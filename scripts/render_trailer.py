#!/usr/bin/env python
"""Render the trailer: a fast camera move through a Genesis scene full of robots.

100 robots run the released v2 policy in one scene: marching rows walk forward with their heading
held, the rows between them turn on the spot. One robot steps out in front and plays a scripted
sequence: walk, turn left, walk, a sideways push (shown in slow motion), stand. The camera

    0-2.2 s     orbits above the whole group
    2.2-4.2 s   cranes down onto the robot in front
    4.2-12.6 s  circles it, cutting on the action: low and in front for the turn, beside it for
                the push, behind it as it stops
    12.6-15 s   pulls back up to the group

Frames are taken at exact multiples of the 100 Hz control step (every second step: 50 fps; every
step during the 2x slow motion), so the motion is even. Camera targets are low-pass filtered so the
gait does not shake the camera. The frame is 2.35:1 with captions in the bars, never over the
picture. Shadows need a GPU renderer (Genesis turns them off for Mesa's software rasteriser):

    PYOPENGL_PLATFORM=egl python scripts/render_trailer.py --device cuda:0 --out docs/assets/trailer

writes ``<out>.mp4`` (1920 x 1080 at 50 fps, for web pages), ``<out>.gif`` (the picture only, for
the README) and a still ``<out>.png``.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import genesis as gs
import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from ainexgym.policy import checkpoint_for, load_policy, run_configs
from ainexgym.render import CameraEnv

W, H, BAR = 1920, 1080, 132                      # output frame and letterbox bars (picture 1920 x 816)
SECONDS = 15.0
#: the robot in front: (start s, forward m/s, turn rad/s or None = hold the heading reached)
HERO_PLAN = [(0.0, 0.15, None), (6.5, 0.10, 0.45), (8.5, 0.15, None), (11.3, 0.0, None)]
PUSH_T, PUSH_V = 10.0, 0.3                      # sideways kick (m/s) of the robot in front
SLOW = (9.8, 11.0)                              # 2x slow motion: a frame every control step
#: camera blend between the aerial orbit (0) and the shot around the robot in front (1)
BLEND = [(0.0, 0.0), (2.2, 0.0), (4.2, 1.0), (12.6, 1.0), (15.0, 0.0)]
#: shots around the robot in front: time, distance (m), azimuth from its heading (deg, 0 = in front),
#: elevation (deg), look-at height (m), field of view (deg); two rows 0.1 ms apart are a cut
SHOTS = [(2.2, 2.6, 200, 35, 0.16, 38), (4.2, 1.25, 165, 18, 0.16, 40), (6.5, 1.0, 60, 12, 0.16, 44),
         (6.5001, 0.8, 25, 3, 0.13, 50), (8.5, 0.95, -10, 6, 0.14, 46),
         (8.5001, 1.6, -100, 22, 0.16, 36), (9.7, 1.1, -60, 8, 0.15, 40), (11.2, 0.95, -35, 6, 0.15, 42),
         (11.2001, 1.2, -150, 16, 0.16, 38), (12.6, 1.3, -230, 22, 0.16, 38), (15.0, 2.6, -280, 36, 0.16, 38)]
CAPTIONS = [(0.2, 2.4, "{n} robots  ·  one policy  ·  simulated in parallel in Genesis"),
            (4.3, 6.4, "walk  ·  heading held"),
            (6.6, 8.4, "turn left  ·  0.45 rad/s"),
            (9.8, 11.1, "push recovery  ·  slow motion"),
            (11.4, 12.6, "stand"),
            (12.9, 15.0, "AiNexGym  ·  reinforcement learning for the AiNex humanoid")]


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def keyframed(table, t: float, columns: slice):
    """Smoothstep interpolation of the rows of ``table`` (first column: time) at ``t``."""
    rows = np.asarray([r[columns] for r in table], float)
    times = np.asarray([r[0] for r in table], float)
    if t <= times[0]:
        return rows[0]
    if t >= times[-1]:
        return rows[-1]
    i = int(np.searchsorted(times, t) - 1)
    a = smoothstep((t - times[i]) / (times[i + 1] - times[i]))
    return (1 - a) * rows[i] + a * rows[i + 1]


def make_env_class():
    class TrailerEnv(CameraEnv):
        show_world_frame = False
        vis_style = dict(shadow=True)                                  # the Genesis look, with shadows

        def __init__(self, *args, **kwargs):
            self.cmd = None
            super().__init__(*args, **kwargs)

        def _resample_commands(self, envs_idx):
            self.commands[envs_idx] = 0.0 if self.cmd is None else self.cmd[envs_idx]

    return TrailerEnv


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def caption_at(t: float):
    for t0, t1, text in CAPTIONS:
        if t0 <= t <= t1:
            return text, min(1.0, (t - t0) / 0.25, (t1 - t) / 0.25)
    return None, 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, help="default: the released v2 policy")
    ap.add_argument("--grid", type=int, default=10, help="robots per row (grid x grid robots)")
    ap.add_argument("--spacing", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=50, help="output rate; 100 / fps control steps per frame")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 (shadows, reflections) or cpu")
    ap.add_argument("--gif-width", type=int, default=520)
    ap.add_argument("--gif-fps", type=float, default=12.5)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/trailer"))
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu if args.device == "cpu" else gs.gpu)
    n = args.grid ** 2
    env_cfg, obs_cfg, reward_cfg, command_cfg = run_configs("v2", 0.15)
    env_cfg = {**env_cfg, "episode_length_s": 10 * SECONDS}          # no time-out resets during the take
    Env = make_env_class()
    env = Env(n, env_cfg, obs_cfg, reward_cfg, command_cfg, device=args.device, render_envs=range(n),
              env_spacing=(args.spacing, args.spacing), resolution=(W, H - 2 * BAR), fov=38)
    policy = load_policy(env, args.checkpoint or checkpoint_for("v2"), args.device)
    dev = env.device

    # the formation: marching rows and turning rows; the robot in front steps out of the front row
    env.reset()
    drawn = env.drawn_offsets()
    rows = np.unique(np.round(drawn[:, 1], 3))
    row_of = np.searchsorted(rows, np.round(drawn[:, 1], 3))
    front = drawn[:, 0] == drawn[:, 0].max()
    hero = int(np.flatnonzero(front)[np.argmin(np.abs(drawn[front, 1] - drawn[:, 1].mean()))])
    marching = (row_of % 2 == 0)
    marching[hero] = False
    spin = np.where(np.arange(n) % 2 == 0, 0.5, -0.5)
    standing = (~marching) & (np.arange(n) % 5 == 0)
    standing[hero] = False

    env.cmd = torch.zeros((n, 3), device=dev)
    obs, _ = env.reset()
    p0 = env.robot.get_pos()[hero:hero + 1].clone()
    p0[0, 0] += 2.5                                                  # 2.5 m ahead of the front row
    env.robot.set_pos(p0, envs_idx=[hero])
    target = torch.zeros(n, device=dev)

    dt = env.dt
    frames, gif_frames = [], []
    h_pos, h_yaw, c_pos = None, None, None
    steps_per_frame = max(1, round(1.0 / (args.fps * dt)))
    big, small, title = font(26), font(17), font(19, True)
    k = 0
    while k * dt < SECONDS:
        t = k * dt
        # commands
        yaw = env.base_euler[:, 2]
        cmd = torch.zeros((n, 3), device=dev)
        err = torch.remainder(target - yaw + math.pi, 2 * math.pi) - math.pi
        m = torch.as_tensor(marching, device=dev)
        cmd[m, 0] = 0.15
        cmd[m, 2] = torch.clip(0.5 * err[m], -0.5, 0.5)
        s = torch.as_tensor((~marching) & (~standing), device=dev)
        s[hero] = False
        cmd[s, 0] = 0.05
        cmd[s, 2] = torch.as_tensor(spin, device=dev, dtype=cmd.dtype)[s]
        _, vx, turn = [p for p in HERO_PLAN if p[0] <= t][-1]
        prev = [p for p in HERO_PLAN if p[0] <= t - dt]
        if turn is None and (k == 0 or (prev and prev[-1][2] is not None)):
            target[hero] = yaw[hero]
        cmd[hero, 0] = vx
        cmd[hero, 2] = turn if turn is not None else (float(torch.clip(0.5 * err[hero], -0.5, 0.5)) if vx else 0.0)
        env.commands[:] = cmd
        env.cmd = cmd
        if abs(t - PUSH_T) < dt / 2:
            vel = env.robot.get_dofs_velocity(dofs_idx_local=[0, 1], envs_idx=[hero])
            c, s_ = math.cos(float(yaw[hero])), math.sin(float(yaw[hero]))
            kick = torch.tensor([[-s_ * PUSH_V, c * PUSH_V]], device=dev, dtype=vel.dtype)
            env.robot.set_dofs_velocity(vel + kick, dofs_idx_local=[0, 1], envs_idx=[hero])
        obs, *_ = env.step(policy(obs))
        k += 1

        # smoothed targets of the camera
        pos = env.base_pos.cpu().numpy()[:, :2] + drawn
        hp = np.array([pos[hero, 0], pos[hero, 1], 0.0])
        hy = float(env.base_euler[hero, 2])
        cp = np.r_[pos[np.arange(n) != hero].mean(axis=0), 0.0]
        h_pos = hp if h_pos is None else h_pos + 0.04 * (hp - h_pos)
        h_yaw = hy if h_yaw is None else h_yaw + 0.03 * math.remainder(hy - h_yaw, 2 * math.pi)
        c_pos = cp if c_pos is None else c_pos + 0.04 * (cp - c_pos)
        stride = 1 if SLOW[0] <= t < SLOW[1] else steps_per_frame
        if k % stride:
            continue

        # camera: aerial orbit, the shot around the robot in front, and the blend between them
        a = math.radians(-60.0 + 14.0 * t)
        reach = 0.9 * args.grid
        a_pos = c_pos + np.array([reach * math.cos(a), reach * math.sin(a), 0.65 * reach])
        a_look, a_fov = c_pos.copy(), 40.0
        dist, az, el, lz, fov = keyframed(SHOTS, t, slice(1, 6))
        ang, elv = h_yaw + math.radians(az), math.radians(el)
        f_look = h_pos + np.array([0.0, 0.0, lz])
        f_pos = f_look + dist * np.array([math.cos(elv) * math.cos(ang), math.cos(elv) * math.sin(ang), math.sin(elv)])
        w = float(keyframed(BLEND, t, slice(1, 2))[0])
        wz = w ** 2                                                  # stay high longer, drop at the end
        cam = np.r_[(1 - w) * a_pos[:2] + w * f_pos[:2], (1 - wz) * a_pos[2] + wz * f_pos[2]]
        wl = math.sqrt(w)                                            # turn towards the robot early
        look = (1 - wl) * a_look + wl * f_look
        env.camera.set_params(fov=(1 - w) * a_fov + w * fov)
        picture = env.frame(cam, look)

        canvas = Image.new("RGB", (W, H), (6, 10, 16))
        canvas.paste(Image.fromarray(picture), (0, BAR))
        d = ImageDraw.Draw(canvas)
        d.text((48, BAR // 2), "AiNexGym", font=title, fill=(210, 216, 228), anchor="lm")
        d.text((W - 48, BAR // 2), "v2 policy  ·  Genesis", font=small, fill=(120, 130, 148), anchor="rm")
        text, alpha = caption_at(t)
        if text:
            text = text.format(n=n)
            g = int(225 * alpha + 4 * (1 - alpha))
            d.text((W // 2, H - BAR // 2), text, font=big, fill=(g, g, min(255, g + 8)), anchor="mm")
        fade = min(1.0, t / 0.4, (SECONDS - t) / 0.4)
        frame = (np.asarray(canvas).astype(np.float32) * fade).astype(np.uint8)
        frames.append(frame)
        if len(frames) % max(1, round(args.fps / args.gif_fps)) == 0:
            gif_frames.append(Image.fromarray(picture).resize((args.gif_width, round(args.gif_width * (H - 2 * BAR) / W)),
                                                               Image.LANCZOS))
        if len(frames) % 60 == 0:
            print(f"frame {len(frames)}  t = {t:.1f} s", flush=True)

    import imageio.v2 as imageio

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frames[int(len(frames) * 0.42)]).save(args.out.with_suffix(".png"))
    imageio.mimwrite(args.out.with_suffix(".mp4"), frames, fps=args.fps, codec="libx264", quality=None,
                     macro_block_size=8, ffmpeg_params=["-crf", "21", "-preset", "slow", "-pix_fmt", "yuv420p"])
    pal = [f.quantize(colors=192, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in gif_frames]
    pal[0].save(args.out.with_suffix(".gif"), save_all=True, append_images=pal[1:],
                duration=int(1000 / args.gif_fps), loop=0, optimize=True, disposal=1)
    print(f"wrote {args.out}.mp4 / .gif / .png  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
