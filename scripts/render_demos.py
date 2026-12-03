#!/usr/bin/env python
"""Render the demo clips: one per behaviour (MP4 for the web demo, GIF for the README).

    stand        zero command: stands still
    walk         0.15 m/s, an outer heading loop keeps the heading
    turn_left    0.1 m/s while turning at +0.4 rad/s
    turn_right   0.1 m/s while turning at -0.4 rad/s
    push         walking at 0.1 m/s, pushed sideways (0.3 m/s) at 2 s and 4 s
    v1_vs_v2     the same straight-walking request, v1 (left) and v2 (right) side by side

    PYOPENGL_PLATFORM=egl python scripts/render_demos.py --variant v2 --checkpoint logs/v2_s1/model_3000.pt \\
        --v1-checkpoint checkpoints/ainex_walk/model_1900.pt --out docs/demo/clips
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import genesis as gs
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from ainexgym.config import task_configs
from ainexgym.env import wrap_to_pi
from ainexgym.policy import load_policy
from ainexgym.render import CameraEnv

MODES = {  # vx, wz, heading hold, pushes (s)
    "stand": (0.0, 0.0, False, ()),
    "walk": (0.15, 0.0, True, ()),
    "turn_left": (0.10, 0.4, False, ()),
    "turn_right": (0.10, -0.4, False, ()),
    "push": (0.10, 0.0, True, (2.0, 4.0)),
}
FONT = Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"


def make_env(variant, size, command):
    env_cfg, obs_cfg, reward_cfg, command_cfg = task_configs(variant)
    env_cfg = {**env_cfg, "robust": None, "resampling_time_s": 1e6}
    command_cfg = {**command_cfg, "lin_vel_x_range": [0.0, 0.0], "lin_vel_y_range": [0.0, 0.0],
                   "ang_vel_range": [0.0, 0.0], "heading_prob": 0.0, "stand_prob": 0.0, "zero_below": 0.0}
    env = CameraEnv(1, env_cfg, obs_cfg, reward_cfg, command_cfg, device="cpu", resolution=size, fov=38)
    env.max_episode_length = 10**9
    env.demo_command = torch.tensor([command], dtype=torch.float32)
    return env


BG = (12, 16, 26)


def compose(frame: np.ndarray, path: np.ndarray, extent, title: str, sub: str = "",
            accent=(255, 255, 255)) -> np.ndarray:
    """The render with a title band above it and a top view of the path beside it (no overlays)."""
    H, W = frame.shape[:2]
    head, side = max(34, H // 9), int(0.45 * H)
    canvas = Image.new("RGB", (W + side, H + head), BG)
    canvas.paste(Image.fromarray(frame), (0, head))
    d = ImageDraw.Draw(canvas, "RGBA")
    big = ImageFont.truetype(str(FONT), max(14, head // 2))
    small = ImageFont.truetype(str(FONT), max(11, head // 3))
    d.text((12, head // 2), title, font=big, fill=accent, anchor="lm")
    if sub:
        d.text((24 + d.textlength(title, font=big), head // 2), sub, font=small, fill=accent, anchor="lm")
    d.text((W + side // 2, head + 16), "top view", font=small, fill=(150, 160, 175), anchor="mm")
    m = side - 20
    ox, oy = W + 10, head + 32
    d.rounded_rectangle([ox, oy, ox + m, oy + m], radius=8, fill=(22, 28, 42), outline=(255, 255, 255, 60))
    (x0, x1), (y0, y1) = extent
    sc = (m - 16) / max(x1 - x0, y1 - y0)
    pts = [(ox + 8 + (x - x0) * sc, oy + m - 8 - (y - y0) * sc) for x, y in path]
    if len(pts) > 1:
        d.line(pts, fill=(102, 204, 238, 255), width=3, joint="curve")
    if pts:
        cx, cy = pts[-1]
        d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(255, 196, 92, 255))
    return np.asarray(canvas)


def rollout(env, policy, seconds, heading, pushes, fps):
    obs, _ = env.reset()
    env.commands[:] = env.demo_command
    stride = max(1, round(1.0 / (fps * env.dt)))
    push_steps = {int(t / env.dt) for t in pushes}
    frames, banner, path = [], 0, []
    for k in range(int(seconds / env.dt)):
        if heading:
            env.commands[:, 2] = torch.clip(0.5 * wrap_to_pi(-env.base_euler[:, 2]), -0.5, 0.5)
        if k in push_steps:
            vel = env.robot.get_dofs_velocity(dofs_idx_local=[0, 1])
            yaw = float(env.base_euler[0, 2])
            side = torch.tensor([[-math.sin(yaw), math.cos(yaw)]]) * 0.3
            env.robot.set_dofs_velocity(vel + side, dofs_idx_local=[0, 1])
            banner = int(0.6 / env.dt)
        obs, *_ = env.step(policy(obs))
        path.append(env.base_pos[0, :2].cpu().numpy().copy())
        if k % stride == 0:
            frame = env.follow(offset=(0.55, -0.75, 0.30))
            frames.append((frame, banner > 0, len(path)))
        banner -= 1
    path = np.array(path)
    lo, hi = path.min(axis=0) - 0.15, path.max(axis=0) + 0.15
    span = max(hi - lo)
    mid = (lo + hi) / 2
    extent = ((mid[0] - span / 2, mid[0] + span / 2), (mid[1] - span / 2, mid[1] + span / 2))
    return [(f, pushed, path[:n]) for f, pushed, n in frames], extent


def save(frames, path: Path, fps: int, gif_width: int = 480):
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path.with_suffix(".mp4"), frames, fps=fps, quality=7, macro_block_size=8)
    small = [Image.fromarray(f).resize((gif_width, int(gif_width * f.shape[0] / f.shape[1])), Image.LANCZOS)
             for f in frames[::2]]
    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=96, dither=Image.NONE) for im in small]
    pal[0].save(path.with_suffix(".gif"), save_all=True, append_images=pal[1:], duration=int(2000 / fps), loop=0,
                optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="v2")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--v1-checkpoint", type=Path)
    ap.add_argument("--modes", nargs="+", default=[*MODES, "v1_vs_v2"])
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", type=int, nargs=2, default=[640, 400])
    ap.add_argument("--out", type=Path, default=Path("docs/demo/clips"))
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu)
    titles = {"stand": "Stand", "walk": "Walk  0.15 m/s", "turn_left": "Turn left", "turn_right": "Turn right",
              "push": "Push recovery"}
    for mode in args.modes:
        if mode == "v1_vs_v2":
            continue
        vx, wz, heading, pushes = MODES[mode]
        env = make_env(args.variant, tuple(args.size), [vx, 0.0, wz])
        policy = load_policy(env, args.checkpoint)
        frames, extent = rollout(env, policy, args.seconds, heading, pushes, args.fps)
        out = [compose(f, path, extent, titles[mode], "push!" if pushed else "",
                       (255, 196, 92) if pushed else (255, 255, 255)) for f, pushed, path in frames]
        save(out, args.out / mode, args.fps)
        print(f"wrote {args.out / mode}.mp4/.gif", flush=True)

    if "v1_vs_v2" in args.modes and args.v1_checkpoint:
        clips = []
        for variant, ckpt, name in (("v1", args.v1_checkpoint, "v1"), (args.variant, args.checkpoint, "v2")):
            env = make_env(variant, (args.size[0] // 2 * 2 // 2 + args.size[0] // 4, args.size[1]), [0.15, 0.0, 0.0])
            policy = load_policy(env, ckpt)
            frames, extent = rollout(env, policy, args.seconds * 1.5, True, (), args.fps)
            clips.append([compose(f, path, extent, name, "asked to walk straight") for f, _, path in frames])
        gap = np.full((clips[0][0].shape[0], 8, 3), 40, np.uint8)
        both = [np.concatenate([a, gap, b], axis=1) for a, b in zip(*clips)]
        save(both, args.out / "v1_vs_v2", args.fps, gif_width=720)
        print(f"wrote {args.out / 'v1_vs_v2'}.mp4/.gif", flush=True)


if __name__ == "__main__":
    main()
