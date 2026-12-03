#!/usr/bin/env python
"""Render the README animation: a grid of AiNex robots, each walking at its own commanded speed.

All robots run the released policy of ``--variant`` in one Genesis scene (the way the policy was
trained, thousands at a time). Each gets a fixed forward-speed command, spread over ``--speeds``;
v2 robots hold their heading with the outer loop of ``scripts/compare.py``. A camera slowly circles
the grid. Writes an optimised GIF (and the middle frame as PNG).

    PYOPENGL_PLATFORM=egl python scripts/render_hero.py --out docs/assets/hero.gif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import genesis as gs
import numpy as np
import torch
from PIL import Image

from ainexgym.policy import checkpoint_for, hold_heading, load_policy, run_configs
from ainexgym.render import CameraEnv


class ParadeEnv(CameraEnv):
    """Robot ``i`` always receives forward-speed command ``speeds[i]``."""

    def __init__(self, speeds, *args, **kwargs):
        self.speeds = torch.as_tensor(speeds, dtype=torch.float32)
        super().__init__(*args, **kwargs)

    def _resample_commands(self, envs_idx):
        self.commands[envs_idx, 0] = self.speeds.to(self.commands.device)[envs_idx]
        self.commands[envs_idx, 1:] = 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="v2", help="v1 or v2")
    ap.add_argument("--checkpoint", type=Path, help="default: the released policy of --variant")
    ap.add_argument("--grid", type=int, default=4, help="robots per row (grid x grid robots)")
    ap.add_argument("--spacing", type=float, default=0.8, help="distance between robots (m), visual only")
    ap.add_argument("--speeds", type=float, nargs=2, default=[0.1, 0.2], help="command range (m/s)")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--warmup", type=float, default=1.5, help="simulated before recording starts (s)")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--size", type=int, nargs=2, default=[880, 440])
    ap.add_argument("--orbit-deg", type=float, default=30.0, help="camera sweep over the clip")
    ap.add_argument("--out", type=Path, default=Path("docs/assets/hero.gif"))
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu)
    n = args.grid ** 2
    rng = np.random.default_rng(0)
    speeds = rng.permutation(np.linspace(*args.speeds, n))
    env_cfg, obs_cfg, reward_cfg, command_cfg = run_configs(args.variant, float(speeds.mean()))
    env = ParadeEnv(speeds, n, env_cfg, obs_cfg, reward_cfg, command_cfg, device="cpu",
                    render_envs=range(n), env_spacing=(args.spacing, args.spacing),
                    resolution=tuple(args.size), fov=32)
    policy = load_policy(env, args.checkpoint or checkpoint_for(args.variant), "cpu")

    obs, _ = env.reset()
    stride = max(1, round(1.0 / (args.fps * env.dt)))
    n_rec = int(args.seconds / env.dt)
    frames = []
    off = np.asarray(env.scene.envs_offset, float)[:, :2]
    centre = (off - off.min(axis=0)).mean(axis=0)       # the renderer lays the grid out from the origin
    start = env.base_pos.cpu().numpy()[:, :2].mean(axis=0)
    radius = 1.5 * args.spacing * args.grid + 0.3
    for k in range(int(args.warmup / env.dt) + n_rec):
        obs, *_ = env.step(policy(obs))
        if args.variant != "v1":
            hold_heading(env)
        rec = k - int(args.warmup / env.dt)
        if rec >= 0 and rec % stride == 0:
            a = np.deg2rad(-35.0 + args.orbit_deg * rec / n_rec)
            look = centre + env.base_pos.cpu().numpy()[:, :2].mean(axis=0) - start   # follow the group
            pos = (look[0] + radius * np.cos(a), look[1] + radius * np.sin(a), 0.55 * radius)
            frames.append(env.frame(pos, (look[0], look[1], 0.0)))
            if len(frames) % 20 == 0:
                print(f"frame {len(frames)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frames[len(frames) // 2]).save(args.out.with_suffix(".png"))
    imgs = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=96, dither=Image.NONE) for f in frames]
    imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=int(1000 / args.fps), loop=0,
                 optimize=True, disposal=1)
    print(f"wrote {args.out}  {len(frames)} frames  {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
