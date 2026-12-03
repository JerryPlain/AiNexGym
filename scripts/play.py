#!/usr/bin/env python
"""Run a trained policy at a fixed forward speed: in the interactive viewer, or headless to a video.

    python scripts/play.py --vel 0.15                                 # viewer, v2
    python scripts/play.py --vel 0.15 --record walk.mp4 --seconds 8   # headless, MP4 or GIF
    python scripts/play.py --variant v1 --vel 0.2                     # the original v1 policy

``--checkpoint`` defaults to the released policy of ``--variant`` (``checkpoints/ainex_walk_v2`` or
``checkpoints/ainex_walk``). v2 holds its heading with the outer loop of ``scripts/compare.py``.
Headless recording renders with the Genesis rasteriser; without a display set
``PYOPENGL_PLATFORM=egl`` (Mesa's software EGL also works on CPU-only machines).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import genesis as gs

from ainexgym.env import AinexEnv
from ainexgym.policy import checkpoint_for, hold_heading, load_policy, run_configs
from ainexgym.render import CameraEnv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="v2", help="v1, v2 or a v2 ablation")
    ap.add_argument("--checkpoint", type=Path, help="default: the released policy of --variant")
    ap.add_argument("--vel", type=float, default=0.2, help="forward speed command (m/s)")
    ap.add_argument("--record", type=Path, help="write a video (.mp4 or .gif) instead of opening the viewer")
    ap.add_argument("--seconds", type=float, default=10.0, help="recording length")
    ap.add_argument("--fps", type=int, default=50, help="recording frame rate (the simulation runs at 100 Hz)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0")
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu if args.device == "cpu" else gs.gpu)
    env_cfg, obs_cfg, reward_cfg, command_cfg = run_configs(args.variant, args.vel)
    if args.record is None:
        env = AinexEnv(1, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=True, device=args.device)
    else:
        env = CameraEnv(1, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False, device=args.device)
    policy = load_policy(env, args.checkpoint or checkpoint_for(args.variant), args.device)

    def step(obs):
        out = env.step(policy(obs))
        if args.variant != "v1":
            hold_heading(env)
        return out[0]

    obs, _ = env.reset()
    if args.record is None:
        while True:
            obs = step(obs)

    import imageio.v2 as imageio

    stride = max(1, round(1.0 / (args.fps * env.dt)))
    frames = []
    for k in range(int(args.seconds / env.dt)):
        obs = step(obs)
        if k % stride == 0:
            frames.append(env.follow())
    args.record.parent.mkdir(parents=True, exist_ok=True)
    if args.record.suffix == ".gif":
        imageio.mimsave(args.record, frames, duration=1000 * stride * env.dt, loop=0)
    else:
        imageio.mimsave(args.record, frames, fps=round(1.0 / (stride * env.dt)), quality=8)
    print(f"wrote {args.record} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
