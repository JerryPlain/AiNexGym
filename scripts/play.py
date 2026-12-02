#!/usr/bin/env python
"""Run a trained policy at a fixed forward speed: in the interactive viewer, or headless to a video.

    python scripts/play.py --vel 0.2                                  # viewer
    python scripts/play.py --vel 0.2 --record walk.mp4 --seconds 8    # headless, MP4 or GIF

``--checkpoint`` defaults to the released policy (``checkpoints/ainex_walk/model_1900.pt``).
Headless recording renders with the Genesis rasteriser; without a display set
``PYOPENGL_PLATFORM=egl`` (Mesa's software EGL also works on CPU-only machines).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import genesis as gs

from ainexgym.config import task_configs
from ainexgym.env import AinexEnv
from ainexgym.policy import DEFAULT_CHECKPOINT, fixed_command, load_policy
from ainexgym.render import CameraEnv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--vel", type=float, default=0.2, help="forward speed command (m/s)")
    ap.add_argument("--record", type=Path, help="write a video (.mp4 or .gif) instead of opening the viewer")
    ap.add_argument("--seconds", type=float, default=10.0, help="recording length")
    ap.add_argument("--fps", type=int, default=50, help="recording frame rate (the simulation runs at 100 Hz)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0")
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu if args.device == "cpu" else gs.gpu)
    env_cfg, obs_cfg, reward_cfg, _ = task_configs()
    command_cfg = fixed_command(args.vel)
    if args.record is None:
        env = AinexEnv(1, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=True, device=args.device)
    else:
        env = CameraEnv(1, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False, device=args.device)
    policy = load_policy(env, args.checkpoint, args.device)

    obs, _ = env.reset()
    if args.record is None:
        while True:
            obs, *_ = env.step(policy(obs))

    import imageio.v2 as imageio

    stride = max(1, round(1.0 / (args.fps * env.dt)))
    frames = []
    for k in range(int(args.seconds / env.dt)):
        obs, *_ = env.step(policy(obs))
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
