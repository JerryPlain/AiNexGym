#!/usr/bin/env python
"""Drive a trained policy from the keyboard while the Genesis viewer shows the robot.

    python scripts/teleop.py --checkpoint checkpoints/ainex_walk_v2/model.pt

Keys (typed in this terminal):  W / S  faster / slower    A / D  turn left / right
                                space  stop (stand)        Q      quit

The forward-speed command moves in 0.05 m/s steps within [-0.1, 0.25] m/s and the turn command in
0.2 rad/s steps within [-0.5, 0.5] rad/s. Requires a display; on Linux and macOS.
"""
from __future__ import annotations

import argparse
import select
import sys
import termios
import tty
from pathlib import Path

import genesis as gs
import torch

from ainexgym.config import task_configs
from ainexgym.env import AinexEnv
from ainexgym.policy import load_policy

ROOT = Path(__file__).resolve().parents[1]


def read_key():
    """A key press, or ``None`` if none is waiting (non-blocking)."""
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.read(1)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "ainex_walk_v2" / "model.pt")
    ap.add_argument("--variant", default="v2")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu if args.device == "cpu" else gs.gpu)
    env_cfg, obs_cfg, reward_cfg, command_cfg = task_configs(args.variant)
    env_cfg = {**env_cfg, "robust": None, "resampling_time_s": 1e6}
    command_cfg = {**command_cfg, "lin_vel_x_range": [0.0, 0.0], "lin_vel_y_range": [0.0, 0.0],
                   "ang_vel_range": [0.0, 0.0], "heading_prob": 0.0, "stand_prob": 0.0, "zero_below": 0.0}
    env = AinexEnv(1, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=True, device=args.device)
    env.max_episode_length = 10**9
    policy = load_policy(env, args.checkpoint, args.device)
    obs, _ = env.reset()
    vx, wz = 0.0, 0.0
    print(__doc__.split("Keys")[1].split("The forward")[0])

    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    try:
        while True:
            key = read_key()
            if key:
                key = key.lower()
                if key == "q":
                    break
                vx = {"w": min(vx + 0.05, 0.25), "s": max(vx - 0.05, -0.1)}.get(key, vx)
                wz = {"a": min(wz + 0.2, 0.5), "d": max(wz - 0.2, -0.5)}.get(key, wz)
                if key == " ":
                    vx, wz = 0.0, 0.0
                print(f"\rcommand: forward {vx:+.2f} m/s, turn {wz:+.1f} rad/s   ", end="", flush=True)
            env.commands[:] = torch.tensor([[vx, 0.0, wz]], device=env.device)
            if env.reset_buf.any():                           # fell over: start again
                obs, _ = env.reset()
            obs, *_ = env.step(policy(obs))
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        print()


if __name__ == "__main__":
    main()
