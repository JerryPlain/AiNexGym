#!/usr/bin/env python
"""Measure how well a policy tracks fixed forward-speed commands.

For every commanded speed, ``--num-envs`` robots walk one full episode (10 s) from standing.
Reported per command, after a 2 s start-up: mean forward and lateral speed in the robot frame
(the command is a robot-frame velocity), speed along the walked path, mean yaw rate and turn
radius, torso height, and the fraction of robots that fell before the time limit.

    python scripts/evaluate.py --vel 0.1 0.2 0.3 --out results/eval.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from ainexgym.config import task_configs
from ainexgym.env import AinexEnv
from ainexgym.policy import DEFAULT_CHECKPOINT, fixed_command, load_policy


def evaluate(env, policy, steps: int, settle_s: float = 2.0) -> dict:
    """One episode of ``steps`` control steps for every robot. Speeds are averaged after the
    first ``settle_s`` seconds (the start from standing); robots that fall are excluded."""
    obs, _ = env.reset()
    fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    v_body, yaw, xy = [], [], []
    for _ in range(steps):
        obs, _, _, dones, extras = env.step(policy(obs))
        fell |= dones.bool() & (extras["time_outs"] == 0)
        v_body.append(env.base_lin_vel[:, :2].cpu().numpy().copy())
        yaw.append(env.base_euler[:, 2].cpu().numpy().copy())
        xy.append(env.base_pos[:, :2].cpu().numpy().copy())
    ok = ~fell.cpu().numpy()
    k0 = int(round(settle_s / env.dt))
    v_body, xy = np.stack(v_body)[k0:], np.stack(xy)[k0:]
    heading = np.unwrap(np.stack(yaw), axis=0)[k0:]                 # (T, envs) rad
    window = (len(heading) - 1) * env.dt
    path = np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=-1), axis=0)
    out = {"fall_rate": float(1.0 - ok.mean()), "num_envs": int(env.num_envs), "window_s": window}
    if ok.any():
        yaw_rate = (heading[-1] - heading[0]) / window
        out.update({
            "forward_speed_mps": float(v_body[:, ok, 0].mean()),        # robot frame: what is commanded
            "lateral_speed_mps": float(v_body[:, ok, 1].mean()),
            "path_speed_mps": float(path[ok].mean() / window),
            "yaw_rate_deg_s": float(np.degrees(yaw_rate[ok].mean())),
            "turn_radius_m": float(np.mean(path[ok] / window / np.abs(yaw_rate[ok]))),
            "torso_height_m": float(env.base_pos[torch.as_tensor(ok), 2].mean()),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--vel", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--num-envs", type=int, default=1, help="robots per command (rollouts are deterministic)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu if args.device == "cpu" else gs.gpu)
    env_cfg, obs_cfg, reward_cfg, _ = task_configs()
    steps = int(round(env_cfg["episode_length_s"] / env_cfg["dt"]))
    results = {}
    for v in args.vel:
        env = AinexEnv(args.num_envs, env_cfg, obs_cfg, reward_cfg, fixed_command(v), device=args.device)
        r = evaluate(env, load_policy(env, args.checkpoint, args.device), steps)
        results[f"{v:.2f}"] = {"command_mps": v, **r}
        print(f"command {v:.2f} m/s: forward {r.get('forward_speed_mps', float('nan')):.3f} m/s, "
              f"path {r.get('path_speed_mps', float('nan')):.3f} m/s, "
              f"yaw rate {r.get('yaw_rate_deg_s', float('nan')):+.1f} deg/s, "
              f"radius {r.get('turn_radius_m', float('nan')):.2f} m, "
              f"height {r.get('torso_height_m', float('nan')):.3f} m, falls {100 * r['fall_rate']:.0f} %", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
