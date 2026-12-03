#!/usr/bin/env python
"""Measure what the README section "What changed from v1 to v2" quotes, for v1 or v2.

    rest       the robot standing on its default pose with a zero action for 1 s: torso height and
               every link with a contact force above 1 N (v1: the hidden hip links push on each other)
    rollout    the trained policy under training conditions (randomised episode starts, commands
               resampled every 3 s): share of each reward group in the total |reward| and the mean
               distance to the gait reference ||q - q0 - q_ref|| over the joints that reward uses

    python scripts/measure_fixes.py --variant v1
    python scripts/measure_fixes.py --variant v2 --robots 256 --seconds 6
"""
from __future__ import annotations

import argparse
import json

import genesis as gs
import numpy as np
import torch

GROUPS = {
    "gait": ["joint_pos", "feet_contact_number", "feet_air_time", "foot_slip", "feet_clearance", "feet_distance",
             "knee_distance"],
    "velocity tracking": ["tracking_lin_vel", "tracking_ang_vel", "vel_mismatch_exp", "low_speed", "track_vel_hard"],
    "posture": ["default_joint_pos", "orientation", "base_height"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["v1", "v2"], default="v1")
    ap.add_argument("--robots", type=int, default=256)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    gs.init(backend=gs.cpu if args.device == "cpu" else gs.gpu, logging_level="error")
    torch.manual_seed(args.seed)
    from ainexgym.config import task_configs
    from ainexgym.env import AinexEnv
    from ainexgym.policy import checkpoint_for, load_policy

    cfgs = task_configs(args.variant)
    out = {"variant": args.variant}

    env = AinexEnv(1, *cfgs, device=args.device)
    env.reset()
    for _ in range(int(1.0 / env.dt)):
        env.step(torch.zeros((1, env.num_actions), device=env.device))
    force = env.links_net_force[0].norm(dim=-1)
    out["rest"] = {"torso_height_m": round(float(env.base_pos[0, 2]), 4),
                   "contact_force_N": {link.name: round(float(force[i]), 1)
                                       for i, link in enumerate(env.robot.links) if force[i] > 1.0},
                   "body_weight_N": round(sum(link.get_mass() for link in env.robot.links) * 9.81, 1)}

    env = AinexEnv(args.robots, *cfgs, device=args.device)
    policy = load_policy(env, checkpoint_for(args.variant), args.device)
    total = {name: 0.0 for name in env.reward_functions}
    for name, fn in list(env.reward_functions.items()):
        def counted(fn=fn, name=name):
            r = fn()
            total[name] += float((r * env.reward_scales[name]).abs().sum())
            return r
        env.reward_functions[name] = counted
    obs, _ = env.reset()
    env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
    joints = [2, 3, 4, 8, 9, 10] if env.design_v2 else [2, 3, 8, 9]
    err = []
    with torch.no_grad():
        for _ in range(int(args.seconds / env.dt)):
            obs, *_ = env.step(policy(obs))
            e = (env.dof_pos - env.default_dof_pos - env.ref_dof_pos)[:, joints]
            err.append(float(e.norm(dim=1).mean()))
    s = sum(total.values())
    share = {g: 100 * sum(total.get(t, 0.0) for t in terms) / s for g, terms in GROUPS.items()}
    share["regularisation"] = 100 - sum(share.values())
    out["reward_share_pct"] = {k: round(v, 1) for k, v in share.items()}
    out["reward_share_pct"]["joint_pos (follow the reference)"] = round(100 * total["joint_pos"] / s, 1)
    out["gait_reference_error_rad"] = round(float(np.mean(err)), 3)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
