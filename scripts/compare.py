#!/usr/bin/env python
"""The controlled comparison: v1, v2 and the v2 ablations under identical tests (JSON).

Each policy is tested in the simulator it was trained in (v1 physics for v1), with domain
randomisation switched off; disturbances come only from the tests themselves:

    straight    20 s at 0.15 m/s; an outer heading loop (the same for every policy) asks for yaw
                rate 0.5 * heading error; heading error, sideways drift and the path at the end
    tracking    forward speed (robot frame) and open-loop yaw rate at 0.05 ... 0.25 m/s
    turning     measured yaw rate for commanded -0.4 / 0 / +0.4 rad/s at 0.1 m/s
    robustness  fall rate of 16 robots per cell, 10 s at 0.1 m/s, pushed at 3 s and 6 s in
                random directions, on a grid of push speeds x ground friction (all cells at once)
    gait        one 10 s walk at 0.15 m/s: knee ahead of the hip-ankle line, torque saturation,
                actions beyond the clip, cost of transport, peak foot impact, contact vs gait clock

    python scripts/compare.py --policy v1=v1:checkpoints/ainex_walk/model_1900.pt \\
        --policy v2=v2:logs/v2_s1/model_3000.pt --out results/compare.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import genesis as gs
import numpy as np
import torch
from genesis.utils.geom import inv_quat, transform_by_quat

from ainexgym.config import task_configs
from ainexgym.env import AinexEnv, wrap_to_pi
from ainexgym.policy import load_policy

PUSHES = [0.0, 0.1, 0.2, 0.3, 0.4]           # m/s
FRICTIONS = [0.3, 0.5, 0.8, 1.0, 1.2]


ROBUST_N = int(os.environ.get("ROBUST_N", 16))          # robots per push x friction cell

def make_env(variant: str, commands, device: str) -> AinexEnv:
    """One robot per row of ``commands`` ``(n, 3)``, held fixed; no randomisation, no timeouts."""
    env_cfg, obs_cfg, reward_cfg, command_cfg = task_configs(variant)
    env_cfg = {**env_cfg, "robust": None, "resampling_time_s": 1e6}
    command_cfg = {**command_cfg, "lin_vel_x_range": [0.0, 0.0], "lin_vel_y_range": [0.0, 0.0],
                   "ang_vel_range": [0.0, 0.0], "heading_prob": 0.0, "stand_prob": 0.0, "zero_below": 0.0}
    commands = torch.as_tensor(commands, dtype=torch.float32)
    env = AinexEnv(len(commands), env_cfg, obs_cfg, reward_cfg, command_cfg, device=device)
    env.max_episode_length = 10**9
    env.fixed_commands = commands.to(env.device)
    return env


def start(env, ckpt, device):
    policy = load_policy(env, ckpt, device)
    obs, _ = env.reset()
    env.commands[:] = env.fixed_commands
    return policy, obs


def run(env, policy, obs, steps, on_step=None):
    """Roll out; returns the fall mask. ``on_step(k)`` runs after every step."""
    fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for k in range(steps):
        obs, _, _, done, _ = env.step(policy(obs))
        fell |= done.bool()
        if on_step is not None:
            on_step(k)
    return fell.cpu().numpy()


def straight(variant, ckpt, device, vx=0.15, seconds=20.0) -> dict:
    env = make_env(variant, [[vx, 0.0, 0.0]], device)
    policy, obs = start(env, ckpt, device)
    path = []

    def loop(k):                                          # the same outer heading loop for every policy
        err = wrap_to_pi(-env.base_euler[:, 2])
        env.commands[:, 2] = torch.clip(0.5 * err, -0.5, 0.5)
        path.append(env.base_pos[0, :2].cpu().numpy().copy())

    fell = run(env, policy, obs, int(seconds / env.dt), loop)
    path = np.array(path)
    return {"fell": bool(fell[0]), "path": path[::5].round(4).tolist(),
            "heading_error_deg": float(np.degrees(abs(float(env.base_euler[0, 2])))),
            "lateral_drift_m": float(abs(path[-1, 1])), "distance_m": float(path[-1, 0])}


def tracking(variant, ckpt, device, speeds=(0.05, 0.1, 0.15, 0.2, 0.25), seconds=10.0, settle=2.0) -> dict:
    env = make_env(variant, [[v, 0.0, 0.0] for v in speeds], device)
    policy, obs = start(env, ckpt, device)
    vel, yaw = [], []
    k0 = int(settle / env.dt)

    def log(k):
        if k >= k0:
            vel.append(env.base_lin_vel[:, 0].cpu().numpy().copy())
            yaw.append(env.base_euler[:, 2].cpu().numpy().copy())

    fell = run(env, policy, obs, int(seconds / env.dt), log)
    h = np.unwrap(np.array(yaw), axis=0)
    rate = np.degrees(h[-1] - h[0]) / (len(h) * env.dt)
    return {f"{v:.2f}": {"fell": bool(fell[i]), "speed": float(np.mean(np.array(vel)[:, i])),
                         "yaw_rate_deg_s": float(rate[i])} for i, v in enumerate(speeds)}


def turning(variant, ckpt, device, rates=(-0.4, 0.0, 0.4), vx=0.1, seconds=8.0, settle=2.0) -> dict:
    env = make_env(variant, [[vx, 0.0, w] for w in rates], device)
    policy, obs = start(env, ckpt, device)
    yaw = []
    k0 = int(settle / env.dt)
    run(env, policy, obs, int(seconds / env.dt), lambda k: yaw.append(env.base_euler[:, 2].cpu().numpy().copy())
        if k >= k0 else None)
    h = np.unwrap(np.array(yaw), axis=0)
    rate = (h[-1] - h[0]) / (len(h) * env.dt)
    return {f"{w:+.1f}": float(rate[i]) for i, w in enumerate(rates)}


def robustness(variant, ckpt, device, n=ROBUST_N, seconds=10.0, vx=0.1, seed=0) -> dict:
    """All grid cells at once: robot ``c * n + i`` belongs to cell ``c`` (friction-major)."""
    cells = [(mu, push) for mu in FRICTIONS for push in PUSHES]
    env = make_env(variant, [[vx, 0.0, 0.0]] * (len(cells) * n), device)
    mu = torch.tensor([c[0] for c in cells for _ in range(n)], device=env.device)
    push = torch.tensor([c[1] for c in cells for _ in range(n)], device=env.device)
    # the ground and the soles, not the parts that touch each other inside the hip of the original robot
    env.plane.set_friction_ratio(mu.unsqueeze(1), [0])
    env.robot.set_friction_ratio(mu.unsqueeze(1).repeat(1, len(env.feet_indices)), env.feet_indices)
    policy, obs = start(env, ckpt, device)
    gen = torch.Generator(device=env.device).manual_seed(seed)
    kicks = (int(3 / env.dt), int(6 / env.dt))

    def kick(k):
        if k in kicks:
            ang = torch.rand(env.num_envs, generator=gen, device=env.device) * 2 * math.pi
            vel = env.robot.get_dofs_velocity(dofs_idx_local=[0, 1])
            env.robot.set_dofs_velocity(vel + push.unsqueeze(1) * torch.stack([ang.cos(), ang.sin()], 1),
                                        dofs_idx_local=[0, 1])

    fell = run(env, policy, obs, int(seconds / env.dt), kick)
    grid = fell.reshape(len(FRICTIONS), len(PUSHES), n).mean(axis=2)
    return {"frictions": FRICTIONS, "pushes": PUSHES, "fall_rate": grid.round(4).tolist()}


def motor_torque(env) -> torch.Tensor:
    """What the leg motors of the first robot did in the last physics step. (``env.dofs_force`` is the sum of all
    forces on a joint: the motor's, gravity and the contacts.)"""
    if isinstance(env.scene, gs.Scene):
        applied = env.scene.rigid_solver.dofs_state.qf_applied.to_numpy()[env.motor_dofs, 0]
        return torch.as_tensor(applied, device=env.device)
    return env.robot.get_dofs_control_force(env.motor_dofs)[0]


def gait(variant, ckpt, device, vx=0.15, seconds=10.0, settle=3.0) -> dict:
    env = make_env(variant, [[vx, 0.0, 0.0]], device)
    policy, obs = start(env, ckpt, device)
    links = {n: env.robot.get_link(n).idx_local for n in
             ("l_hip_pitch_link", "l_knee_link", "l_ank_pitch_link", "r_hip_pitch_link", "r_knee_link", "r_ank_pitch_link")}
    limit = env.env_cfg.get("torque_limit", float(env.dofs_force_limits.max()))
    clip = env.env_cfg["clip_actions"]
    mass = sum(link.get_mass() for link in env.robot.links)
    log = {k: [] for k in ("knee", "sat", "beyond", "power", "speed", "impact", "match")}
    for k in range(int(seconds / env.dt)):
        raw = policy(obs)
        obs, _, _, done, _ = env.step(raw)
        if done.any():
            return {"fell": True}
        if k * env.dt < settle:
            continue
        rel = {nm: transform_by_quat((env.links_pos[0, i] - env.base_pos[0])[None], inv_quat(env.base_quat[0:1]))[0]
               for nm, i in links.items()}
        for s in "lr":
            h, kn, a = rel[f"{s}_hip_pitch_link"], rel[f"{s}_knee_link"], rel[f"{s}_ank_pitch_link"]
            t = (kn[2] - h[2]) / (a[2] - h[2])
            log["knee"].append(float(kn[0] - (h[0] + t * (a[0] - h[0]))))
        tau, qd = motor_torque(env), env.dof_vel[0]
        log["sat"].append(float((tau.abs() >= 0.98 * limit).float().mean()))
        log["beyond"].append(float((raw[0].abs() > clip).float().mean()))
        log["power"].append(float((tau * qd).abs().sum()))
        log["speed"].append(float(env.base_lin_vel[0, 0]))
        log["impact"].append(float(env.links_net_force[0, env.feet_indices].norm(dim=-1).max()))
        contact = (env.links_net_force[0, env.feet_indices, 2] > 5.0).float()
        log["match"].append(float((contact == env.stance_mask[0]).float().mean()))
    v = max(float(np.mean(log["speed"])), 1e-3)
    return {"fell": False, "knee_ahead_mm": 1000 * float(np.mean(log["knee"])),
            "torque_saturation": float(np.mean(log["sat"])), "action_beyond_clip": float(np.mean(log["beyond"])),
            "cost_of_transport": float(np.mean(log["power"]) / (mass * 9.81 * v)),
            "peak_impact_bw": float(np.max(log["impact"]) / (mass * 9.81)),
            "contact_phase_match": float(np.mean(log["match"]))}


TESTS = {"straight": straight, "tracking": tracking, "turning": turning, "gait": gait, "robustness": robustness}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", action="append", required=True, help="label=variant:checkpoint")
    ap.add_argument("--tests", nargs="+", default=list(TESTS), choices=list(TESTS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0")
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu if args.device == "cpu" else gs.gpu)
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for spec in args.policy:
        label, rest = spec.split("=", 1)
        variant, ckpt = rest.split(":", 1)
        res = results.setdefault(label, {"variant": variant, "checkpoint": ckpt})
        for name in args.tests:
            res[name] = TESTS[name](variant, ckpt, args.device)
            print(f"{label:16s} {name:10s} done", flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
