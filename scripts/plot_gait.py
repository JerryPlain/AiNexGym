#!/usr/bin/env python
"""Gait analysis figure of a policy at one commanded speed (PDF + PNG).

    (a) one gait cycle seen from the robot's side, rendered every 1/8 cycle
    (b) hip-pitch and knee flexion of both legs
    (c) measured foot contacts against the planned stance phases of the gait clock
    (d) forward speed (robot frame) and torso height

    PYOPENGL_PLATFORM=egl python scripts/plot_gait.py --vel 0.2 --out docs/assets/gait
"""
from __future__ import annotations

import argparse
from pathlib import Path

import genesis as gs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ainexgym.config import task_configs
from ainexgym.policy import DEFAULT_CHECKPOINT, fixed_command, load_policy
from ainexgym.render import CameraEnv
from ainexgym.rewards import CONTACT_FORCE_N
from ainexgym.viz import TYPE, C, apply_style, save

LEFT, RIGHT = C["ours"], C["red"]


def side_view(env, distance: float = 1.3, height: float = 0.17) -> np.ndarray:
    """A frame from the robot's right side, perpendicular to its heading."""
    base = env.base_pos[0].cpu().numpy()
    yaw = float(env.base_euler[0, 2])
    side = np.array([np.sin(yaw), -np.cos(yaw), 0.0])                    # robot's right
    ahead = 0.035 * np.array([np.cos(yaw), np.sin(yaw), 0.0])             # the feet reach forward
    target = np.array([base[0], base[1], height]) + ahead
    return env.frame(target + distance * side + np.array([0.0, 0.0, 0.05]), target)


def crop_robot(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    x0 = (w - width) // 2
    return img[:, x0:x0 + width]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--vel", type=float, default=0.2)
    ap.add_argument("--start", type=float, default=3.0, help="start of the analysed window (s)")
    ap.add_argument("--cycles", type=int, default=2, help="gait cycles shown in (b)-(d)")
    ap.add_argument("--out", type=Path, default=Path("docs/assets/gait"))
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu)
    env_cfg, obs_cfg, reward_cfg, _ = task_configs()
    env = CameraEnv(1, env_cfg, obs_cfg, reward_cfg, fixed_command(args.vel), device="cpu",
                    resolution=(440, 620), fov=24)
    policy = load_policy(env, args.checkpoint, "cpu")
    T = reward_cfg["cycle_time"]
    dt = env.dt
    k_start = int(round(args.start / dt))
    k_end = k_start + int(round(args.cycles * T / dt))
    snaps_at = {k_start + int(round(i * T / 8 / dt)) for i in range(8)}

    log = {key: [] for key in ("t", "q", "contact", "stance", "v", "h")}
    snaps = []
    obs, _ = env.reset()
    for k in range(1, k_end + 1):
        obs, *_ = env.step(policy(obs))
        if k >= k_start:
            log["t"].append(k * dt)
            log["q"].append((env.dof_pos - env.default_dof_pos)[0, [2, 3, 8, 9]].cpu().numpy())
            log["contact"].append((env.links_net_force[0, env.feet_indices, 2] > CONTACT_FORCE_N).cpu().numpy())
            log["stance"].append(env.stance_mask[0].cpu().numpy())
            log["v"].append(float(env.base_lin_vel[0, 0]))
            log["h"].append(float(env.base_pos[0, 2]))
        if k in snaps_at:
            snaps.append(side_view(env))
    L = {k: np.asarray(v) for k, v in log.items()}
    t = L["t"] - L["t"][0]

    apply_style()
    fig = plt.figure(figsize=(6.875, 3.55))
    gs_top = fig.add_gridspec(1, 8, left=0.035, right=0.995, top=0.995, bottom=0.53, wspace=0.02)
    for i, img in enumerate(snaps):
        ax = fig.add_subplot(gs_top[0, i])
        ax.imshow(crop_robot(img, img.shape[1]))
        ax.set_axis_off()
        ax.text(0.5, 0.02, f"{i}/8", transform=ax.transAxes, ha="center", va="bottom", fontsize=TYPE["tiny"],
                color="white")
    fig.text(0.005, 0.93, "(a)", fontsize=TYPE["body"], va="top")
    gs_bot = fig.add_gridspec(1, 3, left=0.065, right=0.99, top=0.44, bottom=0.11, wspace=0.42,
                              width_ratios=[1.25, 1.0, 1.0])

    ax = fig.add_subplot(gs_bot[0, 0])
    # flexion: the URDF mirrors the joint axes of the two legs; flip signs so that both legs read alike
    flex = L["q"] * np.array([1.0, -1.0, -1.0, 1.0])                   # [l hip, l knee, r hip, r knee]
    for (li, ri), ls in zip(((0, 2), (1, 3)), ((0, (4, 1.5)), "-")):           # hip pitch, knee
        ax.plot(t, flex[:, li], color=LEFT, lw=1.0, ls=ls)
        ax.plot(t, flex[:, ri], color=RIGHT, lw=1.0, ls=ls)
    ax.set_ylabel("flexion (rad)")
    ax.set_xlabel("time (s)")
    ax.legend(handles=[Line2D([], [], color=LEFT, lw=1.0, label="left"),
                       Line2D([], [], color=RIGHT, lw=1.0, label="right"),
                       Line2D([], [], color="k", lw=1.0, ls=(0, (4, 1.5)), label="hip pitch"),
                       Line2D([], [], color="k", lw=1.0, label="knee")],
              loc="upper right", fontsize=TYPE["tiny"], ncol=4, handlelength=1.5, columnspacing=0.8,
              bbox_to_anchor=(1.02, 1.22))

    ax = fig.add_subplot(gs_bot[0, 1])
    for row, color in enumerate((LEFT, RIGHT)):
        y = 1 - row
        st = L["stance"][:, row] > 0.5
        ct = L["contact"][:, row]
        ax.fill_between(t, y - 0.36, y + 0.36, where=st, color=color, alpha=0.13, lw=0, step="mid")
        ax.fill_between(t, y - 0.2, y + 0.2, where=ct, color=color, alpha=0.95, lw=0, step="mid")
    ax.set_yticks([1, 0], ["left", "right"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("time (s)")
    ax.grid(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.25, label="planned stance"),
                       plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.95, label="contact")],
              loc="upper right", fontsize=TYPE["tiny"], ncol=2, handlelength=1.0, bbox_to_anchor=(1.0, 1.22))

    ax = fig.add_subplot(gs_bot[0, 2])
    ax.plot(t, L["v"], color=C["ours"], lw=0.9, label="forward speed")
    ax.axhline(args.vel, color=C["dark"], lw=0.7, ls=(0, (3, 2)), label="command")
    ax.set_ylabel("speed (m/s)")
    ax.set_xlabel("time (s)")
    ax2 = ax.twinx()
    ax2.plot(t, 100 * L["h"], color=C["green"], lw=0.9, label="torso height")
    ax2.set_ylabel("torso height (cm)", color=C["green"])
    ax2.spines["right"].set_visible(True)
    ax2.tick_params(axis="y", colors=C["green"])
    ax2.grid(False)
    ax.legend(loc="upper right", fontsize=TYPE["tiny"], ncol=2, handlelength=1.2, bbox_to_anchor=(1.0, 1.22))
    for letter, x in (("(b)", 0.005), ("(c)", 0.415), ("(d)", 0.69)):
        fig.text(x, 0.47, letter, fontsize=TYPE["body"], va="bottom")
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
