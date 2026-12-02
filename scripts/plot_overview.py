#!/usr/bin/env python
"""The method overview of the README (PDF + PNG): robot -> observation -> policy -> training.

    PYOPENGL_PLATFORM=egl python scripts/plot_overview.py --grid-image docs/assets/hero.png \\
        --out docs/assets/overview

The robot is rendered mid-stride with the released policy; ``--grid-image`` is a frame of
``scripts/render_hero.py`` (many robots in one scene).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import genesis as gs
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

from ainexgym.config import task_configs, train_config
from ainexgym.policy import DEFAULT_CHECKPOINT, fixed_command, load_policy
from ainexgym.render import CameraEnv
from ainexgym.viz import apply_style

BOLD = FontProperties(fname=str(Path(mpl.get_data_path()) / "fonts" / "ttf" / "cmb10.ttf"))
INK, MUTED, FAINT = "#1f2430", "#5b6270", "#9aa1ad"
STAGES = [  # title, subtitle, accent, tint
    ("Robot", "Hiwonder AiNex, 24 joints", "#3b6fb6", "#eef3fa"),
    ("Observe", "proprioception + gait clock", "#2e8b57", "#edf6f0"),
    ("Act", "MLP policy, joint PD control", "#8e44ad", "#f4eef8"),
    ("Train", "PPO, thousands of robots", "#d9622b", "#fcf1eb"),
]
FIG_W, FIG_H = 7.0, 2.45
X0, W, GAP = 0.006, 0.2335, 0.0185
OBS = [  # name, size, colour
    ("clock", 2, "#e0457b"), ("command", 3, "#d9622b"), ("ang. vel.", 3, "#e6a23c"), ("gravity", 3, "#c9b037"),
    ("joint pos.", 12, "#3b6fb6"), ("joint vel.", 12, "#5aa0d8"), ("ref. error", 12, "#2e8b57"),
    ("stance", 2, "#7fbf7f"), ("last action", 12, "#8e44ad"),
]


def render_robot(checkpoint, size=900) -> np.ndarray:
    env_cfg, obs_cfg, reward_cfg, _ = task_configs()
    env = CameraEnv(1, env_cfg, obs_cfg, reward_cfg, fixed_command(0.15), device="cpu", resolution=(size, size),
                    fov=26)
    policy = load_policy(env, checkpoint, "cpu")
    obs, _ = env.reset()
    for _ in range(240):
        obs, *_ = env.step(policy(obs))
    yaw = float(env.base_euler[0, 2])
    d = np.array([np.cos(yaw + 0.85), np.sin(yaw + 0.85), 0.0])          # front-left of the robot
    base = env.base_pos[0].cpu().numpy()
    target = np.array([base[0], base[1], 0.19])
    return env.frame(target + 1.1 * d + np.array([0, 0, 0.12]), target)


def block(fig, k: int) -> float:
    title, sub, accent, tint = STAGES[k]
    x = X0 + k * (W + GAP)
    fig.add_artist(FancyBboxPatch((x, 0.02), W, 0.96, boxstyle="round,pad=0,rounding_size=0.012",
                                  transform=fig.transFigure, facecolor=tint,
                                  edgecolor=mpl.colors.to_rgba(accent, 0.55), lw=0.6, zorder=0,
                                  mutation_aspect=FIG_W / FIG_H))
    fig.text(x + 0.018, 0.905, str(k + 1), fontproperties=BOLD, fontsize=7.0, color="white", ha="center",
             va="center", zorder=3, bbox=dict(boxstyle="circle,pad=0.32", facecolor=accent, edgecolor="none"))
    fig.text(x + 0.035, 0.905, title, fontproperties=BOLD, fontsize=9.8, color=INK, va="center")
    fig.text(x + 0.0355, 0.835, sub, fontsize=6.5, color=MUTED, va="center")
    if k:
        fig.add_artist(FancyArrowPatch((x - GAP + 0.003, 0.5), (x - 0.002, 0.5), transform=fig.transFigure,
                                       arrowstyle="simple,head_length=0.6,head_width=0.8,tail_width=0.32",
                                       mutation_scale=9, facecolor=FAINT, edgecolor="none", zorder=3))
    return x


def chip(ax, x, y, text, color, w, h=0.12, fs=5.8, fill=0.12):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor=mpl.colors.to_rgba(color, fill), edgecolor=color, lw=0.5,
                                transform=ax.transAxes, clip_on=False, mutation_aspect=0.5))
    ax.text(x, y, text, fontsize=fs, color=color, ha="center", va="center_baseline", transform=ax.transAxes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--grid-image", type=Path, default=Path("docs/assets/hero.png"))
    ap.add_argument("--out", type=Path, default=Path("docs/assets/overview"))
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu)
    robot = render_robot(args.checkpoint)
    grid = np.asarray(Image.open(args.grid_image).convert("RGB"))
    env_cfg, obs_cfg, reward_cfg, _ = task_configs()
    train = train_config()

    apply_style()
    mpl.rcParams.update({"axes.grid": False})
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    xs = [block(fig, k) for k in range(4)]
    aspect = lambda w, h: w * FIG_W / (h * FIG_H)                      # noqa: E731

    # 1 Robot --------------------------------------------------------------------------------
    x = xs[0]
    ax = fig.add_axes([x + 0.008, 0.2, W - 0.016, 0.59])
    a = aspect(W - 0.016, 0.59)
    H, Wd = robot.shape[:2]
    if Wd / H > a:                                                      # crop the width
        cw = int(H * a)
        robot = robot[:, (Wd - cw) // 2:(Wd + cw) // 2]
    else:                                                               # crop the height
        ch = int(Wd / a)
        robot = robot[(H - ch) // 2:(H + ch) // 2]
    ax.imshow(robot)
    ax.set_axis_off()
    axc = fig.add_axes([x + 0.008, 0.04, W - 0.016, 0.13])
    axc.set_axis_off()
    chip(axc, 0.27, 0.5, "12 leg joints", STAGES[0][2], 0.46, h=0.62, fs=6.0)
    chip(axc, 0.75, 0.5, "arms held", MUTED, 0.42, h=0.62, fs=6.0, fill=0.06)

    # 2 Observe ------------------------------------------------------------------------------
    x = xs[1]
    ax = fig.add_axes([x + 0.012, 0.12, W - 0.024, 0.66])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    total = sum(s for _, s, _ in OBS)
    y0, h = 0.86, 0.07
    left = 0.0
    for i, (name, size, color) in enumerate(OBS):
        w = size / total
        ax.add_patch(Rectangle((left, y0), w, h, facecolor=color, edgecolor="white", lw=0.4))
        col, row = divmod(i, 5)
        tx, ty = 0.02 + 0.5 * col, 0.70 - 0.105 * row
        ax.add_patch(Rectangle((tx, ty - 0.025), 0.05, 0.05, facecolor=color, edgecolor="none"))
        ax.text(tx + 0.075, ty, name, fontsize=5.8, color=INK, va="center")
        ax.text(tx + 0.46, ty, str(size), fontsize=5.8, color=MUTED, va="center", ha="right")
        left += w
    ax.text(0.0, y0 + h + 0.03, f"one frame: {total} values", fontsize=5.9, color=MUTED, va="bottom")
    ax.text(0.5, 0.11, rf"$\times${obs_cfg['frame_stack']} frames $=$ {obs_cfg['num_obs']} policy inputs",
            fontsize=6.2, color=INK, ha="center")
    ax.text(0.5, -0.02, "the critic also sees the torso velocity", fontsize=5.7, color=MUTED, ha="center")

    # 3 Act ----------------------------------------------------------------------------------
    x = xs[2]
    ax = fig.add_axes([x + 0.008, 0.06, W - 0.016, 0.72])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    dims = [obs_cfg["num_obs"], *train["policy"]["actor_hidden_dims"], env_cfg["num_actions"]]
    xs_layer = np.linspace(0.1, 0.9, len(dims))
    hmax = 0.62
    for i, (xl, d) in enumerate(zip(xs_layer, dims)):
        hh = hmax * (np.log(d) / np.log(max(dims))) ** 1.5
        color = STAGES[1][2] if i == 0 else (STAGES[2][2] if i < len(dims) - 1 else STAGES[0][2])
        ax.add_patch(FancyBboxPatch((xl - 0.045, 0.62 - hh / 2), 0.09, hh, boxstyle="round,pad=0,rounding_size=0.02",
                                    facecolor=mpl.colors.to_rgba(color, 0.18), edgecolor=color, lw=0.6))
        ax.text(xl, 0.62 - hh / 2 - 0.05, str(d), fontsize=5.8, color=INK, ha="center", va="top")
        if i:
            ax.add_patch(FancyArrowPatch((xs_layer[i - 1] + 0.05, 0.62), (xl - 0.05, 0.62), arrowstyle="-|>",
                                         mutation_scale=5, color=FAINT, lw=0.6))
    ax.text(0.5, 0.96, f"ELU MLP {' / '.join(map(str, dims[1:-1]))}", fontsize=6.0, color=INK, ha="center")
    chip(ax, 0.5, 0.14, rf"PD targets, $k_p$ {env_cfg['kp']:.0f}, $k_d$ {env_cfg['kd']:.0f}, 100 Hz",
         STAGES[2][2], 0.95, h=0.1, fs=5.8)

    # 4 Train --------------------------------------------------------------------------------
    x = xs[3]
    ax = fig.add_axes([x + 0.008, 0.33, W - 0.016, 0.46])
    a = aspect(W - 0.016, 0.46)
    H, Wd = grid.shape[:2]
    ch = int(Wd / a)
    top = max(0, (H - ch) // 2)
    ax.imshow(grid[top:top + ch])
    ax.set_axis_off()
    axc = fig.add_axes([x + 0.008, 0.04, W - 0.016, 0.29])
    axc.set_axis_off()
    chip(axc, 0.27, 0.82, "PPO (rsl-rl)", STAGES[3][2], 0.46, h=0.22, fs=5.9)
    chip(axc, 0.75, 0.82, "4096 robots", STAGES[3][2], 0.42, h=0.22, fs=5.9)
    for i, (name, color) in enumerate((("gait", "#2e8b57"), ("tracking", "#3b6fb6"), ("posture", "#c9b037"),
                                       ("smooth", MUTED))):
        chip(axc, 0.125 + 0.25 * i, 0.47, name, color, 0.23, h=0.2, fs=5.4, fill=0.08)
    active = sum(1 for v in reward_cfg["reward_scales"].values() if v != 0)
    axc.text(0.5, 0.12, f"{active} weighted reward terms", fontsize=5.8, color=MUTED,
             ha="center", transform=axc.transAxes)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
