#!/usr/bin/env python
"""Training curves of a run (PDF + PNG), from its TensorBoard events or from an exported CSV.

    python scripts/plot_training.py logs/ainex_walk --export docs/data/training_curves.csv
    python scripts/plot_training.py docs/data/training_curves.csv --out docs/assets/training

(a) mean episode return and (b) mean episode length (s) against the PPO iteration; (c) the
weighted per-second contribution of the main reward terms. A run resumed from a checkpoint
restarts rsl_rl's episode statistics, which shows as a brief dip; resumes are marked.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ainexgym.viz import TYPE, C, figure, save

TERMS = [("tracking_lin_vel", "lin. velocity tracking", C["ours"]), ("low_speed", "speed band", C["cyan"]),
         ("feet_air_time", "foot air time", C["green"]), ("orientation", "orientation", C["yellow"]),
         ("base_height", "torso height", C["purple"]), ("joint_pos", "gait reference", C["red"])]
TAGS = ["Train/mean_reward", "Train/mean_episode_length"] + [f"Episode/rew_{t}" for t, _, _ in TERMS]


def from_events(run: Path) -> tuple[dict, list]:
    """Scalars per tag ``{tag: (steps, values)}`` merged over the run's event files, and the
    iterations at which later files (resumes) start."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    data = {t: {} for t in TAGS}
    starts = []
    for f in sorted(run.glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        first = None
        for t in TAGS:
            if t in ea.Tags()["scalars"]:
                for e in ea.Scalars(t):
                    data[t][e.step] = e.value
                    first = e.step if first is None else min(first, e.step)
        if first is not None:
            starts.append(first)
    curves = {t: (np.array(sorted(d)), np.array([d[k] for k in sorted(d)])) for t, d in data.items() if d}
    return curves, starts[1:]


def to_csv(curves: dict, resumes: list, path: Path) -> None:
    steps = sorted(set().union(*[set(s.tolist()) for s, _ in curves.values()]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        fh.write(f"# resumed_at: {' '.join(map(str, resumes))}\n")
        w = csv.writer(fh)
        w.writerow(["iteration", *curves])
        lookup = {t: dict(zip(s.tolist(), v.tolist())) for t, (s, v) in curves.items()}
        for k in steps:
            w.writerow([k, *[f"{lookup[t].get(k, float('nan')):.6g}" for t in curves]])


def from_csv(path: Path) -> tuple[dict, list]:
    with open(path) as fh:
        resumes = [int(x) for x in fh.readline().split(":", 1)[1].split()]
        rows = list(csv.reader(fh))
    head, body = rows[0], np.array(rows[1:], float)
    return {t: (body[:, 0], body[:, i + 1]) for i, t in enumerate(head[1:])}, resumes


def smooth(y: np.ndarray, k: int = 15) -> np.ndarray:
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="run directory with TensorBoard events, or a CSV export")
    ap.add_argument("--export", type=Path, help="also write the curves to this CSV")
    ap.add_argument("--dt", type=float, default=0.01, help="control period (s), for episode lengths")
    ap.add_argument("--out", type=Path, default=Path("docs/assets/training"))
    args = ap.parse_args()

    curves, resumes = from_csv(args.source) if args.source.suffix == ".csv" else from_events(args.source)
    if args.export:
        to_csv(curves, resumes, args.export)

    fig, axes = figure(3, 1, width="text", height=1.75, gridspec_kw={"width_ratios": [1, 1, 1.0]})
    panels = [("Train/mean_reward", "episode return", 1.0), ("Train/mean_episode_length", "episode length (s)", args.dt)]
    for ax, (tag, label, scale) in zip(axes[:2], panels):
        it, y = curves[tag]
        ax.plot(it, y * scale, color=C["ours"], alpha=0.25, lw=0.6)
        ax.plot(it, smooth(y) * scale, color=C["ours"], lw=1.3)
        ax.set_ylabel(label)
    ax = axes[2]
    for tag, label, color in TERMS:
        key = f"Episode/rew_{tag}"
        if key in curves:
            it, y = curves[key]
            ax.plot(it, smooth(y), color=color, lw=1.1, label=label)
    ax.set_ylabel("reward term (per s)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=TYPE["tiny"], handlelength=1.2,
              labelspacing=0.5, borderaxespad=0)
    for ax, letter in zip(axes, "abc"):
        ax.set_xlabel("PPO iteration")
        for r in resumes:
            ax.axvline(r, color=C["grey"], lw=0.6, ls=(0, (2, 2)), zorder=0)
        ax.text(-0.02, 1.08, f"({letter})", transform=ax.transAxes, fontsize=TYPE["body"], va="bottom", ha="right")
    if resumes:
        axes[0].text(resumes[-1], 0.97, " resumed", transform=axes[0].get_xaxis_transform(), fontsize=TYPE["tiny"],
                     color="#777777", va="top")
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
