#!/usr/bin/env python
"""Speed-tracking figure from ``scripts/evaluate.py`` output (PDF + PNG).

    (a) measured forward speed (robot frame) against the command; a cross marks a fall
    (b) heading drift: mean yaw rate and turning radius against the command

    python scripts/plot_evaluation.py docs/data/eval.json --out docs/assets/evaluation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ainexgym.viz import TYPE, C, figure, save


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/evaluation"))
    args = ap.parse_args()

    rows = sorted(json.loads(args.results.read_text()).values(), key=lambda r: r["command_mps"])
    cmd = np.array([r["command_mps"] for r in rows])
    ok = np.array([r["fall_rate"] == 0.0 for r in rows])
    v = np.array([r.get("forward_speed_mps", np.nan) for r in rows])
    yaw = np.array([r.get("yaw_rate_deg_s", np.nan) for r in rows])
    rad = np.array([r.get("turn_radius_m", np.nan) for r in rows])

    fig, (a, b) = figure(2, 1, width="column", height=1.6)
    lim = [0.0, max(cmd) * 1.1]
    a.plot(lim, lim, color=C["grey"], lw=0.8, ls=(0, (3, 2)), label="ideal")
    a.plot(cmd[ok], v[ok], "o-", color=C["ours"], ms=3.5, lw=1.1, label="measured")
    a.plot(cmd[~ok], np.zeros((~ok).sum()) + 0.02, "x", color=C["red"], ms=5, mew=1.2, label="fell")
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("command (m/s)")
    a.set_ylabel("forward speed (m/s)")
    a.legend(loc="upper left", fontsize=TYPE["tiny"], handlelength=1.3)
    b.plot(cmd[ok], yaw[ok], "o-", color=C["purple"], ms=3.5, lw=1.1)
    b.set_xlabel("command (m/s)")
    b.set_ylabel(r"yaw rate (deg/s)", color=C["purple"])
    b.tick_params(axis="y", colors=C["purple"])
    b.set_xlim(lim)
    b.set_ylim(0, max(yaw[ok]) * 1.25)
    b2 = b.twinx()
    b2.plot(cmd[ok], rad[ok], "s--", color=C["green"], ms=3, lw=0.9)
    b2.set_ylabel("turn radius (m)", color=C["green"])
    b2.tick_params(axis="y", colors=C["green"])
    b2.spines["right"].set_visible(True)
    b2.set_ylim(0, max(rad[ok]) * 1.25)
    b2.grid(False)
    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.3, 1.04, f"({letter})", transform=ax.transAxes, fontsize=TYPE["body"], va="bottom")
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
