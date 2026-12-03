#!/usr/bin/env python
"""Data of the web demo (``docs/demo/data.json``) from ``scripts/compare.py`` output.

    python scripts/build_demo_data.py results/compare.json --v2-label v2/s1 --out docs/demo/data.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FIXES = [
    ("physics", "Hip parts no longer jammed",
     "Collision hulls inside the hip overlapped at rest: thousands of newtons of fake force on a 2.3 kg robot. "
     "Internal collisions removed, flat box feet."),
    ("physics", "Knees bend the right way",
     "Every joint could turn ±120°, so v1 learned to walk on backward-bending knees. v2 has anatomical limits."),
    ("physics", "Joints are springs, not switches",
     "kp 300 on a 6 N·m motor saturated 58 % of the time. v2: kp 30, kd 1, 4 N·m, 200 Hz physics."),
    ("rewards", "A tracking reward with a slope",
     "exp(−1500 ω²) gave no learning signal beyond 2 °/s of turning. v2 uses Gaussian kernels scaled to the robot."),
    ("rewards", "Heading control",
     "v1 never saw a turn command and ignored any. v2 learns ±0.5 rad/s turns and a heading-hold mode."),
    ("rewards", "One stance for everything",
     "Straight-leg default vs a 20 cm height target forced v1 to invent a crouch. v2 starts from a bent, flat-foot stance."),
    ("rewards", "The gait reference counts",
     "Gait terms were 5 % of v1's reward and the reference was violated throughout. v2 rebalances them and adds the ankle."),
    ("training", "Trained for the real world",
     "Randomised friction, mass, motor strength and latency, sensor noise and random pushes."),
    ("training", "Clean resets",
     "v1 cleared every robot's history when one reset and kept stale frames. Fixed and unit-tested."),
    ("training", "Trained to convergence",
     "One fixed configuration from scratch, three seeds, bounded actions; v1's noise grew from 2.5 to 5.9."),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--v1-label", default="v1")
    ap.add_argument("--v2-label", default="v2/s1")
    ap.add_argument("--out", type=Path, default=Path("docs/demo/data.json"))
    args = ap.parse_args()

    R = json.loads(args.results.read_text())
    v2_runs = [r for k, r in R.items() if k.split("/")[0] == "v2"]

    def grid(runs):
        g = np.mean([r["robustness"]["fall_rate"] for r in runs], axis=0)
        r0 = runs[0]["robustness"]
        return {"frictions": r0["frictions"], "pushes": r0["pushes"], "fall_rate": g.round(3).tolist(),
                "mean": float(g.mean())}

    data = {
        "path_seconds": 20.0,
        "paths": {"v1": R[args.v1_label]["straight"]["path"], "v2": R[args.v2_label]["straight"]["path"]},
        "robustness": {"v1": grid([R[args.v1_label]]), "v2": grid(v2_runs)},
        "fixes": [{"group": g, "title": t, "text": x} for g, t, x in FIXES],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
