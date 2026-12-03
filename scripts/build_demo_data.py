#!/usr/bin/env python
"""Data of the web demo (``docs/demo/data.json``) from ``scripts/compare.py`` output.

    python scripts/build_demo_data.py results/compare.json --v2-label v2/s1 --out docs/demo/data.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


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
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
