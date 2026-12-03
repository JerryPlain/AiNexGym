#!/usr/bin/env python
"""Figures of the controlled comparison (PDF + PNG) from ``scripts/compare.py`` output.

    main        v1 against v2: top view of the 20 s straight-walk test and fall-rate heat maps over
                push speed x ground friction
    ablation    v2 and its ablations: heading error, speed-tracking error, fall rate and torque
                saturation per variant, the straight-walk paths, and the fall rates that change

Labels in the JSON are ``<group>`` or ``<group>/s<seed>``; seeds are averaged.

    python scripts/plot_compare.py results/compare.json --out docs/assets
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ainexgym.viz import TYPE, WIDTH, C, apply_style, save

GROUPS = ["v1", "v2", "v2-physics", "v2-task", "v2-heading", "v2-robust"]
NAMES = {"v1": "v1", "v2": "v2", "v2-physics": "v2 $-$ physics", "v2-task": "v2 $-$ rewards",
         "v2-heading": "v2 $-$ heading", "v2-robust": "v2 $-$ robustness"}
COLORS = {"v1": C["red"], "v2": C["ours"], "v2-physics": C["yellow"], "v2-task": C["purple"],
          "v2-heading": C["green"], "v2-robust": C["cyan"]}


def grouped(results: dict) -> dict:
    out = defaultdict(list)
    for label, res in results.items():
        out[label.split("/")[0]].append(res)
    return {g: out[g] for g in GROUPS if g in out}


def metric(res: dict, name: str) -> float:
    if name == "heading":
        s = res["straight"]
        return 180.0 if s["fell"] else s["heading_error_deg"]
    if name == "tracking":
        t = res["tracking"]
        errs = [abs(v["speed"] - float(k)) / float(k) for k, v in t.items() if not v["fell"]]
        return 100 * float(np.mean(errs)) if len(errs) == len(t) else 100.0
    if name == "falls":
        return 100 * float(np.mean(res["robustness"]["fall_rate"]))
    if name == "saturation":
        g = res["gait"]
        return float("nan") if g.get("fell") else 100 * g["torque_saturation"]
    raise KeyError(name)


def paths_panel(ax, G: dict, groups: list[str], title: str, legend: bool = True) -> None:
    for g in groups:
        for i, res in enumerate(G[g]):
            p = np.array(res["straight"]["path"])
            ax.plot(p[:, 0], p[:, 1], color=COLORS[g], lw=1.4 if g in ("v1", "v2") else 1.0,
                    alpha=0.95 if i == 0 else 0.45, label=NAMES[g] if i == 0 else None)
    ax.plot(0, 0, "o", color=C["dark"], ms=3, zorder=5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, axis="both", alpha=0.3)
    ax.set_title(title, loc="left")
    if legend:
        ax.legend(loc="upper left", fontsize=TYPE["tiny"], handlelength=1.4)


def heat_panel(ax, G: dict, g: str):
    grid = np.mean([r["robustness"]["fall_rate"] for r in G[g]], axis=0)
    r0 = G[g][0]["robustness"]
    im = ax.imshow(100 * grid, origin="lower", cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(r0["pushes"])), [f"{p:g}" for p in r0["pushes"]])
    ax.set_yticks(range(len(r0["frictions"])), [f"{m:g}" for m in r0["frictions"]])
    for (i, j), v in np.ndenumerate(grid):
        rgba = im.cmap(im.norm(100 * v))                         # text colour from cell luminance
        dark = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.55
        ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=TYPE["tiny"],
                color="white" if dark else C["dark"])
    ax.set_xlabel("push (m/s)")
    ax.grid(False)
    return im, grid


def fig_main(G: dict, out: Path) -> None:
    """v1 against v2: straight-walk paths and fall rates under pushes and low friction."""
    fig = plt.figure(figsize=(WIDTH["text"], 1.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.32, left=0.07, right=0.92, bottom=0.2, top=0.88)
    paths_panel(fig.add_subplot(gs[0]), G, ["v1", "v2"], "(a) 20 s of straight walking")
    for k, g in enumerate(("v1", "v2")):
        ax = fig.add_subplot(gs[k + 1])
        im, grid = heat_panel(ax, G, g)
        ax.set_title(f"({'bc'[k]}) {NAMES[g]} falls: {100 * grid.mean():.0f} %", loc="left")
        if k == 0:
            ax.set_ylabel("ground friction")
    cax = fig.add_axes([0.935, 0.2, 0.012, 0.68])
    fig.colorbar(im, cax=cax).set_label("fall rate (%)")
    save(fig, out / "compare_main")


def fig_ablation(G: dict, out: Path) -> None:
    """v2 and its ablations: paths, the scorecard and the fall rates that change."""
    groups = [g for g in GROUPS[1:] if g in G]
    fig = plt.figure(figsize=(WIDTH["text"], 4.1))
    top = fig.add_gridspec(1, 4, left=0.07, right=0.985, bottom=0.62, top=0.94, wspace=0.42)
    panels = [("heading", "heading error, 20 s (deg)"), ("tracking", "speed error (%)"),
              ("falls", r"falls, push $\times$ friction (%)"), ("saturation", "torque at its limit (%)")]
    for k, (name, title) in enumerate(panels):
        ax = fig.add_subplot(top[k])
        for i, g in enumerate(groups):
            vals = np.array([metric(r, name) for r in G[g]], float)
            ax.bar(i, np.nanmean(vals), color=COLORS[g], width=0.7, alpha=0.9)
            ax.plot(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals, "o", ms=2.2,
                    color=C["dark"], alpha=0.7)
        ax.set_xticks(range(len(groups)), [NAMES[g].replace("v2 $-$ ", "$-$") for g in groups],
                      rotation=40, ha="right", fontsize=TYPE["tiny"])
        ax.set_title(f"({'abcd'[k]}) {title}", loc="left", fontsize=TYPE["small"])
        ax.set_ylim(bottom=0)
    bottom = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], left=0.07, right=0.92, bottom=0.08, top=0.43,
                              wspace=0.35)
    paths_panel(fig.add_subplot(bottom[0]), G, groups, "(e) straight walking (colours as in a-d)", legend=False)
    for k, g in enumerate(("v2-physics", "v2-robust")):
        ax = fig.add_subplot(bottom[k + 1])
        im, grid = heat_panel(ax, G, g)
        ax.set_title(f"({'fg'[k]}) {NAMES[g]} falls: {100 * grid.mean():.0f} %", loc="left", fontsize=TYPE["small"])
        if k == 0:
            ax.set_ylabel("ground friction")
    cax = fig.add_axes([0.935, 0.08, 0.012, 0.35])
    fig.colorbar(im, cax=cax).set_label("fall rate (%)")
    save(fig, out / "compare_ablation")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/assets"))
    args = ap.parse_args()
    apply_style()
    G = grouped(json.loads(args.results.read_text()))
    fig_main(G, args.out)
    fig_ablation(G, args.out)
    print(f"wrote {args.out}/compare_*.pdf / .png")


if __name__ == "__main__":
    main()
