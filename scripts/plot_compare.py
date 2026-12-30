#!/usr/bin/env python
"""Figures of the controlled tests (PDF + PNG) from ``scripts/compare.py`` output.

    results     the policy (v2): top view of the 20 s straight walk, speed and turn rate asked against
                measured, and fall rates over push speed x ground friction
    ablation    the policy trained again without one group of design choices: heading error,
                speed-tracking error, fall rate and torque saturation per variant, the straight-walk
                paths, and the fall rates of the two variants that fall most
    main        v1 against v2 (docs/design-notes.md): straight-walk paths and fall rates
    engines     the same policies tested in Genesis and in MuJoCo (with ``--mujoco``)

Labels in the JSON are ``<group>`` or ``<group>/s<seed>``; seeds are averaged.

    python scripts/plot_compare.py docs/data/compare.json --mujoco docs/data/compare_mujoco.json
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
NAMES = {"v1": "v1", "v2": "v2"}
ABLATIONS = {"v2": "full design", "v2-physics": "robot, motors", "v2-task": "rewards", "v2-heading": "heading",
             "v2-robust": "randomisation"}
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
    if name == "transport":
        return float("nan") if res["gait"].get("fell") else res["gait"]["cost_of_transport"]
    if name == "turning":
        return 100 * float(np.mean([rate / float(asked) for asked, rate in res["turning"].items() if float(asked)]))
    raise KeyError(name)


def paths_panel(ax, G: dict, groups: list[str], title: str, legend: bool = True) -> None:
    for g in groups:
        for i, res in enumerate(G[g]):
            p = np.array(res["straight"]["path"])
            ax.plot(p[:, 0], p[:, 1], color=COLORS[g], lw=1.4 if g in ("v1", "v2") else 1.0,
                    alpha=0.95 if i == 0 else 0.45, label=NAMES.get(g) if i == 0 else None)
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


def asked_panel(ax, runs: list[dict], title: str, unit: str) -> None:
    """Commanded against measured: one dot per seed, the mean as a line, the ideal dashed."""
    x = np.array(sorted(runs[0]))
    y = np.array([[r[k] for k in x] for r in runs])
    pad = 0.08 * (x[-1] - x[0])
    ax.plot([x[0] - pad, x[-1] + pad], [x[0] - pad, x[-1] + pad], "--", color=C["dark"], lw=0.8, label="ideal")
    ax.plot(x, y.mean(0), color=C["ours"], label="measured")
    ax.plot(np.tile(x, len(y)), y.ravel(), "o", ms=2.4, color=C["ours"], alpha=0.6)
    ticks = x[::2] if len(x) > 3 else x
    ax.set_xticks(ticks, [f"{v:g}".replace("-", "$-$") for v in ticks])
    ax.set_xlabel(f"asked ({unit})")
    ax.set_ylabel(f"measured ({unit})")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", fontsize=TYPE["tiny"], handlelength=1.6)


def fig_results(G: dict, out: Path) -> None:
    """The policy on every test: straight walking, speed, turning, pushes on slippery floors."""
    runs = G["v2"]
    fig = plt.figure(figsize=(WIDTH["text"], 1.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.5, 1, 1, 1], wspace=0.55, left=0.06, right=0.99, bottom=0.22, top=0.88)
    ax = fig.add_subplot(gs[0])
    ax.plot([0, 3], [0, 0], "--", color=C["dark"], lw=0.8, label="ideal")
    paths_panel(ax, {"v2": runs}, ["v2"], "(a) 20 s straight ahead", legend=False)
    ax.legend(*[v[:1] for v in ax.get_legend_handles_labels()], loc="upper left", fontsize=TYPE["tiny"], handlelength=1.6)
    asked_panel(fig.add_subplot(gs[1]), [{float(k): v["speed"] for k, v in r["tracking"].items()} for r in runs],
                "(b) speed", "m/s")
    asked_panel(fig.add_subplot(gs[2]), [{float(k): v for k, v in r["turning"].items()} for r in runs],
                "(c) turning", "rad/s")
    ax = fig.add_subplot(gs[3])
    _, grid = heat_panel(ax, G, "v2")
    ax.set_ylabel("ground friction")
    ax.set_title(f"(d) falls: {100 * grid.mean():.0f} %", loc="left")
    save(fig, out / "results")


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
    """The policy and its ablations: the scorecard, the paths and the fall rates of the two that fall most."""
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
        ax.set_xticks(range(len(groups)), [ABLATIONS[g] if g == "v2" else f"$-$ {ABLATIONS[g]}" for g in groups],
                      rotation=40, ha="right", fontsize=TYPE["tiny"])
        ax.set_title(f"({'abcd'[k]}) {title}", loc="left", fontsize=TYPE["small"])
        ax.set_ylim(bottom=0)
    bottom = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], left=0.07, right=0.92, bottom=0.08, top=0.43,
                              wspace=0.35)
    paths_panel(fig.add_subplot(bottom[0]), G, groups, "(e) straight walking (colours as in a-d)", legend=False)
    for k, g in enumerate(("v2-task", "v2-robust")):
        ax = fig.add_subplot(bottom[k + 1])
        im, grid = heat_panel(ax, G, g)
        ax.set_title(f"({'fg'[k]}) $-$ {ABLATIONS[g]}: {100 * grid.mean():.0f} % fall", loc="left",
                     fontsize=TYPE["small"])
        if k == 0:
            ax.set_ylabel("ground friction")
    cax = fig.add_axes([0.935, 0.08, 0.012, 0.35])
    fig.colorbar(im, cax=cax).set_label("fall rate (%)")
    save(fig, out / "compare_ablation")


def fig_engines(G: dict, M: dict, out: Path) -> None:
    """Every policy in both engines: one dot per seed; on the diagonal, the engine makes no difference."""
    panels = [("falls", r"falls, push $\times$ friction (%)", 30, 10), ("turning", "turn rate reached (%)", 100, 50),
              ("tracking", "speed error (%)", 60, 20), ("saturation", "torque at its limit (%)", 100, 50),
              ("transport", "cost of transport", 22, 10)]
    fig = plt.figure(figsize=(WIDTH["text"], 1.78))
    gs = fig.add_gridspec(1, len(panels), left=0.055, right=0.99, bottom=0.36, top=0.88, wspace=0.42)
    for k, (name, title, top, tick) in enumerate(panels):
        ax = fig.add_subplot(gs[k])
        low = -0.12 * top if name == "turning" else -0.03 * top
        ax.plot([low, top], [low, top], "--", color=C["dark"], lw=0.7)
        for g in GROUPS[1:]:
            pairs = [(metric(a, name), metric(b, name)) for a, b in zip(G[g], M[g])]
            ax.plot(*zip(*pairs), "o", ms=3.4, color=COLORS[g], alpha=0.85, mec="white", mew=0.3,
                    label=ABLATIONS[g] if g == "v2" else f"$-$ {ABLATIONS[g]}", clip_on=False)
        ax.set(xlim=(low, top), ylim=(low, top), xticks=range(0, top + 1, tick), yticks=range(0, top + 1, tick), aspect="equal")
        ax.set_xlabel("Genesis")
        ax.grid(True, axis="both", alpha=0.3)
        if k == 0:
            ax.set_ylabel("MuJoCo")
        ax.set_title(f"({'abcde'[k]}) {title}", loc="left", fontsize=TYPE["tiny"])
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=TYPE["tiny"],
               handletextpad=0.2, columnspacing=1.6)
    save(fig, out / "engines")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--mujoco", type=Path, help="the same tests from scripts/compare_mujoco.py")
    ap.add_argument("--out", type=Path, default=Path("docs/assets"))
    args = ap.parse_args()
    apply_style()
    G = grouped(json.loads(args.results.read_text()))
    fig_results(G, args.out)
    fig_ablation(G, args.out)
    fig_main(G, args.out)
    names = ["results", "compare_ablation", "compare_main"]
    if args.mujoco:
        fig_engines(G, grouped(json.loads(args.mujoco.read_text())), args.out)
        names.append("engines")
    print(f"wrote {', '.join(names)} (.pdf / .png) to {args.out}")


if __name__ == "__main__":
    main()
