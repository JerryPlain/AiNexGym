#!/usr/bin/env python
"""Markdown tables of the controlled tests (``scripts/compare.py`` output).

    results    the policy (v2) on every test, mean +- std over its seeds (README)
    ablation   the policy trained again without one group of design choices (README)
    main       v1 against v2 on every test (docs/design-notes.md)
    engines    the ablation in Genesis and in MuJoCo (with ``--mujoco``), and whether the variants that differ
               in the first also differ in the second

    python scripts/compare_tables.py docs/data/compare.json --mujoco docs/data/compare_mujoco.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

GROUPS = ["v1", "v2", "v2-physics", "v2-task", "v2-heading", "v2-robust"]
ABLATION_NAMES = {"v2": "**full design**", "v2-physics": "without the robot and motor model (A, B)",
                  "v2-task": "without the reward and command design (C, D)",
                  "v2-heading": "without turning and heading commands (D)",
                  "v2-robust": "without randomisation (E)"}


def turn_tracking(res: dict) -> float:
    """Measured / commanded yaw rate, averaged over the +-0.4 rad/s commands (100 % = exact)."""
    t = res["turning"]
    return 100.0 * np.mean([t[k] / float(k) for k in t if float(k) != 0.0])


def speed_error(res: dict) -> float:
    t = res["tracking"]
    if any(v["fell"] for v in t.values()):
        return float("nan")
    return 100.0 * float(np.mean([abs(v["speed"] - float(k)) / float(k) for k, v in t.items()]))


#: name, unit, function, better ("lower" / "higher" / "zero"), format
METRICS = [
    ("heading error after 20 s straight walk", "deg", lambda r: r["straight"]["heading_error_deg"], "lower", "{:.1f}"),
    ("sideways drift after 20 s", "m", lambda r: r["straight"]["lateral_drift_m"], "lower", "{:.2f}"),
    ("distance walked in 20 s (0.15 m/s asked: 3 m)", "m", lambda r: r["straight"]["distance_m"], "higher", "{:.2f}"),
    ("forward-speed error, 0.05-0.25 m/s", "%", speed_error, "lower", "{:.1f}"),
    ("turn-rate tracking at &plusmn;0.4 rad/s", "%", turn_tracking, "higher", "{:.0f}"),
    ("falls under pushes and low friction", "%", lambda r: 100 * np.mean(r["robustness"]["fall_rate"]), "lower", "{:.1f}"),
    ("knee ahead of the hip-ankle line", "mm", lambda r: r["gait"]["knee_ahead_mm"], "higher", "{:+.0f}"),
    ("leg torque at its limit", "%", lambda r: 100 * r["gait"]["torque_saturation"], "lower", "{:.0f}"),
    ("actions beyond the clip", "%", lambda r: 100 * r["gait"]["action_beyond_clip"], "lower", "{:.0f}"),
    ("cost of transport", "", lambda r: r["gait"]["cost_of_transport"], "lower", "{:.1f}"),
    ("peak foot impact", "body weights", lambda r: r["gait"]["peak_impact_bw"], "lower", "{:.1f}"),
    ("foot contacts matching the gait clock", "%", lambda r: 100 * r["gait"]["contact_phase_match"], "higher", "{:.0f}"),
]
ABLATION_METRICS = {0: "heading error (deg)", 3: "speed error (%)", 4: "turn tracking (%)", 5: "falls (%)",
                    6: "knee ahead (mm)", 7: "torque at limit (%)", 9: "cost of transport"}


def grouped(results: dict) -> dict:
    out = defaultdict(list)
    for label, res in results.items():
        out[label.split("/")[0]].append(res)
    return {g: out[g] for g in GROUPS if g in out}


def cell(values: list, fmt: str) -> str:
    """Mean (+- std over seeds); runs that fell during the test are left out and counted."""
    v = np.array(values, float)
    fell = int(np.isnan(v).sum())
    if fell == len(v):
        return "falls"
    m = np.nanmean(v)
    if fmt.format(m).lstrip("+-").strip("0.") == "":                 # no "-0"
        m = 0.0
    out = fmt.format(m) if len(v) - fell == 1 else f"{fmt.format(m)} &plusmn; {fmt.format(np.nanstd(v)).lstrip('+')}"
    return out + (f" ({fell} of {len(v)} fell)" if fell else "")


def apart(a: list, b: list) -> int:
    """-1 / +1 if every seed of ``a`` is below / above every seed of ``b``, 0 if they overlap."""
    a, b = [np.array(x)[~np.isnan(x)] for x in (a, b)]
    return -1 if a.max() < b.min() else 1 if a.min() > b.max() else 0


def engines(G: dict, M: dict) -> None:
    metrics = [i for i in ABLATION_METRICS if i != 6]                # without the knee, which no variant changes much
    print("| Genesis / MuJoCo | " + " | ".join(ABLATION_METRICS[i] for i in metrics) + " |\n|---|" + ":---:|" * len(metrics))
    values = {i: [{g: [METRICS[i][2](r) for r in E[g]] for g in GROUPS[1:]} for E in (G, M)] for i in metrics}
    for g in GROUPS[1:]:
        cells = [" / ".join(cell(v[g], METRICS[i][4]).split(" (")[0] for v in values[i]) for i in metrics]
        print(f"| {ABLATION_NAMES[g]} | " + " | ".join(cells) + " |")
    pairs = [[apart(v[a], v[b]) for v in values[i]] for i in metrics for a, b in combinations(GROUPS[1:], 2)]
    clear = [(p, q) for p, q in pairs if p]
    print(f"\nIn Genesis, {len(clear)} of {len(pairs)} comparisons of two variants come out the same with all seeds; of these, "
          f"{sum(p == q for p, q in clear)} do so in MuJoCo too and {sum(p == -q for p, q in clear)} the other way round.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--mujoco", type=Path, help="the same tests from scripts/compare_mujoco.py")
    args = ap.parse_args()
    G = grouped(json.loads(args.results.read_text()))
    arrow = {"lower": "&darr;", "higher": "&uarr;"}

    print("| test | result |\n|---|:---:|")
    for name, unit, fn, _, fmt in METRICS:
        print(f"| {name}{f' ({unit})' if unit else ''} | {cell([fn(r) for r in G['v2']], fmt)} |")
    print()

    cols = [METRICS[i] for i in ABLATION_METRICS]
    heads = [f"{h} {arrow[METRICS[i][3]]}" for i, h in ABLATION_METRICS.items()]
    print("| trained | " + " | ".join(heads) + " |")
    print("|---|" + ":---:|" * len(cols))
    for g in [g for g in GROUPS[1:] if g in G]:
        print(f"| {ABLATION_NAMES[g]} | " + " | ".join(cell([fn(r) for r in G[g]], fmt) for _, _, fn, _, fmt in cols) + " |")
    print()

    print("| test | v1 | v2 |\n|---|:---:|:---:|")
    for name, unit, fn, better, fmt in METRICS:
        v1, v2 = [fn(r) for r in G["v1"]], [fn(r) for r in G["v2"]]
        m1, m2 = np.nanmean(v1), np.nanmean(v2)
        win = (m2 < m1) if better == "lower" else (m2 > m1)
        c1, c2 = cell(v1, fmt), cell(v2, fmt)
        c1, c2 = (c1, f"**{c2}**") if win else (f"**{c1}**", c2)
        label = f"{name} ({unit}) {arrow[better]}" if unit else f"{name} {arrow[better]}"
        print(f"| {label} | {c1} | {c2} |")

    if args.mujoco:
        print()
        engines(G, grouped(json.loads(args.mujoco.read_text())))


if __name__ == "__main__":
    main()
