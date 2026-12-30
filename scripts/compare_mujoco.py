#!/usr/bin/env python
"""The controlled comparison in a second physics engine: the tests of ``compare.py`` in MuJoCo (JSON).

Do the differences between the variants belong to the policies, or only to Genesis, where they were both
trained and tested? Nothing is retrained. Commands, pushes, floor frictions, observations, falls and metrics
are the same code (``compare.py`` and :class:`~ainexgym.env.AinexEnv`); only the scene is another one
(:mod:`ainexgym.mujoco_robot`). As in ``compare.py``, every variant keeps the robot, the motors and the
time step that it was trained with. The random push directions are drawn on the CPU, so they are not those
of a Genesis run on a GPU.

    python scripts/compare_mujoco.py --jobs 8                       # all 15 policies

Genesis follows MuJoCo's contact law. With equal settings the two engines differ in the contact points, the
solver and the precision; whether a result also survives other physics is what the options are for:

    python scripts/compare_mujoco.py --out results/half.json --substeps 2           # half the time step
    python scripts/compare_mujoco.py --out results/elliptic.json --cone elliptic    # another law of friction
    python scripts/compare_mujoco.py --out results/soft.json --contact-time 4       # softer contacts
    python scripts/compare_mujoco.py --out results/fresh.json --fresh               # readings without delay

The falls of the policy and of the variant without randomisation in these four settings (``--tests robustness``)
are in ``docs/data/compare_mujoco_settings.json``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import genesis as gs
import torch

import compare
from ainexgym.config import ABLATIONS
from ainexgym.env import AinexEnv
from ainexgym.mujoco_robot import MujocoScene

POLICIES = [f"{v}/s{seed}={v}:logs/{v}_s{seed}/model_3000.pt" for v in ABLATIONS for seed in (1, 2, 3)]


def prepare(options: dict) -> None:
    """In every worker process: Genesis for its number types, MuJoCo for the physics."""
    torch.set_num_threads(1)
    gs.init(logging_level="warning", backend=gs.cpu)
    AinexEnv.scene_class = partial(MujocoScene, **options)


def run_tests(spec: str, tests: list) -> tuple[str, dict]:
    label, rest = spec.split("=", 1)
    variant, ckpt = rest.split(":", 1)
    return label, {"variant": variant, "checkpoint": ckpt} | {t: compare.TESTS[t](variant, ckpt, "cpu") for t in tests}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", action="append", help="label=variant:checkpoint (default: the ablation, 3 seeds each)")
    ap.add_argument("--tests", nargs="+", default=list(compare.TESTS), choices=list(compare.TESTS))
    ap.add_argument("--out", type=Path, default=Path("docs/data/compare_mujoco.json"))
    ap.add_argument("--jobs", type=int, default=1, help="policies tested at the same time")
    ap.add_argument("--substeps", type=int, default=1, help="MuJoCo steps per physics step of the environment")
    ap.add_argument("--cone", default="pyramidal", choices=["pyramidal", "elliptic"], help="friction cone")
    ap.add_argument("--contact-time", type=float, default=2.0, help="time constant of a contact, in physics steps")
    ap.add_argument("--fresh", action="store_true", help="readings without Genesis' delay of one physics step")
    args = ap.parse_args()

    options = {"substeps": args.substeps, "cone": args.cone, "contact_time": args.contact_time, "fresh": args.fresh}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    with ProcessPoolExecutor(args.jobs, multiprocessing.get_context("spawn"), prepare, (options,)) as pool:
        for label, res in pool.map(partial(run_tests, tests=args.tests), args.policy or POLICIES):
            results[label] = res
            args.out.write_text(json.dumps(results, indent=1) + "\n")
            print(f"{label:16s} done", flush=True)


if __name__ == "__main__":
    main()
