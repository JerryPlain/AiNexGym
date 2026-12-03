#!/usr/bin/env python
"""Train the AiNex walking policy with PPO (rsl_rl).

    python scripts/train.py --variant v2 --seed 1 --max-iterations 3000      # v2
    python scripts/train.py --variant v2-robust --seed 1                      # v2 without domain randomisation
    python scripts/train.py --variant v1 --max-iterations 1000                # the original setup

Checkpoints (``model_<iteration>.pt``, every 50 iterations), TensorBoard events and the
configuration (``config.yaml``) are written to ``logs/<exp-name>/``. A fresh run (no ``--resume``)
replaces an existing directory of the same name.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import genesis as gs
import yaml
from rsl_rl.runners import OnPolicyRunner

from ainexgym.config import ABLATIONS, task_configs, train_config, train_config_v2
from ainexgym.env import AinexEnv

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="v2", choices=("v1", *ABLATIONS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-e", "--exp-name", default=None, help="default: <variant>_s<seed>")
    ap.add_argument("-B", "--num-envs", type=int, default=4096)
    ap.add_argument("--max-iterations", type=int, default=3000)
    ap.add_argument("--resume", type=int, default=0, help="continue from logs/<exp-name>/model_<resume>.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--log-root", type=Path, default=ROOT / "logs")
    args = ap.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu if args.device == "cpu" else gs.gpu, seed=args.seed)
    exp = args.exp_name or f"{args.variant}_s{args.seed}"
    log_dir = args.log_root / exp
    env_cfg, obs_cfg, reward_cfg, command_cfg = task_configs(args.variant)
    if args.variant == "v1":
        train_cfg = train_config(exp, args.max_iterations)
        train_cfg["seed"] = args.seed
    else:
        train_cfg = train_config_v2(exp, args.max_iterations, args.seed)
    if args.resume == 0 and log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    env = AinexEnv(args.num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False, device=args.device)
    runner = OnPolicyRunner(env, train_cfg, str(log_dir), device=args.device)
    if args.resume > 0:
        runner.load(str(log_dir / f"model_{args.resume}.pt"))
    (log_dir / "config.yaml").write_text(yaml.safe_dump(
        {"variant": args.variant, "env": env_cfg, "obs": obs_cfg, "reward": reward_cfg, "command": command_cfg,
         "train": train_cfg},
        sort_keys=False))
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
