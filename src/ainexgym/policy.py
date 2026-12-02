"""Loading a trained policy and running it in an :class:`~ainexgym.env.AinexEnv`."""
from __future__ import annotations

from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from .config import task_configs, train_config

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "ainex_walk" / "model_1900.pt"


def fixed_command(vel_x: float) -> dict:
    """A command configuration that always asks for forward speed ``vel_x`` (m/s)."""
    _, _, _, command_cfg = task_configs()
    return {**command_cfg, "lin_vel_x_range": [vel_x, vel_x], "lin_vel_y_range": [0.0, 0.0],
            "ang_vel_range": [0.0, 0.0]}


def load_policy(env, checkpoint=DEFAULT_CHECKPOINT, device: str = "cpu"):
    """The deterministic actor of a checkpoint, as a callable ``obs -> actions``."""
    runner = OnPolicyRunner(env, train_config(), log_dir=None, device=device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=device)

    def act(obs):
        with torch.no_grad():
            return policy(obs)

    return act
