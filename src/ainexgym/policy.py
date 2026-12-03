"""Loading a trained policy and running it in an :class:`~ainexgym.env.AinexEnv`."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from .config import task_configs, train_config

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "ainex_walk" / "model_1900.pt"          # v1
V2_CHECKPOINT = ROOT / "checkpoints" / "ainex_walk_v2" / "model.pt"


def fixed_command(vel_x: float) -> dict:
    """A command configuration that always asks for forward speed ``vel_x`` (m/s)."""
    _, _, _, command_cfg = task_configs()
    return {**command_cfg, "lin_vel_x_range": [vel_x, vel_x], "lin_vel_y_range": [0.0, 0.0],
            "ang_vel_range": [0.0, 0.0]}


def load_policy(env, checkpoint=DEFAULT_CHECKPOINT, device: str = "cpu"):
    """The deterministic actor of a checkpoint, as a callable ``obs -> actions``."""
    runner = OnPolicyRunner(env, train_config(), log_dir=None, device=device)
    state = torch.load(str(checkpoint), map_location=device)     # GPU-trained checkpoints load on a CPU too
    runner.alg.actor_critic.load_state_dict(state["model_state_dict"])
    policy = runner.get_inference_policy(device=device)

    def act(obs):
        with torch.no_grad():
            return policy(obs)

    return act


def checkpoint_for(variant: str) -> Path:
    """The released checkpoint of ``v1`` or ``v2``."""
    return DEFAULT_CHECKPOINT if variant == "v1" else V2_CHECKPOINT


def run_configs(variant: str, vel_x: float) -> tuple[dict, dict, dict, dict]:
    """``(env, obs, reward, command)`` to run a policy at forward speed ``vel_x``: v1 exactly as
    released; v2 without domain randomisation, pushes or random commands."""
    if variant == "v1":
        env, obs, reward, _ = task_configs("v1")
        return env, obs, reward, fixed_command(vel_x)
    env, obs, reward, command = task_configs(variant)
    env = {**env, "robust": None, "resampling_time_s": 1e6}
    command = {**command, "lin_vel_x_range": [vel_x, vel_x], "lin_vel_y_range": [0.0, 0.0],
               "ang_vel_range": [0.0, 0.0], "heading_prob": 0.0, "stand_prob": 0.0, "zero_below": 0.0}
    return env, obs, reward, command


def hold_heading(env, target: float = 0.0, kp: float = 0.5, limit: float = 0.5) -> None:
    """Outer heading loop (the one ``scripts/compare.py`` uses): yaw-rate command = kp * heading error."""
    err = torch.remainder(target - env.base_euler[:, 2] + math.pi, 2 * math.pi) - math.pi
    env.commands[:, 2] = torch.clip(kp * err, -limit, limit)
