import inspect
import xml.etree.ElementTree as ET

import pytest
import torch

from ainexgym import ASSETS
from ainexgym.config import ALL_JOINTS, LEG_JOINTS, task_configs, train_config
from ainexgym.rewards import RewardTerms

URDF = ASSETS / "ainex_description" / "urdf" / "ainex.urdf"
CHECKPOINT = ASSETS.parents[2] / "checkpoints" / "ainex_walk" / "model_1900.pt"


def test_observation_sizes_add_up():
    env, obs, _, command = task_configs()
    single = 2 + command["num_commands"] + 3 + 3 + 3 * env["num_actions"] + 2 + env["num_actions"]
    assert single == obs["num_single_obs"] == 61
    assert obs["num_single_privileged_obs"] == single + 3
    assert obs["num_obs"] == single * obs["frame_stack"]


def test_every_reward_term_exists():
    _, _, reward, _ = task_configs()
    methods = {name for name, _ in inspect.getmembers(RewardTerms, inspect.isfunction)}
    assert {f"_reward_{k}" for k in reward["reward_scales"]} <= methods


def test_robot_description_matches_the_config():
    root = ET.parse(URDF).getroot()
    joints = {j.get("name") for j in root.iter("joint") if j.get("type") != "fixed"}
    links = {link.get("name") for link in root.iter("link")}
    env, _, _, _ = task_configs()
    assert set(ALL_JOINTS) <= joints and set(LEG_JOINTS) <= joints
    assert set(env["foot_names"] + env["knee_names"]) <= links
    for mesh in root.iter("mesh"):
        name = mesh.get("filename").split("meshes/")[-1]
        assert (ASSETS / "ainex_description" / "meshes" / name).is_file(), name


def test_checkpoint_matches_the_network():
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    _, obs, _, _ = task_configs()
    dims = train_config()["policy"]["actor_hidden_dims"]
    assert sd["actor.0.weight"].shape == (dims[0], obs["num_obs"])
    assert sd["critic.0.weight"].shape[1] == obs["num_privileged_obs"]
    assert sd[f"actor.{2 * len(dims)}.weight"].shape[0] == 12
    assert ckpt["iter"] == 1900


@pytest.mark.slow
def test_policy_walks_without_falling():
    gs = pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")
    from ainexgym.env import AinexEnv
    from ainexgym.policy import fixed_command, load_policy

    gs.init(backend=gs.cpu, logging_level="warning")
    env_cfg, obs_cfg, reward_cfg, _ = task_configs()
    env = AinexEnv(2, env_cfg, obs_cfg, reward_cfg, fixed_command(0.15), device="cpu")
    policy = load_policy(env, CHECKPOINT, "cpu")
    obs, _ = env.reset()
    for _ in range(150):
        obs, _, _, dones, _ = env.step(policy(obs))
        assert not dones.any()
    assert obs.shape == (2, obs_cfg["num_obs"])
    assert env.base_lin_vel[:, 0].mean() > 0.05
