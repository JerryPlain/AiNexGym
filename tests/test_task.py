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


def _genesis():
    gs = pytest.importorskip("genesis")
    if not getattr(gs, "_initialized", False):
        gs.init(backend=gs.cpu, logging_level="warning")
    return gs


@pytest.mark.slow
def test_policy_walks_without_falling():
    _genesis()
    pytest.importorskip("rsl_rl")
    from ainexgym.env import AinexEnv
    from ainexgym.policy import fixed_command, load_policy

    env_cfg, obs_cfg, reward_cfg, _ = task_configs()
    env = AinexEnv(2, env_cfg, obs_cfg, reward_cfg, fixed_command(0.15), device="cpu")
    policy = load_policy(env, CHECKPOINT, "cpu")
    obs, _ = env.reset()
    for _ in range(150):
        obs, _, _, dones, _ = env.step(policy(obs))
        assert not dones.any()
    assert obs.shape == (2, obs_cfg["num_obs"])
    assert env.base_lin_vel[:, 0].mean() > 0.05


@pytest.mark.slow
def test_reset_is_per_robot():
    """Problem 9: resetting one robot leaves the others' buffers alone and starts its own history clean
    (v2); v1 zeroes the previous-step buffers of every robot (kept for reproducibility)."""
    _genesis()
    from ainexgym.env import AinexEnv

    for variant in ("v2", "v1"):
        env = AinexEnv(3, *task_configs(variant), device="cpu")
        env.reset()
        torch.manual_seed(0)
        for _ in range(20):
            env.step(0.1 * torch.randn(3, 12))
        others = env.last_base_lin_vel[1:].clone()
        assert others.abs().sum() > 0
        env.reset_idx(torch.tensor([0]))
        if variant == "v1":
            assert env.last_base_lin_vel.abs().sum() == 0
            continue
        assert torch.equal(env.last_base_lin_vel[1:], others)
        assert env.last_base_lin_vel[0].abs().sum() == 0
        obs, *_ = env.step(torch.zeros(3, 12))
        frames = obs.reshape(3, env.frame_stack, -1)
        assert torch.equal(frames[0], frames[0, -1:].expand_as(frames[0]))     # no frames of the old episode
        assert not torch.equal(frames[1], frames[1, -1:].expand_as(frames[1]))


@pytest.mark.parametrize("name", ["ainex.urdf", "ainex_v2.urdf"])
def test_mujoco_builds_the_robot_of_the_urdf(name):
    pytest.importorskip("mujoco")
    from ainexgym.mujoco_robot import load_robot

    urdf = URDF.with_name(name)
    root = ET.parse(urdf).getroot()
    m = load_robot(urdf, dt=0.005, pos=(0.0, 0.0, 0.25), quat=(1.0, 0.0, 0.0, 0.0))
    assert m.body_mass.sum() == pytest.approx(sum(float(mass.get("value")) for mass in root.iter("mass")))
    for joint in root.findall("joint"):
        if joint.get("type") == "fixed":
            continue
        j, limit = m.joint(joint.get("name")), joint.find("limit")
        assert j.range == pytest.approx([float(limit.get("lower")), float(limit.get("upper"))])
        assert (j.armature, j.damping, j.frictionloss) == (0.1, 0.0, 0.0)            # what Genesis gives a URDF joint
    assert {m.actuator(i).name for i in range(m.nu)} == set(ALL_JOINTS)


def test_policy_walks_in_mujoco_and_repeats_exactly(monkeypatch):
    """The environment runs unchanged on the other engine's scene; over one stride the floor carries the weight."""
    pytest.importorskip("mujoco")
    _genesis()
    pytest.importorskip("rsl_rl")
    from ainexgym.env import AinexEnv
    from ainexgym.mujoco_robot import MujocoScene
    from ainexgym.policy import checkpoint_for, load_policy, run_configs

    monkeypatch.setattr(AinexEnv, "scene_class", MujocoScene)
    last = []
    for _ in range(2):
        env = AinexEnv(1, *run_configs("v2", 0.15), device="cpu")
        policy = load_policy(env, checkpoint_for("v2"))
        obs, _ = env.reset()
        load = []
        for _ in range(300):
            obs, _, _, dones, _ = env.step(policy(obs))
            assert not dones.any()
            load.append(env.links_net_force[0, :, 2].sum())                          # contacts between links cancel
        assert env.base_pos[0, 0] > 0.25                                             # 3 s at 0.15 m/s: at most 0.45 m
        weight = 9.81 * sum(link.get_mass() for link in env.robot.links)
        assert torch.stack(load[-100:]).mean() == pytest.approx(weight, rel=0.1)     # it sees every 2nd physics step
        last.append(obs)
    assert torch.equal(*last)
