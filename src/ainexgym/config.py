"""Configuration of the AiNex walking task and of PPO: v1 (the original release) and v2.

``task_configs("v1")`` and ``train_config()`` are the exact settings of the v1 checkpoint
(``checkpoints/ainex_walk``). ``task_configs("v2")`` fixes the ten problems found in v1, in four
switchable groups (see ``ABLATIONS``): ``physics`` (problems 1-3), ``task`` (4-7), ``heading``
(5 only) and ``robust`` (8). The reset fixes (9) and the training protocol (10) are always on in v2.
Every function returns fresh dictionaries, so callers may modify them freely.
"""
from __future__ import annotations

#: All 24 actuated joints of AiNex, in the order used for the home pose.
ALL_JOINTS = [
    "head_pan", "head_tilt",
    "l_sho_pitch", "l_sho_roll", "l_el_pitch", "l_el_yaw", "l_gripper",
    "r_sho_pitch", "r_sho_roll", "r_el_pitch", "r_el_yaw", "r_gripper",
    "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ank_pitch", "l_ank_roll",
    "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ank_pitch", "r_ank_roll",
]

#: The 12 leg joints driven by the policy.
LEG_JOINTS = [
    "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ank_pitch", "l_ank_roll",
    "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ank_pitch", "r_ank_roll",
]


def env_config() -> dict:
    return {
        "all_dof_names": list(ALL_JOINTS),
        "dof_names": list(LEG_JOINTS),
        "foot_names": ["l_ank_roll_link", "r_ank_roll_link"],
        "knee_names": ["l_knee_link", "r_knee_link"],
        "penalize_contacts_on": ["base"],
        "default_joint_angles": {name: 0.0 for name in LEG_JOINTS},
        "kp": 300.0,                              # joint PD gains
        "kd": 20.0,
        "num_actions": 12,
        "clip_actions": 1.0,
        "action_scale": 1.0,                      # target = action * scale + default angle (rad)
        "base_init_pos": [0.0, 0.0, 0.25],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "episode_length_s": 10.0,
        "resampling_time_s": 3.0,                 # a new velocity command every 3 s
        "termination_if_pitch_greater_than": 0.7,  # rad
        "termination_if_roll_greater_than": 0.7,   # rad
        "termination_if_height_lower_than": 0.15,  # m
        "dt": 0.01,                               # 100 Hz control and simulation
    }


def obs_config() -> dict:
    return {
        "num_single_obs": 61,
        "num_single_privileged_obs": 64,
        "frame_stack": 5,                         # policy input: 5 x 61 = 305
        "c_frame_stack": 5,                       # critic input: 5 x 64 = 320
        "num_obs": 61 * 5,
        "num_privileged_obs": 64 * 5,
        "obs_scales": {"lin_vel": 2.0, "ang_vel": 0.25, "dof_pos": 1.0, "dof_vel": 0.05},
    }


def reward_config() -> dict:
    return {
        "cycle_time": 1.0,                        # gait period (s)
        "target_joint_pos_scale": 0.5,            # amplitude of the reference hip / knee swing (rad)
        "max_contact_force": 1000.0,              # N; about 900 N when standing still
        "tracking_sigma": 300.0,                  # sharpness of the velocity-tracking rewards
        "base_height_target": 0.20,               # m
        "feet_height_target": 0.04,               # swing-foot clearance (m)
        "soft_torque_limit": 0.9,                 # fraction of the torque limit before a penalty
        "min_distance": 0.02,                     # m, between the feet and between the knees
        "max_distance": 0.19,
        "reward_scales": {
            # gait
            "joint_pos": 0.1,
            "feet_contact_number": 0.03,
            "feet_air_time": 1.0,
            "foot_slip": -0.05,
            "feet_clearance": 0.01,
            "feet_distance": 0.01,
            "knee_distance": 0.05,
            # command tracking
            "tracking_lin_vel": 0.5,
            "tracking_ang_vel": 0.4,
            "vel_mismatch_exp": 0.02,
            "low_speed": 0.2,
            "track_vel_hard": 0,
            # posture
            "default_joint_pos": 0.01,
            "orientation": 0.2,
            "base_height": 0.15,
            # regularisation
            "base_acc": 0.01,
            "feet_contact_forces": 0,
            "action_smoothness": 0,
            "torques": 0,
            "dof_vel": 0,
            "dof_acc": 0,
            "collision": -1.0,
            "torque_rate": 0,
            "torque_limits": 0,
        },
    }


def command_config() -> dict:
    return {
        "num_commands": 3,                        # [v_x, v_y, yaw rate]
        "lin_vel_x_range": [-0.05, 0.3],          # m/s; the real robot's top speed is about 0.21 m/s
        "lin_vel_y_range": [-0.01, 0.01],
        "ang_vel_range": [-0.0, 0.0],
    }


def train_config(exp_name: str = "ainex_walk", max_iterations: int = 1000) -> dict:
    """PPO settings for ``rsl_rl.runners.OnPolicyRunner`` (rsl_rl 1.0.2)."""
    return {
        "algorithm": {
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 512,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "init_member_classes": {},
        "policy": {
            "activation": "elu",
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "init_noise_std": 1.0,
        },
        "runner": {
            "algorithm_class_name": "PPO",
            "checkpoint": -1,
            "experiment_name": exp_name,
            "load_run": -1,
            "log_interval": 1,
            "max_iterations": max_iterations,
            "num_steps_per_env": 96,
            "policy_class_name": "ActorCritic",
            "record_interval": -1,
            "resume": False,
            "resume_path": None,
            "run_name": "",
            "runner_class_name": "runner_class_name",
            "save_interval": 50,
        },
        "runner_class_name": "OnPolicyRunner",
        "seed": 1,
    }


# ---------------------------------------------------------------------------------------------
# v2
# ---------------------------------------------------------------------------------------------
KNEE_BEND = 0.8                     # rad; default stance: knee 0.8, hip -0.4, ankle 0.4 (flat foot)


def bent_stance(knee: float = KNEE_BEND) -> dict:
    """A human-like crouch with flat feet. The leg joint axes are mirrored left / right."""
    h, k, a = -knee / 2, knee, knee / 2
    return {"l_hip_yaw": 0.0, "l_hip_roll": 0.0, "l_hip_pitch": h, "l_knee": k, "l_ank_pitch": a, "l_ank_roll": 0.0,
            "r_hip_yaw": 0.0, "r_hip_roll": 0.0, "r_hip_pitch": -h, "r_knee": -k, "r_ank_pitch": -a, "r_ank_roll": 0.0}


def physics_v2(env: dict) -> dict:
    """Problems 1-3: clean collision model, anatomical joint limits, realistic actuation."""
    return {**env, "physics": "v2", "urdf": "ainex_v2.urdf",
            "kp": 30.0, "kd": 1.0, "torque_limit": 4.0,          # leg joints, explicit PD in torque mode
            "sim_dt": 0.005, "decimation": 2}                    # 200 Hz physics, 100 Hz control


def task_v2(env: dict, reward: dict, command: dict) -> tuple[dict, dict, dict]:
    """Problems 4-7: well-shaped tracking kernels, heading control, a consistent stance, a gait
    reference that matches it, bounded actions and balanced reward weights."""
    env = {**env, "default_joint_angles": bent_stance(), "action_scale": 0.25, "clip_actions": 4.0}
    reward = {
        **reward, "design": "v2", "scale_by_dt": True,
        "sigma_lin_vel": 0.1,            # m/s
        "sigma_ang_vel": 0.5,            # rad/s
        "target_joint_pos_scale": 0.3,   # reference swing amplitude (rad)
        "base_height_target": 0.22,      # torso height of the default stance (m)
        "feet_height_target": 0.053,     # foot-link height at mid swing: 2.3 cm sole offset + 3 cm lift
        "min_distance": 0.06, "max_distance": 0.16,
        "reward_scales": {
            "joint_pos": 1.6, "feet_contact_number": 1.2, "feet_air_time": 1.0, "foot_slip": -0.05,
            "feet_clearance": 1.0, "feet_distance": 0.2, "knee_distance": 0.2,
            "tracking_lin_vel": 1.2, "tracking_ang_vel": 1.1, "vel_mismatch_exp": 0.5, "low_speed": 0.2,
            "default_joint_pos": 0.5, "orientation": 1.0, "base_height": 0.2,
            "base_acc": 0.2, "action_smoothness": -0.002, "torques": -1e-5, "dof_vel": -5e-4, "dof_acc": -1e-7,
            "collision": -1.0, "dof_pos_limits": -10.0, "action_limit": -1.0,
        },
    }
    command = {**command, "lin_vel_x_range": [-0.1, 0.25], "lin_vel_y_range": [-0.05, 0.05],
               "ang_vel_range": [-0.5, 0.5], "heading_prob": 0.5, "heading_kp": 0.5, "stand_prob": 0.1,
               "zero_below": 0.03}
    return env, reward, command


def no_heading(command: dict) -> dict:
    """Ablation of problem 5: no yaw-rate commands and no heading mode (as in v1)."""
    return {**command, "ang_vel_range": [0.0, 0.0], "heading_prob": 0.0}


def robust_v2(env: dict) -> dict:
    """Problem 8: domain randomisation, pushes, observation noise and action latency."""
    return {**env, "robust": {
        "friction": [0.3, 1.2],             # ground-contact friction ratio
        "torso_mass": [-0.2, 0.3],          # kg added to the torso (2.35 kg robot)
        "kp_scale": [0.8, 1.2], "kd_scale": [0.8, 1.2], "strength": [0.85, 1.15],
        "latency_prob": 0.5,                # share of robots acting one step late
        "push_interval_s": 4.0, "push_vel": 0.3,     # m/s, random horizontal kick
        "init_joint_noise": 0.05,           # rad
        "obs_noise": {"ang_vel": 0.2, "gravity": 0.05, "dof_pos": 0.01, "dof_vel": 1.5},
    }}


ABLATIONS = ("v2", "v2-physics", "v2-task", "v2-heading", "v2-robust")


def task_configs(variant: str = "v1") -> tuple[dict, dict, dict, dict]:
    """``(env, obs, reward, command)`` for ``v1``, ``v2`` or a v2 ablation ``v2-<group>`` (group removed)."""
    env, obs, reward, command = env_config(), obs_config(), reward_config(), command_config()
    if variant == "v1":
        return env, obs, reward, command
    if variant not in ABLATIONS:
        raise ValueError(f"unknown variant {variant!r}; choose v1 or one of {ABLATIONS}")
    env = {**env, "legacy_reset": False}
    if variant != "v2-physics":
        env = physics_v2(env)
    if variant != "v2-task":
        env, reward, command = task_v2(env, reward, command)
    if variant == "v2-heading":
        command = no_heading(command)
    if variant != "v2-robust":
        env = robust_v2(env)
    obs = {**obs, "num_single_privileged_obs": 76, "num_privileged_obs": 76 * obs["c_frame_stack"]}
    return env, obs, reward, command


def train_config_v2(exp_name: str = "ainex_walk_v2", max_iterations: int = 3000, seed: int = 1) -> dict:
    """PPO for v2 (problem 10): standard legged-gym batch layout, smaller initial noise."""
    cfg = train_config(exp_name, max_iterations)
    cfg["algorithm"].update({"num_mini_batches": 4, "entropy_coef": 0.005})
    cfg["policy"]["init_noise_std"] = 0.5
    cfg["runner"].update({"num_steps_per_env": 48, "save_interval": 100})
    cfg["seed"] = seed
    return cfg
