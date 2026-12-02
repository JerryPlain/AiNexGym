"""Configuration of the AiNex walking task and of PPO.

These are the exact settings the released checkpoint (``checkpoints/ainex_walk``) was trained
with. Every function returns fresh dictionaries, so callers may modify them freely.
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


def task_configs() -> tuple[dict, dict, dict, dict]:
    """``(env, obs, reward, command)`` configurations."""
    return env_config(), obs_config(), reward_config(), command_config()
