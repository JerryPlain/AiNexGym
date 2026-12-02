"""The AiNex walking environment: thousands of AiNex humanoids in one Genesis scene.

The policy commands the 12 leg joints of every robot through joint PD control at 100 Hz; arms
and head are held in a fixed pose. A 1 s gait clock drives the observations and the
reference hip / knee swing of the reward. The interface is the one ``rsl_rl`` 1.0.2's
``OnPolicyRunner`` expects::

    obs, privileged_obs, rewards, dones, extras = env.step(actions)

Observation (61 values per frame, 5 stacked frames = 305): gait clock ``sin`` / ``cos`` (2),
scaled velocity command (3), torso angular velocity (3), projected gravity (3), joint positions
(12) and velocities (12), joint positions relative to the gait reference (12), stance mask (2),
last action (12). The critic additionally sees the torso linear velocity (64 per frame, 5 frames).

The scaffolding follows the Genesis locomotion examples (Apache-2.0); the reward terms are in
:mod:`ainexgym.rewards`.
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import genesis as gs
import numpy as np
import torch
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, transform_quat_by_quat

from .rewards import RewardTerms

URDF = Path(__file__).resolve().parent / "assets" / "ainex_description" / "urdf" / "ainex.urdf"

#: Arms out to the side, everything else straight: the pose of all 24 joints at reset.
HOME_POSE = [
    0.0, 0.0,                         # head pan, tilt
    0.0, -1.4, 0.0, 0.0, 0.0,         # left shoulder pitch, roll, elbow pitch, yaw, gripper
    0.0, 1.4, 0.0, 0.0, 0.0,          # right shoulder pitch, roll, elbow pitch, yaw, gripper
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,     # left hip yaw, roll, pitch, knee, ankle pitch, roll
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,     # right hip yaw, roll, pitch, knee, ankle pitch, roll
]


def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class AinexEnv(RewardTerms):
    """``num_envs`` robots; ``render_envs`` and ``env_spacing`` only change what is drawn (the first
    robot, all robots on one spot by default), never the simulation."""

    show_world_frame = True                    # draw the world axes (viewer / cameras)

    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False, device=None,
                 render_envs=(0,), env_spacing=(0.0, 0.0)):
        self.device = torch.device(device if device is not None else gs.device)
        self.num_envs = num_envs
        self.num_single_obs = obs_cfg["num_single_obs"]
        self.num_single_privileged_obs = obs_cfg["num_single_privileged_obs"]
        self.frame_stack = obs_cfg["frame_stack"]
        self.c_frame_stack = obs_cfg["c_frame_stack"]
        self.num_obs = self.num_single_obs * obs_cfg["frame_stack"]
        self.num_privileged_obs = self.num_single_privileged_obs * obs_cfg["c_frame_stack"]
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]

        self.simulate_action_latency = False
        self.dt = env_cfg["dt"]
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = reward_cfg["reward_scales"]
        self.cycle_time = reward_cfg["cycle_time"]

        # ---- scene ---------------------------------------------------------------------------
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=int(0.5 / self.dt),
                camera_pos=(2.0, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(render_envs),
                                              show_world_frame=self.show_world_frame),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
            ),
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.Plane())
        self.base_init_pos = torch.tensor(self.env_cfg["base_init_pos"], device=self.device)
        self.base_init_quat = torch.tensor(self.env_cfg["base_init_quat"], device=self.device)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file=str(URDF),
                pos=self.base_init_pos.cpu().numpy(),
                quat=self.base_init_quat.cpu().numpy(),
                fixed=False,
            ),
        )
        self.on_build()
        self.scene.build(n_envs=num_envs, env_spacing=tuple(env_spacing))

        # ---- joints: hold the home pose, then hand the legs to the policy ------------------------
        self.num_actuated_joints = len(self.robot.joints) - 1                 # all but the free base joint
        self.q_home = torch.tensor([HOME_POSE], device=self.device, dtype=gs.tc_float).repeat(self.num_envs, 1)
        self.ref_dof_pos = self.q_home[:, -12:]
        self.all_motor_dofs = [self.robot.get_joint(name).dofs_idx_local[0] for name in self.env_cfg["all_dof_names"]]
        self.robot.set_dofs_kp(kp=np.ones(self.num_actuated_joints) * self.env_cfg["kp"],
                               dofs_idx_local=self.all_motor_dofs)
        self.robot.set_dofs_kv(kv=np.ones(self.num_actuated_joints) * self.env_cfg["kd"],
                               dofs_idx_local=self.all_motor_dofs)
        self.robot.control_dofs_position(self.q_home, self.all_motor_dofs)

        self.motor_dofs = [self.robot.get_joint(name).dofs_idx_local[0] for name in self.env_cfg["dof_names"]]
        self.robot.set_dofs_kp(np.ones(self.num_actions) * self.env_cfg["kp"], self.motor_dofs)
        self.robot.set_dofs_kv(np.ones(self.num_actions) * self.env_cfg["kd"], self.motor_dofs)

        # ---- rewards -------------------------------------------------------------------------
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        # ---- buffers -------------------------------------------------------------------------
        n, f = self.num_envs, gs.tc_float
        self.base_lin_vel = torch.zeros((n, 3), device=self.device, dtype=f)
        self.last_base_lin_vel = torch.zeros((n, 3), device=self.device, dtype=f)
        self.base_ang_vel = torch.zeros((n, 3), device=self.device, dtype=f)
        self.projected_gravity = torch.zeros((n, 3), device=self.device, dtype=f)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=f).repeat(n, 1)

        self.obs_buf = torch.zeros((n, self.num_single_obs), device=self.device, dtype=f)
        self.privileged_obs_buf = torch.zeros((n, self.num_single_privileged_obs), device=self.device, dtype=f)
        self.obs_history = deque(maxlen=self.frame_stack)
        self.privileged_obs_history = deque(maxlen=self.c_frame_stack)
        for _ in range(self.frame_stack):
            self.obs_history.append(torch.zeros(n, self.num_single_obs, dtype=f, device=self.device))
        for _ in range(self.c_frame_stack):
            self.privileged_obs_history.append(torch.zeros(n, self.num_single_privileged_obs, dtype=f, device=self.device))
        self._stack_history()

        self.rew_buf = torch.zeros((n,), device=self.device, dtype=f)
        self.reset_buf = torch.ones((n,), device=self.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((n,), device=self.device, dtype=gs.tc_int)
        self.commands = torch.zeros((n, self.num_commands), device=self.device, dtype=f)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            device=self.device, dtype=f,
        )
        self.actions = torch.zeros((n, self.num_actions), device=self.device, dtype=f)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.dofs_force = torch.zeros_like(self.actions)
        self.last_dofs_force = torch.zeros_like(self.actions)
        self.dofs_force_limits = self.robot.get_dofs_force_range()[1][self.motor_dofs]
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros((n, 3), device=self.device, dtype=f)
        self.base_quat = torch.zeros((n, 4), device=self.device, dtype=f)
        self.default_dof_pos = torch.tensor(
            [self.env_cfg["default_joint_angles"][name] for name in self.env_cfg["dof_names"]],
            device=self.device, dtype=f,
        )
        self.extras = dict()

        n_links = len(self.robot.links)
        self.links_pos = torch.zeros((n, n_links, 3), device=self.device, dtype=f)
        self.links_vel = torch.zeros((n, n_links, 3), device=self.device, dtype=f)
        self.links_net_force = torch.zeros((n, n_links, 3), device=self.device, dtype=f)

        self.feet_indices = [self.robot.get_link(name).idx_local for name in self.env_cfg["foot_names"]]
        self.knee_indices = [self.robot.get_link(name).idx_local for name in self.env_cfg["knee_names"]]
        self.penalize_contacts_indices = [self.robot.get_link(name).idx_local
                                          for name in self.env_cfg["penalize_contacts_on"]]
        self.feet_air_time = torch.zeros(n, len(self.feet_indices), dtype=f, device=self.device)
        self.last_feet_contact_xy = torch.zeros(n, len(self.feet_indices), 2, dtype=f, device=self.device)
        self.last_contacts = torch.zeros(n, len(self.feet_indices), dtype=torch.bool, device=self.device)

    def on_build(self) -> None:
        """Hook to add entities (e.g. a recording camera) before the scene is built."""

    def _stack_history(self) -> None:
        self.obs_buf_all = torch.stack(list(self.obs_history), dim=1).reshape(self.num_envs, -1)
        self.privileged_obs_buf_all = torch.stack(list(self.privileged_obs_history), dim=1).reshape(self.num_envs, -1)

    def _resample_commands(self, envs_idx):
        self.commands[envs_idx, 0] = gs_rand_float(*self.command_cfg["lin_vel_x_range"], (len(envs_idx),), self.device)
        self.commands[envs_idx, 1] = gs_rand_float(*self.command_cfg["lin_vel_y_range"], (len(envs_idx),), self.device)
        self.commands[envs_idx, 2] = gs_rand_float(*self.command_cfg["ang_vel_range"], (len(envs_idx),), self.device)

    # ---- step --------------------------------------------------------------------------------
    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motor_dofs)
        self.scene.step()

        # state
        self.episode_length_buf += 1
        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat)
        )
        inv_base_quat = inv_quat(self.base_quat)
        self.base_lin_vel[:] = transform_by_quat(self.robot.get_vel(), inv_base_quat)
        self.base_ang_vel[:] = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.dof_pos[:] = self.robot.get_dofs_position(self.motor_dofs)
        self.dof_vel[:] = self.robot.get_dofs_velocity(self.motor_dofs)
        self.dofs_force[:] = self.robot.get_dofs_force(self.motor_dofs)
        self.links_pos[:] = self.robot.get_links_pos()
        self.links_vel[:] = self.robot.get_links_vel()
        self.links_net_force[:] = self.robot.get_links_net_contact_force()

        # commands
        envs_idx = (
            (self.episode_length_buf % int(self.env_cfg["resampling_time_s"] / self.dt) == 0)
            .nonzero(as_tuple=False)
            .flatten()
        )
        self._resample_commands(envs_idx)

        # termination: timeout, tipping over, falling
        self.reset_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"]
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"]
        self.reset_buf |= torch.abs(self.base_pos[:, 2]) < self.env_cfg["termination_if_height_lower_than"]

        time_out_idx = (self.episode_length_buf > self.max_episode_length).nonzero(as_tuple=False).flatten()
        self.extras["time_outs"] = torch.zeros_like(self.reset_buf, device=self.device, dtype=gs.tc_float)
        self.extras["time_outs"][time_out_idx] = 1.0

        self.reset_idx(self.reset_buf.nonzero(as_tuple=False).flatten())

        # rewards
        self._get_phase()
        self.rew_buf[:] = 0.0
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        # observations
        self.obs_buf = torch.cat(
            [
                torch.sin(2 * torch.pi * self.phase).unsqueeze(-1),                       # 1
                torch.cos(2 * torch.pi * self.phase).unsqueeze(-1),                       # 1
                self.commands * self.commands_scale,                                      # 3
                self.base_ang_vel * self.obs_scales["ang_vel"],                           # 3
                self.projected_gravity,                                                   # 3
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],       # 12
                self.dof_vel * self.obs_scales["dof_vel"],                                # 12
                (self.dof_pos - self.default_dof_pos - self.ref_dof_pos) * self.obs_scales["dof_pos"],  # 12
                self.stance_mask,                                                         # 2
                self.actions,                                                             # 12
            ],
            axis=-1,
        )
        self.privileged_obs_buf = torch.cat(
            [self.obs_buf, self.base_lin_vel * self.obs_scales["lin_vel"]],              # 61 + 3
            axis=-1,
        )
        self.obs_history.append(self.obs_buf)
        self.privileged_obs_history.append(self.privileged_obs_buf)
        self._stack_history()

        self.last_last_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_dofs_force[:] = self.dofs_force[:]
        self.last_base_lin_vel[:] = self.base_lin_vel[:]

        return self.obs_buf_all, self.privileged_obs_buf_all, self.rew_buf, self.reset_buf, self.extras

    def _get_phase(self):
        """Gait clock, stance mask and the reference hip-pitch / knee swing.

        The left leg swings while ``sin(2 pi t / T) < 0``, the right leg while it is positive;
        both feet are on the ground near the zero crossings (double support).
        """
        self.phase = (self.episode_length_buf * self.dt) / self.cycle_time
        sin_pos = torch.sin(2 * math.pi * self.phase)
        self.stance_mask = torch.zeros((self.num_envs, 2), device=self.device, dtype=gs.tc_float)
        self.stance_mask[:, 0] = sin_pos >= 0                    # left foot stance
        self.stance_mask[:, 1] = sin_pos < 0                     # right foot stance
        self.stance_mask[torch.abs(sin_pos) < 0.1] = 1           # double support

        self.ref_dof_pos = torch.zeros_like(self.dof_pos)
        sin_pos_l = sin_pos.clone()
        sin_pos_r = sin_pos.clone()
        scale_1 = self.reward_cfg["target_joint_pos_scale"]
        scale_2 = 1.5 * scale_1
        sin_pos_l[sin_pos_l > 0] = 0
        self.ref_dof_pos[:, 2] = sin_pos_l * scale_2             # left hip pitch
        self.ref_dof_pos[:, 3] = -sin_pos_l * scale_1            # left knee
        sin_pos_r[sin_pos_r < 0] = 0
        self.ref_dof_pos[:, 8] = sin_pos_r * scale_2             # right hip pitch
        self.ref_dof_pos[:, 9] = -sin_pos_r * scale_1            # right knee
        self.ref_dof_pos[torch.abs(sin_pos) < 0.1] = 0

    def get_observations(self):
        return self.obs_buf_all

    def get_privileged_observations(self):
        return self.privileged_obs_buf_all

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return

        self.dof_pos[envs_idx] = self.default_dof_pos
        self.dof_vel[envs_idx] = 0.0
        self.robot.set_dofs_position(
            position=self.dof_pos[envs_idx],
            dofs_idx_local=self.motor_dofs,
            zero_velocity=True,
            envs_idx=envs_idx,
        )

        self.base_pos[envs_idx] = self.base_init_pos
        self.base_quat[envs_idx] = self.base_init_quat.reshape(1, -1)
        self.robot.set_pos(self.base_pos[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.set_quat(self.base_quat[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.base_lin_vel[envs_idx] = 0
        self.base_ang_vel[envs_idx] = 0
        self.robot.zero_all_dofs_velocity(envs_idx)

        self.last_actions[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True
        # note: these clear the history of every environment, not only the reset ones
        self.last_dof_vel[:] = 0.0
        self.last_dofs_force[:] = 0.0
        self.last_base_lin_vel[:] = 0.0
        self.last_contacts[:] = False

        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / self.env_cfg["episode_length_s"]
            )
            self.episode_sums[key][envs_idx] = 0.0

        self._resample_commands(envs_idx)

    def reset(self):
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        return self.obs_buf_all, None
