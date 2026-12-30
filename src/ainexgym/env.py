"""The AiNex walking environment: thousands of AiNex humanoids in one Genesis scene.

The policy commands the 12 leg joints of every robot at 100 Hz; arms and head hold a fixed pose.
A 1 s gait clock drives the observations and the reference leg swing of the reward. The interface
is the one ``rsl_rl`` 1.0.2's ``OnPolicyRunner`` expects::

    obs, privileged_obs, rewards, dones, extras = env.step(actions)

Observation (61 values per frame, 5 stacked frames = 305): gait clock ``sin`` / ``cos`` (2),
scaled velocity command (3), torso angular velocity (3), projected gravity (3), joint positions
(12) and velocities (12), joint positions relative to the gait reference (12), stance mask (2),
last action (12). The critic additionally sees the torso linear velocity (v1: 64 per frame) and,
in v2, the randomised physics and contact state (76 per frame).

Two versions share this class, selected by the configuration (:func:`ainexgym.config.task_configs`):

* **v1** (``physics="v1"``, ``design="v1"``, ``legacy_reset``): the original release, kept
  bit-for-bit (Genesis position control at 100 Hz, the upstream URDF, the v1 rewards).
* **v2**: the clean robot model with explicit torque-mode PD at 200 Hz (``physics="v2"``), the v2
  rewards and commands with heading control (``design="v2"``), domain randomisation (``robust``)
  and per-robot resets.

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

URDF_DIR = Path(__file__).resolve().parent / "assets" / "ainex_description" / "urdf"
URDF = URDF_DIR / "ainex.urdf"

#: Arms out to the side, everything else straight: the v1 pose of all 24 joints at reset.
HOME_POSE = [
    0.0, 0.0,                         # head pan, tilt
    0.0, -1.4, 0.0, 0.0, 0.0,         # left shoulder pitch, roll, elbow pitch, yaw, gripper
    0.0, 1.4, 0.0, 0.0, 0.0,          # right shoulder pitch, roll, elbow pitch, yaw, gripper
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,     # left hip yaw, roll, pitch, knee, ankle pitch, roll
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,     # right hip yaw, roll, pitch, knee, ankle pitch, roll
]
ARM_KP, ARM_KD = 300.0, 20.0          # arms and head: stiff position hold (v1 gains)


def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


def wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    return (x + math.pi) % (2 * math.pi) - math.pi


class AinexEnv(RewardTerms):
    """``num_envs`` robots; ``render_envs`` and ``env_spacing`` only change what is drawn (the first
    robot, all robots on one spot by default), never the simulation."""

    scene_class = gs.Scene                     # the physics engine (the other one: mujoco_robot.MujocoScene)
    show_world_frame = True                    # draw the world axes (viewer / cameras)
    vis_style: dict = {}                       # extra gs.options.VisOptions fields (rendering only)
    floor_style: dict = {}                     # extra arguments of the ground plane entity (e.g. surface)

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
        self.dt = env_cfg["dt"]                                    # control period
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = dict(reward_cfg["reward_scales"])
        self.cycle_time = reward_cfg["cycle_time"]

        # version switches (defaults reproduce v1)
        self.physics_v2 = env_cfg.get("physics", "v1") == "v2"
        self.design_v2 = reward_cfg.get("design", "v1") == "v2"
        self.legacy_reset = env_cfg.get("legacy_reset", True)
        self.robust = env_cfg.get("robust")
        self.decimation = int(env_cfg.get("decimation", 1))
        sim_dt = env_cfg.get("sim_dt", self.dt)

        # ---- scene ---------------------------------------------------------------------------
        self.scene = self.scene_class(
            sim_options=gs.options.SimOptions(dt=sim_dt),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=int(0.5 / self.dt),
                camera_pos=(2.0, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(render_envs),
                                              show_world_frame=self.show_world_frame, **self.vis_style),
            rigid_options=gs.options.RigidOptions(
                dt=sim_dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
            ),
            show_viewer=show_viewer,
        )
        self.plane = self.scene.add_entity(gs.morphs.Plane(), **self.floor_style)
        self.base_init_pos = torch.tensor(self.env_cfg["base_init_pos"], device=self.device)
        self.base_init_quat = torch.tensor(self.env_cfg["base_init_quat"], device=self.device)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file=str(URDF_DIR / env_cfg.get("urdf", "ainex.urdf")),
                pos=self.base_init_pos.cpu().numpy(),
                quat=self.base_init_quat.cpu().numpy(),
                fixed=False,
            ),
        )
        self.on_build()
        self.scene.build(n_envs=num_envs, env_spacing=tuple(env_spacing))

        # ---- joints: hold the home pose, then hand the legs to the policy ------------------------
        self.num_actuated_joints = len(self.robot.joints) - 1                 # all but the free base joint
        home = list(HOME_POSE)
        home[-12:] = [self.env_cfg["default_joint_angles"][name] for name in self.env_cfg["dof_names"]]
        self.q_home = torch.tensor([home], device=self.device, dtype=gs.tc_float).repeat(self.num_envs, 1)
        self.ref_dof_pos = self.q_home[:, -12:]
        self.all_motor_dofs = [self.robot.get_joint(name).dofs_idx_local[0] for name in self.env_cfg["all_dof_names"]]
        arm_kp, arm_kd = (ARM_KP, ARM_KD) if self.physics_v2 else (self.env_cfg["kp"], self.env_cfg["kd"])
        self.robot.set_dofs_kp(kp=np.ones(self.num_actuated_joints) * arm_kp, dofs_idx_local=self.all_motor_dofs)
        self.robot.set_dofs_kv(kv=np.ones(self.num_actuated_joints) * arm_kd, dofs_idx_local=self.all_motor_dofs)
        self.robot.control_dofs_position(self.q_home, self.all_motor_dofs)

        self.motor_dofs = [self.robot.get_joint(name).dofs_idx_local[0] for name in self.env_cfg["dof_names"]]
        if self.physics_v2:                    # legs: explicit PD in torque mode (see _apply_pd)
            self.robot.set_dofs_kp(np.zeros(self.num_actions), self.motor_dofs)
            self.robot.set_dofs_kv(np.zeros(self.num_actions), self.motor_dofs)
            lim = self.env_cfg["torque_limit"]
            self.robot.set_dofs_force_range(-lim * np.ones(self.num_actions), lim * np.ones(self.num_actions),
                                            self.motor_dofs)
        else:
            self.robot.set_dofs_kp(np.ones(self.num_actions) * self.env_cfg["kp"], self.motor_dofs)
            self.robot.set_dofs_kv(np.ones(self.num_actions) * self.env_cfg["kd"], self.motor_dofs)

        # ---- rewards -------------------------------------------------------------------------
        if self.reward_cfg.get("scale_by_dt", False):
            self.reward_scales = {k: v * self.dt for k, v in self.reward_scales.items()}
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
        self.raw_actions = torch.zeros_like(self.actions)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.dofs_force = torch.zeros_like(self.actions)
        self.last_dofs_force = torch.zeros_like(self.actions)
        self.dofs_force_limits = self.robot.get_dofs_force_range()[1][self.motor_dofs]
        lower, upper = self.robot.get_dofs_limit(self.motor_dofs)
        mid, half = (lower + upper) / 2, (upper - lower) / 2
        self.dof_soft_limits = (mid - 0.9 * half, mid + 0.9 * half)          # 90 % of the range
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros((n, 3), device=self.device, dtype=f)
        self.base_quat = torch.zeros((n, 4), device=self.device, dtype=f)
        self.base_euler = torch.zeros((n, 3), device=self.device, dtype=f)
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

        # ---- v2: commands with heading, randomised physics ------------------------------------
        self.heading_mode = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.heading_target = torch.zeros(n, device=self.device, dtype=f)
        self.standing = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.friction = torch.ones(n, 1, device=self.device, dtype=f)
        self.mass_shift = torch.zeros(n, 1, device=self.device, dtype=f)
        self.kp_scale = torch.ones(n, 1, device=self.device, dtype=f)
        self.kd_scale = torch.ones(n, 1, device=self.device, dtype=f)
        self.strength = torch.ones(n, 1, device=self.device, dtype=f)
        self.latency = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.push_vel = torch.zeros(n, 2, device=self.device, dtype=f)
        self.push_offset = (torch.randint(0, 10_000, (n,), device=self.device) if self.robust
                            else torch.zeros(n, dtype=torch.long, device=self.device))   # keep v1's RNG stream
        self._fresh = torch.zeros(n, dtype=torch.bool, device=self.device)

    def on_build(self) -> None:
        """Hook to add entities (e.g. a recording camera) before the scene is built."""

    def _stack_history(self) -> None:
        self.obs_buf_all = torch.stack(list(self.obs_history), dim=1).reshape(self.num_envs, -1)
        self.privileged_obs_buf_all = torch.stack(list(self.privileged_obs_history), dim=1).reshape(self.num_envs, -1)

    # ---- commands ----------------------------------------------------------------------------
    def _resample_commands(self, envs_idx):
        self.commands[envs_idx, 0] = gs_rand_float(*self.command_cfg["lin_vel_x_range"], (len(envs_idx),), self.device)
        self.commands[envs_idx, 1] = gs_rand_float(*self.command_cfg["lin_vel_y_range"], (len(envs_idx),), self.device)
        self.commands[envs_idx, 2] = gs_rand_float(*self.command_cfg["ang_vel_range"], (len(envs_idx),), self.device)
        if not self.design_v2 or len(envs_idx) == 0:
            return
        k = len(envs_idx)
        self.heading_mode[envs_idx] = torch.rand(k, device=self.device) < self.command_cfg.get("heading_prob", 0.0)
        self.heading_target[envs_idx] = gs_rand_float(-math.pi, math.pi, (k,), self.device)
        self.standing[envs_idx] = torch.rand(k, device=self.device) < self.command_cfg.get("stand_prob", 0.0)
        small = self.command_cfg.get("zero_below", 0.0)
        self.commands[envs_idx, :2] *= (self.commands[envs_idx, :2].abs() >= small)
        self.commands[envs_idx] *= (~self.standing[envs_idx]).unsqueeze(1)

    def _update_heading(self):
        """Heading mode: a P-controller turns the heading error into the yaw-rate command."""
        h = self.heading_mode & ~self.standing
        if h.any():
            err = wrap_to_pi(self.heading_target - self.base_euler[:, 2])
            lo, hi = self.command_cfg["ang_vel_range"]
            self.commands[h, 2] = torch.clip(self.command_cfg["heading_kp"] * err[h], lo, hi)

    # ---- step --------------------------------------------------------------------------------
    def _apply_pd(self, target):
        """v2 actuation: PD on the leg joints computed here, applied as torque, ``decimation``
        physics steps per control step."""
        kp = self.env_cfg["kp"] * self.kp_scale
        kd = self.env_cfg["kd"] * self.kd_scale
        lim = self.env_cfg["torque_limit"] * self.strength
        for _ in range(self.decimation):
            q = self.robot.get_dofs_position(self.motor_dofs)
            qd = self.robot.get_dofs_velocity(self.motor_dofs)
            tau = torch.maximum(torch.minimum(kp * (target - q) - kd * qd, lim), -lim)
            self.robot.control_dofs_force(tau, self.motor_dofs)
            self.scene.step()

    def step(self, actions):
        self.raw_actions = actions
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        if self.robust:
            exec_actions = torch.where(self.latency.unsqueeze(1), self.last_actions, self.actions)
        else:
            exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        if self.physics_v2:
            self._apply_pd(target_dof_pos)
        else:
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

        if self.robust:
            self._push()

        # commands
        envs_idx = (
            (self.episode_length_buf % int(self.env_cfg["resampling_time_s"] / self.dt) == 0)
            .nonzero(as_tuple=False)
            .flatten()
        )
        self._resample_commands(envs_idx)
        if self.design_v2:
            self._update_heading()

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
        if self.design_v2 or self.physics_v2 or self.robust is not None:
            self.privileged_obs_buf = torch.cat([self.obs_buf, self.base_lin_vel * self.obs_scales["lin_vel"],
                                                 self._privileged_extras()], axis=-1)       # 61 + 3 + 12
            if self.robust:
                self.obs_buf = self.obs_buf + self._obs_noise()                           # the actor's view is noisy
        else:
            self.privileged_obs_buf = torch.cat(
                [self.obs_buf, self.base_lin_vel * self.obs_scales["lin_vel"]],           # 61 + 3
                axis=-1,
            )
        self.obs_history.append(self.obs_buf)
        self.privileged_obs_history.append(self.privileged_obs_buf)
        if not self.legacy_reset and self._fresh.any():                     # a new episode starts with a clean history
            for frame in self.obs_history:
                frame[self._fresh] = self.obs_buf[self._fresh]
            for frame in self.privileged_obs_history:
                frame[self._fresh] = self.privileged_obs_buf[self._fresh]
            self._fresh[:] = False
        self._stack_history()

        self.last_last_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_dofs_force[:] = self.dofs_force[:]
        self.last_base_lin_vel[:] = self.base_lin_vel[:]

        return self.obs_buf_all, self.privileged_obs_buf_all, self.rew_buf, self.reset_buf, self.extras

    def _get_phase(self):
        """Gait clock, stance mask and the reference leg swing.

        The left leg swings while ``sin(2 pi t / T) < 0``, the right leg while it is positive;
        both feet are on the ground near the zero crossings (double support). In v2 the ankle
        follows hip + knee so that the swing foot stays level, and a standing robot gets no swing.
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
        if self.design_v2:
            self.ref_dof_pos[:, 4] = self.ref_dof_pos[:, 2] + self.ref_dof_pos[:, 3]     # left ankle: level foot
            self.ref_dof_pos[:, 10] = self.ref_dof_pos[:, 8] + self.ref_dof_pos[:, 9]    # right ankle
        self.ref_dof_pos[torch.abs(sin_pos) < 0.1] = 0
        if self.design_v2:
            still = self.standing | (self.commands.norm(dim=1) < 1e-6)
            self.ref_dof_pos[still] = 0
            self.stance_mask[still] = 1

    # ---- v2: robustness ----------------------------------------------------------------------
    def _push(self):
        """Every ``push_interval_s`` (staggered per robot), add a random horizontal velocity."""
        every = int(self.robust["push_interval_s"] / self.dt)
        due = ((self.episode_length_buf + self.push_offset) % every == 0) & (self.episode_length_buf > 0)
        idx = due.nonzero(as_tuple=False).flatten()
        if len(idx) == 0:
            return
        kick = gs_rand_float(-self.robust["push_vel"], self.robust["push_vel"], (len(idx), 2), self.device)
        vel = self.robot.get_dofs_velocity(dofs_idx_local=[0, 1], envs_idx=idx)
        self.robot.set_dofs_velocity(vel + kick, dofs_idx_local=[0, 1], envs_idx=idx)
        self.push_vel[idx] = kick

    def _obs_noise(self) -> torch.Tensor:
        s, sc = self.robust["obs_noise"], self.obs_scales
        scale = torch.zeros(self.num_single_obs, device=self.device)
        scale[5:8] = s["ang_vel"] * sc["ang_vel"]
        scale[8:11] = s["gravity"]
        scale[11:23] = s["dof_pos"] * sc["dof_pos"]
        scale[23:35] = s["dof_vel"] * sc["dof_vel"]
        scale[35:47] = s["dof_pos"] * sc["dof_pos"]
        return (2 * torch.rand_like(self.obs_buf) - 1) * scale

    def _privileged_extras(self) -> torch.Tensor:
        contact = (self.links_net_force[:, self.feet_indices, 2] > 5.0).float()
        feet_z = self.links_pos[:, self.feet_indices, 2]
        return torch.cat([self.friction, self.mass_shift, self.kp_scale, self.kd_scale, self.strength,
                          self.latency.float().unsqueeze(1), contact, feet_z, self.push_vel], dim=1)   # 12

    def _randomise(self, envs_idx):
        r, k = self.robust, len(envs_idx)
        self.friction[envs_idx] = gs_rand_float(*r["friction"], (k, 1), self.device)
        for entity in (self.plane, self.robot):
            ratio = self.friction[envs_idx].repeat(1, len(entity.links))
            entity.set_friction_ratio(ratio, list(range(len(entity.links))), envs_idx)
        self.mass_shift[envs_idx] = gs_rand_float(*r["torso_mass"], (k, 1), self.device)
        self.robot.set_mass_shift(self.mass_shift[envs_idx], [0], envs_idx)
        self.kp_scale[envs_idx] = gs_rand_float(*r["kp_scale"], (k, 1), self.device)
        self.kd_scale[envs_idx] = gs_rand_float(*r["kd_scale"], (k, 1), self.device)
        self.strength[envs_idx] = gs_rand_float(*r["strength"], (k, 1), self.device)
        self.latency[envs_idx] = torch.rand(k, device=self.device) < r["latency_prob"]
        self.push_vel[envs_idx] = 0.0

    def get_observations(self):
        return self.obs_buf_all

    def get_privileged_observations(self):
        return self.privileged_obs_buf_all

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return

        self.dof_pos[envs_idx] = self.default_dof_pos
        if self.robust:
            self.dof_pos[envs_idx] += gs_rand_float(-self.robust["init_joint_noise"], self.robust["init_joint_noise"],
                                                    (len(envs_idx), self.num_actions), self.device)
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
        if self.legacy_reset:
            # v1 behaviour, kept for reproducibility: clears these buffers for EVERY robot
            self.last_dof_vel[:] = 0.0
            self.last_dofs_force[:] = 0.0
            self.last_base_lin_vel[:] = 0.0
            self.last_contacts[:] = False
        else:
            self.last_last_actions[envs_idx] = 0.0
            self.last_dofs_force[envs_idx] = 0.0
            self.last_base_lin_vel[envs_idx] = 0.0
            self.last_contacts[envs_idx] = False
            self.feet_air_time[envs_idx] = 0.0
            self.last_feet_contact_xy[envs_idx] = self.links_pos[envs_idx][:, self.feet_indices, :2]
            self._fresh[envs_idx] = True
            if self.robust:
                self._randomise(envs_idx)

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
