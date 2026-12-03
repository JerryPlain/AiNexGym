# Reward terms for humanoid walking, adapted to Genesis and the AiNex leg layout from Humanoid-Gym
# (https://github.com/roboterax/humanoid-gym), which carries the following notice:
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2024 Beijing RobotEra TECHNOLOGY CO.,LTD. All rights reserved.
"""Reward terms of :class:`ainexgym.env.AinexEnv`.

Each ``_reward_<name>`` returns one value per environment; the environment multiplies it by
``reward_scales[<name>]`` and sums the enabled terms. A term with scale 0 is computed but has no
effect. Leg-joint indices follow :data:`ainexgym.config.LEG_JOINTS` (0-5 left, 6-11 right; 2/8 hip
pitch, 3/9 knee).
"""
from __future__ import annotations

import torch

CONTACT_FORCE_N = 5.0          # a foot is in contact when its vertical contact force exceeds this


class RewardTerms:
    """Mixin holding the reward functions; reads the state buffers of the environment."""

    # ---- gait ------------------------------------------------------------------------------
    def _reward_joint_pos(self):
        """Hip-pitch and knee (v2: and ankle-pitch) angles close to the gait-phase reference."""
        joint_pos = self.dof_pos.clone()
        pos_target = self.ref_dof_pos.clone()
        diff = joint_pos - self.default_dof_pos - pos_target
        diff = diff[:, [2, 3, 4, 8, 9, 10] if self.design_v2 else [2, 3, 8, 9]]
        return torch.exp(-2 * torch.norm(diff, dim=1)) - 0.2 * torch.norm(diff, dim=1).clamp(0, 0.5)

    def _reward_feet_contact_number(self):
        """+1 per foot whose contact state matches the gait phase, -0.3 otherwise."""
        contact = self.links_net_force[:, self.feet_indices, 2] > CONTACT_FORCE_N
        reward = torch.where(contact == self.stance_mask, 1, -0.3)
        return torch.mean(reward, dim=1)

    def _reward_feet_air_time(self):
        """Air time (capped at 0.5 s) of a foot at touchdown: favours longer steps."""
        contact = self.links_net_force[:, self.feet_indices, 2] > CONTACT_FORCE_N
        self.contact_filt = torch.logical_or(torch.logical_or(contact, self.stance_mask), self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.0) * self.contact_filt
        cur_feet_contact_xy = self.links_pos[:, self.feet_indices, :2]
        self.feet_contact_xy_error = torch.norm(
            torch.norm((cur_feet_contact_xy - self.last_feet_contact_xy) * first_contact.unsqueeze(2), dim=2), dim=1)
        self.feet_contact_xy_error = torch.exp(-self.feet_contact_xy_error * 50)
        self.last_feet_contact_xy[self.contact_filt] = cur_feet_contact_xy[self.contact_filt]
        self.feet_air_time += self.dt
        air_time = torch.sum(self.feet_air_time.clamp(0, 0.5) * first_contact, dim=1)
        self.feet_air_time *= ~self.contact_filt
        return air_time

    def _reward_foot_slip(self):
        """Square root of the horizontal speed of feet in contact (used as a penalty)."""
        contact = self.links_net_force[:, self.feet_indices, 2] > CONTACT_FORCE_N
        foot_speed_norm = torch.norm(self.links_vel[:, self.feet_indices, :2], dim=2)
        rew = torch.sqrt(foot_speed_norm)
        rew *= contact
        return torch.sum(rew, dim=1)

    def _reward_feet_clearance(self):
        """Swing feet within 15 mm of the target clearance height."""
        contact = self.links_net_force[:, self.feet_indices, 2] > CONTACT_FORCE_N
        self.feet_height = self.links_pos[:, self.feet_indices, 2]
        rew_pos = torch.abs(self.feet_height - self.reward_cfg["feet_height_target"]) < 0.015
        rew_pos = torch.sum(rew_pos * (1 - self.stance_mask), dim=1)
        self.feet_height *= ~contact
        return rew_pos

    def _reward_feet_distance(self):
        """Keeps the distance between the feet inside ``[min_distance, max_distance]``."""
        foot_l = self.links_pos[:, self.feet_indices[0], :]
        foot_r = self.links_pos[:, self.feet_indices[1], :]
        foot_dist = torch.norm(foot_l - foot_r, dim=1)
        d_min = torch.clamp(foot_dist - self.reward_cfg["min_distance"], -0.5, 0.0)
        d_max = torch.clamp(foot_dist - self.reward_cfg["max_distance"], 0, 0.5)
        return (torch.exp(-torch.abs(d_min) * 100) + torch.exp(-torch.abs(d_max) * 100)) / 2

    def _reward_knee_distance(self):
        """Keeps the distance between the knees inside ``[min_distance, max_distance]``."""
        knee_l = self.links_pos[:, self.knee_indices[0], :]
        knee_r = self.links_pos[:, self.knee_indices[1], :]
        knee_dist = torch.norm(knee_l - knee_r, dim=1)
        d_min = torch.clamp(knee_dist - self.reward_cfg["min_distance"], -0.5, 0.0)
        d_max = torch.clamp(knee_dist - self.reward_cfg["max_distance"], 0, 0.5)
        return (torch.exp(-torch.abs(d_min) * 100) + torch.exp(-torch.abs(d_max) * 100)) / 2

    # ---- command tracking ------------------------------------------------------------------
    def _reward_tracking_lin_vel(self):
        """Planar velocity close to the command. v1: error relative to the command magnitude with a
        very sharp kernel; v2: Gaussian kernel ``exp(-|e|^2 / sigma^2)``."""
        if self.design_v2:
            err = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
            return torch.exp(-err / self.reward_cfg["sigma_lin_vel"] ** 2)
        vel_bias = torch.zeros_like(self.commands[:, :2])
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] + vel_bias - self.base_lin_vel[:, :2]), dim=1) \
            / (torch.norm(self.commands[:, :2], dim=1) + 0.05)
        return torch.exp(-lin_vel_error * self.reward_cfg["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        """Yaw rate close to the command. v1: ``exp(-1500 w^2)`` for a zero command (no learning
        signal beyond ~2 deg/s); v2: Gaussian kernel with ``sigma_ang_vel``."""
        if self.design_v2:
            err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
            return torch.exp(-err / self.reward_cfg["sigma_ang_vel"] ** 2)
        ang_bias = torch.zeros_like(self.commands[:, 2])
        ang_vel_error = torch.square(self.commands[:, 2] + ang_bias - self.base_ang_vel[:, 2]) \
            / (torch.abs(self.commands[:, 2]) + 0.02)
        return torch.exp(-ang_vel_error * 0.1 * self.reward_cfg["tracking_sigma"])

    def _reward_vel_mismatch_exp(self):
        """Small vertical velocity and small roll / pitch rates."""
        lin_mismatch = torch.exp(-torch.square(self.base_lin_vel[:, 2]) * 10)
        ang_mismatch = torch.exp(-torch.norm(self.base_ang_vel[:, :2], dim=1) * 5.0)
        return (lin_mismatch + ang_mismatch) / 2.0

    def _reward_low_speed(self):
        """+1.2 within [0.5, 1.2] x the commanded forward speed, -1 when slower, -2 when moving
        against the command; only for commands above 0.1 m/s."""
        absolute_speed = torch.abs(self.base_lin_vel[:, 0])
        absolute_command = torch.abs(self.commands[:, 0])
        speed_too_low = absolute_speed < 0.5 * absolute_command
        speed_too_high = absolute_speed > 1.2 * absolute_command
        speed_desired = ~(speed_too_low | speed_too_high)
        sign_mismatch = torch.sign(self.base_lin_vel[:, 0]) != torch.sign(self.commands[:, 0])
        reward = torch.zeros_like(self.base_lin_vel[:, 0])
        reward[speed_too_low] = -1.0
        reward[speed_too_high] = 0.0
        reward[speed_desired] = 1.2
        reward[sign_mismatch] = -2.0
        return reward * (self.commands[:, 0].abs() > 0.1)

    def _reward_track_vel_hard(self):
        """Sharp combined linear and yaw tracking with a linear error penalty."""
        lin_vel_error = torch.norm(self.commands[:, :2] - self.base_lin_vel[:, :2], dim=1) \
            / (torch.norm(self.commands[:, :2], dim=1) + 0.02)
        lin_vel_error_exp = torch.exp(-lin_vel_error * 5.0)
        ang_vel_error = torch.abs(self.commands[:, 2] - self.base_ang_vel[:, 2]) / (torch.abs(self.commands[:, 2]) + 0.02)
        ang_vel_error_exp = torch.exp(-ang_vel_error * 5.0)
        linear_error = 0.2 * (lin_vel_error + ang_vel_error)
        return (lin_vel_error_exp + ang_vel_error_exp) / 2.0 - linear_error

    # ---- posture ---------------------------------------------------------------------------
    def _reward_default_joint_pos(self):
        """Hip yaw and roll near their defaults, a weak pull of all joints towards default."""
        joint_diff = self.dof_pos - self.default_dof_pos
        left_yaw_roll = joint_diff[:, :2]
        right_yaw_roll = joint_diff[:, 6:8]
        yaw_roll = torch.norm(left_yaw_roll, dim=1) + torch.norm(right_yaw_roll, dim=1)
        yaw_roll = torch.clamp(yaw_roll - 0.1, 0, 50)
        return torch.exp(-yaw_roll * 100) - 0.01 * torch.norm(joint_diff, dim=1)

    def _reward_orientation(self):
        """A level torso: small roll / pitch and projected gravity along -z."""
        quat_mismatch = torch.exp(-torch.sum(torch.abs(self.base_euler[:, :2]), dim=1) * 30)
        orientation = torch.exp(-torch.norm(self.projected_gravity[:, :2], dim=1) * 20)
        return (quat_mismatch + orientation) / 2.0

    def _reward_base_height(self):
        """Torso height close to ``base_height_target``."""
        base_height = self.base_pos[:, 2]
        return torch.exp(-torch.abs(base_height - self.reward_cfg["base_height_target"]) * 100)

    # ---- regularisation --------------------------------------------------------------------
    def _reward_base_acc(self):
        """Small torso acceleration."""
        root_acc = self.last_base_lin_vel - self.base_lin_vel
        return torch.exp(-torch.norm(root_acc, dim=1) * 3)

    def _reward_feet_contact_forces(self):
        """Squared foot contact force above ``max_contact_force`` (capped at 200 N)."""
        return torch.sum((torch.norm(self.links_net_force[:, self.feet_indices, :], dim=-1)
                          - self.reward_cfg["max_contact_force"]).clip(0, 200).square(), dim=1)

    def _reward_action_smoothness(self):
        """First and second differences of the actions and their magnitude."""
        term_1 = torch.sum(torch.square(self.last_actions - self.actions), dim=1)
        term_2 = torch.sum(torch.square(self.actions + self.last_last_actions - 2 * self.last_actions), dim=1)
        term_3 = 0.05 * torch.sum(torch.abs(self.actions), dim=1)
        return term_1 + term_2 + term_3

    def _reward_torques(self):
        """Squared joint torques relative to their limits."""
        return torch.sum(torch.square(self.dofs_force / self.dofs_force_limits), dim=1)

    def _reward_dof_vel(self):
        """Squared joint velocities."""
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_dof_acc(self):
        """Squared joint accelerations."""
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

    def _reward_collision(self):
        """Number of penalised bodies (the torso) touching anything."""
        return torch.sum(1.0 * (torch.norm(self.links_net_force[:, self.penalize_contacts_indices, :], dim=-1) > 0.1),
                         dim=1)

    def _reward_torque_rate(self):
        """Squared rate of change of the joint torques relative to their limits."""
        return torch.sum(torch.square((self.last_dofs_force - self.dofs_force) / self.dofs_force_limits / self.dt), dim=1)

    def _reward_torque_limits(self):
        """Torque in excess of ``soft_torque_limit`` x the joint limit."""
        return torch.sum(((torch.abs(self.dofs_force) - self.dofs_force_limits * self.reward_cfg["soft_torque_limit"])
                          / self.dofs_force_limits).clip(min=0.0), dim=1)

    # ---- v2 ----------------------------------------------------------------------------------
    def _reward_dof_pos_limits(self):
        """Joint angles beyond 90 % of their range (soft limits)."""
        lo, hi = self.dof_soft_limits
        return torch.sum((lo - self.dof_pos).clip(min=0.0) + (self.dof_pos - hi).clip(min=0.0), dim=1)

    def _reward_action_limit(self):
        """Squared policy output beyond the action clip: outputs past the clip change nothing, so
        without this term they (and the exploration noise) drift away."""
        excess = (self.raw_actions.abs() - self.env_cfg["clip_actions"]).clip(min=0.0)
        return torch.sum(torch.square(excess), dim=1)
