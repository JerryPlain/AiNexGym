"""The same robot in a second physics engine: MuJoCo behind the calls of a Genesis scene.

:class:`~ainexgym.env.AinexEnv` only talks to its scene, its floor and its robot. :class:`MujocoScene`
answers the same calls, so the observations, the gait clock, the motor law, the resets and every test
stay the same code, and only the physics changes::

    AinexEnv.scene_class = MujocoScene

The robot is the one that Genesis builds. MuJoCo reads the same URDF, the environment sets the same gains
and torque limits, and :func:`load_robot` adds what Genesis gives every URDF robot. Two habits of Genesis
are kept because the policies were trained with them: joint angles, poses, body velocities and contact
forces are reported as they were when the last physics step started (joint velocities as they are at its
end), and the "force" of a joint is the sum of all forces on it, not only the motor's.

What differs is the engine: how it finds the contact points, how it solves for the forces, and double instead
of single precision. The law of a contact is the same, because Genesis follows MuJoCo's. This is for testing
only: the domain randomisation of training is not supported.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np
import torch


def load_robot(urdf: Path, dt: float, pos, quat, cone: str = "pyramidal", contact_time: float = 2.0) -> mujoco.MjModel:
    """The robot of a URDF, free to move above a floor, with the constants that Genesis adds to a URDF:
    armature 0.1 and no damping or friction in the joints (it does not read the URDF's), ground friction 1,
    and contacts and joint limits that yield with a time constant of ``contact_time`` = 2 physics steps."""
    compiler = f'<compiler meshdir="{urdf.resolve().parents[1] / "meshes"}" balanceinertia="false"/>'
    spec = mujoco.MjSpec.from_string(urdf.read_text().replace("</robot>", f"<mujoco>{compiler}</mujoco></robot>"))
    spec.option.timestep = dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST           # damping gains implicit, as in Genesis
    spec.option.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[cone]
    for joint in spec.joints:
        joint.armature, joint.damping, joint.frictionloss = 0.1, 0.0, 0.0
        joint.solref_limit = [contact_time * dt, 1.0]
        servo = spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        servo.set_to_position(kp=0.0, kv=0.0)                                  # the environment sets the gains
    torso = spec.body("base_link")
    torso.pos, torso.quat = pos, quat
    torso.add_freejoint()
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 1.0])
    for geom in spec.geoms:
        geom.solref = [contact_time * dt, 1.0]
    return spec.compile()


class MujocoScene:
    """``n_envs`` robots, each in a MuJoCo world of its own.

    The arguments after ``sim_options`` exist for the checks of ``scripts/compare_mujoco.py``: ``substeps``
    MuJoCo steps per physics step, the friction ``cone``, the ``contact_time`` of :func:`load_robot`, and
    ``fresh`` readings without the delay of one step. ``model`` replaces the robot of the URDF.
    """

    def __init__(self, sim_options, substeps: int = 1, cone: str = "pyramidal", contact_time: float = 2.0,
                 fresh: bool = False, model: mujoco.MjModel | None = None, **_):
        self.dt, self.substeps, self.fresh, self.model = sim_options.dt, substeps, fresh, model
        self.contact = {"cone": cone, "contact_time": contact_time}

    def add_entity(self, morph, **_):
        if not hasattr(morph, "file"):                                         # the plane is part of the robot's model
            return Floor(self)
        if self.model is None:
            self.model = load_robot(Path(morph.file), self.dt, morph.pos, morph.quat, **self.contact)
        self.model.opt.timestep = self.dt / self.substeps
        return Robot(self)

    def build(self, n_envs: int, **_) -> None:
        self.data = [mujoco.MjData(self.model) for _ in range(n_envs)]
        self.friction = np.ones((n_envs, self.model.ngeom))
        self.q = np.zeros((n_envs, self.model.nq))                             # the joint angles as reported
        for i, _ in self.worlds():
            self.read(i)

    def worlds(self, envs_idx=None):
        """The robots in turn. They share one model, so each brings its own friction."""
        for i in range(len(self.data)) if envs_idx is None else envs_idx.tolist():
            self.model.geom_friction[:, 0] = self.friction[i]
            yield i, self.data[i]

    def read(self, i: int) -> None:
        """Bring everything that robot ``i`` reports up to its present state."""
        self.q[i] = self.data[i].qpos
        mujoco.mj_forward(self.model, self.data[i])

    def step(self) -> None:
        for i, d in self.worlds():
            mujoco.mj_step(self.model, d, self.substeps - 1)
            self.q[i] = d.qpos
            mujoco.mj_step(self.model, d)                # poses, velocities and forces in d are those of its start
            if self.fresh:
                self.read(i)


class Link(NamedTuple):
    name: str
    idx_local: int
    mass: float

    def get_mass(self) -> float:
        return self.mass


class Joint(NamedTuple):
    name: str
    dofs_idx_local: list


def tensor(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


class Floor:
    links = (Link("floor", 0, 0.0),)

    def __init__(self, scene: MujocoScene):
        self.scene = scene

    def set_friction_ratio(self, ratio, links_idx_local) -> None:
        self.scene.friction[:, 0] = ratio[:, 0]


class Robot:
    """The robots' links, joints and motors. Joint axes (``dofs``) count as in Genesis: 0 to 5 move the torso."""

    def __init__(self, scene: MujocoScene):
        m = self.model = scene.model
        self.scene = scene
        names = ["base"] + [m.body(b).name for b in range(2, m.nbody)]         # Genesis' name for the torso
        self.links = [Link(name, i, float(m.body_mass[i + 1])) for i, name in enumerate(names)]
        self.joints = [Joint(m.joint(j).name, np.flatnonzero(m.dof_jntid == j).tolist()) for j in range(m.njnt)]
        self.joint_of = m.dof_jntid                                            # of each dof, as the two below
        self.angle_of = m.jnt_qposadr[m.dof_jntid]
        self.motor_of = {int(m.jnt_dofadr[j]): a for a, j in enumerate(m.actuator_trnid[:, 0])}

    def get_link(self, name: str) -> Link:
        return next(link for link in self.links if link.name == name)

    def get_joint(self, name: str) -> Joint:
        return next(joint for joint in self.joints if joint.name == name)

    # ---- motors ------------------------------------------------------------------------------
    def set_dofs_kp(self, kp, dofs_idx_local) -> None:
        a = [self.motor_of[v] for v in dofs_idx_local]
        self.model.actuator_gainprm[a, 0], self.model.actuator_biasprm[a, 1] = kp, -kp

    def set_dofs_kv(self, kv, dofs_idx_local) -> None:
        self.model.actuator_biasprm[[self.motor_of[v] for v in dofs_idx_local], 2] = -kv

    def set_dofs_force_range(self, lower, upper, dofs_idx_local) -> None:
        self.model.jnt_actfrcrange[self.joint_of[dofs_idx_local]] = np.stack([lower, upper], 1)

    def control_dofs_position(self, position, dofs_idx_local) -> None:
        a = [self.motor_of[v] for v in dofs_idx_local]
        for d, target in zip(self.scene.data, np.asarray(position)):
            d.ctrl[a] = target

    def control_dofs_force(self, force, dofs_idx_local) -> None:
        for d, tau in zip(self.scene.data, np.asarray(force)):
            d.qfrc_applied[dofs_idx_local] = tau

    # ---- readings ----------------------------------------------------------------------------
    def _stack(self, name: str) -> np.ndarray:
        return np.stack([getattr(d, name) for d in self.scene.data])

    def get_dofs_position(self, dofs_idx_local):
        return tensor(self.scene.q[:, self.angle_of[dofs_idx_local]])

    def get_dofs_velocity(self, dofs_idx_local):
        return tensor(self._stack("qvel")[:, dofs_idx_local])

    def get_dofs_force(self, dofs_idx_local):
        return tensor((self._stack("qfrc_smooth") + self._stack("qfrc_constraint"))[:, dofs_idx_local])

    def get_dofs_control_force(self, dofs_idx_local):
        """The motors' part of the force, in the last step."""
        return tensor((self._stack("qfrc_applied") + self._stack("qfrc_actuator"))[:, dofs_idx_local])

    def get_dofs_limit(self, dofs_idx_local):
        return tensor(self.model.jnt_range[self.joint_of[dofs_idx_local]].T)

    def get_dofs_force_range(self):
        return tensor(self.model.jnt_actfrcrange[self.joint_of].T)

    def get_pos(self):
        return self.get_links_pos()[:, 0]

    def get_quat(self):
        return tensor(self._stack("xquat")[:, 1])

    def get_vel(self):
        return self.get_links_vel()[:, 0]

    def get_ang(self):
        return tensor(self._stack("cvel")[:, 1, :3])

    def get_links_pos(self):
        return tensor(self._stack("xpos")[:, 1:])

    def get_links_vel(self):
        """At each link's own origin; MuJoCo gives the velocities at the robot's centre of mass."""
        turn, move = np.split(self._stack("cvel")[:, 1:], 2, axis=2)
        return tensor(move + np.cross(turn, self._stack("xpos")[:, 1:] - self._stack("subtree_com")[:, 1:2]))

    def get_links_net_contact_force(self):
        for d in self.scene.data:
            mujoco.mj_rnePostConstraint(self.model, d)                         # sums the contacts of each body
        return tensor(self._stack("cfrc_ext")[:, 1:, 3:])

    # ---- changes from outside; the readings follow at once, as in Genesis ---------------------
    def _write(self, envs_idx, name: str, index, value, zero_velocity: bool = False) -> None:
        for (i, d), x in zip(self.scene.worlds(envs_idx), np.asarray(value)):
            getattr(d, name)[index] = x
            if zero_velocity:
                d.qvel[:] = 0.0
            self.scene.read(i)

    def set_pos(self, pos, zero_velocity, envs_idx) -> None:
        self._write(envs_idx, "qpos", slice(0, 3), pos, zero_velocity)

    def set_quat(self, quat, zero_velocity, envs_idx) -> None:
        self._write(envs_idx, "qpos", slice(3, 7), quat, zero_velocity)

    def set_dofs_position(self, position, dofs_idx_local, zero_velocity, envs_idx) -> None:
        self._write(envs_idx, "qpos", self.angle_of[dofs_idx_local], position, zero_velocity)

    def set_dofs_velocity(self, velocity, dofs_idx_local, envs_idx=None) -> None:
        self._write(envs_idx, "qvel", dofs_idx_local, velocity)

    def zero_all_dofs_velocity(self, envs_idx) -> None:
        self._write(envs_idx, "qvel", slice(None), np.zeros((len(envs_idx), self.model.nv)))

    def set_friction_ratio(self, ratio, links_idx_local) -> None:
        for link, values in zip(links_idx_local, np.asarray(ratio).T):
            self.scene.friction[:, self.model.geom_bodyid == link + 1] = values[:, None]
