"""Headless rendering: an :class:`~ainexgym.env.AinexEnv` with a camera.

Uses the Genesis rasteriser. Without a display set ``PYOPENGL_PLATFORM=egl`` (and, on machines
without a GPU, ``EGL_PLATFORM=surfaceless`` for Mesa's software EGL).
"""
from __future__ import annotations

import numpy as np

from .env import AinexEnv


class CameraEnv(AinexEnv):
    """The environment plus one camera; ``frame()`` renders the scene as RGB ``(H, W, 3)`` uint8."""

    show_world_frame = False

    def __init__(self, *args, resolution=(960, 540), fov=35.0, **kwargs):
        self.resolution, self.fov = tuple(resolution), float(fov)
        super().__init__(*args, **kwargs)

    def on_build(self) -> None:
        self.camera = self.scene.add_camera(res=self.resolution, pos=(1.0, -1.0, 0.5), lookat=(0.0, 0.0, 0.18),
                                            fov=self.fov, GUI=False)

    def frame(self, pos=None, lookat=None) -> np.ndarray:
        if pos is not None:
            self.camera.set_pose(pos=np.asarray(pos, float), lookat=np.asarray(lookat, float))
        return np.asarray(self.camera.render()[0])

    def drawn_offsets(self) -> np.ndarray:
        """Where each robot's environment is drawn, ``(num_envs, 2)`` world metres.

        Genesis lays the environments out on a grid, but whether the drawn grid is centred on the
        origin differs between backends, so the two layouts are tested: a camera looks straight down
        at the centre of each candidate, and the one whose robots are centred in the depth image wins.
        """
        off = np.asarray(self.scene.envs_offset, float)[:, :2]
        candidates = [off, off - off.min(axis=0)]
        if np.allclose(candidates[0], candidates[1]):
            return off
        pos0, look0 = self.camera.pos, self.camera.lookat
        errors = []
        for cand in candidates:
            c = cand.mean(axis=0) + self.base_pos.cpu().numpy()[:, :2].mean(axis=0)
            height = 3.0 * (np.ptp(cand, axis=0).max() + 1.0)
            self.camera.set_pose(pos=np.array([c[0], c[1], height]), lookat=np.array([c[0] + 1e-3, c[1], 0.0]))
            depth = np.asarray(self.camera.render(rgb=False, depth=True)[1], float)
            robots = depth < np.nanmax(depth) - 0.15                       # robots stand out of the floor
            if not robots.any():
                errors.append(np.inf)
                continue
            rows, cols = np.nonzero(robots)
            errors.append(np.hypot(rows.mean() / robots.shape[0] - 0.5, cols.mean() / robots.shape[1] - 0.5))
        self.camera.set_pose(pos=np.asarray(pos0), lookat=np.asarray(look0))
        return candidates[int(np.argmin(errors))]

    def follow(self, offset=(0.75, -0.75, 0.32), height: float = 0.17, env: int = 0) -> np.ndarray:
        """A frame from ``offset`` (world axes) relative to robot ``env``, looking at its torso."""
        base = self.base_pos[env].cpu().numpy()
        target = np.array([base[0], base[1], height])
        return self.frame(target + np.asarray(offset, float), target)
