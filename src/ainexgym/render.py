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

    def follow(self, offset=(0.75, -0.75, 0.32), height: float = 0.17, env: int = 0) -> np.ndarray:
        """A frame from ``offset`` (world axes) relative to robot ``env``, looking at its torso."""
        base = self.base_pos[env].cpu().numpy()
        target = np.array([base[0], base[1], height])
        return self.frame(target + np.asarray(offset, float), target)
