"""Camera-only geometry. No task or renderer state crosses this boundary."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    xyz: np.ndarray
    depth: np.ndarray
    camera_origin: np.ndarray | None = None

    @classmethod
    def project(cls, camera):
        z, k = camera.depth_m, camera.intrinsics
        y, x = np.ogrid[: z.shape[0], : z.shape[1]]
        # Pixel centres in OpenGL are at half-integer coordinates.
        rays = np.stack(
            ((x + 0.5 - k[0, 2]) * z / k[0, 0], (y + 0.5 - k[1, 2]) * z / k[1, 1], z), axis=2
        )
        T = camera.camera_pose.as_matrix()
        xyz = rays @ T[:3, :3].T + T[:3, 3]
        return cls(camera.rgb, xyz, z, T[:3, 3].copy())
