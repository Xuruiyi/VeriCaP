"""Offline plate diagnostic only. The all-flat gate failed historical retention."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import label


@dataclass(frozen=True)
class PlateSupport:
    """Observed central bearing surface. Coordinates and cell sizes are in metres."""

    center: np.ndarray
    radius: float
    cell: float
    xy: np.ndarray
    samples: np.ndarray
    flat: np.ndarray
    slope: np.ndarray
    known: np.ndarray
    plane: np.ndarray

    @classmethod
    def bind(cls, frame, center, radius):
        """Separate a continuous central plane from sloped or unobserved cells."""
        if (getattr(frame, "depth", None) is None or frame.depth.shape != frame.xyz.shape[:2]
                or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0):
            return None
        cell = .004
        local = frame.xyz.reshape(-1, 3) - center
        depth = frame.depth.ravel()
        valid = np.isfinite(local).all(axis=1) & np.isfinite(depth) & (depth > 0)
        distance = np.linalg.norm(local[:, :2], axis=1)
        core = local[valid & (distance <= radius / 3)]
        if len(core) < 40 or np.any(np.ptp(core[:, :2], axis=0) < radius / 2):
            return None
        design = np.c_[core[:, :2], np.ones(len(core))]
        plane, _, rank, _ = np.linalg.lstsq(design, core[:, 2], rcond=None)
        if (rank < 3 or abs(plane[2]) > .002 or np.linalg.norm(plane[:2]) > .08
                or np.max(abs(core[:, 2] - design @ plane)) > .002):
            return None
        # No filling of depth holes or interpolation between disconnected patches.
        n = int(np.ceil(radius / cell)) + 1
        x, y = np.mgrid[-n:n+1, -n:n+1] * cell
        pts = local[valid & (distance <= radius)]
        ix = tuple((np.rint(pts[:, :2] / cell).astype(int) + n).T)
        count = np.zeros_like(x)
        height = np.zeros_like(x)
        residual = np.zeros_like(x)
        np.add.at(count, ix, 1)
        np.add.at(height, ix, pts[:, 2])
        np.maximum.at(residual, ix, abs(pts[:, 2] - pts[:, :2] @ plane[:2] - plane[2]))
        height /= np.maximum(count, 1)
        known = (count >= 2) & (np.hypot(x, y) <= radius)
        observed = known.copy()
        for axis in (0, 1):
            observed &= np.roll(known, 1, axis) & np.roll(known, -1, axis)
        slope = np.hypot(*np.gradient(height, cell))
        # About 1 mm of rise over 12 mm means the patch has left the flat seat.
        components, _ = label(observed & (residual <= .001) & (slope <= .08))
        if components[n, n] == 0:
            return None
        flat = components == components[n, n]
        return cls(center, float(radius), cell, np.stack([x, y], axis=2), pts[flat[ix], :2],
                   flat, slope, observed, plane)

    def assess(self, destination, span, yaw, *, position_error, yaw_error):
        """Require the whole uncertain footprint on measured flat support."""
        half = np.asarray(span, float) / 2
        offset = np.asarray(destination[:2]) - self.center[:2]
        if (half.shape != (2,) or np.any(half <= 0) or min(position_error, yaw_error) < 0
                or not np.isfinite(np.r_[half, offset, yaw, position_error, yaw_error]).all()):
            return {"feasible": False, "reason": "invalid_pose"}
        c, s = np.cos(yaw), np.sin(yaw)
        axes = np.array([[c, -s], [s, c]])
        radius = np.linalg.norm(half)
        # Farthest corner travel under a yaw error is the chord, not the arc.
        reserve = position_error + 2 * radius * np.sin(min(np.pi, yaw_error) / 2)
        diagonal = self.cell / np.sqrt(2.)
        local = (self.xy - offset) @ axes
        distances = np.linalg.norm(np.maximum(abs(local) - half, 0.), axis=2)
        area = distances <= reserve + diagonal
        known = self.known & area
        support = (self.samples - offset) @ axes
        footprint = np.all(abs(support) <= half, axis=1)
        margin = None
        if footprint.sum() >= 3:
            hull = cv2.convexHull(np.float32(support[footprint] * 1000))
            if cv2.contourArea(hull) > 0:
                margin = cv2.pointPolygonTest(hull, (0., 0.), True) / 1000 - position_error
        corners = np.array([[i, j] for i in (-1., 1.) for j in (-1., 1.)]) * half @ axes.T + offset
        if np.max(np.linalg.norm(corners, axis=1)) + reserve > self.radius:
            reason = "outside_rim"
        elif np.any(area & ~self.known):
            reason = "unobserved_footprint"
        elif np.any(known & ~self.flat):
            reason = "nonplanar_footprint"
        elif margin is None or margin <= 0:
            reason = "center_not_supported"
        else:
            reason = "supported"
        return dict(feasible=reason == "supported", reason=reason, reserve_m=float(reserve),
                    center_margin_m=margin, required_cells=int(area.sum()),
                    unknown_cells=int((area & ~self.known).sum()),
                    nonplanar_cells=int((known & ~self.flat).sum()),
                    max_slope=float(self.slope[known].max()) if known.any() else None)
