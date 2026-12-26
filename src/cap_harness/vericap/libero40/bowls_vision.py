"""Role binding from visible contours and their calibrated RGB-D geometry."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Rim:
    center: np.ndarray
    normal: np.ndarray
    radius: float

    def height_at(self, xy):
        """A bowl perched on another vessel can have a substantially tilted rim."""
        return self.center[2] - (xy - self.center[:2]) @ self.normal[:2] / self.normal[2]


def _groups(frame, mask, width, count):
    thick = cv2.dilate(mask.astype(np.uint8), np.ones((width, width), np.uint8))
    _, labels = cv2.connectedComponents(thick)
    ids = labels[mask]
    points = frame.xyz[mask]
    for i in np.flatnonzero(np.bincount(ids) >= count):
        yield points[ids == i]


def _circle(xy):
    a = np.column_stack((2 * xy, np.ones(len(xy))))
    center = np.linalg.lstsq(a, (xy * xy).sum(axis=1), rcond=None)[0][:2]
    return center, np.linalg.norm(xy - center, axis=1)


def fit_rim(points):
    """Fit the lip in its own plane, rejecting boundary pixels on the table."""
    if len(points) < 26:
        return None
    points = points[abs(points[:, 2] - np.median(points[:, 2])) < 0.035]
    for tolerance in (0.004, 0.0025):
        if len(points) < 26:
            return None
        origin = points.mean(axis=0)
        axes = np.linalg.eigh(np.cov(points.T))[1]
        normal = axes[:, 0] * np.sign(axes[2, 0])
        if normal[2] < 0.75:
            return None
        local = (points - origin) @ axes
        mask = abs(local[:, 0]) < tolerance
        if mask.sum() < 26:
            return None
        points = points[mask]
        c, r = _circle(local[mask, 1:])
        points = points[abs(r - np.median(r)) < tolerance]
    if len(points) < 26 or not 0.051 < np.median(r) < 0.0585:
        return None
    center = origin + axes[:, 1:] @ c
    # Reject a fit to a tiny piece of trim or a line.
    if np.max(np.ptp(points, axis=0)) < 0.064 or np.std(r) > 0.0025:
        return None
    return Rim(center, normal, float(np.median(r)))


def _hsv(frame):
    return cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)


def _workspace(frame):
    x, y, z = frame.xyz.transpose(2, 0, 1)
    return (x > 0.16) & (x < 0.99) & (abs(y) < 0.49) & (z > -0.028) & (z < 0.45)


def rims(frame):
    h, s, v = _hsv(frame)
    gold = (h >= 23) & (h <= 40) & (s > 26) & (v > 90)
    gold &= _workspace(frame) & (frame.xyz[:, :, 2] > 0.020)
    result = []
    for points in _groups(frame, gold, 5, 26):
        rim = fit_rim(points)
        if rim is not None and all(np.linalg.norm(rim.center - b.center) > 0.04 for b in result):
            result.append(rim)
    return result


def find_bowls(frame):
    """Return measured black-bowl centres at lip height."""
    return [rim.center for rim in rims(frame)]


def _red(frame):
    h, s, v = _hsv(frame)
    return ((h < 9) | (h > 175)) & (s > 30) & (v > 80) & _workspace(frame)


def find_plate(frame):
    """Fit the red bands of the plate, discarding compact red packaging."""
    mask = _red(frame) & (frame.xyz[:, :, 2] < 0.022)
    circles = []
    for p in _groups(frame, mask, 5, 150):
        center, r = _circle(p[:, :2])
        if 0.051 <= np.median(r) <= 0.065 and (abs(r - 0.058) < 0.011).mean() > 0.88:
            circles.append((len(r), np.r_[center, np.median(p[:, 2])]))
    return max(circles, key=lambda c: c[0])[1] if circles else None


def _cookies(frame, plate):
    xyz = frame.xyz
    mask = _red(frame) & (xyz[:, :, 2] < 0.018)
    mask &= (xyz[:, :, 0] - plate[0]) ** 2 + (xyz[:, :, 1] - plate[1]) ** 2 > 0.078**2
    p = xyz[mask]
    return np.median(p[:, :2], axis=0) if len(p) >= 50 else None


def _ramekin(frame):
    """The unpainted porcelain rim is smaller and lower than the black bowl."""
    _, s, v = _hsv(frame)
    mask = (s < 28) & (v > 100) & (abs(frame.xyz[:, :, 2] - 0.0305) < 0.0035) & _workspace(frame)
    circles = []
    for p in _groups(frame, mask, 3, 60):
        center, r = _circle(p[:, :2])
        if 0.041 < np.median(r) < 0.0445 and np.std(r) < 0.002:
            circles.append((len(r), center))
    return max(circles, key=lambda c: c[0])[1] if circles else None


def _table_center(frame):
    surface = frame.xyz[abs(frame.xyz[:, :, 2] + 0.012) < 0.003]
    if len(surface) < 1000:
        return None
    return np.mean(np.quantile(surface[:, :2], [0.015, 0.985], axis=0), axis=0)


def choose_bowl(frame, candidates, relation, plate):
    """Rank visible bowls by a named relation to an observed landmark."""
    if not candidates:
        return None
    if relation == "only":
        return candidates[0] if len(candidates) == 1 else None
    if relation in {"drawer", "cabinet", "stove"}:
        # Match support class, not the index of a detection. Nominal lip height
        # is measured from public frames on each kind of support.
        low, high = {"drawer": (0.155, 0.236), "cabinet": (0.235, 0.3), "stove": (0.055, 0.09)}[
            relation
        ]
        matches = [b for b in candidates if low < b.center[2] < high]
        return matches[0] if len(matches) == 1 else None
    if relation == "plate":
        landmark = plate[:2]
    elif relation == "center":
        landmark = _table_center(frame)
    elif relation == "cookies":
        landmark = _cookies(frame, plate)
    else:
        landmark = _ramekin(frame)
        if relation == "between" and landmark is not None:
            landmark = (landmark + plate[:2]) / 2
    if landmark is None:
        return None
    distance = np.array([np.linalg.norm(b.center[:2] - landmark) for b in candidates])
    if len(distance) > 1 and np.diff(np.sort(distance)[:2])[0] < 0.035:
        return None
    return candidates[int(distance.argmin())] if distance.min() < 0.21 else None


def level_support(points):
    """Isolate a level bearing surface when its mask also includes a wider base."""
    z = np.quantile(points[:, 2], .9)
    top = points[abs(points[:, 2] - z) < .001]
    if len(top) < 500:
        return None
    low, high = np.quantile(top[:, :2], [.005, .995], axis=0)
    if np.all((high - low > .1) & (high - low < .15)):
        return np.r_[(low + high) / 2, z]
    return None


def find_stove(frame):
    """The dark circular heating element on top of the metal housing."""
    _, s, v = _hsv(frame)
    z = frame.xyz[:, :, 2]
    mask = (v < 145) & (s < 12) & (z > 0.011) & (z < 0.026) & _workspace(frame)
    surfaces = []
    for p in _groups(frame, mask, 3, 500):
        low, high = np.quantile(p[:, :2], [0.005, 0.995], axis=0)
        if np.all((high - low > 0.1) & (high - low < 0.15)):
            return np.r_[(low + high) / 2, np.quantile(p[:, 2], 0.9)]
        if (surface := level_support(p)) is not None:
            surfaces.append(surface)
    return surfaces[0] if len(surfaces) == 1 else None


def _has_rect_fill(pts2, axes, min_fill: float = 0.55) -> bool:
    proj = (pts2 - pts2.mean(axis=0)) @ axes
    qlo, qhi = np.quantile(proj, [0.005, 0.995], axis=0)
    span = qhi - qlo
    if not np.all(span > 1e-3):
        return False
    inside = np.all((proj >= qlo) & (proj <= qhi), axis=1)
    p_in = proj[inside]
    if len(p_in) < 900:
        return False
    norm = (p_in - qlo) / span
    gx = np.clip((norm[:, 0] * 8).astype(int), 0, 7)
    gy = np.clip((norm[:, 1] * 8).astype(int), 0, 7)
    return len(set(zip(gx.tolist(), gy.tolist(), strict=True))) / 64.0 >= min_fill


def cabinet(frame):
    """A large elevated horizontal plane determines the rail frame."""
    z = frame.xyz[:, :, 2]
    mask = (abs(z - 0.215) < 0.002) & _workspace(frame)
    for p in _groups(frame, mask, 3, 1200):
        lo, hi = np.quantile(p, [0.005, 0.995], axis=0)
        pts2 = p[:, :2]
        if 0.22 < hi[0] - lo[0] < 0.28 and 0.16 < hi[1] - lo[1] < 0.22:
            if _has_rect_fill(pts2, np.eye(2)):
                return (lo + hi) / 2
            continue
        # Accept rotated cabinet tops via outlier-trimmed PCA footprint extents
        # with an occupancy fill check so sparse crosses/clutter cannot match.
        axes = np.linalg.eigh(np.cov(pts2.T))[1]
        proj = (pts2 - pts2.mean(axis=0)) @ axes
        qlo, qhi = np.quantile(proj, [0.005, 0.995], axis=0)
        minor, major = sorted(float(v) for v in (qhi - qlo))
        if 0.16 < minor < 0.23 and 0.22 < major < 0.29 and _has_rect_fill(pts2, axes):
            return (lo + hi) / 2
    return None


def source_rail(frame, level, *, baseline=None):
    """Observe a pull even when the cabinet is oblique or its roof is occluded."""
    height = 0.215 - {"top": 0.036, "middle": 0.109, "bottom": 0.178}[level]
    _, s, v = _hsv(frame)
    mask = (_workspace(frame) & (abs(frame.xyz[:, :, 2] - height) < .012)
            & (v < 150) & (v > 31) & (s < 13))
    matches = []
    for points in _groups(frame, mask, 2, 120):
        lo, hi = np.quantile(points, [.01, .99], axis=0)
        length = np.linalg.norm((hi-lo)[:2])
        if .065 < length < .113 and .006 < hi[2]-lo[2] < .019:
            matches.append((lo+hi)/2)
    if baseline is not None and len(matches) > 1:
        # A moving hand or a rising bowl may add a remote contour. Do not
        # bind a second nearby pull, average detections, or advance the origin.
        if np.shape(baseline) != (3,) or not np.isfinite(baseline).all():
            return None
        matches = [p for p in matches if np.linalg.norm(p - baseline) < .045]
    return matches[0] if len(matches) == 1 else None


def rail(frame, roof, level):
    """Separate the exposed horizontal bar from the cabinet and its mounting posts."""
    x, y, z = frame.xyz.transpose(2, 0, 1)
    _, s, v = _hsv(frame)
    left = roof[1] < 0
    facing = 1 if left else -1
    front = (y - roof[1]) * facing
    height = roof[2] - {"top": 0.036, "middle": 0.109, "bottom": 0.178}[level]
    m = (
        (abs(z - height) < 0.012)
        & (abs(x - roof[0]) < 0.072)
        & (front > 0.10)
        & (front < 0.32)
        & (v < 150)
        & (v > 31)
        & (s < 13)
    )
    matches = []
    for points in _groups(frame, m, 2, 120):
        edge = np.quantile(points[:, 1] * facing, 0.99)
        bar = points[points[:, 1] * facing > edge - 0.016]
        lo, hi = np.quantile(bar, [0.02, 0.98], axis=0)
        if 0.059 < hi[0] - lo[0] < 0.095 and 0.004 < hi[2] - lo[2] < 0.019:
            matches.append(np.r_[(lo[0] + hi[0]) / 2, facing * (edge - 0.008), (lo[2] + hi[2]) / 2])
    return matches[0] if len(matches) == 1 else None
