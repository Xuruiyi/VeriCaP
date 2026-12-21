"""Public RGB-D measurements shared by tabletop, appliance and shelf programs.

All dimensions are robot-base metres. Parts are anchored to observed planes,
upper contours or handles. No object poses or segmentation IDs are consumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects, label


class Unresolved(Exception):
    """No distinct visible match for a part required by the next action."""


def require(points, minimum, name):
    if len(points) < minimum:
        raise Unresolved(name)
    return points


def bounds(points, trim=0.01):
    return np.quantile(points, [trim, 1.0 - trim], axis=0)


def midpoint(points, trim=0.01):
    return bounds(points, trim).mean(axis=0)


def components(mask, minimum=40):
    """Return connected RGB-D patches after a geometric or colour gate."""
    regions, _ = label(mask, structure=np.ones((3, 3)))
    for key, box in enumerate(find_objects(regions), 1):
        u, v = np.nonzero(regions[box] == key)
        if len(u) >= minimum:
            yield u + box[0].start, v + box[1].start


def plane(z, width=0.001):
    """Median of the densest height band, ignoring narrow foreground clutter."""
    z = np.asarray(z)
    require(z, 12, "plane")
    values, count = np.unique(np.rint(z / width), return_counts=True)
    height = values[count.argmax()] * width
    return float(np.median(z[abs(z - height) < width]))


@dataclass(frozen=True)
class Circle:
    xy: np.ndarray
    z: float
    radius: float


def circle(points, trim=0.01):
    """Estimate the centre from a full rim and reject elongated fragments."""
    low, high = bounds(points[:, :2], trim)
    c = (low + high) / 2
    radii = np.linalg.norm(points[:, :2] - c, axis=1)
    # Fit the outside band. Exclude points deep inside a lip or on a handle.
    r = np.quantile(radii, 0.82)
    for _ in range(2):
        ring = points[abs(radii - r) < 0.004, :2]
        if len(ring) < 18:
            break
        ab = ring - c
        delta = np.linalg.lstsq(
            np.c_[2 * ab, np.ones(len(ab))], np.einsum("ij,ij->i", ab, ab), rcond=None
        )[0]
        if np.linalg.norm(delta[:2]) > 0.008:
            break
        c += delta[:2]
        radii = np.linalg.norm(points[:, :2] - c, axis=1)
        r = np.quantile(radii, 0.82)
    return c, float(r)


@dataclass(frozen=True)
class Stove:
    dial: np.ndarray
    yaw: float
    burner: np.ndarray


@dataclass(frozen=True)
class Shelf:
    center: np.ndarray
    slope: float
    width: float
    depth: float


@dataclass(frozen=True)
class BottleProfile:
    """Fixed-camera body and shoulder witnesses for an initially identified bottle."""

    shape: tuple[int, ...]
    samples: tuple

    @staticmethod
    def _green(rgb):
        red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        return (green >= red) & (green >= blue) & (green < 36)

    @classmethod
    def bind(cls, frame, cap):
        if not hasattr(frame, "rgb") or np.shape(cap) != (3,) or not np.isfinite(cap).all():
            return None
        delta = frame.xyz - cap
        near = (np.linalg.norm(delta[:, :, :2], axis=2) < .026) & cls._green(frame.rgb)
        samples = []
        # Require both sides on two separated sections. No cap extrapolation
        # from a token patch or the tabletop behind the container.
        for low, high in ((-.135, -.095), (-.080, -.040)):
            mask = near & (delta[:, :, 2] > low) & (delta[:, :, 2] < high)
            for side in (-1, 1):
                indices = np.nonzero(mask & (side * delta[:, :, 1] > .003))
                xyz = frame.xyz[indices]
                if len(xyz) < 28 or np.ptp(xyz[:, 2]) < .020:
                    return None
                samples.append((indices, xyz.copy()))
        return cls(frame.xyz.shape, tuple(samples))

    def displacement(self, frame):
        if frame.xyz.shape != self.shape or not hasattr(frame, "rgb"):
            return None
        offsets = []
        for indices, original in self.samples:
            shift = frame.xyz[indices] - original
            same = self._green(frame.rgb[indices]) & (np.linalg.norm(shift, axis=1) < .002)
            if same.mean() < .60 or np.ptp(original[same, 2]) < .014:
                return None
            offsets.append(np.median(shift[same], axis=0))
        return np.mean(offsets, axis=0)


@dataclass(frozen=True)
class CupProfile:
    """Distributed depth and colour evidence when the lip leaves the outer view."""

    shape: tuple[int, ...]
    samples: tuple
    depth: tuple
    radius: float
    rim: tuple = ()

    @classmethod
    def bind(cls, frame, cup):
        if not hasattr(frame, "rgb") or not hasattr(cup, "radius"):
            return None
        delta = frame.xyz - np.r_[cup.xy, cup.z]
        distance = np.linalg.norm(delta[:, :, :2], axis=2)
        wall = (distance >= .45 * cup.radius) & (distance < 1.15 * cup.radius)
        samples = []
        for z_min, z_max in ((-.100, -.066), (-.060, -.026)):
            for sign in (-1, 1):
                region = wall & (sign * delta[:, :, 1] > .10 * cup.radius)
                ix = np.nonzero(region & (delta[:, :, 2] > z_min) & (delta[:, :, 2] < z_max))
                if len(ix[0]) < 25:
                    return None
                samples.append((ix, frame.xyz[ix].copy(), frame.rgb[ix].astype(float)))
        high = []
        for sign in (-1, 1):
            region = wall & (sign * delta[:, :, 1] > .10 * cup.radius)
            ix = np.nonzero(region & (delta[:, :, 2] > -.025) & (delta[:, :, 2] <= .002))
            if len(ix[0]) >= 25:
                high.append((ix, frame.xyz[ix].copy(), frame.rgb[ix].astype(float)))
        return cls(frame.xyz.shape, tuple(samples),
                   tuple(frame.depth[ix].copy() for ix, _, _ in samples), float(cup.radius),
                   tuple(high) if len(high) == 2 else ())

    def lift_occlusion(self, origin, pinch, rotation, travel, tool):
        """Worst patch fraction shadowed by the rising palm, for ranking only."""
        hx, hy, hz = tool
        worst = 0.
        for _, xyz, _ in self.samples + self.rim:
            # Intersect each camera ray with the swept box of a vertical grasp.
            start = (xyz - pinch) @ rotation
            delta = (origin - xyz) @ rotation
            lo, hi = np.zeros(len(xyz)), np.ones(len(xyz))
            for k, (a, b) in enumerate(((-hx, hx), (-hy, hy), (pinch[2] - travel - hz - .026, -.026))):
                parallel = abs(delta[:, k]) < 1e-10
                hi[parallel & ((start[:, k] < a) | (start[:, k] > b))] = -1
                d = np.where(parallel, 1., delta[:, k])
                u, v = (a - start[:, k]) / d, (b - start[:, k]) / d
                lo = np.where(parallel, lo, np.maximum(lo, np.minimum(u, v)))
                hi = np.where(parallel, hi, np.minimum(hi, np.maximum(u, v)))
            worst = max(worst, float(np.mean(lo <= hi)))
        return worst

    def foreground(self, frame):
        """A hidden patch must be covered by nearer depth, not vacated or missing."""
        if (not hasattr(frame, "depth") or frame.depth is None
                or frame.xyz.shape != self.shape or frame.depth.shape != self.shape[:2]):
            return False
        blocked = 0
        for (ix, _, _), depth in zip(self.samples, self.depth, strict=True):
            now = frame.depth[ix]
            if not np.isfinite(now).all() or np.any(now <= 0) or not np.isfinite(depth).all():
                return False
            if np.any(now > depth + .002):
                return False
            blocked += int(np.count_nonzero(now < depth - .025))
        return blocked >= 25

    def displacement(self, frame):
        if frame.xyz.shape != self.shape or not hasattr(frame, "rgb"):
            return None
        return self._match(frame, self.samples)

    def visible_upper_wall(self, frame):
        # Require both sides at two elevations, and foreground on the
        # missing lower wall. Never accept a hole or a vacated footprint.
        if not self.rim or not self.foreground(frame):
            return None
        return self._match(frame, self.samples[2:] + self.rim)

    @staticmethod
    def _match(frame, patches):
        offsets = []
        for ix, xyz, colour in patches:
            shift = frame.xyz[ix] - xyz
            same = (np.linalg.norm(shift, axis=1) < .002) & (
                np.max(abs(frame.rgb[ix] - colour), axis=1) <= 35
            )
            if same.mean() < .60 or np.ptp(xyz[same, 2]) < .012:
                return None
            offsets.append(np.median(shift[same], axis=0))
        return np.mean(offsets, axis=0)


class Scene:
    """One observation, with a measured table reference and a workspace crop."""

    def __init__(self, frame):
        self.xyz = frame.xyz
        self.rgb = frame.rgb
        self.x, self.y, self.z = self.xyz.transpose(2, 0, 1)
        self.red, self.green, self.blue = self.rgb.astype(np.int16).transpose(2, 0, 1)
        self.room = (self.x > 0.17) & (self.x < 0.91) & (abs(self.y) < 0.49) & np.isfinite(self.z)
        self.table = plane(self.z[self.room & (abs(self.z) < 0.05)])
        self.h = self.z - self.table

    def plates(self):
        ring = (
            self.room
            & (self.h > 0.006)
            & (self.h < 0.042)
            & (self.red > 85)
            & (self.red > self.green + 18)
            & (abs(self.green - self.blue) < 16)
        )
        result = []
        for region in components(ring, 80):
            pts = self.xyz[region]
            span = np.ptp(pts[:, :2], axis=0)
            if not np.all((span > 0.105) & (span < 0.151)):
                continue
            center, radius = circle(pts)
            if not 0.049 <= radius <= 0.074 or any(
                np.linalg.norm(center - r.xy) < 0.03 for r in result
            ):
                continue
            inside = (self.x - center[0]) ** 2 + (self.y - center[1]) ** 2 < 0.025**2
            floor = self.z[inside & (self.h > 0.002) & (self.h < 0.045)]
            if len(floor) >= 20:
                result.append(Circle(center, float(np.median(floor)), radius))
        return sorted(result, key=lambda plate: plate.xy[1])

    def mugs(self):
        # The upper 7 mm of the lip excludes both handles. Colour below
        # that lip separates white porcelain from the yellow interior.
        visible = (
            self.room
            & (self.h > 0.085)
            & (self.h < 0.138)
            & (self.red > 48)
            & (self.red < self.green + 39)
        )
        result = {}
        for region in components(visible, 100):
            pts = self.xyz[region]
            high = np.quantile(pts[:, 2], 0.994)
            upper = pts[pts[:, 2] > high - 0.007]
            span = np.ptp(upper[:, :2], axis=0)
            if len(upper) < 80 or not np.all((span > 0.073) & (span < 0.119)):
                continue
            center, r = circle(upper)
            if not 0.038 <= r <= 0.055:
                continue
            near = (self.x - center[0]) ** 2 + (self.y - center[1]) ** 2 < (r + 0.02) ** 2
            selected = near & (self.h > 0.045) & (self.z < high + 0.002)
            yellow = (self.green - self.blue > 22) & (self.red > self.blue + 38)
            key = "yellow" if np.mean(yellow[selected]) > 0.08 else "white"
            if key in result:
                raise Unresolved("ambiguous mug colour")
            result[key] = Circle(center, float(high), r)
        return result

    def pudding(self):
        # Patterned rectangular lid. Use the horizontal top, excluding cup
        # walls and the vertical side of the carton.
        lid = self.room & (self.h > 0.035) & (self.h < 0.045)
        for region in components(lid, 180):
            points = self.xyz[region]
            low, high = bounds(points)
            if 0.062 < high[0] - low[0] < 0.100 and 0.033 < high[1] - low[1] < 0.061:
                return (low + high) / 2
        raise Unresolved("pudding lid")

    def stove(self):
        # The black raised bar sits on a disk. The heating element is the
        # adjacent low circular surface in front of this bar.
        black = (self.red < 82) & (self.green < 82) & (self.blue < 82)
        bars = self.room & black & (self.h > 0.035) & (self.h < 0.065)
        for region in components(bars, 120):
            pts = self.xyz[region]
            center = midpoint(pts)
            values, vectors = np.linalg.eigh(np.cov(pts[:, :2].T))
            along = vectors[:, -1]
            length, width = np.ptp(pts[:, :2] @ vectors, axis=0)[::-1]
            if not (0.058 < length < 0.102 and 0.012 < width < 0.041 and values[1] > values[0] * 2):
                continue
            near = self.room & (abs(self.x - center[0]) < 0.056) & (abs(self.y - center[1]) < 0.055)
            base = self.xyz[near & (self.h > 0.017) & (self.h < 0.0235) & black]
            if len(base) < 100 or np.ptp(base[:, 1]) < 0.069:
                continue
            # Both bar and circular base are useful under asymmetric viewing.
            dial = midpoint(base, 0.005)
            dial[0] = 0.5 * (center[0] + dial[0])
            dial[2] = np.quantile(pts[:, 2], 0.94) - 0.025
            angle = np.arctan2(along[1], along[0])
            angle = (angle + np.pi / 2) % np.pi - np.pi / 2
            coil = (
                self.room
                & (self.x - dial[0] > 0.078)
                & (self.x - dial[0] < 0.243)
                & (abs(self.y - dial[1]) < 0.078)
                & (self.h > 0.0265)
                & (self.h < 0.0335)
            )
            heat = self.xyz[coil]
            if len(heat) < 100 or np.min(np.ptp(heat[:, :2], axis=0)) < 0.09:
                continue
            return Stove(dial, float(angle), midpoint(heat, 0.006))
        raise Unresolved("stove bar and burner")

    def lit(self, burner):
        near = (self.x - burner[0]) ** 2 + (self.y - burner[1]) ** 2 < 0.069**2
        red = (self.red > 140) & (self.red > self.green * 2)
        return np.count_nonzero(near & red & (abs(self.z - burner[2]) < 0.015)) >= 30

    def pots(self):
        # Find the compact knob above each bright lid and then the black
        # handle at the same depth. The frying pan is below this band.
        tips = self.room & (self.h > 0.144) & (self.h < 0.163)
        pots = []
        for region in components(tips, 18):
            cap = self.xyz[region]
            if np.max(np.ptp(cap[:, :2], axis=0)) > 0.029:
                continue
            center = midpoint(cap)
            near = abs(self.x - center[0]) < 0.025
            dark = (self.red < 66) & (self.green < 66) & (self.blue < 66)
            handle = self.xyz[
                near
                & dark
                & (self.y - center[1] < -0.049)
                & (self.y - center[1] > -0.1)
                & (self.z > center[2] - 0.078)
                & (self.z < center[2] - 0.014)
            ]
            if len(handle) < 28:
                continue
            grip = center.copy()
            grip[1] = np.quantile(handle[:, 1], 0.22) + 0.005
            grip[2] = np.quantile(handle[:, 2], 0.86) - 0.010
            pots.append((center, grip))
        return sorted(pots, key=lambda part: part[0][1])

    def bottle(self):
        # Bottle cap above a compact dark green cylindrical body.
        dark = (self.green >= self.red) & (self.green >= self.blue) & (self.green < 36)
        mask = self.room & (self.h > 0.064) & (self.h < 0.149) & dark
        for region in components(mask, 80):
            points = self.xyz[region]
            low, high = bounds(points)
            if not (0.05 < high[2] - low[2] < 0.095 and 0.02 < high[1] - low[1] < 0.052):
                continue
            near = (self.x - low[0]) ** 2 + (self.y - (high[1] + low[1]) / 2) ** 2 < 0.024**2
            cap = self.xyz[near & (self.h > 0.151) & (self.h < 0.18)]
            if len(cap) >= 12 and np.max(np.ptp(cap[:, :2], axis=0)) < 0.024:
                return midpoint(cap)
        raise Unresolved("bottle cap")

    def cabinet(self):
        top = self.room & (self.h > 0.21) & (self.h < 0.245) & (self.red < 60)
        level = plane(self.z[top])
        pts = self.xyz[top & (abs(self.z - level) < 0.002)]
        low, high = bounds(require(pts, 500, "cabinet top"))
        if not np.all((high[:2] - low[:2] > 0.14) & (high[:2] - low[:2] < 0.37)):
            raise Unresolved("cabinet dimensions")
        return (low + high) / 2

    def rack(self):
        # Recover tilt from the wood grain plane. Ignore the central stopper.
        wood = self.room & (self.red > 80) & (self.red > self.blue + 22) & (self.h > 0.23)
        pts = require(self.xyz[wood & (self.h < 0.33)], 250, "rack top")
        low, high = bounds(pts)
        c = (low + high) / 2
        slope, intercept = np.polyfit(pts[:, 1], pts[:, 2], 1)
        c[2] = slope * c[1] + intercept
        if not -0.75 < slope < -0.38:
            raise Unresolved("rack tilt")
        return Shelf(c, float(slope), float(high[0] - low[0]), float(high[1] - low[1]))
