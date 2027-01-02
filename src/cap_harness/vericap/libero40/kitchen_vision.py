"""Public RGB-D measurements shared by tabletop, appliance and shelf programs.

All dimensions are robot-base metres. Parts are anchored to observed planes,
upper contours or handles. No object poses or segmentation IDs are consumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, label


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


def _origin(frame):
    origin = getattr(frame, "camera_origin", None)
    if origin is None:
        return None
    return np.asarray(origin, dtype=float).copy()


def _same_camera_rays(frame, indices, xyz, depth, origin):
    """For a fixed camera the same pixel has a fixed vector per metre of depth."""
    if origin is None:
        # Uncalibrated fixtures cannot establish a *changed* depth as foreground.
        return np.array_equal(frame.depth[indices], depth)
    current = getattr(frame, "camera_origin", None)
    if (np.shape(current) != (3,) or not np.isfinite(current).all()
            or not np.allclose(current, origin, atol=1e-6, rtol=0)):
        return False
    predicted = origin + (xyz - origin) * (frame.depth[indices] / depth)[:, None]
    return bool(np.all(np.abs(frame.xyz[indices] - predicted) <= 1e-5))


@dataclass(frozen=True)
class BottleProfile:
    """Fixed-camera body and shoulder witnesses for an initially identified bottle."""

    shape: tuple[int, ...]
    samples: tuple
    depth: tuple = ()
    origin: np.ndarray | None = None

    @staticmethod
    def _green(rgb):
        red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        return (green > red) & (green > blue) & (green >= 1) & (green < 36)

    @classmethod
    def bind(cls, frame, cap):
        if not hasattr(frame, "rgb") or np.shape(cap) != (3,) or not np.isfinite(cap).all():
            return None
        has_d = hasattr(frame, "depth") and frame.depth is not None and frame.depth.shape == frame.xyz.shape[:2]
        if not has_d:
            return None
        origin = _origin(frame)
        if origin is not None and (origin.shape != (3,) or not np.isfinite(origin).all()):
            return None
        delta = frame.xyz - cap
        near = (np.linalg.norm(delta[:, :, :2], axis=2) < .026) & cls._green(frame.rgb)
        # Bind once, before motion. If the foot is occluded, slide both
        # 40 mm bands up by half a band, still below the cap. Keep the
        # same side, separation, sample count and vertical extent checks.
        for offset in (0., .020):
            samples = []
            depths = []
            for low, high in ((-.135, -.095), (-.080, -.040)):
                mask = near & (delta[:, :, 2] > low + offset) & (delta[:, :, 2] < high + offset)
                for side in (-1, 1):
                    indices = np.nonzero(mask & (side * delta[:, :, 1] > .003))
                    xyz = frame.xyz[indices]
                    dep = frame.depth[indices]
                    if (
                        len(xyz) >= 28
                        and np.ptp(xyz[:, 2]) >= .020
                        and np.isfinite(xyz).all()
                        and np.isfinite(dep).all()
                        and np.all(dep > 0)
                    ):
                        samples.append((indices, xyz.copy()))
                        depths.append(dep.copy())
            if len(samples) == 4:
                return cls(frame.xyz.shape, tuple(samples), tuple(depths), origin)
        return None

    def displacement(self, frame):
        if frame.xyz.shape != self.shape or not hasattr(frame, "rgb"):
            return None
        if not hasattr(frame, "depth") or frame.depth is None or frame.depth.shape != self.shape[:2]:
            return None
        if len(self.depth) != len(self.samples):
            return None
        offsets = []
        total_vis = []
        total_same = 0
        for idx, (indices, original) in enumerate(self.samples):
            now_d = frame.depth[indices]
            dep0 = self.depth[idx]
            if (
                not np.isfinite(now_d).all()
                or np.any(now_d <= 0)
                or not np.isfinite(dep0).all()
                or np.any(dep0 <= 0)
                or not np.isfinite(frame.xyz[indices]).all()
            ):
                return None
            if not _same_camera_rays(frame, indices, original, dep0, self.origin):
                return None
            shift = frame.xyz[indices] - original
            dist = np.linalg.norm(shift, axis=1)
            # Reject desynced depth/xyz buffers or vacated depth holes.
            if np.any(now_d > dep0 + 0.004):
                return None
            abs_dd = np.abs(now_d - dep0)
            if np.any((abs_dd > 0.004) & (dist < 0.85 * abs_dd)):
                return None
            # Only strictly nearer, ray-consistent foreground pixels may be masked out.
            # Any ambiguous nearer shift (0.004 < dep0 - now_d <= 0.025) vetoes immediately.
            occluded = (now_d < dep0 - 0.025) & (dist >= 0.85 * abs_dd)
            if np.any(occluded) and self.origin is None:
                return None
            if np.any((dep0 - now_d > 0.004) & ~occluded):
                return None
            visible = ~occluded
            n_vis = int(np.count_nonzero(visible))
            if n_vis == 0:
                return None
            if np.any(dist[visible] > 0.020):
                return None
            same = self._green(frame.rgb[indices]) & (dist < .002)
            vis_same = same[visible]
            total_vis.append(visible)
            total_same += int(np.count_nonzero(same & visible))
            if n_vis < 25 or float(visible.mean()) < 0.25:
                # Heavily occluded sliver patch (e.g. shadow edge of passing wrist):
                # skip only if every remaining visible pixel matches geometry and color.
                if np.any(dist[visible] >= 0.002) or not np.all(vis_same):
                    return None
                continue
            if float(vis_same.mean()) < .90:
                return None
            if np.ptp(original[same & visible, 2]) < .014:
                continue
            offsets.append(np.median(shift[same & visible], axis=0))
        tot_v = sum(int(np.count_nonzero(v)) for v in total_vis)
        tot_n = max(1, sum(len(v) for v in total_vis))
        min_offsets = min(3, len(self.samples))
        if len(offsets) < min_offsets or tot_v / tot_n < 0.75 or total_same / max(1, tot_v) < 0.95:
            return None
        return np.mean(offsets, axis=0)


@dataclass(frozen=True)
class CupProfile:
    """Distributed depth and colour evidence when the lip leaves the outer view."""

    shape: tuple[int, ...]
    samples: tuple
    depth: tuple
    radius: float
    rim: tuple = ()
    _rim_depth: tuple = ()
    origin: np.ndarray | None = None

    @classmethod
    def bind(cls, frame, cup):
        if (
            not hasattr(frame, "rgb")
            or not hasattr(cup, "radius")
            or not hasattr(frame, "depth")
            or frame.depth is None
            or frame.depth.shape != frame.xyz.shape[:2]
        ):
            return None
        origin = _origin(frame)
        if origin is not None and (origin.shape != (3,) or not np.isfinite(origin).all()):
            return None
        delta = frame.xyz - np.r_[cup.xy, cup.z]
        distance = np.linalg.norm(delta[:, :, :2], axis=2)
        wall = (distance >= .45 * cup.radius) & (distance < 1.15 * cup.radius)
        samples = []
        sample_depths = []
        for z_min, z_max in ((-.100, -.066), (-.060, -.026)):
            for sign in (-1, 1):
                region = wall & (sign * delta[:, :, 1] > .10 * cup.radius)
                ix = np.nonzero(region & (delta[:, :, 2] > z_min) & (delta[:, :, 2] < z_max))
                if len(ix[0]) < 25:
                    return None
                dep = frame.depth[ix]
                xyz = frame.xyz[ix]
                if not np.isfinite(dep).all() or np.any(dep <= 0) or not np.isfinite(xyz).all():
                    return None
                samples.append((ix, xyz.copy(), frame.rgb[ix].astype(float)))
                sample_depths.append(dep.copy())
        high = []
        high_depths = []
        for sign in (-1, 1):
            region = wall & (sign * delta[:, :, 1] > .10 * cup.radius)
            ix = np.nonzero(region & (delta[:, :, 2] > -.025) & (delta[:, :, 2] <= .002))
            if len(ix[0]) >= 25:
                dep = frame.depth[ix]
                xyz = frame.xyz[ix]
                if not np.isfinite(dep).all() or np.any(dep <= 0) or not np.isfinite(xyz).all():
                    return None
                high.append((ix, xyz.copy(), frame.rgb[ix].astype(float)))
                high_depths.append(dep.copy())
        rim_patches = tuple(high) if len(high) == 2 else ()
        rim_depths = tuple(high_depths) if len(high_depths) == 2 else ()
        return cls(frame.xyz.shape, tuple(samples), tuple(sample_depths), float(cup.radius),
                   rim_patches, rim_depths, origin)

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

    def carry_occlusion_metrics(self, origin, points, rotation, tool, payload_half=(0.0, 0.0, 0.0)):
        """Return (max, mean, blocked_fraction) patch occlusion along a polyline (ranking only)."""
        pts = [np.asarray(p, dtype=float) for p in points]
        if len(pts) < 2 or origin is None or not np.isfinite(origin).all():
            return 0.0, 0.0, 0.0
        hx = float(tool[0]) + float(payload_half[0])
        hy = float(tool[1]) + float(payload_half[1])
        hz_up = float(tool[2])
        hz_dn = float(payload_half[2]) + 0.026
        origin_a = np.asarray(origin, dtype=float)
        patches = self.samples + self.rim
        if not patches:
            return 0.0, 0.0, 0.0
        step_worsts: list[float] = []
        for a, b in zip(pts[:-1], pts[1:]):
            seg_len = float(np.linalg.norm(b - a))
            steps = max(2, min(15, int(np.ceil(seg_len / 0.04)) + 1))
            for t in np.linspace(0.0, 1.0, steps):
                p = a + t * (b - a)
                step_max = 0.0
                for _, xyz, _ in patches:
                    start = (xyz - p) @ rotation
                    delta = (origin_a - xyz) @ rotation
                    lo, hi = np.zeros(len(xyz)), np.ones(len(xyz))
                    for k, (lo_b, hi_b) in enumerate(((-hx, hx), (-hy, hy), (-hz_up, hz_dn))):
                        parallel = abs(delta[:, k]) < 1e-10
                        hi[parallel & ((start[:, k] < lo_b) | (start[:, k] > hi_b))] = -1
                        d = np.where(parallel, 1.0, delta[:, k])
                        u, v = (lo_b - start[:, k]) / d, (hi_b - start[:, k]) / d
                        lo = np.where(parallel, lo, np.maximum(lo, np.minimum(u, v)))
                        hi = np.where(parallel, hi, np.minimum(hi, np.maximum(u, v)))
                    step_max = max(step_max, float(np.mean(lo <= hi)))
                step_worsts.append(step_max)
        if not step_worsts:
            return 0.0, 0.0, 0.0
        arr = np.asarray(step_worsts, dtype=float)
        return float(arr.max()), float(arr.mean()), float(np.mean(arr > 0.15))

    def carry_occlusion(self, origin, points, rotation, tool, payload_half=(0.0, 0.0, 0.0)):
        """Combined peak/mean/duration occlusion score along a polyline (ranking only)."""
        worst, mean, frac = self.carry_occlusion_metrics(origin, points, rotation, tool, payload_half)
        return float(0.5 * worst + 0.35 * mean + 0.15 * frac)

    def foreground(self, frame):
        """A hidden patch must be covered by nearer depth, not vacated or missing."""
        if (not hasattr(frame, "depth") or frame.depth is None
                or frame.xyz.shape != self.shape or frame.depth.shape != self.shape[:2]):
            return False
        blocked = 0
        for (ix, xyz, _), depth in zip(self.samples, self.depth, strict=True):
            now = frame.depth[ix]
            if (
                not np.isfinite(now).all()
                or np.any(now <= 0)
                or not np.isfinite(frame.xyz[ix]).all()
                or not np.isfinite(depth).all()
            ):
                return False
            if self.origin is not None and not _same_camera_rays(frame, ix, xyz, depth, self.origin):
                return False
            if np.any(now > depth + .002):
                return False
            blocked += int(np.count_nonzero(now < depth - .025))
        return blocked >= 25

    def displacement(self, frame):
        if (
            frame.xyz.shape != self.shape
            or not hasattr(frame, "rgb")
            or not hasattr(frame, "depth")
            or frame.depth is None
            or frame.depth.shape != self.shape[:2]
            or len(self.depth) != len(self.samples)
        ):
            return None
        for (ix, xyz, _), dep0 in zip(self.samples, self.depth, strict=True):
            now_d = frame.depth[ix]
            if (
                not np.isfinite(now_d).all()
                or np.any(now_d <= 0)
                or not np.isfinite(dep0).all()
                or np.any(dep0 <= 0)
                or not np.isfinite(frame.xyz[ix]).all()
                or np.any(now_d > dep0 + 0.004)
            ):
                return None
            if not _same_camera_rays(frame, ix, xyz, dep0, self.origin):
                return None
            dist_xyz = np.linalg.norm(frame.xyz[ix] - xyz, axis=1)
            abs_dd = np.abs(now_d - dep0)
            if np.any((abs_dd > 0.004) & (dist_xyz < 0.85 * abs_dd)):
                return None
        return self._match(frame, self.samples)

    def visible_upper_wall(self, frame):
        # Require both sides at two elevations, and foreground on the
        # missing lower wall. Never accept a hole or a vacated footprint.
        if not self.rim or not self.foreground(frame):
            return None
        all_patches = self.samples + self.rim
        all_depths = self.depth + tuple(getattr(self, "_rim_depth", ()))
        if len(all_depths) != len(all_patches):
            return None
        # Reject invalid stored depths, vacated holes, desynced depth/xyz,
        # and ambiguous nearer shifts (0.004 < dep0 - now_d <= 0.025) on ALL patches.
        for (ix, xyz, _), dep0 in zip(all_patches, all_depths, strict=True):
            now_d = frame.depth[ix]
            if (
                not np.isfinite(dep0).all()
                or np.any(dep0 <= 0)
                or not np.isfinite(now_d).all()
                or np.any(now_d <= 0)
                or not np.isfinite(frame.xyz[ix]).all()
                or np.any(now_d > dep0 + 0.004)
            ):
                return None
            if not _same_camera_rays(frame, ix, xyz, dep0, self.origin):
                return None
            dist_xyz = np.linalg.norm(frame.xyz[ix] - xyz, axis=1)
            abs_dd = np.abs(now_d - dep0)
            if np.any((abs_dd > 0.004) & (dist_xyz < 0.85 * abs_dd)):
                return None
            occluded = (now_d < dep0 - 0.025) & (dist_xyz >= 0.85 * abs_dd)
            if np.any(occluded) and self.origin is None:
                return None
            if np.any((dep0 - now_d > 0.004) & ~occluded):
                return None
        # Partial foreground occlusion (e.g. a carried object or forearm crossing
        # part of the cup) must still leave zero vacated pixels, zero desync, zero
        # ambiguous nearer shifts, ray-consistent foreground depth on every occluded
        # pixel, >=90% exact (<2 mm, RGB<=35) match per offset witness, <=10 mm max
        # visible shift, >=95% global exact match, >=55% total visible pixels, and
        # >=4 of 6 patches spanning both sides, >=2 elevations, and >=1 rim patch.
        offsets = []
        matched_sides: set[int] = set()
        matched_elev: set[int] = set()
        rim_matched = 0
        tot_n = 0
        tot_vis = 0
        tot_same = 0
        for idx, ((ix, xyz, colour), dep0) in enumerate(zip(all_patches, all_depths, strict=True)):
            now_d = frame.depth[ix]
            shift = frame.xyz[ix] - xyz
            dist_xyz = np.linalg.norm(shift, axis=1)
            abs_dd = np.abs(now_d - dep0)
            occluded = (now_d < dep0 - .025) & (dist_xyz >= 0.85 * abs_dd)
            visible = ~occluded
            n_vis = int(np.count_nonzero(visible))
            tot_n += len(dep0)
            tot_vis += n_vis
            if n_vis == 0:
                continue
            if np.any(dist_xyz[visible] > 0.010):
                return None
            same = (dist_xyz < .002) & (
                np.max(abs(frame.rgb[ix] - colour), axis=1) <= 35
            )
            vis_same = same[visible]
            tot_same += int(np.count_nonzero(vis_same))
            if n_vis < 25 or float(visible.mean()) < 0.25:
                # Never use a sliver as an offset witness. A one-pixel foreground
                # boundary can darken unchanged cup pixels. Count those as misses
                # and require a ray-verified foreground neighbour in the same
                # patch, including diagonal edges of a partially covered pixel.
                if np.any(dist_xyz[visible] >= .002):
                    return None
                if not np.all(vis_same):
                    bad = visible & ~same
                    if np.count_nonzero(vis_same) < 25 or np.any(dist_xyz[bad] > 1e-5):
                        return None
                    rgb = frame.rgb[ix][bad]
                    if not np.all((rgb >= .5 * colour[bad]) & (rgb <= .8 * colour[bad] + 8)):
                        return None
                    edge = np.zeros(frame.depth.shape, dtype=bool)
                    edge[ix] = occluded
                    adjacent = binary_dilation(edge, structure=np.ones((3, 3), bool))
                    if not np.all(adjacent[ix][bad]):
                        return None
                continue
            if float(vis_same.mean()) < .90:
                return None
            if np.ptp(xyz[same & visible, 2]) < .012:
                continue
            offsets.append(np.median(shift[same & visible], axis=0))
            matched_sides.add(idx % 2)
            matched_elev.add(idx // 2)
            if idx >= len(self.samples):
                rim_matched += 1
        if (
            rim_matched < 1
            or len(offsets) < 4
            or len(matched_sides) < 2
            or len(matched_elev) < 2
            or tot_vis / max(1, tot_n) < 0.55
            or tot_same / max(1, tot_vis) < 0.95
        ):
            return None
        return np.median(offsets, axis=0)

    @staticmethod
    def _match(frame, patches, *, min_frac: float = 0.60):
        offsets = []
        for ix, xyz, colour in patches:
            shift = frame.xyz[ix] - xyz
            same = (np.linalg.norm(shift, axis=1) < .002) & (
                np.max(abs(frame.rgb[ix] - colour), axis=1) <= 35
            )
            if same.mean() < min_frac or np.ptp(xyz[same, 2]) < .012:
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
        return self._plates(rim_only=False)

    def plate_rims(self):
        return self._plates(rim_only=True)

    def _plates(self, *, rim_only):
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
            if rim_only:
                offsets = pts[:, :2] - center
                bins = np.floor(np.arctan2(offsets[:, 1], offsets[:, 0]) * 4 / np.pi).astype(int) % 8
                if len(np.unique(bins)) >= 6 and np.ptp(np.quantile(pts[:, 2], [.1, .9])) < .012:
                    result.append(Circle(center, float(np.median(pts[:, 2])), radius))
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

    def stove(self, *, before_pull=None):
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
                # An open drawer may occlude the coil. Require the current dial
                # and a stationary patch of the previously localized heating disk.
                if before_pull is not None and len(heat) >= 100 and before_pull.xyz.shape == self.xyz.shape:
                    prior = Scene(before_pull).stove()
                    if np.linalg.norm(dial - prior.dial) > .005:
                        continue
                    same = np.linalg.norm(heat - before_pull.xyz[coil], axis=1) < .001
                    local = np.linalg.norm(heat - prior.burner, axis=1) < .067
                    visible = heat[same & local]
                    if len(visible) >= 100 and np.min(np.ptp(visible[:, :2], axis=0)) >= .035:
                        return Stove(dial, float(angle), prior.burner)
                continue
            return Stove(dial, float(angle), midpoint(heat, 0.006))
        raise Unresolved("stove bar and burner")

    def turned_bar_yaw(self, prior, *, before=None):
        """Follow a bound dial when the rotated bar hides much of its base."""
        if not self.lit(prior.burner):
            raise Unresolved("unlit burner")
        local = self.room & (np.linalg.norm(self.xyz[:, :, :2] - prior.dial[:2], axis=2) < .061)
        dark = local & (self.red < 82) & (self.green < 82) & (self.blue < 82)
        mask = dark & (self.h > .017) & (self.h < .0235)
        base = self.xyz[mask]
        if len(base) < 40 or np.ptp(base[:, 1]) < .069:
            raise Unresolved("dial base moved or hidden")
        if np.linalg.norm(midpoint(base)[:2] - prior.dial[:2]) > .008:
            # A turned bar hides one side of the disk. Match stationary points
            # on both sides of the pivot instead of centering the visible part.
            if before is None or before.xyz.shape != self.xyz.shape:
                raise Unresolved("dial base moved or hidden")
            fixed = base[np.linalg.norm(base - before.xyz[mask], axis=1) < .001]
            if (len(fixed) < 40 or np.ptp(fixed[:, 1]) < .069
                    or not np.all((fixed.min(0)[:2] < prior.dial[:2]) & (prior.dial[:2] < fixed.max(0)[:2]))):
                raise Unresolved("dial base moved or hidden")
        angles = []
        for region in components(dark & (self.h > .035) & (self.h < .065), 120):
            pts = self.xyz[region]
            values, axes = np.linalg.eigh(np.cov(pts[:, :2].T))
            width, length = np.ptp(pts[:, :2] @ axes, axis=0)
            delta = (midpoint(pts)[:2] - prior.dial[:2]) @ axes
            if (.058 < length < .102 and .012 < width < .041 and values[1] > values[0] * 2
                    and abs(delta[0]) <= width / 2 + .004 and abs(delta[1]) < length / 4
                    and abs(np.quantile(pts[:, 2], .94) - .025 - prior.dial[2]) <= .004):
                angles.append(float(np.arctan2(axes[1, 1], axes[0, 1])))
        if len(angles) != 1:
            raise Unresolved("ambiguous dial rotation")
        return angles[0]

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
            if not len(cap):
                # Confirm a shorter bottle by the compact cork directly above
                # the green neck, excluding the tall background in the same column.
                cork = (near & (self.h > .136) & (self.h <= .151)
                        & (self.red > self.green + 15) & (self.green > self.blue + 10))
                tips = [self.xyz[r] for r in components(cork, 12)]
                if len(tips) == 1:
                    tip = tips[0]
                    span = np.ptp(tip[:, :2], axis=0)
                    if (np.all((span > .006) & (span < .024))
                            and 0 < midpoint(tip)[2] - high[2] < .014):
                        return midpoint(tip)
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
