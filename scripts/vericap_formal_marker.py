"""Visual target binding from public calibrated images, with empty-hand line-of-sight recovery."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import groupby

import cv2
import numpy as np
from scipy import ndimage

from cap_harness.vericap.programs.calibration import (
    _segment_to_segment_distance,
    locate_block_geometry,
)


@dataclass
class Marker:
    blue: np.ndarray
    front: np.ndarray
    xy: np.ndarray
    blocked: dict
    K: np.ndarray
    T: np.ndarray
    rgb: np.ndarray | None = None
    xyz: np.ndarray | None = None

    def center(self):
        if any(self.blocked.values()):
            raise ValueError("marker edge hidden")
        low, high = np.quantile(self.xy, [0.01, 0.99], axis=0)
        return np.r_[(low + high) / 2.0, 0.0]

    def evidence(self):
        return dict(
            blocked=self.blocked, pixels=int(self.blue.sum()), span=np.ptp(self.xy, axis=0).tolist()
        )


def _surface(frame):
    depth = np.asarray(frame.depth)
    if depth.ndim != 2 or not np.isfinite(depth).all() or not np.any(depth > 0):
        raise ValueError("missing depth")
    v, u = np.indices(depth.shape)
    rays = np.stack((u + 0.5, v + 0.5, np.ones_like(depth)), -1) @ np.linalg.inv(frame.K).T
    xyz = rays * depth[..., None] @ frame.T[:3, :3].T + frame.T[:3, 3]
    r, g, b = np.moveaxis(frame.rgb.astype(float), -1, 0)
    pixels = (b > 100) & (b > 1.7 * r) & (b > 1.5 * g)
    near = pixels & (depth > 0) & (np.abs(xyz[:, :, 2]) < 0.01)
    return near, xyz


def marker(frame):
    blue, xyz = _surface(frame)
    v, u = np.nonzero(blue)
    h, w = blue.shape
    if len(u) < 30:
        raise ValueError("missing target surface")
    if not (0 < v.min() <= v.max() < h - 1 and 0 < u.min() <= u.max() < w - 1):
        raise ValueError("image-clipped marker")
    if ndimage.label(blue)[1] != 1 or np.any(ndimage.binary_fill_holes(blue) != blue):
        raise ValueError("ambiguous or fragmented marker")
    z = xyz[..., 2]
    surface = float(np.median(z[blue]))
    if not 0.001 <= surface < 0.01:
        raise ValueError("unverified marker plane")
    front = z > surface + 0.01
    blocked = {}
    for axis, offset, name in ((0, 1, "up"), (0, -1, "down"), (1, 1, "left"), (1, -1, "right")):
        outside = np.roll(blue, -offset, axis=axis) & ~blue
        if np.any((frame.depth <= 0) & outside):
            raise ValueError("unobserved edge depth")
        blocked[name] = int(np.count_nonzero(outside & front))
    xy = xyz[blue, :2]
    if not any(blocked.values()):
        if np.min(np.ptp(xy, axis=0)) < 0.02:
            raise ValueError("insufficient surface extent")
        # The registered visual zone is a rectangle. No truth dimensions enter the fit.
        region = blue[v.min() : v.max() + 1, u.min() : u.max() + 1]
        if np.mean(region) < 0.94 or not region[1:-1, 1:-1].all():
            raise ValueError("incomplete marker interior")
    return Marker(blue, front, xy, blocked, frame.K, frame.T, frame.rgb, xyz)


def compare_views(prior, current):
    """Compare in both directions in the same stationary, calibrated camera."""
    if (
        prior.blue.shape != current.blue.shape
        or not np.array_equal(prior.K, current.K)
        or not np.array_equal(prior.T, current.T)
    ):
        raise ValueError("different calibration within episode")
    for a, b in ((prior, current), (current, prior)):
        # Revealed points must have been occluded, never previously bare tabletop.
        unexplained = a.blue & ~(b.blue | b.front)
        if unexplained.any():
            raise ValueError("inconsistent marker observations")


def _source(frame):
    return locate_block_geometry(frame.rgb, frame.depth, frame.K, frame.T)


def _candidate_poses(bot, first, source):
    base = np.array(bot.capability.base_xy, dtype=float)
    p = bot.p
    radius = np.linalg.norm(p[:2] - base)
    if not np.isfinite(radius) or radius < 0.1:
        raise ValueError("no safe viewing arc")
    outward = (p[:2] - base) / radius
    side = np.array([-outward[1], outward[0]])
    shoulder = np.r_[base, max(0.24, p[2])]
    source_top = np.r_[source["center"][:2], source["top_z"]]
    rays = [source_top, *(np.r_[point, 0.0] for point in first.xy[:: max(1, len(first.xy) // 12)])]
    sweep_radius = np.linalg.norm(bot.capability.tool_envelope_m[:2])
    candidates = []
    for sign in (1.0, -1.0):
        choices = []
        for angle in np.deg2rad([22.0, 30.0, 38.0]):
            for factor in (0.72, 0.82):
                direction = np.cos(angle) * outward + np.sin(angle) * sign * side
                xy = base + radius * factor * direction
                goal = np.r_[xy, max(p[2], source["top_z"] + 0.12)]
                gap = (
                    min(
                        _segment_to_segment_distance(shoulder, goal, first.T[:3, 3], anchor)
                        for anchor in rays
                    )
                    - sweep_radius
                )
                if gap > 0.01:
                    choices.append((gap - 0.15 * np.linalg.norm(goal - p), goal))
        if choices:
            candidates.append(max(choices, key=lambda pair: pair[0]))
    return [goal for _, goal in sorted(candidates, key=lambda pair: -pair[0])]


def _clear_view(bot, goal, floor, budget_end):
    for _ in range(175):
        if (
            not np.isfinite(bot.p).all()
            or not 0.75 <= bot.width <= 1.1
            or bot.p[2] < floor
            or bot.steps >= budget_end
        ):
            raise ValueError("open-hand movement unavailable")
        if np.linalg.norm(goal - bot.p) < 0.004:
            for _ in range(3):
                if bot.steps >= budget_end or bot.width < 0.75 or bot.p[2] < floor:
                    raise ValueError("empty-hand clearance lost")
                bot.move(bot.q, 1.0)
            if bot.width < 0.75 or bot.p[2] < floor:
                raise ValueError("empty-hand clearance lost")
            return
        q = bot.goal(goal)
        if q is None:
            raise ValueError("viewpoint unreachable")
        bot.move(q, 1.0)
    raise ValueError("viewpoint not attained")


def bind_target(bot):
    initial = bot.observe()
    first = marker(initial)
    source = _source(initial)
    first_step = bot.steps
    log = bot.public_measurements
    log["opening_marker"] = first.evidence()
    log["source_before"] = source["center"].tolist()
    log["sightline_moves"] = []
    history = [first]
    if any(first.blocked.values()):
        for pose in _candidate_poses(bot, first, source):
            move = dict(start=bot.steps, goal=pose.tolist())
            log["sightline_moves"].append(move)
            _clear_view(bot, pose, source["top_z"] + 0.08, first_step + 360)
            frame = bot.observe()
            observed = marker(frame)
            latest = _source(frame)
            move.update(stop=bot.steps, observation=observed.evidence())
            if np.linalg.norm(latest["center"] - source["center"]) > 0.01:
                raise ValueError("source changed before grasp")
            for previous in history:
                compare_views(previous, observed)
            history.append(observed)
            if not any(observed.blocked.values()):
                break
    complete = history[-1]
    center = complete.center()
    confirm = bot.observe()
    repeat = marker(confirm)
    compare_views(complete, repeat)
    second = repeat.center()
    if (
        np.linalg.norm(center - second) > 0.005
        or np.linalg.norm(_source(confirm)["center"] - source["center"]) > 0.01
    ):
        raise ValueError("unstable public observations")
    bot.target_zone = second
    bot.half_height = source["half_height_m"]
    log.update(
        target=second.tolist(),
        resolved_marker=repeat.evidence(),
        survey_ticks=bot.steps - first_step,
    )
    return repeat


def _run(mask):
    return max((len(list(points)) for active, points in groupby(mask) if active), default=0)


def _red_surface(rgb, xyz):
    r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
    red = (r >= 15) & (r > 1.7 * g) & (r > 1.7 * b) & (np.abs(g - b) <= 3)
    if ndimage.label(red, np.ones((3, 3)))[1] != 1:
        raise ValueError("red identity")
    high = red & (xyz[..., 2] > 0.020) & (r > 90)
    if high.sum() < 30:
        raise ValueError("red support")
    height = float(np.median(xyz[high, 2]))
    top = red & (np.abs(xyz[..., 2] - height) <= 0.002)
    median = np.median(rgb[top], axis=0)
    lit = top & (r >= 0.90 * median[0])
    if lit.sum() < 30:
        raise ValueError("bright red top")
    return red, height, top, lit, median


@dataclass
class Square:
    center: np.ndarray
    rotation: np.ndarray
    radius: np.ndarray
    pitch: float
    height: float
    edge_runs: list[int]

    @property
    def width(self):
        return 2 * self.radius * self.pitch


def _fit(frame, height, top):
    """An edge sample cannot act as a vertex of the fitted core."""
    if (
        not np.allclose(frame.T[:3, 2], [0, 0, -1], atol=1e-5)
        or not np.isclose(frame.K[0, 0], frame.K[1, 1])
        or frame.K[0, 0] <= 0
    ):
        raise ValueError("camera outside calibration")
    if np.any(ndimage.binary_fill_holes(top) != top):
        raise ValueError("hole in red top")
    core = ndimage.binary_erosion(top, np.ones((5, 5)))
    if core.sum() < 30 or ndimage.label(core)[1] != 1:
        raise ValueError("fragmented red core")
    y, x = np.nonzero(core)
    c, s, theta = cv2.minAreaRect(np.column_stack((x, y)).astype(np.float32))
    cs, sn = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    rotation = np.array([[cs, -sn], [sn, cs]])
    radius = np.array(s) / 2 + 2 * (abs(cs) + abs(sn)) + 0.5
    pitch = (frame.T[2, 3] - height) / frame.K[0, 0]
    y, x = np.nonzero(top)
    uv = (np.column_stack((x, y)) - c) @ rotation
    runs = []
    for axis, sign in ((0, 1), (1, 1), (0, -1), (1, -1)):
        along = np.rint(uv[abs(uv[:, axis] * sign - radius[axis]) <= 1.5, 1 - axis]).astype(int)
        runs.append(_run(np.isin(np.arange(-int(radius.max()), int(radius.max()) + 1), along)))
    if min(runs) < 3:
        raise ValueError("missing red edge")
    return Square(np.array(c), rotation, radius, pitch, height, runs)


def _project(frame, xyz, top, before, after):
    """Use source width and the opposite edge to predict each edge, including every red top pixel."""
    pitch = after.pitch
    source_width = float(before.width.mean()) / pitch
    if np.max(abs(2 * after.radius - source_width)) > 2:
        raise ValueError("changed width")
    i, j = np.indices(top.shape)
    uv = np.stack((j, i), axis=-1)
    k = frame.K[:2, 2] - 0.5
    local = (uv - after.center) @ after.rotation
    rel = abs(local) - after.radius
    top_d = np.max(rel, axis=-1)
    cross = np.max(abs(local) + after.radius - source_width, axis=-1)
    if np.max(top_d[top]) > 0.5 or np.max(cross[top]) > 2 or np.any((top_d < -1) & ~top):
        raise ValueError("top violates independent outline")
    actual = (uv - k) * (1 - (xyz[..., 2:3] - after.height) / (frame.T[2, 3] - after.height)) + k
    measured = (actual - after.center) @ after.rotation
    camera = (k - after.center) @ after.rotation
    faces = []
    for axis, sign in ((0, 1), (1, 1), (0, -1), (1, -1)):
        along = abs(measured[..., 1 - axis]) <= after.radius[1 - axis] + 1.5
        near = abs(measured[..., axis] * sign - after.radius[axis]) <= 1.5
        faces.append(along & near & (camera[axis] * sign > after.radius[axis]))
    return np.stack(faces), np.abs(top_d) <= 1.5, float(np.max(cross[top]))


def _direct_runs(direct, xyz):
    runs = []
    for axis in (0, 1):
        start = direct & np.roll(direct, -1, axis) & np.roll(direct, -2, axis)
        runs.append(np.stack([np.roll(xyz[..., :2], -k, axis)[start] for k in range(3)], axis=1))
    return np.concatenate(runs, axis=0)


def _position(frame, pixel, z, pixel_range, dz):
    """XY interval for pixel quantization and measured depth error, in table coordinates."""
    inv = np.linalg.inv(frame.K)

    def point(uv, height):
        ray = frame.T[:3, :3] @ inv @ np.r_[uv + 0.5, 1.0]
        if ray[2] >= 0:
            raise ValueError("invalid camera ray")
        return (frame.T[:3, 3] + ray * ((height - frame.T[2, 3]) / ray[2]))[:2]

    center = point(pixel, z)
    radius = max(
        np.linalg.norm(point(pixel + np.array([a, b]) * pixel_range, z + c * dz) - center)
        for a in (-1, 1)
        for b in (-1, 1)
        for c in (-1, 1)
    )
    if not np.isfinite(radius) or radius > 0.010:
        raise ValueError("insufficient localization precision")
    return center, float(radius)


def _boundary(frame, area, direct, xyz, visible):
    """Measure all four sides from currently exposed interior/exterior ray pairs."""
    if not direct.any():
        raise ValueError("target not visible")
    z = float(np.median(xyz[..., 2][direct]))
    if not 0.001 <= z < 0.010:
        raise ValueError("unverified target height")
    outside = (~visible) & (frame.depth > 0) & (xyz[..., 2] <= z + 0.010)
    v, u = np.nonzero(direct)
    runs = []
    for axis, border, sign in (
        (0, v.min(), -1),
        (0, v.max(), 1),
        (1, u.min(), -1),
        (1, u.max(), 1),
    ):
        line = np.take(direct, border, axis=axis)
        neighbor = np.take(outside & ~area, border + sign, axis=axis)
        runs.append(_run(line & neighbor))
    if min(runs) < 3 or direct.sum() < 30:
        raise ValueError("insufficient exposed edges")
    center, radius = _position(
        frame, np.array([(u.min() + u.max()) * 0.5, (v.min() + v.max()) * 0.5]), z, 1.5, 0.001
    )
    return center, radius, runs


def pregrasp_reference(frame, bound):
    """Revalidate the current empty-hand observation before the first grasp command."""
    current = marker(frame)
    compare_views(bound, current)
    center = current.center()
    if (
        not np.array_equal(current.blue, bound.blue)
        or np.max(abs(current.rgb[current.blue].astype(float) - bound.rgb[current.blue])) > 2.0
        or np.max(abs(current.xyz[current.blue, 2] - bound.xyz[current.blue, 2])) > 0.001
    ):
        raise ValueError("changed marker before grasp")
    estimate, uncertainty, runs = _boundary(
        frame, current.blue, current.blue, current.xyz, current.blue
    )
    _, old_h, old_top, _, old_c = _red_surface(bound.rgb, bound.xyz)
    _, h, top, _, color = _red_surface(current.rgb, current.xyz)
    old = _fit(frame, old_h, old_top)
    observed = _fit(frame, h, top)
    source, source_radius = _position(frame, observed.center, h, 2.0, 0.002)
    earlier, _ = _position(frame, old.center, old_h, 2.0, 0.002)
    if (
        abs(h - old_h) > 0.010
        or np.max(abs(color - old_c)) > 20
        or not np.array_equal(top, old_top)
        or np.linalg.norm(source - earlier) + source_radius > 0.010
        or np.linalg.norm(source - _source(frame)["center"][:2]) + source_radius > 0.010
        or np.linalg.norm(estimate - center[:2]) + uncertainty > 0.010
    ):
        raise ValueError("unstable source or target")
    return dict(
        source=source.tolist(),
        source_radius=source_radius,
        target=estimate.tolist(),
        target_radius=uncertainty,
        edge_runs=runs,
    )


def _possible_edge(base, observed, light, reference, plane, high, side):
    """A contradiction test only. Feasible mixed rays contribute no localization samples."""
    for lit in range(4):
        if lit and light is None:
            continue
        for dark in range(4 - lit):
            if not lit + dark:
                continue
            if plane:
                if lit + dark > 2 and dark != 3:
                    continue
            elif not ((high and lit) or (side and dark)):
                continue
            prediction = base * (4 - lit - dark)
            if lit:
                prediction += lit * light
            residual = 4 * observed - prediction
            if not dark:
                if abs(residual).max() <= 8.0:
                    return True
                continue
            # Feasibility of the already calibrated material intervals. No dark
            # color is fitted, stored or used as an observation of the object.
            lo = np.maximum((residual - 8.0) / dark, [15.0, 0.0, 0.0])
            hi = np.minimum((residual + 8.0) / dark, [reference[0] * 0.25, 255.0, 255.0])
            hi[1:] = np.minimum(hi[1:], hi[0] / 1.7)
            if np.all(lo <= hi) and lo[1] <= hi[2] + 3 and lo[2] <= hi[1] + 3:
                return True
    return False


def _foreground_edge(i, j, before, after, bright, rgb, base, z, z0):
    """A mixed ray may be *occluded*, never a new vote for the unseen marker."""
    if abs(z[i,j] - after.height) > .001 or z[i,j] - z0[i,j] < .010:
        return False
    uv = (np.array([j,i]) - after.center) @ after.rotation
    if np.max(abs(uv) - after.radius) > .5 or np.max(abs(uv) + after.radius - before.width.mean()/after.pitch) > 2:
        return False
    # Exclude the sample under test. Its colour and depth cannot establish
    # a new edge or the identity of the cuboid behind that edge.
    steps = np.arange(1,4)
    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
        r, c = i+dy*steps, j+dx*steps
        if not (0 <= r[-1] < z.shape[0] and 0 <= c[-1] < z.shape[1]):
            continue
        if not np.all(bright[r,c]) or np.max(abs(z[r,c]-after.height)) > .001:
            continue
        distance = abs((np.array([c[-1],r[-1]])-after.center) @ after.rotation)
        if np.any(distance >= after.radius-1):
            continue
        red = np.median(rgb[r,c],axis=0)
        for n in (1,2,3):
            if np.max(abs((base*(4-n) + red*n)/4 - rgb[i,j])) <= 2:
                return True
    return False


def _side_transition(i,j,direct,face,red,rgb,old,z,z0,top):
    """Require opposite, directly measured background and foreground neighbours."""
    if abs(z[i,j]-z0[i,j])>.001 or not (0<i<z.shape[0]-1 and 0<j<z.shape[1]-1):
        return False
    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
        adj=(i+dy,j+dx)
        if (not direct[i-dy,j-dx] or not face[adj] or not red[adj]
                or not z0[i,j]+.010 <= z[adj] < top-.002):
            continue
        if any(np.max(abs((old*(4-n)+n*rgb[adj])/4-rgb[i,j]))<=2 for n in (1,2)):
            return True
    return False


def _inverted_depth(i,j,direct,red,side,faces,depth,z):
    """Check an apparent height reversal against the independently projected sloping face."""
    if not (0<i<z.shape[0]-1 and 0<j<z.shape[1]-1):
        return True
    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
        adj=(i+dy,j+dx)
        if not (direct[i-dy,j-dx] and red[adj] and side[adj] and z[i,j]>z[adj]+.001):
            continue
        far=(i+2*dy,j+2*dx)
        if (not (0<=far[0]<z.shape[0] and 0<=far[1]<z.shape[1])
                or not red[far] or not side[far]
                or not np.any(faces[:,i,j] & faces[:,adj[0],adj[1]] & faces[:,far[0],far[1]])):
            return True
        samples = np.array([depth[i,j],depth[adj],depth[far]],float)
        if not np.isfinite(samples).all() or min(samples)<=0:
            return True
        predicted = 2/samples[1]-1/samples[2]
        if predicted<=0 or abs(1/predicted-samples[0])>.001:
            return True
    return False


def release_evidence(frame, bound, *, detailed=False):
    result = dict(confirmed=False, reason="missing evidence")
    if (
        bound.rgb is None
        or bound.xyz is None
        or frame.rgb.shape != bound.rgb.shape
        or not np.array_equal(frame.K, bound.K)
        or not np.array_equal(frame.T, bound.T)
    ):
        return result
    try:
        visible, xyz = _surface(frame)
        bound.center()
        _, h0, old_top, _, old_color = _red_surface(bound.rgb, bound.xyz)
        red, h, top, lit, color = _red_surface(frame.rgb, xyz)
        old = locate_block_geometry(
            bound.rgb, (bound.xyz - bound.T[:3, 3]) @ bound.T[:3, 2], bound.K, bound.T
        )
        new = _source(frame)
        before = _fit(frame, h0, old_top)
        after = _fit(frame, h, top)
        faces, top_edge, excess = _project(frame, xyz, top, before, after)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(result, reason=str(exc))
    if (
        abs(h0 - h) > 0.010
        or np.max(abs(color - old_color)) > 20
        or np.max(abs(np.subtract(new["span_xy_m"], old["span_xy_m"]))) > 0.018
    ):
        return dict(result, reason="source changed")
    area = bound.blue
    z, z0 = xyz[..., 2], bound.xyz[..., 2]
    plane = abs(z - z0) <= 0.001
    rgb = frame.rgb.astype(float)
    direct = area & visible & plane & (np.max(abs(rgb - bound.rgb), axis=2) <= 2.0)
    try:
        target, target_radius, runs = _boundary(frame, area, direct, xyz, visible)
        end, end_radius = _position(frame, after.center, h, 2.0, 0.002)
        start, start_radius = _position(frame, before.center, h0, 2.0, 0.002)
    except ValueError as exc:
        return dict(result, reason=str(exc))
    upper = float(np.linalg.norm(target - end) + target_radius + end_radius)
    result.update(
        target=target.tolist(),
        target_radius=target_radius,
        end=end.tolist(),
        end_radius=end_radius,
        start=start.tolist(),
        start_radius=start_radius,
        placement_upper=upper,
    )
    if (
        np.linalg.norm(old["center"][:2] - start) + start_radius > 0.010
        or np.linalg.norm(new["center"][:2] - end) + end_radius > 0.010
        or np.linalg.norm(target - bound.center()[:2]) + target_radius > 0.010
        or upper >= 0.035
    ):
        return dict(result, reason="position interval outside tolerance")
    result.update(
        direct=int(direct.sum()),
        edge_runs=runs,
        red_runs=after.edge_runs,
        source_width=before.width.tolist(),
        end_width=after.width.tolist(),
        cross_prediction_max=excess,
        new_blue=int((visible & ~area).sum()),
        region=int(area.sum()),
    )
    if result["new_blue"] or not np.all(frame.depth[area] > 0):
        return dict(result, reason="new blue or missing depth")
    if min(runs) < 3 or result["direct"] < 30:
        return dict(result, reason="insufficient direct support")
    side = np.any(faces, axis=0) & (z >= z0 - 0.001) & (z < h - 0.002)
    if np.any(red & ~top & ~side & area):
        return dict(result, reason="red outside projected side")
    direct_runs = _direct_runs(direct, bound.xyz)
    counts = Counter(direct=result["direct"], foreground=int((area & top).sum()))
    points = []
    for i, j in np.argwhere(area & ~direct & ~top):
        kind, ev = "unexplained", {}
        patch = np.s_[i - 1 : i + 2, j - 1 : j + 2]
        if red[i, j] and side[i, j]:
            if not plane[i, j]:
                kind = "side"
            else:
                matching = np.max(abs(rgb[patch] - rgb[i, j]), axis=-1) <= 2
                rising = red[patch] & matching & (z[patch] > z[i, j] + 0.001) & side[patch]
                if rising.sum() >= 2:
                    kind = "side_foot"
        elif (
            red[patch].any()
            and z[i, j] >= z0[i, j] - 0.001
            and (top_edge[i, j] or side[i, j] or faces[:, i, j].any())
        ):
            delta = direct_runs - bound.xyz[i, j, :2]
            support = int(np.sum(np.all(np.einsum("ijk,ijk->ij", delta, delta) <= 0.01**2, axis=1)))
            if support:
                bright = rgb[patch][lit[patch]]
                light = np.median(bright, axis=0) if len(bright) and top_edge[i, j] else None
                possible = _possible_edge(
                    bound.rgb[i, j].astype(float),
                    rgb[i, j],
                    light,
                    color,
                    bool(plane[i, j]),
                    abs(z[i, j] - h) <= 0.002,
                    bool(side[i, j]),
                )
                if possible:
                    kind = "uncertain_boundary"
                    ev = dict(support_runs=support)
            elif top_edge[i, j] and _foreground_edge(
                i, j, before, after, lit, rgb, bound.rgb[i,j].astype(float), z, z0
            ):
                kind = "occluded_boundary"
                ev = dict(support_runs=0)
        if kind=="uncertain_boundary" and side[i,j] and _inverted_depth(i,j,direct,red,side,faces,frame.depth,z):
            kind="unexplained"
            ev=dict(reason="inverted foreground depth")
        if (kind == "unexplained" and plane[i,j] and _side_transition(
                i,j,direct,side,red,rgb,bound.rgb[i,j].astype(float),z,z0,h)):
            delta = direct_runs - bound.xyz[i,j,:2]
            support = int(np.sum(np.all(np.einsum("ijk,ijk->ij",delta,delta) <= .01**2,axis=1)))
            if support:
                kind = "mixed_side_boundary"
                ev = dict(support_runs=support)
        counts[kind] += 1
        if detailed:
            points.append(dict(pixel=[int(i), int(j)], layer=kind, **ev))
    result.update(
        counts=dict(counts),
        confirmed=not counts["unexplained"],
        reason="unexplained pixels" if counts["unexplained"] else "verified",
    )
    if detailed:
        result["points"] = points
    return result


def release_matches(frame, bound):
    return release_evidence(frame, bound)["confirmed"]
