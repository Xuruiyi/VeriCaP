"""Reacquire ambiguous place settings after a fresh, settled RGB-D view."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .bowls_vision import (
    Rim,
    _circle,
    _cookies,
    _groups,
    _hsv,
    _ramekin,
    _red,
    _table_center,
    _workspace,
    choose_bowl,
    find_plate,
    fit_rim,
    rims,
)
from .motion import HIGH, LOW, cartesian_path, down, release_for_retreat


def _band(frame, mask, radius, width, minimum):
    """A fixed-radius robust fit separates touching circles and packaging.

    Projected colours can be connected in the image while the contour
    occupies only a subset. Require both support and angular coverage.
    """
    options = []
    for p in _groups(frame, mask, 1, minimum):
        xy = p[:, :2]
        start, _ = _circle(xy)
        fit = least_squares(
            lambda c: np.linalg.norm(xy - c, axis=1) - radius,
            start,
            loss="soft_l1",
            f_scale=width / 3,
        )
        good = abs(fit.fun) <= width
        if not fit.success or good.sum() < minimum:
            continue
        x, y = (xy[good] - fit.x).T
        bins = np.histogram(np.arctan2(y, x), bins=16, range=(-np.pi, np.pi))[0]
        if np.count_nonzero(bins >= 3) < 9:
            continue
        options.append((good.sum(), np.r_[fit.x, np.median(p[good, 2])]))
    return max(options, key=lambda item: item[0])[1] if options else None


def red_bands(frame):
    return _band(frame, _red(frame) & (frame.xyz[:, :, 2] < 0.035), 0.058, 0.011, 500)


def unpainted_surface(frame):
    """Fit the outer silhouette and exposed foot of an overturned plate.

    Require a full circular outline and a level central support. Ignore
    ordinary red bands, clutter and smaller porcelain vessels.
    """
    _, s, v = _hsv(frame)
    z = frame.xyz[:, :, 2]
    mask = _workspace(frame) & (s < 36) & (v > 70) & (z > -0.009) & (z < 0.025)
    plates = []
    for points in _groups(frame, mask, 3, 600):
        xy = points[:, :2]
        low, high = np.quantile(xy, [0.005, 0.995], axis=0)
        if np.any(high - low < 0.104) or np.any(high - low > 0.156):
            continue
        center = (low + high) / 2
        # Fit the outer envelope with equal weights for near and far sides.
        for _ in range(2):
            x, y = (xy - center).T
            radius = np.hypot(x, y)
            angles = np.floor((np.arctan2(y, x) + np.pi) * (16 / np.pi)).astype(int) % 32
            edge = []
            for group in range(32):
                ids = np.flatnonzero(angles == group)
                if len(ids) >= 8:
                    edge.append(xy[ids[np.argmax(radius[ids])]])
            if len(edge) < 28:
                break
            center, radial = _circle(np.asarray(edge))
        else:
            if not 0.055 < np.median(radial) < 0.078 or np.std(radial) > 0.005:
                continue
            distance = np.linalg.norm(xy - center, axis=1)
            inner = points[distance < 0.029, 2]
            outer = points[distance > 0.82 * np.median(radial), 2]
            if len(inner) < 80 or len(outer) < 80:
                continue
            height = np.median(inner)
            if (
                0.0 < height < 0.019
                and np.std(inner) < 0.0025
                and np.median(outer) < height - 0.002
            ):
                plates.append(np.r_[center, height])
    return plates[0] if len(plates) == 1 else None


def plate_surface(frame):
    """Fit tilted red bands in their own plane when a flat fit fails."""
    plate = find_plate(frame)
    if plate is None:
        plate = red_bands(frame)
    if plate is not None:
        return plate
    candidates = []
    for points in _groups(frame, _red(frame), 1, 500):
        mean = points.mean(axis=0)
        axes = np.linalg.eigh(np.cov(points.T))[1]
        local = (points - mean) @ axes
        center, r = _circle(local[:, 1:])
        visible = (abs(r - 0.058) < 0.011) & (abs(local[:, 0]) < 0.010)
        if visible.mean() < 0.84 or visible.sum() < 500:
            continue
        x, y = (local[visible, 1:] - center).T
        if np.count_nonzero(np.histogram(np.arctan2(y, x), 16, (-np.pi, np.pi))[0] > 4) >= 12:
            candidates.append(mean + axes[:, 1:] @ center)
    if not candidates:
        return unpainted_surface(frame)
    return candidates[0] if len(candidates) == 1 else None


def porcelain(frame):
    _, s, v = _hsv(frame)
    mask = (s < 30) & (v > 90) & (abs(frame.xyz[:, :, 2] - 0.03) < 0.004)
    return _band(frame, mask & _workspace(frame), 0.0422, 0.0025, 90)


def fit_side(points):
    """A steep lip needs a 3-D circle with a reliably oriented plane."""
    if len(points) < 28 or np.ptp(points[:, 2]) < 0.045:
        return None
    mean = points.mean(axis=0)
    basis = np.linalg.eigh(np.cov(points.T))[1]
    normal = basis[:, 0] * np.sign(basis[2, 0])
    if not 0.0 < normal[2] < 0.75:
        return None
    local = (points - mean) @ basis
    center, r = _circle(local[:, 1:])
    if np.std(local[:, 0]) > 0.002 or np.std(r) > 0.0025 or not 0.051 < np.median(r) < 0.0585:
        return None
    if len(points) < 45:
        # A foreshortened gold rim may expose only a thin arc. Reject
        # small samples unless curvature, planarity and span agree.
        chord = np.linalg.norm(np.ptp(local[:, 1:], axis=0))
        if np.std(local[:, 0]) > 0.001 or np.std(r) > 0.0009 or chord < 0.068:
            return None
    return Rim(mean + basis[:, 1:] @ center, normal, float(np.median(r)))


def orient_lip(frame, rim):
    """Resolve the sign of a steep plane from the silver wall behind its lip."""
    if rim.normal[2] >= 0.35:
        return rim
    _, saturation, value = _hsv(frame)
    mask = (saturation < 25) & (value > 29) & (value < 211) & (frame.xyz[:, :, 2] > 0.006)
    delta = frame.xyz[mask] - rim.center
    axial = delta @ rim.normal
    radial = np.linalg.norm(delta - axial[:, None] * rim.normal, axis=1)
    wall = (
        (abs(axial) > 0.009)
        & (abs(axial) < 0.044)
        & (abs(radial - (rim.radius - 0.46 * abs(axial))) < 0.007)
    )
    front = np.count_nonzero(wall & (axial > 0))
    back = np.count_nonzero(wall & (axial < 0))
    if front > max(80, 2 * back):
        return Rim(rim.center, -rim.normal, rim.radius)
    return rim


def _tangent_pair(points):
    """Two touching upright rims may remain connected at any useful scale."""
    if len(points) < 120:
        return []
    xy = points[:, :2]
    direction = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    low, high = np.quantile(xy @ direction, [0.005, 0.995])
    if not 0.195 < high - low < 0.245 or np.ptp(points[:, 2]) > 0.014:
        return []
    # Bisect in the plane, then fit the contours separately and
    # reassign points by radial residual rather than an image gap.
    labels = xy @ direction > (low + high) / 2
    for _ in range(2):
        choices = []
        for side in [False, True]:
            part = points[labels == side]
            rim = fit_rim(part)
            if rim is None or rim.normal[2] < 0.985:
                return []
            x, y = (part[:, :2] - rim.center[:2]).T
            bins = np.histogram(np.arctan2(y, x), 16, (-np.pi, np.pi))[0]
            if np.count_nonzero(bins >= 2) < 10:
                return []
            choices.append(rim)
        errors = [abs(np.linalg.norm(xy - r.center[:2], axis=1) - r.radius) for r in choices]
        labels = errors[1] < errors[0]
    separation = np.linalg.norm(choices[0].center - choices[1].center)
    if separation < 0.92 * sum(r.radius for r in choices):
        return []
    return choices


def split_rims(frame):
    """Separate lip arcs in 3-D, splitting narrower gaps only if needed."""
    h, s, v = _hsv(frame)
    mask = (h >= 23) & (h <= 40) & (s > 26) & (v > 90)
    points = frame.xyz[mask & _workspace(frame) & (frame.xyz[:, :, 2] > 0.012)]
    if len(points) < 26:
        return []
    tree = cKDTree(points)
    result = []
    for spacing in (0.010, 0.005, 0.0025):
        graph = tree.sparse_distance_matrix(tree, spacing, output_type="coo_matrix")
        groups, labels = connected_components(graph, directed=False)
        for i in range(groups):
            cluster = points[labels == i]
            rim = fit_rim(cluster) or fit_side(cluster)
            if rim is None or any(np.linalg.norm(b.center - rim.center) < 0.04 for b in result):
                continue
            if spacing < 0.010:
                # Refit the whole contour after a partial arc supplies the centre.
                near = abs(np.linalg.norm(points - rim.center, axis=1) - rim.radius) < 0.004
                near &= abs((points - rim.center) @ rim.normal) < 0.004
                rim = fit_rim(points[near]) or fit_side(points[near]) or rim
            result.append(rim)
        if len(result) >= 2:
            break
    if len(result) < 2:
        recovered = _tangent_pair(points)
        if recovered:
            return recovered
    return result


def between(candidates, plate, other):
    """Use the segment, not only the distance to its midpoint."""
    axis = plate[:2] - other[:2]
    length = np.linalg.norm(axis)
    if length < 0.12:
        return None
    axis = axis / length
    matches = []
    for rim in candidates:
        delta = rim.center[:2] - other[:2]
        along = delta @ axis
        distance = np.linalg.norm(delta - axis * along)
        if 0.02 <= along <= length - 0.02 and distance < 0.09:
            matches.append(rim)
    return matches[0] if len(matches) == 1 else None


def peripheral_lips(frame):
    """Read a partial gold arc beyond the action crop as a protected landmark."""
    x, y, z = frame.xyz.transpose(2, 0, 1)
    hue, sat, value = _hsv(frame)
    mask = (
        (hue >= 23)
        & (hue <= 40)
        & (sat > 26)
        & (value > 90)
        & (abs(y) > 0.40)
        & (x > 0.16)
        & (x < 0.99)
        & (z > 0.023)
        & (z < 0.053)
    )
    for points in _groups(frame, mask, 5, 55):
        lip = fit_rim(points)
        if lip is None or lip.normal[2] < 0.97:
            continue
        distance = (x - lip.center[0]) ** 2 + (y - lip.center[1]) ** 2
        table = (distance > 0.060**2) & (distance < 0.095**2) & (abs(z + 0.012) < 0.003)
        if table.sum() >= 120:
            yield lip


def _outer_rim(frame, visible=()):
    """Keep the outer landmark in view even if it crosses the action crop."""
    if len(visible) == 2:
        inside, outside = sorted(visible, key=lambda r: abs(r.center[1]))
        if abs(outside.center[1]) - abs(inside.center[1]) > 3 * outside.radius:
            return outside
    x, y, z = frame.xyz.transpose(2, 0, 1)
    hue, sat, value = _hsv(frame)
    mask = (
        (hue >= 23)
        & (hue <= 40)
        & (sat > 26)
        & (value > 90)
        & (abs(y) > 0.34)
        & (x > 0.16)
        & (x < 0.99)
        & (z > 0.002)
        & (z < 0.14)
    )
    seen = []
    for points in _groups(frame, mask, 4, 28):
        rim = fit_rim(points) or fit_side(points)
        if rim is None or abs(rim.center[1]) < 0.35:
            continue
        coverage = (points - rim.center) @ rim.normal
        if np.mean(abs(coverage) < 0.004) >= 0.85:
            seen.append(orient_lip(frame, rim))
    return seen[0] if len(seen) == 1 else None


def _guard_rolled(previous, current):
    """A later still view must not erase a large observed change of tilt."""
    if previous is None or current is None:
        return False
    return (
        np.linalg.norm(previous.center - current.center) < 0.12
        and abs(previous.radius - current.radius) < 0.004
        and previous.normal @ current.normal < np.cos(np.radians(14))
    )


def detections(frame, guard=None):
    plate = plate_surface(frame)
    candidates = rims(frame)
    if len(candidates) < 2:
        for rim in split_rims(frame):
            if all(np.linalg.norm(other.center - rim.center) > 0.04 for other in candidates):
                candidates.append(rim)
    if len(candidates) < 2 and guard in {"by_plate", "by_ramekin"}:
        for rim in peripheral_lips(frame):
            if all(np.linalg.norm(other.center - rim.center) > 0.04 for other in candidates):
                candidates.append(rim)
    return plate, [orient_lip(frame, rim) for rim in candidates]


def _small_dish(frame):
    reference = _ramekin(frame)
    return porcelain(frame) if reference is None else reference


def _matches_anchor(frame, bowl, role, plate):
    """Verify the *other* bowl independently, before approaching the target."""
    z = bowl.center[2]
    if role == "cabinet":
        return 0.235 < z < 0.30
    if role == "stove":
        return 0.055 < z < 0.09
    if role in ("on_cookies", "by_cookies"):
        anchor = _cookies(frame, plate)
    elif role == "by_ramekin":
        anchor = _small_dish(frame)
    elif role == "by_plate":
        anchor = plate
    else:
        raise ValueError("unknown protected landmark")
    if anchor is None:
        return False
    delta = bowl.center[:2] - anchor[:2]
    distance = np.linalg.norm(delta)
    if role == "on_cookies":
        return 0.045 < z < 0.08 and distance < 0.085
    if role == "by_plate":
        center = _table_center(frame)
        beyond_plate = (
            abs(bowl.center[1]) > 0.40 and abs(delta[0]) < 0.12 and delta[1] * plate[1] > 0
        )
        return (
            center is not None
            and np.linalg.norm(bowl.center[:2] - center) > 0.18
            and 0.022 < z < 0.052
            and (0.07 < distance < 0.27 or beyond_plate)
        )
    if role == "by_ramekin":
        direction = plate[:2] - anchor[:2]
        along = delta @ direction / max(0.01, np.linalg.norm(direction))
        # A bowl lying along the plate-to-dish segment is a possible target.
        if abs(along) > 0.09 or np.linalg.norm(delta) ** 2 - along**2 < 0.07**2:
            return False
    return 0.022 < z < 0.052 and 0.07 < distance < 0.215


def _same_rim(a, b, tolerance=0.006):
    return bool(np.linalg.norm(a.center - b.center) < tolerance and a.normal @ b.normal > 0.993)


def _separate_landmarks(bowl, partner, plate, dish):
    """Accept a wider gap only when both relative assignments agree."""
    if dish is None or min(bowl.normal[2], partner.normal[2]) < 0.98:
        return False
    a, b = bowl.center[:2], partner.center[:2]
    p, d = plate[:2], dish[:2]
    gap = np.linalg.norm(p - d)
    margin = min(bowl.radius, partner.radius) * 0.5
    return (
        0.025 < bowl.center[2] < 0.05
        and np.linalg.norm(a - p) < gap
        and np.linalg.norm(a - p) + margin < np.linalg.norm(b - p)
        and np.linalg.norm(b - d) + margin < np.linalg.norm(a - d)
        and (a - b) @ (p - d) > gap * 1.5 * bowl.radius
    )


def _opposite_sides(frame, plate, bowl, partner):
    """A displaced target may sit inward of or directly behind the small dish."""
    dish = _small_dish(frame)
    middle = _table_center(frame)
    if dish is None or middle is None or partner.normal[2] < 0.98 or bowl.normal[2] < 0.90:
        return False
    axis = plate[:2] - dish[:2]
    span = np.linalg.norm(axis)
    if span < 0.12:
        return False
    side = np.array([-axis[1], axis[0]]) / span
    outward = (dish[:2] - middle) @ side
    side *= np.sign(outward)
    offset = bowl.center[:2] - dish[:2]
    inward = offset @ side < -bowl.radius
    behind = offset @ axis < -1.5 * bowl.radius * span and abs(offset @ side) < bowl.radius
    return (
        abs(outward) > bowl.radius
        and 0.025 < bowl.center[2] < 0.05
        and (partner.center[:2] - dish[:2]) @ side > 1.3 * partner.radius
        and (inward or behind)
    )


def _isolated_landmark(frame, bowl, partner, plate):
    """Assign by exclusion after a displacement, with a unique close guard."""
    reference = _small_dish(frame)
    if reference is None or partner.normal[2] < 0.98:
        return False
    axis = plate[:2] - reference[:2]
    delta = partner.center[:2] - reference[:2]
    side = np.array([-axis[1], axis[0]]) / max(0.01, np.linalg.norm(axis))
    near = np.linalg.norm(delta)
    far = np.linalg.norm(bowl.center[:2] - reference[:2])
    return (
        abs(delta @ side) > 0.07
        and near < 3 * partner.radius
        and far > max(4 * bowl.radius, near + 1.5 * bowl.radius)
        and 0.025 < bowl.center[2] < 0.075
    )


def bind_pair(frame, relation, guard, plate, candidates, previous, *, settled):
    """Require two distinct detections plus a stationary landmark-matched partner.

    A jostled bowl can settle outside its named region. Use temporal
    association only when the other identity is unambiguous and stationary.
    """
    if plate is None or len(candidates) != 2:
        return None, "incomplete_pair"
    if relation == "between":
        reference = _small_dish(frame)
        target = None if reference is None else between(candidates, plate, reference)
    else:
        target = choose_bowl(frame, candidates, relation, plate)
    valid = []
    for i, other in enumerate(candidates):
        candidate = candidates[1 - i]
        isolated = (
            settled
            and target is None
            and guard == "by_ramekin"
            and _isolated_landmark(frame, candidate, other, plate)
        )
        across = (
            settled
            and relation == "between"
            and guard == "by_ramekin"
            and target is candidate
            and _opposite_sides(frame, plate, candidate, other)
        )
        if not (isolated or across or _matches_anchor(frame, other, guard, plate)):
            continue
        matched = [old for old in previous if _same_rim(other, old)]
        if len(matched) != 1:
            continue
        if target is candidate:
            if settled or any(_same_rim(candidate, old, 0.003) for old in previous):
                valid.append((candidate, "two_anchors"))
        elif settled and target is None and len(previous) == 2:
            moving = next(old for old in previous if old is not matched[0])
            shift = np.linalg.norm(moving.center - candidate.center)
            drop = moving.center[2] - candidate.center[2]
            if 0.014 < shift < 0.14 and drop > 0.007:
                valid.append((candidate, "tracked_displacement"))
            elif (
                0.006 < shift < 0.08
                and drop > 0.002
                and moving.normal[2] < 0.985
                and candidate.normal[2] > 0.995
                and 0.032 < candidate.center[2] < 0.044
                and _same_rim(other, matched[0], 0.003)
            ):
                # The lip of a rocking bowl can move by less than the
                # displacement threshold even when its tilt changes clearly.
                valid.append((candidate, "settled_upright"))
            elif (
                relation == "plate"
                and guard == "by_ramekin"
                and _same_rim(candidate, moving, 0.003)
                and _separate_landmarks(candidate, other, plate, _small_dish(frame))
            ):
                valid.append((candidate, "relative_landmarks"))
            elif (
                relation == "between"
                and guard == "by_ramekin"
                and _same_rim(candidate, moving, 0.003)
                and _same_rim(other, matched[0], 0.003)
                and _opposite_sides(frame, plate, candidate, other)
            ):
                valid.append((candidate, "opposite_sides"))
            elif isolated and _same_rim(candidate, moving) and _same_rim(other, matched[0], 0.003):
                valid.append((candidate, "isolated_landmark"))
    if (
        not valid
        and settled
        and relation == "center"
        and guard == "by_plate"
        and target is not None
    ):
        # After a settling view, allow a stationary partner to lie diagonally
        # beyond the plate. The table centre and both stable, upright rims
        # still have to be visible. A lone or moving bowl never qualifies.
        other = next(r for r in candidates if r is not target)
        center = _table_center(frame)
        if center is not None and len(previous) == 2:
            stable = all(
                bowl.normal[2] > 0.98
                and 0.025 < bowl.center[2] < 0.05
                and sum(_same_rim(bowl, old, 0.003) for old in previous) == 1
                for bowl in (target, other)
            )
            outside = other.center[1] - plate[1]
            # Judge direction relative to the table, not a strip between
            # the plate and centre. A bowl can be far along the side edge.
            offset = other.center[:2] - center
            if (
                stable
                and np.linalg.norm(target.center[:2] - center) < 2 * target.radius
                and abs(outside) > 2 * other.radius
                and outside * (plate[1] - center[1]) > 0
                and abs(offset[1]) > abs(offset[0])
                and np.linalg.norm(offset) > 5 * other.radius
            ):
                return target, "stable_outer_partner"
    return valid[0] if len(valid) == 1 else (None, "ambiguous_pair")


def displaced_receiver(before, current, item, plate, measured):
    """A plate can hook onto a tilted lip and fall away during transport.

    Regrasp only the released item, never the undisturbed second bowl.
    """
    if measured is None or not -0.005 < measured[2] < 0.012:
        return None
    if np.linalg.norm(measured[:2] - plate[:2]) < item.radius:
        return None
    if len(before) != len(current) or len(before) not in (1, 2):
        return None
    others = [r for r in before if not _same_rim(r, item)]
    if len(others) != len(before) - 1:
        return None
    choices = [r for r in current if not any(_same_rim(r, old) for old in others)]
    if len(choices) != 1:
        return None
    found = choices[0]
    if (
        found.normal[2] > 0.98
        and 0.028 < found.center[2] < 0.048
        and np.linalg.norm(found.center[:2] - plate[:2]) < found.radius * 1.5
        and np.linalg.norm(found.center[:2] - measured[:2]) > found.radius * 1.8
    ):
        return found
    return None


def acquire_pair(bot, initial, relation, guard):
    """Reobserve after opening and allow a rocking target to finish settling."""
    initial_plate, previous = detections(initial, guard)
    outer = _outer_rim(initial, previous) if guard == "by_plate" else None
    for attempt in range(3):
        settled = attempt > 0
        if settled:
            bot.hold(22)
        frame = bot.observe()
        plate, candidates = detections(frame, guard)
        if outer is not None:
            now = _outer_rim(frame, candidates)
            if _guard_rolled(outer, now):
                bot.event("partner_rolled", previous=outer.normal, observed=now.normal)
                return frame, None, None
        rim, reason = bind_pair(
            frame, relation, guard, plate, candidates, previous, settled=settled
        )
        bot.event(
            "pair_binding",
            relation=relation,
            guard=guard,
            settled=settled,
            previous=[b.center for b in previous],
            centers=[b.center for b in candidates],
            plate=plate,
            selected=rim.center if rim else None,
            reason=reason,
        )
        if rim is not None:
            # Reuse an unchanged, verified acquisition to preserve the
            # original contact point under subpixel measurement noise.
            if (
                not settled
                and initial_plate is not None
                and np.linalg.norm(plate - initial_plate) < 0.002
            ):
                match = [b for b in previous if _same_rim(b, rim, 0.003)]
                if len(match) == 1:
                    return initial, initial_plate, match[0]
            return frame, plate, rim
        if settled:
            # Only wait longer if one anchor has stayed put and a second
            # visible rim is still changing pose. Do not promote a lone rim.
            if (
                guard != "by_ramekin"
                or plate is None
                or len(candidates) != 2
                or len(previous) != 2
                or not any(
                    _matches_anchor(frame, stable, guard, plate)
                    and _same_rim(stable, old, 0.003)
                    and not _same_rim(candidates[1 - i], previous[1 - j])
                    for i, stable in enumerate(candidates)
                    for j, old in enumerate(previous)
                )
            ):
                break
        if settled or len(previous) < 2:
            previous = candidates
    return frame, plate, None


def _clear(points, tcp, R):
    x, y, z = ((points - tcp) @ R).T
    fingers = (abs(x) < 0.015) & (abs(abs(y) - 0.045) < 0.014) & (z < 0.008) & (z > -0.14)
    palm = (abs(x) < 0.036) & (abs(y) < 0.098) & (z < -0.047) & (z > -0.17)
    return not (fingers.any() or palm.any())


def _preflight(start, route, *, margins=None):
    pos, rot, q = start
    for goal, orientation in route:
        path = cartesian_path(pos, rot, q, goal, orientation)
        if path is None:
            return None
        if margins is not None:
            margins.append(np.minimum(path - LOW, HIGH - path).min())
        pos, rot, q = goal, orientation, path[-1]
    return pos, rot, q


def _level_route(start, grip, rim, plate, points):
    """Level about the lip tangent and exploit the circle's free heading."""
    z = np.array([0.0, 0.0, 1.0])
    n = rim.normal
    tangent = np.cross(z, n)
    tangent /= max(1e-9, np.linalg.norm(tangent))
    straight = Rotation.from_rotvec(-np.arccos(n[2]) * tangent).as_matrix()
    # A half turn is ambiguous in axis-angle coordinates. Try both
    # intermediate headings before approaching either side of the cut.
    for eighths in (0, 2, -2, 3, -3, 1, -1, 3.85, -3.85):
        yaw = eighths * np.pi / 4
        transform = Rotation.from_rotvec(yaw * z).as_matrix() @ straight
        end = transform @ grip[1]
        release = plate + 0.076 * z + transform @ (grip[0] - rim.center)
        if not _clear(points, release, end):
            continue
        carry = np.r_[release[:2], 0.226]
        route = [(carry, end), (release, end), (carry, end)]
        if _preflight(start, route) is not None:
            return route
    return None


def _side_route(bot, rim, plate, points, *, extend=False, separation=None):
    """Grasp the highest lip, or the near lip for an outlying upright bowl."""
    z = np.array([0.0, 0.0, 1.0])
    n = rim.normal
    horizontal = np.r_[rim.center[:2], 0.0] if extend else n - n[2] * z
    horizontal /= np.linalg.norm(horizontal)
    tangent = np.cross(z, horizontal)
    upper = np.cross(n, tangent)
    tilt = np.arctan2(n @ horizontal, n[2]) if extend else np.arccos(n[2])
    roll = np.arctan2(horizontal[1], horizontal[0]) % np.pi
    # A route that rides the elbow stop can cease making progress under
    # load. Rotate around the rim to find more joint clearance first.
    fallback, best = None, -np.inf
    for turn in (0.0, -np.pi / 4, np.pi / 4):
        spin = Rotation.from_rotvec(turn * n).as_matrix()
        grip = rim.center + (rim.radius - 0.006) * (spin @ upper) - 0.009 * n
        high = np.r_[grip[:2], 0.226]
        lift = high.copy()
        if separation is not None:
            lift[:2] += separation
        for slope in (0.46, 0.60, 0.74, 0.92):
            approach = spin @ Rotation.from_rotvec((tilt - slope) * tangent).as_matrix()
            for yaw in (roll, roll - np.pi):
                R = approach @ down(yaw)
                if not _clear(points, grip, R):
                    continue
                route = [(high, R), (grip - 0.063 * R[:, 2], R), (grip, R)]
                if separation is not None:
                    # Disengage the lower lip before lifting the payload vertically.
                    release_lip = grip + np.r_[0.60 * separation, 0.012]
                    # The gripper is closed on the lip here. The open-finger
                    # envelope would incorrectly intersect the held object.
                    x, y, z_local = ((points - release_lip) @ R).T
                    palm = (abs(x) < 0.036) & (abs(y) < 0.098) & (z_local < -0.047) & (z_local > -0.17)
                    if palm.any():
                        continue
                    route.append((release_lip, R))
                route.append((lift, R))
                margins = []
                lifted = _preflight((bot.p, bot.R, bot.q), route, margins=margins)
                if lifted is not None and min(margins) > best:
                    finish = _level_route(lifted, route[2], rim, plate, points)
                    if finish:
                        best = min(margins)
                        fallback = route + finish
                        if best >= 0.08:
                            return fallback
    return fallback


def right_and_place(bot, frame, rim, plate, *, extend=False, separation=None, track_plate=True, on_lift=None):
    mask = _workspace(frame)
    if extend:
        mask |= np.linalg.norm(frame.xyz - rim.center, axis=2) < 0.16
    points = frame.xyz[mask & (frame.xyz[:, :, 2] < bot.p[2] - 0.035)]
    if separation is not None:
        plan = _side_route(bot, rim, plate, points, separation=separation)
    elif extend:
        plan = _side_route(bot, rim, plate, points, extend=True)
    else:
        plan = _side_route(bot, rim, plate, points)
    if plan is None:
        bot.event("side_route_unavailable", rim=rim.center, normal=rim.normal)
        return None
    bot.event(
        "side_transfer", rim=rim.center, normal=rim.normal, grip=plan[2][0], release=plan[-2][0]
    )
    lift_index = len(plan) - 4
    for index, (point, R) in enumerate(plan):
        if not bot.move(
            point,
            R,
            speed=0.005 if 2 <= index <= lift_index or index == len(plan) - 2 else 0.009,
            tol=0.0015 if index == 2 else 0.003,
        ):
            return False
        if index == 2:
            empty = getattr(bot, "width", None)
            bot.close()
        elif index == lift_index:
            if not 0.032 <= bot.width < 0.45:
                # A thin lip may occupy less than the nominal aperture. Require
                # an independent elevated contour consistent with this lift.
                expected = rim.center + bot.p - plan[2][0]
                held = []
                if separation is not None and 0.015 < bot.width < 0.032:
                    for camera in ("agentview", "robot0_eye_in_hand"):
                        _, visible = detections(bot.observe(camera))
                        held = [r for r in visible if np.linalg.norm(r.center - expected) < 0.035]
                        if len(held) == 1:
                            bot.event("side_lift_observed", camera=camera, measured=held[0].center)
                            break
                if len(held) != 1:
                    bot.event("side_aperture_inconsistent", width=bot.width)
                    return False
            if on_lift is not None:
                on_lift()
            if track_plate and plate[2] > 0.018:
                # A propped plate can move as the bowl is lifted.
                fresh = bot.observe()
                measured = plate_surface(fresh)
                bot.event("plate_after_lift", before=plate, measured=measured)
                if measured is None:
                    return False
                local = fresh.xyz[_workspace(fresh) & (fresh.xyz[:, :, 2] < bot.p[2] - 0.075)]
                finish = _level_route((bot.p, bot.R, bot.q), plan[2], rim, measured, local)
                if not finish:
                    return False
                plan[lift_index + 1:] = finish
        elif index == len(plan) - 2:
            if not release_for_retreat(bot, empty=empty):
                return False
    bot.hold()
    return True
