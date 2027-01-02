"""Pick packaged foods into a basket or bowl using public RGB-D geometry.

Projecting foreground into a metric overhead grid separates products that
overlap in the image. A label and a measured top contour jointly identify the
package. The same grasp and landing code is used on floor and tabletop scenes.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .bowls_vision import find_bowls
from .motion import down, release_for_retreat

TASKS = {
    4: ("alphabet_soup", "cream_cheese"),
    5: ("alphabet_soup", "tomato_sauce"),
    7: ("cream_cheese", "butter"),
    13: ("cream_cheese",),
    20: ("orange_juice",),
    21: ("ketchup",),
    22: ("cream_cheese",),
    23: ("bbq_sauce",),
    24: ("alphabet_soup",),
    25: ("milk",),
    26: ("salad_dressing",),
    27: ("butter",),
    28: ("tomato_sauce",),
    29: ("chocolate_pudding",),
}


@dataclass(frozen=True)
class Package:
    name: str
    kind: str
    top: np.ndarray
    span: np.ndarray


@dataclass(frozen=True)
class CarryCorrection:
    transit: np.ndarray
    release: np.ndarray
    release_orientation: np.ndarray | None = None


def _clusters(points, colors, *, bridge):
    grid = np.zeros((450, 450), dtype=np.uint8)
    cells = tuple(np.floor((points[:, :2] + [0.0, 0.45]) / 0.002).astype(int).T)
    grid[cells] = 1
    # Bridge a single cell on each side. A two-cell expansion can merge an
    # adjacent low box and carton despite a visible gap of 8–10 millimetres.
    if bridge:
        grid = cv2.dilate(grid, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(grid)
    ids = labels[cells]
    for key in np.flatnonzero(np.bincount(ids) >= 100):
        keep = ids == key
        yield points[keep], colors[keep]


def _overhead(frame):
    """Cluster out-of-plane samples in robot coordinates, not image distance."""
    x, y, z = frame.xyz.transpose(2, 0, 1)
    roi = (x > 0.19) & (x < 0.87) & (abs(y) < 0.43)
    band = z[roi & (abs(z) < 0.05)]
    if len(band) < 100:
        return
    height = (np.bincount(np.rint(1000 * band + 50).astype(int)).argmax() - 50) / 1000
    raised = roi & (z > height + 0.0035) & (z < height + 0.175)
    for points, colors in _clusters(frame.xyz[raised], frame.rgb[raised], bridge=True):
        yield points, colors, height


def _identify(points, colors, plane):
    lo, hi = np.quantile(points, [0.005, 0.995], axis=0)
    h = hi[2] - plane
    high = points[:, 2] > hi[2] - 0.005
    cap = points[high, :2]
    lower, upper = np.quantile(cap, [0.01, 0.99], axis=0)
    top = np.r_[(lower + upper) / 2, hi[2]]
    span = upper - lower
    r, g, b = colors.astype(float).T
    blue = np.mean((b > 1.4 * r) & (b > 1.2 * g) & (b > 32))
    if 0.12 < h < 0.17 and np.all((span > 0.127) & (span < 0.19)):
        # A coloured liner darkens the rim. Verify an open mouth with all
        # four edges present rather than relaxing the solid-surface test.
        local = (cap-top[:2]) / span
        edges = [np.count_nonzero(local[:, axis] * sign > .38)
                 for axis in (0, 1) for sign in (-1, 1)]
        hollow = (min(edges) >= 25 and np.mean(np.max(abs(local), axis=1) < .32) < .02
                  and np.ptp(points[:, 2]) > .09)
        if np.mean(colors[high]) > 130 or hollow:
            return Package("basket", "bin", top, span)
    if np.max(hi[:2] - lo[:2]) > 0.102:
        return None
    if 0.012 < h < 0.047 and 0.061 < span[0] < 0.09 and 0.03 < span[1] < 0.055:
        # Recoloured spreads retain their rectangular footprints. Combine
        # the dimensions with the printing, not just the dominant hue.
        compact = h < .022 and span[0] < .077 and span[1] < .040
        green_wrap = np.mean((g > 1.15*r) & (g > 1.6*b)) > .35
        red_print = np.mean((r > 1.7*g) & (r > 1.9*b) & (r > 60)) > .20
        if blue > 0.17 or (red_print and h < .022 and span[0] >= .077 and .039 < span[1] < .044
                           and np.mean(b[high]-g[high]) > -14):
            label = "cream_cheese"
        elif red_print or (green_wrap and compact):
            label = "butter"
        else:
            label = "chocolate_pudding"
        return Package(label, "box", top, span)
    regular_can = .067 < h < .102 and np.all((span > .051) & (span < .078))
    large_can = .102 <= h < .13 and np.all((span > .082) & (span < .108)) and blue > .17
    if regular_can or large_can:
        # The small pull tab protrudes from one edge of the lid. Estimate
        # centre from the can wall as well to avoid following that protrusion.
        top[:2] = (lo[:2] + hi[:2]) / 2
        green = np.mean((g > 1.65 * b) & (g > 1.1 * r))
        lid = np.linalg.norm(points[:, :2] - top[:2], axis=1) < .018
        lid &= points[:, 2] > top[2] - .015
        warmth = np.median((r - g)[lid]) if lid.sum() >= 40 else None
        if blue > 0.10:
            # Printed labels can change colour independently of the can end.
            metal = warmth is not None and np.median(np.ptp(colors[lid].astype(float), axis=1)) < 20
            label = "tomato_sauce" if metal and warmth < -2.5 else "alphabet_soup"
        elif green > 0.05:
            label = "tomato_sauce"
        else:
            # A foreground carton can hide most of the printed label. On the
            # visible central lid the soup metal is warmer than the sauce lid.
            if warmth is None or abs(warmth) < 1.5:
                return None
            label = "alphabet_soup" if warmth > 0 else "tomato_sauce"
        return Package(label, "can", top, span)
    if 0.123 < h < 0.167 and min(span) < 0.012 and 0.042 < max(span) < 0.061:
        orange = np.mean((r > 50) & (g > r * 0.62) & (b < g * 0.52))
        # Separate an orange fruit print from yellow packaging with a
        # saturated sealing ridge. Keep the observed orientation.
        light_print = (np.ptp(colors.astype(float), axis=1) < 30) & (colors.mean(axis=1) > 70)
        yellow_seam = (np.mean((b[high] < .45*g[high]) & (g[high] > .6*r[high])) > .65
                       and np.mean(light_print) > .05 and np.ptp(points[:, 2]) > .05)
        return Package("orange_juice" if orange > .10 and not yellow_seam else "milk", "carton", top, span)
    if 0.102 < h < 0.17 and np.all((span > 0.016) & (span < 0.042)):
        if h < 0.131:
            label = "bbq_sauce"
        else:
            # A shaded green cap can have fewer than 15 counts of absolute
            # contrast. Require a green majority against both other channels.
            green_cap = (g[high] > 1.45 * r[high]) & (g[high] > 1.35 * b[high])
            green_cap &= g[high] >= 7
            red_cap = (r[high] > 3*g[high]) & (r[high] > 3*b[high]) & (r[high] > 45)
            dressing = (np.mean(g[high] - r[high]) > 15 or np.mean(green_cap) > .60
                        or (np.mean(red_cap) > .75 and np.mean(g > 1.3*r) > .01))
            label = "salad_dressing" if dressing else "ketchup"
        return Package(label, "bottle", top, span)
    return None


def _touching_cans(points, colors, plane):
    """Split a pair of adjacent cans using two lid footprints and their labels.

    A connected side wall can join the objects even in a metric grid with no
    dilation. Test for two circular tops along the long axis before splitting
    the full-height cloud. Never assign a food label by proximity alone.
    """
    top = np.quantile(points[:, 2], 0.995)
    if not 0.067 < top - plane < 0.102:
        return ()
    lids = points[points[:, 2] > top - 0.009, :2]
    if len(lids) < 150:
        return ()
    axis = np.linalg.eigh(np.cov(lids.T))[1][:, -1]
    mid = np.mean(np.quantile(lids @ axis, [0.02, 0.98]))
    split = lids @ axis > mid
    for _ in range(4):
        if min(np.count_nonzero(split), np.count_nonzero(~split)) < 60:
            return ()
        centers = np.asarray(
            [
                np.mean(np.quantile(piece, [0.02, 0.98], axis=0), axis=0)
                for piece in (lids[~split], lids[split])
            ]
        )
        axis = centers[1] - centers[0]
        if not 0.054 < np.linalg.norm(axis) < 0.089:
            return ()
        middle = centers.mean(axis=0)
        split = (lids - middle) @ axis > 0
    members = (points[:, :2] - middle) @ axis > 0
    pair = [_identify(points[mask], colors[mask], plane) for mask in (~members, members)]
    if any(p is None or p.kind != "can" for p in pair) or pair[0].name == pair[1].name:
        return ()
    return pair


def _separate_heights(points, colors, plane):
    """Recover low packages joined to a much taller carton in overhead projection."""
    tall = points[:, 2] - plane > 0.105
    if np.count_nonzero(tall) < 100 or np.count_nonzero(~tall) < 100:
        return ()
    cartons = []
    covered = np.zeros(len(points), dtype=bool)
    for crown, rgb in _clusters(points[tall], colors[tall], bridge=True):
        item = _identify(crown, rgb, plane)
        if item is None or item.kind != "carton":
            continue
        # The narrow ridge gives the centre and the side of the square
        # footprint. A small margin includes the carton seams.
        mask = np.max(np.abs(points[:, :2] - item.top[:2]), axis=1) <= max(item.span) / 2 + 0.003
        if (mask & covered).any():
            return ()
        covered |= mask
        cartons.append(item)
    if not cartons:
        return ()
    low = ~covered & ~tall
    for cloud, rgb in _clusters(points[low], colors[low], bridge=False):
        piece = _identify(cloud, rgb, plane)
        if piece is not None and piece.kind in ("box", "can"):
            cartons.append(piece)
    return cartons


def _classified(frame):
    parts = {}
    for points, colors, plane in _overhead(frame):
        package = _identify(points, colors, plane)
        if package is not None:
            parts.setdefault(package.name, []).append(package)
        elif np.max(np.ptp(points[:, :2], axis=0)) > 0.10:
            # Resolve an unrecognised large region at native grid resolution.
            # Previously accepted regions and duplicate-label checks are kept.
            for small, rgb in _clusters(points, colors, bridge=False):
                piece = _identify(small, rgb, plane)
                if piece is not None:
                    parts.setdefault(piece.name, []).append(piece)
                else:
                    separated = _touching_cans(small, rgb, plane) or _separate_heights(
                        small, rgb, plane
                    )
                    for item in separated:
                        parts.setdefault(item.name, []).append(item)
    return parts


def detect(frame):
    """Only bind uniquely classified visible objects."""
    return {k: ps[0] for k, ps in _classified(frame).items() if len(ps) == 1}


def stationary_bottle(frame, role, prior, basket):
    """Resolve a duplicate cap label only for an already bound bystander.

    A short bottle raised by the basket floor can have the apparent height
    of a tall one. Keep both candidates out of the grasp detector.
    """
    if basket is None or basket.kind != "bin" or not np.isfinite(prior).all():
        return None
    candidates = _classified(frame).get(role, [])
    if len(candidates) != 2 or any(p.kind != "bottle" for p in candidates):
        return None
    near, other = sorted(candidates, key=lambda p: np.linalg.norm(p.top - prior))
    if (np.linalg.norm(near.top - prior) <= .003
            and np.any(abs(near.top[:2] - basket.top[:2]) > basket.span / 2 + .04)
            and np.all(abs(other.top[:2] - basket.top[:2]) + other.span / 2 < basket.span / 2 - .005)):
        return near
    return None


def _obstacle_cloud(frame, tcp, objects):
    """Remove the current gripper and infer the far edges of tall cartons."""
    xyz = frame.xyz.reshape(-1, 3)
    close = np.sum((xyz[:, :2] - tcp[:2]) ** 2, axis=1) < 0.125**2
    hand = close & (xyz[:, 2] > tcp[2] - 0.022)
    cloud = [xyz[~hand]]
    for package in objects.values():
        if package.kind != "carton":
            continue
        # End-on camera views expose just the front wall and sealing ridge.
        # Complete the square shoulder from the measured length of that ridge.
        side = np.linspace(-0.5, 0.5, 17) * max(package.span)
        x, y = np.meshgrid(side, side)
        face = np.stack([x, y, np.full_like(x, -0.022)], axis=-1)
        cloud.append(face.reshape(-1, 3) + package.top)
    return np.concatenate(cloud)


def _grasp(part, cloud):
    """Score finger and palm clearance along a vertical descent."""
    inset = {"can": 0.024, "box": 0.011, "carton": 0.027, "bottle": 0.021}[part.kind]
    center = part.top - [0, 0, inset]
    relative = cloud - center
    # Discard target points but retain nearby higher obstacles. For a box
    # use its whole top-face width, including both ends of a thin package.
    obstacle = (relative[:, 2] > 0.001) & (relative[:, 2] < 0.205)
    obstacle &= (
        (abs(relative[:, 0]) > 0.045)
        | (abs(relative[:, 1]) > 0.035)
        | (relative[:, 2] > inset + 0.005)
    )
    obstacle &= np.max(abs(relative[:, :2]), axis=1) < 0.18
    points = cloud[obstacle]
    options = [(0.0, 0.0, pi / 2)]
    if part.kind == "box":
        options.extend(
            (dx, tilt, pi / 2) for tilt in (0.0, 0.35) for dx in (0.016, -0.016, 0.024, -0.024)
        )
        # A high rim can obstruct even the offset palm. Angle the approach
        # away from it while keeping both pads on the straight package edges.
        end = min(0.028, part.span[0] / 2 - 0.011)
        options.extend(
            (dx, 0.35, pi / 2 + skew) for skew in (0.22, -0.22, 0.32, -0.32) for dx in (end, -end)
        )
    if part.kind in ("bottle", "can"):
        options.extend((0.0, 0.0, yaw) for yaw in (0.0, pi / 4, 3 * pi / 4))
    best = None
    for dx, angle, yaw in options:
        grasp = center + [dx, 0, 0]
        tilt = float(np.copysign(angle, dx))
        skew = yaw - pi / 2
        # Tilt about the jaw axis so both pads remain at the same height.
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.0]) if skew else np.array([0.0, 1.0, 0.0])
        orientation = Rotation.from_rotvec(tilt * axis).as_matrix() @ down(yaw)
        # The palm projects away from a neighbouring tall package when tilted.
        x, y, z = (points - grasp).T
        along = abs(x * np.cos(yaw) + y * np.sin(yaw))
        side = -x * np.sin(yaw) + y * np.cos(yaw)
        hand = (abs(side + 0.060 * np.sin(tilt)) < 0.036) & (along < 0.108) & (z > 0.026)
        fingers = (abs(side) < 0.016) & (along < 0.069)
        risk = int(np.count_nonzero(hand | fingers))
        cost = (
            risk + abs(dx) * 100 + abs(tilt) * 10 + abs(skew) * (25 if part.kind == "box" else 0.1)
        )
        if best is None or cost < best[0]:
            best = (cost, grasp, orientation, risk)
    return best[1:]


def _raised_carton(frame, p, orientation):
    """Locate a package still moving with the open hand above the receiver."""
    points = frame.xyz.reshape(-1, 3) - p
    local = points @ orientation
    below = (
        (local[:, 2] > 0.025)
        & (local[:, 2] < 0.105)
        & (abs(local[:, 0]) < 0.046)
        & (abs(local[:, 1]) < 0.054)
    )
    if below.sum() < 100:
        return None
    lo, hi = np.quantile(local[below], [0.02, 0.98], axis=0)
    if hi[1] - lo[1] < 0.030 or hi[2] - lo[2] < 0.042:
        return None
    return float((hi[1] + lo[1]) / 2)


def _check_withdrawal(bot, aim, high, orientation):
    """Verify separation during a second lowering, before the fingers re-enter."""
    lateral = _raised_carton(bot.observe(), bot.p, bot.R)
    bot.event("carton_withdrawal", raised_offset=lateral)
    if lateral is None:
        return True
    if abs(lateral) < 0.004 or bot.width < 0.91:
        return False
    # A box can separate during downward travel. Stop and observe above a
    # seated box so the open finger cannot press down on it a second time.
    checkpoint = aim + [0.0, 0.0, 0.108]
    if not bot.move(checkpoint, orientation, speed=0.004, tol=0.002):
        return False
    bot.hold(5)
    remaining = _raised_carton(bot.observe(), bot.p, bot.R)
    bot.event("carton_recheck", raised_offset=remaining)
    if remaining is not None:
        peel = np.sign(remaining) * 0.008 * orientation[:, 1]
        if not bot.move(checkpoint + peel, orientation, speed=0.002, tol=0.001):
            return False
        bot.hold(5)
        bot.event("carton_peel", requested=peel, moved=bot.p - checkpoint)
    if not bot.move(high, orientation, speed=0.005):
        return False
    bot.hold(6)
    remaining = _raised_carton(bot.observe(), bot.p, bot.R)
    bot.event("carton_after_peel", raised_offset=remaining)
    return remaining is None


def _transport(
    bot,
    part,
    destination,
    landing,
    cloud,
    *,
    grasp_plan=None,
    on_lift=None,
    on_pinch=None,
    place_orientation=None,
    via_points=(),
    box_pinch=None,
    protected_side=False,
):
    grasp, orientation, risk = _grasp(part, cloud) if grasp_plan is None else grasp_plan
    if box_pinch is not None:
        if (part is not box_pinch.part or bot.limit-bot.steps < 20
                or not box_pinch.check(grasp,orientation,grasp,orientation)["allowed"]
                or not box_pinch.source_clear(cloud,grasp,orientation)):
            return False
    target_orientation = orientation if place_orientation is None else place_orientation
    # Maintain the measured relative position when gripping off centre to
    # clear an obstacle. Account for the taller payload beneath a bottle cap.
    travel = (
        destination[2] + {"box": 0.069, "can": 0.112, "bottle": 0.185, "carton": 0.185}[part.kind]
    )
    travel = max(travel, 0.218, part.top[2] + 0.078)
    source_above = np.r_[grasp[:2], travel]
    if place_orientation is None:
        aim_xy = destination[:2] + grasp[:2] - part.top[:2]
    else:
        rel_rot = target_orientation @ orientation.T
        offset_world = rel_rot @ np.r_[grasp[:2] - part.top[:2], 0.0]
        aim_xy = destination[:2] + offset_world[:2]
    aim = np.r_[aim_xy, destination[2] + landing]
    target_above = np.r_[aim[:2], travel]
    bot.event(
        "grocery_plan",
        item=part.name,
        kind=part.kind,
        observed_top=part.top,
        grasp=grasp,
        clearance_points=risk,
        destination=destination,
        aim=aim,
        rotated_place=place_orientation is not None,
    )
    if not bot.move(source_above, orientation):
        return False
    if not bot.move(grasp + [0.0, 0.0, 0.037], orientation, speed=0.008):
        return False
    if box_pinch is not None:
        empty = bot.width
        closed = box_pinch.close(bot,grasp,orientation)
    else:
        if not bot.move(grasp, orientation, speed=0.003, tol=0.0009):
            if np.linalg.norm(bot.p - grasp) > 0.004:
                bot.move(source_above, orientation, speed=0.008)
                return False
        empty = getattr(bot, "width", None)
        closed = bot.close(18)
    if closed < 0.08:
        bot.event("empty_grasp", item=part.name, width=closed)
        return False
    if on_pinch is not None:
        on_pinch()
    if not bot.move(grasp + [0.0, 0.0, 0.05], orientation, speed=0.004):
        return False
    if bot.width < closed * 0.60:
        bot.event("lost_grasp", item=part.name, width=bot.width, at_close=closed)
        return False
    if not bot.move(source_above, orientation, speed=0.008):
        return False
    if box_pinch is not None and (
        bot.width < closed * .60
        or not abs(bot.width * box_pinch.capability.gripper_span_m - part.span[1]) <= .006
    ):
        bot.event("lost_grasp", item=part.name, width=bot.width, at_close=closed)
        return False
    release_orientation = None
    if on_lift is not None:
        correction = on_lift(part, grasp, aim, target_above, target_orientation)
        if correction is None:
            return False
        if isinstance(correction, CarryCorrection):
            release_orientation = correction.release_orientation
            aim = aim + correction.release
            target_above = target_above + correction.transit
        else:
            aim = aim + correction
            target_above = target_above + correction
    for via in via_points:
        if not bot.move(via, target_orientation, speed=0.007):
            return False
    if not bot.move(target_above, target_orientation, speed=0.007):
        return False
    if bot.width < closed * 0.60:
        bot.event("lost_grasp", item=part.name, width=bot.width, at_close=closed)
        return False
    final_R = target_orientation if release_orientation is None else release_orientation
    if release_orientation is not None:
        if not bot.move(target_above,final_R,speed=.007):
            return False
        if not abs(bot.width-closed)<=.05:
            return False
    if not bot.move(aim, final_R, speed=0.005, tol=0.0015):
        if protected_side or release_orientation is not None or np.linalg.norm(bot.p - aim) > 0.008:
            return False
    bot.hold(4)
    if protected_side or release_orientation is not None:
        residual = np.linalg.norm(bot.p-aim)
        angle = Rotation.from_matrix(bot.R@final_R.T).magnitude()
        verified = residual<=.0015 and angle<=.012 and abs(bot.width-closed)<=.05
        bot.event("level_before_release",residual_m=residual,angle_rad=angle,width=bot.width,
                  verified=bool(verified))
        if not verified:
            return False
    if not release_for_retreat(bot, empty=empty, ticks=18):
        return False
    if not bot.move(target_above, final_R, speed=0.009):
        return False
    if release_orientation is not None and not bot.move(target_above,target_orientation,speed=.007):
        return False
    bot.hold(6)
    if part.kind == "carton":
        return _check_withdrawal(bot, aim, target_above, target_orientation)
    return True


def _landing(kind, basket, offset):
    """Release above the rim if an open finger would sweep through it."""
    # Tall, flat-sided cartons may follow a single pad during withdrawal.
    # Seat them lower before opening when the centre is clear of both walls.
    default = {"can": -0.009, "box": 0.015, "carton": -0.013, "bottle": 0.007}[kind]
    clearance = np.min(basket.span / 2 - np.abs(offset))
    # An open jaw extends about 40 mm plus a 20 mm finger shell. The lowest
    # point is 9 mm below the grip site. Keep another 6 mm for tracking error.
    return max(default, 0.015) if clearance < 0.060 else default


def _pair_offset(parts, basket):
    """Give two cylindrical packages independent footprints on the basket floor."""
    if any(p.kind != "can" for p in parts):
        return np.array([0.0, 0.034])
    # The shortest diameter excludes the pull tab. Set aside 18 mm per side
    # for wall thickness and taper, then use both axes of the free rectangle.
    radius = max(np.min(p.span) for p in parts) / 2
    room = np.maximum(basket.span / 2 - radius - 0.018, 0.0)
    diagonal = np.linalg.norm(room)
    if diagonal <= radius:
        return None
    half_pitch = min(diagonal, radius + 0.005)
    return np.array([-1.0, 1.0]) * room * (half_pitch / diagonal)


def run(bot, index):
    frame = bot.observe()
    objects = detect(frame)
    names = TASKS[index]
    bowl = index == 13
    if bowl:
        bowls = find_bowls(frame)
        target = bowls[0] if len(bowls) == 1 else None
    else:
        target = objects["basket"].top if "basket" in objects else None
    bot.event(
        "grocery_roles",
        requested=names,
        objects={n: p.top for n, p in objects.items()},
        target=target,
    )
    if target is None or any(n not in objects for n in names):
        return
    cloud = _obstacle_cloud(frame, bot.p, objects)
    offset = np.zeros(2)
    if len(names) == 2:
        offset = _pair_offset([objects[n] for n in names], objects["basket"])
        if offset is None:
            bot.event("insufficient_basket_space", requested=names)
            return
    for i, name in enumerate(names):
        part = objects[name]
        destination = target.copy()
        destination[:2] += offset if i == 0 else -offset
        landing = 0.018 if bowl else _landing(part.kind, objects["basket"], offset)
        if not _transport(bot, part, destination, landing, cloud):
            bot.event("transfer_incomplete", item=name)
            return
