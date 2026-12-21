"""Geometric requirements shared by proposed and observed handoffs (metres)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from math import pi

import numpy as np
from scipy.spatial.transform import Rotation

from ..libero40 import groceries
from ..libero40.motion import down
from .capabilities import EmbodimentCapability, resolve_bot_capability
from .transfer_evidence import transfer_sweep


@dataclass(frozen=True)
class Route:
    p: np.ndarray
    rotation: np.ndarray
    joints: np.ndarray
    ticks: int = 0
    capability: EmbodimentCapability | None = None

    @classmethod
    def start(cls, bot, *, capability: EmbodimentCapability | None = None):
        cap = capability or resolve_bot_capability(bot)
        return cls(bot.p, bot.R, bot.q, 0, cap)

    def extend(self, points, rotation):
        cap = self.capability or resolve_bot_capability(None)
        p, R, q, ticks = self.p, self.rotation, self.joints, self.ticks
        for dest in points:
            path = cap.plan_cartesian(p, R, q, dest, rotation)
            if path is None:
                return None
            ticks += cap.estimate_ticks(path)
            p, R, q = dest, rotation, path[-1]
        return Route(p, R, q, ticks, cap)

    def descend(self, aim, cloud):
        """Evaluate the arm along a vertical entry without a second IK branch."""
        cap = self.capability
        if (cap is None or cap.forearm_overlap is None
                or not np.allclose(self.p[:2], aim[:2]) or aim[2] > self.p[2]):
            return None, "unsupported"
        if (np.ndim(cloud) != 2 or np.shape(cloud)[1] != 3
                or not np.isfinite(cloud).all(axis=1).any()):
            return None, "missing_cloud"
        path = cap.plan_cartesian(self.p, self.rotation, self.joints, aim, self.rotation)
        if path is None or len(path) < 2 or not np.isfinite(path).all():
            return None, "unreachable"
        hits = max(cap.forearm_overlap(cloud, q) for q in path)
        if hits:
            return None, hits
        return Route(aim, self.rotation, path[-1], self.ticks + cap.estimate_ticks(path), cap), 0


def transfer_route(start, points, rotation, *, sweep, remaining, overhead, suffix=()):
    """Reject a blocked carry, unreachable release/exit or unaffordable successor."""
    if not sweep or any(not leg or any(leg.values()) for leg in sweep):
        return None, "sweep"
    if (len(points) < 3 or not np.isfinite(points).all() or not np.isfinite(rotation).all()
            or not np.isfinite([remaining, overhead]).all() or overhead < 0):
        return None, "invalid"
    route = start.extend(points, rotation)
    for xyz, orientation in suffix:
        if route is None:
            break
        if not np.isfinite(xyz).all() or not np.isfinite(orientation).all():
            return None, "invalid"
        route = route.extend([xyz], orientation)
    if route is None:
        return None, "ik"
    return route, "budget" if route.ticks + overhead > remaining else None


@dataclass(frozen=True)
class Placement:
    part: groceries.Package
    offset: np.ndarray
    grasp: tuple
    landing: float


def drawer_sweep(rim, roof, handle, facing):
    """Distance from the rim to the swept drawer and gripper approach rectangle."""
    lateral = abs(rim.center[0] - roof[0]) - 0.125
    along = (rim.center[1] - handle[1]) * facing
    longitudinal = max(-along, along - 0.18)
    gap = np.hypot(max(0, lateral), max(0, longitudinal)) - rim.radius
    return float(gap - 0.012)


def can_radius(part):
    return float(min(part.span) / 2)


def package_footprint_half_extents(part) -> np.ndarray:
    """Return 2D (hx, hy) half-extents for any package shape (can, box, carton, bottle)."""
    span = np.asarray(part.span, dtype=float)
    if part.kind == "can":
        r = float(min(span) / 2)
        return np.array([r, r], dtype=float)
    if part.kind == "box":
        return np.maximum(span / 2, np.array([0.022, 0.018]))
    if part.kind == "carton":
        side = max(0.032, float(np.max(span) / 2))
        return np.array([side, side], dtype=float)
    # bottle or generic compact package
    r = max(0.022, float(np.max(span) / 2))
    return np.array([r, r], dtype=float)


def package_radius(part) -> float:
    return float(np.max(package_footprint_half_extents(part)))


def footprints(basket, parts, occupied):
    """Construct complete packings, leaving room for a later release.

    occupied holds *measured* (centre relative to basket, radius) pairs.
    """
    radii = [can_radius(p) for p in parts]
    room = basket.span / 2 - 0.018 - max(radii)
    if np.min(room) <= 0:
        return
    if len(parts) == 1 and not occupied:
        yield (np.zeros(2),), float(room.min())
        return
    diagonal = np.linalg.norm(room)
    if diagonal <= 0:
        return
    pitch = min(diagonal, max(radii) + 0.005)
    for signs in ((-1, 1), (1, -1), (1, 1), (-1, -1)):
        axis = room * signs / diagonal
        if occupied:
            # Intersect this ray with the exclusion disc of the first *observed* can.
            xy, r = occupied[0]
            along = float(xy @ axis)
            limit = (r + radii[0] + 0.006) ** 2 - float(xy @ xy) + along**2
            pitch = min(diagonal, max(0.0, along + np.sqrt(max(0.0, limit))))
        for distance in (pitch, diagonal) if occupied else (pitch,):
            offset = axis * distance
            locations = (offset, -offset) if len(parts) == 2 else (offset,)
            margin = float(np.min(room - abs(offset)))
            used = list(occupied)
            for xy, radius in zip(locations, radii, strict=True):
                for other, r in used:
                    margin = min(margin, float(np.linalg.norm(xy - other) - radius - r))
                used.append((xy, radius))
            if margin >= -1e-8:
                yield locations, margin


def general_footprints(basket, parts, occupied, *, balance_walls=False):
    """Shape-aware 2D footprints for mixed packages (cans, boxes, cartons, bottles)."""
    # Once the box has been placed the remaining goal may be a single can.
    # Keep rectangular occupied footprints out of the cylinder-only solver.
    if all(p.kind == "can" for p in parts) and all(np.ndim(ext) == 0 for _, ext in occupied):
        yield from footprints(basket, parts, occupied)
        return

    extents = [package_footprint_half_extents(p) for p in parts]
    inner_half = np.asarray(basket.span, dtype=float) / 2 - 0.014

    def wall_margin(xy, ext):
        return float(np.min(inner_half - (np.abs(xy) + ext)))

    def pair_margin(xy1, ext1, xy2, ext2):
        # Separating axis gap: positive if separated along X or Y
        dx = abs(xy1[0] - xy2[0]) - (ext1[0] + ext2[0])
        dy = abs(xy1[1] - xy2[1]) - (ext1[1] + ext2[1])
        return float(max(dx, dy))

    used_obs = [
        (np.asarray(xy, dtype=float), np.array([r, r], dtype=float) if np.ndim(r) == 0 else np.asarray(r, dtype=float))
        for xy, r in occupied
    ]

    if len(parts) == 1 and not used_obs:
        m = wall_margin(np.zeros(2), extents[0])
        if m >= -0.005:
            yield (np.zeros(2),), m
        return

    # Candidate layout axes: Y-axis split (ideal for rectangular boxes), X-axis split, diagonals
    if len(parts) == 2 and not used_obs:
        e0, e1 = extents
        cand_pairs = [
            (np.array([0.0, 0.034]), np.array([0.0, -0.034])),
            (np.array([0.0, -0.034]), np.array([0.0, 0.034])),
            (np.array([0.0, max(0.030, (e0[1] + e1[1]) / 2 + 0.004)]), np.array([0.0, -max(0.030, (e0[1] + e1[1]) / 2 + 0.004)])),
            (np.array([0.032, 0.0]), np.array([-0.032, 0.0])),
            (np.array([-0.032, 0.0]), np.array([0.032, 0.0])),
            (np.array([-0.026, 0.032]), np.array([0.026, -0.032])),
            (np.array([0.026, -0.032]), np.array([-0.026, 0.032])),
        ]
        for p0, p1 in cand_pairs:
            m = min(wall_margin(p0, e0), wall_margin(p1, e1), pair_margin(p0, e0, p1, e1))
            if m >= -0.006:
                yield (p0, p1), m
        return

    # Single remaining item with existing occupied footprints
    e0 = extents[0]
    grid = [
        np.array([0.0, 0.036]),
        np.array([0.0, -0.036]),
        np.array([0.0, 0.044]),
        np.array([0.0, -0.044]),
        np.array([0.034, 0.0]),
        np.array([-0.034, 0.0]),
        np.array([-0.028, 0.034]),
        np.array([0.028, -0.034]),
        np.array([0.028, 0.034]),
        np.array([-0.028, -0.034]),
        np.zeros(2),
    ]
    if balance_walls and parts[0].kind=="can":
        # The available interval is bounded by both the placed package
        # and the sloping inner wall. Its midpoint maximizes the smaller gap.
        centered = []
        for xy, ext in used_obs:
            for axis in range(2):
                sign = -1. if xy[axis]>0 else 1.
                lower = sign*xy[axis] + ext[axis] + e0[axis]
                # Use the same allowance for the sloped wall as the
                # cylinder-only packing path when a can follows a box.
                upper = basket.span[axis]/2 - .018 - e0[axis]
                if lower <= upper:
                    candidate = np.zeros(2)
                    candidate[axis] = sign*(lower+upper)/2
                    centered.append(candidate)
        grid = centered + grid
    for loc in grid:
        m = wall_margin(loc, e0)
        for o_xy, o_ext in used_obs:
            m = min(m, pair_margin(loc, e0, o_xy, o_ext))
        if m >= -0.006:
            yield (loc,), m


def constrained_package_grasp(part, cloud, *, avoid_sides=(), approach=None):
    """Score package grasps while respecting model/recovery side or approach directives.

    approach:
      - None: default combined vertical + tilted search (legacy compatible)
      - "top" / "top_only": strictly vertical top-down pinches (tilt == 0.0)
      - "tilted": strictly angled/tilted end grasps (abs(tilt) >= 0.1)
    """
    if not avoid_sides and approach is None:
        return groceries._grasp(part, cloud)

    inset = {"can": 0.024, "box": 0.011, "carton": 0.027, "bottle": 0.021}[part.kind]
    center = part.top - [0, 0, inset]
    relative = cloud - center
    obstacle = (relative[:, 2] > 0.001) & (relative[:, 2] < 0.205)
    obstacle &= (
        (abs(relative[:, 0]) > 0.045)
        | (abs(relative[:, 1]) > 0.035)
        | (relative[:, 2] > inset + 0.005)
    )
    obstacle &= np.max(abs(relative[:, :2]), axis=1) < 0.18
    points = cloud[obstacle]

    options = [(0.0, 0.0, pi / 2)]
    if part.kind == "box" or approach == "tilted":
        options.extend(
            (dx, tilt, pi / 2) for tilt in (0.0, 0.35) for dx in (0.016, -0.016, 0.024, -0.024)
        )
        # The tracker excludes the central 15 mm on either side of the
        # gripper. Leave at least a millimetre of the near end in view.
        end_inset = 0.016 if part.kind == "box" else 0.011
        end = min(0.028, max(0.016, float(part.span[0]) / 2 - end_inset))
        options.extend(
            (dx, 0.35, pi / 2 + skew) for skew in (0.22, -0.22, 0.32, -0.32) for dx in (end, -end)
        )
    if part.kind in ("bottle", "can"):
        options.extend((0.0, 0.0, yaw) for yaw in (0.0, pi / 4, 3 * pi / 4))
        if approach == "tilted":
            options.extend((dx, 0.30, yaw) for yaw in (0.0, pi / 2) for dx in (0.014, -0.014))

    best = None
    for dx, angle, yaw in options:
        if approach == "tilted" and abs(angle) < 0.1:
            continue
        if approach in ("top", "top_only") and abs(angle) >= 0.1:
            continue
        if "+x" in avoid_sides and dx > 0.005:
            continue
        if "-x" in avoid_sides and dx < -0.005:
            continue
        if ("+y" in avoid_sides or "left" in avoid_sides) and abs(yaw - pi / 2) < 0.15 and angle == 0.0:
            continue
        if ("-y" in avoid_sides or "right" in avoid_sides) and abs(yaw) < 0.15 and angle == 0.0:
            continue
        grasp = center + [dx, 0, 0]
        tilt = float(np.copysign(angle, dx if dx != 0 else 1.0))
        skew = yaw - pi / 2
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.0]) if skew else np.array([0.0, 1.0, 0.0])
        orientation = Rotation.from_rotvec(tilt * axis).as_matrix() @ down(yaw)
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
    return best[1:] if best is not None else None


def pack(bot, basket, parts, occupied, cloud, *, ordered=False, capability=None):
    """Original cylinder packing (preserved for exact Stage 1-4 compatibility)."""
    if not 1 <= len(parts) <= 2 or any(p.kind != "can" for p in parts):
        return None
    return pack_general(
        bot, basket, parts, occupied, cloud, ordered=ordered, capability=capability
    )


def pack_general(
    bot,
    basket,
    parts,
    occupied,
    cloud,
    *,
    ordered=False,
    avoid_sides=None,
    approaches=None,
    capability=None,
    successor_lookahead: bool = True,
):
    """Generalized multi-shape packing for cans, boxes, cartons, and bottles.

    When successor_lookahead=False, ranks the next placement solely by current-action
    margin/feasibility (ignoring pending remaining items) while retaining identical
    hard collision, IK, and budget constraints.
    """
    if not 1 <= len(parts) <= 2:
        return None
    avoid_map = avoid_sides or {}
    approach_map = approaches or {}
    grasps = {}
    for p in parts:
        g = constrained_package_grasp(
            p,
            cloud,
            avoid_sides=avoid_map.get(p.name, ()),
            approach=approach_map.get(p.name),
        )
        if g is None:
            return None
        grasps[p.name] = g

    choices = []
    for order in [parts] if ordered else permutations(parts):
        for locations, margin in general_footprints(basket, order, occupied, balance_walls=True):
            moves = []
            for part, xy in zip(order, locations, strict=True):
                landing = groceries._landing(part.kind, basket, xy)
                moves.append(Placement(part, xy, grasps[part.name], landing))
            choices.append((margin, moves))
    # Both arms enumerate and preflight identical complete candidates. Only the
    # ranking objective changes. Never discard the second item in the control.
    def priority(pair):
        margin, moves = pair
        first = moves[0]
        if not successor_lookahead and len(moves) > 1:
            padding = 0.018 if all(p.kind == "can" for p in parts) else 0.014
            ext = package_footprint_half_extents(first.part)
            margin = float(np.min(basket.span / 2 - padding - abs(first.offset) - ext))
        return -margin, first.grasp[2]

    if hasattr(bot, "event"):
        bot.event("packing_candidates", candidates=[
            dict(order=[m.part.name for m in moves], offsets=[m.offset for m in moves],
                 hard_margin=margin, priority=priority((margin, moves)))
            for margin, moves in choices])
    choices.sort(key=priority)
    cap = capability or resolve_bot_capability(bot)
    for index, (margin, moves) in enumerate(choices):
        route = Route.start(bot, capability=cap)
        for move in moves:
            grip, R, _ = move.grasp
            xyz = basket.top + np.r_[move.offset, 0.0]
            lift_clearance = {
                "box": 0.069,
                "can": 0.112,
                "bottle": 0.185,
                "carton": 0.185,
            }[move.part.kind]
            z = max(xyz[2] + lift_clearance, 0.218, move.part.top[2] + 0.078)
            source = np.r_[grip[:2], z]
            aim = np.r_[xyz[:2] + grip[:2] - move.part.top[:2], xyz[2] + move.landing]
            entry = np.r_[aim[:2], z]
            # Before contact, test nominal loaded travel as well as the
            # empty approach. Recheck measured dimensions/offset after lift.
            sweep = transfer_sweep(
                cloud, source, entry, aim, R, cap.tool_envelope_m,
                payload=np.r_[package_footprint_half_extents(move.part), move.part.top[2] + .028],
                offset=move.part.top - grip, error_m=.003, transit_only=True,
            )
            route, rejection = transfer_route(
                route, [source, grip, source, entry, aim, entry], R,
                sweep=sweep, remaining=bot.limit-bot.steps, overhead=46 * len(moves),
            )
            if rejection:
                if hasattr(bot, "event"):
                    bot.event("packing_exclusion", item=move.part.name, reason=rejection, sweep=sweep)
                route = None
                break
        if route is not None and route.ticks + 46 * len(moves) <= bot.limit - bot.steps:
            if hasattr(bot, "event"):
                bot.event(
                    "packing",
                    order=[p.part.name for p in moves],
                    kinds=[p.part.kind for p in moves],
                    offsets=[p.offset for p in moves],
                    occupied=occupied,
                    margin_m=margin,
                    candidates=len(choices),
                    estimated_ticks=route.ticks + 46 * len(moves),
                    successor_lookahead=bool(successor_lookahead),
                )
                for other_margin, other in choices[index + 1 :]:
                    bot.event(
                        "rejected",
                        reason="lower clearance, approach rank or tie",
                        margin_m=other_margin,
                        order=[m.part.name for m in other],
                        offsets=[m.offset for m in other],
                    )
            return moves[0]
        if hasattr(bot, "event"):
            bot.event(
                "rejected",
                reason="unreachable" if route is None else "budget",
                category="geometric_conflict" if route is None else "budget_exhausted",
                order=[m.part.name for m in moves],
            )
    return None


def lid_offset(frame, basket, expected, radius):
    """Locate the visible horizontal cap inside the rim, without segmentation truth."""
    pts = frame.xyz.reshape(-1, 3) - basket.top
    inside = np.all(abs(pts[:, :2]) < basket.span / 2 - 0.015, axis=1)
    mask = inside & (pts[:, 2] > -0.088) & (pts[:, 2] < -0.021)
    pts = pts[mask]
    pts = pts[np.linalg.norm(pts[:, :2] - expected, axis=1) < radius + 0.013]
    if len(pts) < 45:
        return None
    bins = np.rint(pts[:, 2] * 1000).astype(int) + 100
    lid = pts[abs(bins - np.bincount(bins).argmax()) <= 3, :2]
    if len(lid) < 40:
        return None
    lo, hi = np.quantile(lid, [0.02, 0.98], axis=0)
    if min(hi - lo) < radius * 0.62:
        return None
    centre = (lo + hi) / 2
    return centre if np.linalg.norm(centre - expected) <= 0.023 else None


def bin_presence_offset(frame, basket, expected, half_extents, kind):
    """Confirm any package shape (can, box, carton, bottle) inside an open bin from real RGB-D points.

    Never fabricates `expected` as a measurement. Distinguishes an empty basket floor from
    actual placed object geometry across cans, flat boxes, tall cartons, and bottles.
    """
    if kind == "can":
        r = float(np.min(half_extents))
        found = lid_offset(frame, basket, expected, r)
        if found is not None:
            return found
    pts = frame.xyz.reshape(-1, 3) - basket.top
    if not len(pts):
        return None
    # Reject blank / occluded frames immediately
    valid = np.isfinite(pts).all(axis=1) & (np.linalg.norm(frame.xyz.reshape(-1, 3), axis=1) > 1e-4)
    pts = pts[valid]
    if len(pts) < 50:
        return None

    inside = np.all(abs(pts[:, :2]) < basket.span / 2 - 0.010, axis=1)
    # Basket bottom floor is typically around z ~ -0.095..-0.115 relative to basket.top;
    # boxes rise >= 20 mm above floor (-0.095..0.010), cartons/bottles rise up to +0.130 m above top rim.
    if kind == "box":
        z_low, z_high = -0.105, 0.035
    elif kind in ("carton", "bottle"):
        z_low, z_high = -0.085, 0.135
    else:
        z_low, z_high = -0.095, 0.025

    mask = inside & (pts[:, 2] > z_low) & (pts[:, 2] < z_high)
    cand = pts[mask]
    if len(cand) < 30:
        return None

    # Check if the candidate points are genuinely elevated above the empty basket floor:
    # measure the lowest interior percentile across the whole bin as floor proxy.
    all_inside = pts[inside & (pts[:, 2] > -0.15) & (pts[:, 2] < 0.14)]
    if len(all_inside) >= 60:
        floor_z = float(np.quantile(all_inside[:, 2], 0.08))
    else:
        floor_z = -0.115

    # Search around expected placement first (allowing realistic slide/tilt up to 75 mm inside bin)
    radius = float(np.max(half_extents)) + 0.040
    near = cand[np.linalg.norm(cand[:, :2] - expected, axis=1) < radius]
    if len(near) < 25:
        return None

    top_z = float(np.quantile(near[:, 2], 0.94))
    # Reject flat empty basket floor (must protrude at least 18 mm above floor proxy or above -0.078 m)
    if top_z < max(floor_z + 0.018, -0.082):
        return None

    cap = near[near[:, 2] > top_z - 0.018, :2]
    if len(cap) < 18:
        return None
    lo, hi = np.quantile(cap, [0.05, 0.95], axis=0)
    centre = (lo + hi) / 2
    # Must be inside bin footprint and within physically plausible offset from expected landing
    if np.linalg.norm(centre - expected) > 0.075:
        return None
    return centre
