"""Fit a grasp to the entry, support and escape geometry of a constrained receiver."""

from dataclasses import dataclass, replace

import numpy as np

from ..libero40 import kitchen_oven as door
from ..libero40.kitchen_book import caddy
from ..libero40.kitchen_common import above, goto, let_go, pinch, turn
from ..libero40.kitchen_vision import Scene, Unresolved
from ..libero40.motion import down
from .geometry import Route


@dataclass(frozen=True)
class Insertion:
    part: str
    pick: np.ndarray
    jaw: np.ndarray
    lift: np.ndarray
    entry: np.ndarray
    release: np.ndarray
    final: np.ndarray
    approach: float
    tolerance: float
    exit_speed: float
    fixture: object
    color_key: str = "yellow"
    mid_rot: np.ndarray | None = None
    bypass: float = 0.0
    closure_depth: float = 0.0

    def _midpoint(self):
        mid = 0.5 * (self.lift + self.entry)
        mid[2] = max(self.lift[2], self.entry[2]) + 0.02
        mid[0] += 0.5 * self.bypass
        return mid

    def predict(self, bot, reserve):
        path = Route.start(bot)
        legs = [([above(self.pick, self.pick[2] + self.approach), self.pick, self.lift], self.jaw)]
        if self.mid_rot is not None:
            mid_pt = self._midpoint()
            legs.append(([mid_pt], self.mid_rot))
        legs.append((self._cavity_points() + self._escape(), self.final))
        for points, rotation in legs:
            path = path.extend(points, rotation)
            if path is None:
                raise Unresolved("insertion or withdrawal unreachable")
        expected = path.ticks + 50 + reserve
        bot.event(
            "insertion",
            part=self.part,
            grip=self.pick,
            entry=self.entry,
            release=self.release,
            escape=self.entry,
            ticks=expected,
            closure_reserve=reserve,
        )
        if expected > bot.limit - bot.steps:
            raise Unresolved("insufficient insertion budget")

    def _escape(self):
        if self.part != "handle":
            return [self.entry]
        # Clear the loop axially before any lateral bypass or upward motion.
        return [self.release - [0.0, 0.060, 0.0], self.entry]

    def _cavity_points(self):
        if self.part != "handle":
            return [self.entry, self.release]
        # Clear the sill with the bottom of the rotated load before lowering.
        # Unwind a lateral bypass before the payload reaches the near jamb.
        points = [self.entry]
        if self.bypass:
            points.append(self.entry + [-0.68 * self.bypass, 0.022, 0.0])
        high = above(self.release, self.entry[2])
        high[1] -= self.closure_depth
        if self.mid_rot is not None:
            high[1] -= 0.009
        return [*points, high, self.release]

    def refit(self, bot, offset):
        """Propagate a measured, rotated handle displacement to entry and withdrawal."""
        offset = np.asarray(offset, dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > 0.008:
            raise Unresolved("uncertain load transform")
        correction = np.where(abs(offset) > 0.002, -offset, 0.0)
        moved = replace(self, entry=self.entry + correction, release=self.release + correction)
        route = Route.start(bot)
        if moved.mid_rot is not None:
            route = route.extend([moved._midpoint()], moved.mid_rot)
        if route is not None:
            route = route.extend(moved._cavity_points() + moved._escape(), moved.final)
        reserve = 600 if moved.closure_depth else 0
        needed = None if route is None else route.ticks + 29 + reserve
        bot.event(
            "loaded_insertion",
            measured_offset=offset,
            correction=correction,
            entry=moved.entry,
            release=moved.release,
            escape=moved._escape(),
            remaining=bot.limit - bot.steps,
            ticks=needed,
        )
        if needed is None or needed > bot.limit - bot.steps:
            raise Unresolved("loaded insertion or withdrawal unavailable")
        return moved

    def execute(self, bot, *, on_lift=None):
        pinch(bot, self.pick, self.jaw, approach=self.approach)
        goto(bot, self.lift, self.jaw, self.exit_speed)
        if bot.width < 0.035:
            raise Unresolved("lost payload")
        if on_lift:
            offset = on_lift()
            if self.part == "handle":
                return self.refit(bot, offset)._place(bot, verify_load=True)
        return self._place(bot, verify_load=on_lift is not None)

    def _place(self, bot, *, verify_load):
        if self.mid_rot is not None:
            mid_pt = self._midpoint()
            goto(bot, mid_pt, self.mid_rot, 0.006)
        for point in self._cavity_points()[:-1]:
            try:
                goto(bot, point, self.final, 0.006)
            except Unresolved:
                bot.event(
                    "entry_interrupted", target=point, residual=point - bot.p, width=bot.width
                )
                raise
        if self.part == "handle":
            reached = bot.move(self.release, self.final, speed=0.0015, tol=0.002, max_steps=290)
            residual = self.release - bot.p
            bot.event("seating", residual=residual, arrived=reached, width=bot.width)
            if not reached and np.linalg.norm(residual) > self.tolerance:
                # Unload the position servo at the measured joints. Do not
                # advance, open, or retreat with an unverified payload.
                bot.hold(1)
                raise Unresolved("loaded descent interrupted")
        else:
            goto(bot, self.release, self.final, 0.003, contact=self.tolerance)
        if verify_load and bot.width < 0.035:
            raise Unresolved("payload slipped before release")
        if self.part == "handle":
            bot.event("cavity_entry", actual=bot.p, expected=self.release, width=bot.width)
            bot.hold(4)
            released_at = bot.p.copy()
            bot.open(18)
            bot.event("release_aperture", width=bot.width)
            if bot.width <= 0.55:
                raise Unresolved("release aperture obstructed")
            for pt in self._escape():
                goto(bot, pt, self.final, 0.005, contact=0.009)
                if bot.width <= 0.55:
                    raise Unresolved("gripper obstructed on escape")
            bot.hold(7)
            bot.event("withdrawn", position=bot.p, expected=self.entry)
            return released_at
        else:
            let_go(bot, self.entry, self.final)
            return None

    def observe_effect(self, bot, *, frame=None):
        scene = Scene(bot.observe() if frame is None else frame)
        if self.part == "handle":
            low, high = door.exposed_handle(
                scene, self.release, self.fixture.shelf[2], color_key=self.color_key
            )
            bot.event("exposed_handle", low=low, high=high, color=self.color_key)
            return True
        # The spine should no longer stand at the source. Look for new depth
        # in the open bay above the supporting divider.
        f = self.fixture
        source = np.linalg.norm(scene.xyz[:, :, :2] - f.book[:2], axis=2) < 0.043
        source_count = int(np.sum(source & (abs(scene.z - f.book[2]) < 0.008)))
        slot = (abs(scene.x - f.bay[0]) < 0.032) & (abs(scene.y - f.bay[1]) < 0.065)
        points = scene.xyz[slot & (scene.z > f.divider + 0.012) & (scene.z < self.entry[2] - 0.025)]
        bot.event("slot_check", source=source_count, bay=len(points))
        return source_count < 40 and len(points) > 25


def edge_insertion(scene):
    f = caddy(scene)
    p = f.book - [0.0, 0.0, 0.016]
    height = f.rim + p[2] - scene.table + 0.061
    # Enter parallel to the long walls and tip towards the lower divider.
    # Keep the bottom edge in the back half of the measured bay.
    pitch = 16.5
    length = p[2] - scene.table
    # Place the lower edge in the bay before opening. On a free drop,
    # sliding past the pads can rotate the book away from the divider.
    release = above(f.bay, max(scene.table + length, f.divider + 0.038))
    release[0] += length * np.sin(np.deg2rad(pitch)) - 0.013
    return Insertion(
        "edge",
        p,
        down(f.jaw),
        above(p, height),
        above(release, height),
        release,
        turn("y", pitch) @ down(0.0),
        0.086,
        0.008,
        0.005,
        f,
    )


def _measure_handle_y_sign(scene: Scene, mug) -> float:
    """Estimate whether the mug handle protrudes along -Y or +Y strictly from public RGB-D."""
    d = scene.xyz[:, :, :2] - mug.xy
    r = np.linalg.norm(d, axis=2)
    mask = (
        (r > mug.radius + 0.008)
        & (r < mug.radius + 0.048)
        & (scene.z > scene.table + 0.015)
        & (scene.z < mug.z - 0.005)
    )
    pts = scene.xyz[mask]
    if len(pts) >= 40:
        med_dy = float(np.median(pts[:, 1] - mug.xy[1]))
        if med_dy > 0.020:
            return 1.0
        if med_dy < -0.020:
            return -1.0
    raise Unresolved("handle direction unmeasured")


def handle_insertion(scene, oven, *, color_key="yellow", mug_override=None, close=False):
    mug = mug_override if mug_override is not None else scene.mugs().get(color_key)
    if mug is None:
        raise Unresolved(f"handle not bound for color={color_key}")
    y_sign = _measure_handle_y_sign(scene, mug)
    final_jaw = turn("x", 46.0) @ down()
    if y_sign > 0:
        p = np.r_[mug.xy + [0.0, 0.069], mug.z - 0.034]
        pick_jaw = turn("z", 180.0) @ final_jaw
        mid_rot = turn("z", 90.0) @ final_jaw
    else:
        p = np.r_[mug.xy + [0.0, -0.069], mug.z - 0.034]
        pick_jaw = final_jaw
        mid_rot = None
    # Reserve the sill crossing separately from the final vertical descent.
    # Transit with a rotated payload needs more roof clearance. Its shorter
    # handle already clears the leaf, so stop the high approach at the lip.
    # Tilt under the handle grasp lowers the far edge after a half turn.
    # Leave clearance for that edge and never continue pressing to center the wrist.
    depth = 0.065 if mid_rot is not None else 0.067
    cushion = 0.012 if mid_rot is not None else 0.004
    extra = 0.013 if close else 0.0
    end = oven.shelf + [0.0, -depth + extra, p[2] - scene.table + cushion]
    entry = end + [0.0, depth - extra - 0.225, (0.027 if mid_rot is not None else 0.014) - cushion]
    return Insertion(
        "handle",
        p,
        pick_jaw,
        above(p, entry[2]),
        entry,
        end,
        final_jaw,
        0.09,
        0.010,
        0.004,
        oven,
        color_key,
        mid_rot,
        closure_depth=extra,
    )


def closure_envelope(height, radius, headroom, setback, *, tolerance=0.010):
    """Return an admissible handle arc. An empty arc needs no secondary contact."""
    if not np.isfinite([height, radius, headroom, setback]).all() or height >= headroom:
        return None
    if setback > tolerance:
        return ()
    result = []
    for angle in (9.0, 18.0, 27.0, 36.0, 44.0):
        a = np.deg2rad(angle)
        if height * np.cos(a) + (0.069 + radius) * np.sin(a) >= headroom:
            break
        result.append(angle)
    return tuple(result) or None


def swing_margin(offset, radius, reach, angle, *, guard=0.025):
    """Clearance to the sector swept by a hinged leaf, including its handle."""
    phase = np.arctan2(offset[1], offset[0])
    if angle <= phase <= 0:
        return float(np.linalg.norm(offset) - reach - radius - guard)
    gaps = []
    for ray in (angle, 0.0):
        axis = np.array([np.cos(ray), np.sin(ray)])
        projection = np.clip(offset @ axis, 0.0, reach)
        gaps.append(np.linalg.norm(offset - projection * axis))
    return float(min(gaps) - radius - guard)


def avoid_neighbours(move, cup, neighbours):
    """Offset the transfer and return corridor together, preserving the release site."""
    low, high = sorted((move.pick[1], move.entry[1]))
    shift = 0.0
    for other in neighbours:
        if low - other.radius < other.xy[1] < high + other.radius:
            gap = move.entry[0] - other.xy[0]
            clearance = other.radius + max(cup.radius, 0.055) + 0.012
            if abs(gap) < clearance:
                delta = np.copysign(clearance, gap) - gap
                if shift * delta < 0:
                    raise Unresolved("no common bypass corridor")
                if abs(delta) > abs(shift):
                    shift = float(delta)
    return replace(move, entry=move.entry + [shift, 0.0, 0.0], bypass=shift)


def axial_insertion(offset, tool_half_width, aperture_half_width, travel, *, error_m, step_m):
    """Bound the full straight insertion (fixed-axis tool, no lateral authority)."""
    dimensions = np.asarray([tool_half_width, aperture_half_width, travel, error_m, step_m], float)
    if not np.isfinite(dimensions).all() or dimensions.min() <= 0:
        raise ValueError("invalid axial capability")
    xy = np.asarray(offset, float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise Unresolved("unmeasured insertion offset")
    margin = aperture_half_width - tool_half_width - np.abs(xy) - error_m
    if margin.min() <= 0:
        return dict(status="misaligned", margin=margin.tolist(), commands=[])
    n = int(np.ceil(travel / step_m))
    return dict(
        status="aligned",
        margin=margin.tolist(),
        commands=np.linspace(0.0, travel, n + 1)[1:].tolist(),
    )
