"""Fit a grasp to the entry, support and escape geometry of a constrained receiver."""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull

from ..libero40 import kitchen_oven as door
from ..libero40.finger_sweep import _FINGER, _PAD
from ..libero40.kitchen_book import caddy
from ..libero40.kitchen_common import above, goto, let_go, pinch, turn
from ..libero40.kitchen_vision import Scene, Unresolved
from ..libero40.motion import down, release_for_retreat
from .capabilities import resolve_bot_capability
from .carried_planner import RANKING_MODES, CandidateSpec, select_candidate
from .contact_state import ContactPhase
from .geometry import Route
from .transfer_evidence import _segment_hits


def cavity_sweep(move, cloud, cup, height, *, offset=(0., 0., 0.), capability=None):
    """Visible collisions from the lip to placement and back, in base metres.

    Uses calibrated palm/jaw envelope bounds from `capability` (defaulting to
    the Panda hand.stl envelope in the right_hand frame). Includes full jaw
    travel on escape and 2 mm tracking error allowance.
    """
    path = move._cavity_points()
    loaded = len(path) - 1
    path += move._escape()
    points = np.asarray(cloud, float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or not np.isfinite(path).all()
            or not np.isfinite(move.final).all() or not np.isfinite(offset).all()
            or not np.isfinite(np.r_[cup.xy, cup.z, move.pick]).all()
            or not np.isfinite([cup.radius, height]).all() or min(cup.radius, height) <= 0):
        raise Unresolved("missing cavity geometry")
    cap = capability or resolve_bot_capability(None)
    slope = float(getattr(cap, "palm_taper_slope", 0.26))
    taper_lo, taper_hi = getattr(cap, "palm_taper_bounds", (-0.065, 0.0086))
    p_lo = getattr(cap, "palm_local_lo", (-0.032, -0.104, -0.123))
    p_hi = getattr(cap, "palm_local_hi", (0.032, 0.1005, -0.031))
    jaw_half = np.asarray(getattr(cap, "jaw_local_half", (0.013, 0.069, 0.030)), float)
    axes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, slope], [-1, 0, slope]])
    local = points @ move.final
    projected = local @ axes.T
    lo = np.array([p_lo[0], p_lo[1], p_lo[2], taper_lo, taper_lo]) - .0021
    hi = np.array([p_hi[0], p_hi[1], p_hi[2], taper_hi, taper_hi]) + .0021
    center, half = (lo + hi) / 2, (hi - lo) / 2
    top = move.final @ move.jaw.T @ (np.r_[cup.xy, cup.z] - move.pick) + offset
    body = top - [0., 0., height / 2]
    size = np.array([cup.radius, cup.radius, height / 2]) + .002
    hits = []
    for i, (a, b) in enumerate(zip(path, path[1:])):
        u, v = a @ move.final, b @ move.final
        hits.append(dict(
            palm=_segment_hits(projected, u @ axes.T + center, v @ axes.T + center, half),
            jaws=_segment_hits(local, u - [0, 0, .018], v - [0, 0, .018], jaw_half),
            cup=_segment_hits(points, a + body, b + body, size) if i < loaded else 0,
        ))
    return hits


def _jamb_offsets(move, cloud, *, capability=None):
    """Move only as far as the observed jamb requires. The far side may be hidden."""
    yield 0.
    cap = capability or resolve_bot_capability(None)
    pos_reach, neg_reach = getattr(cap, "asymmetric_palm_reach", (0.1005, 0.104))
    local = cloud - move.fixture.shelf
    band = (abs(local[:, 1] + .082) < .012) & (local[:, 2] > .010) & (local[:, 2] < .14)
    for side, reach in ((-1, pos_reach), (1, neg_reach)):
        wall = side * local[band, 0]
        wall = wall[wall > .05]
        if len(wall) >= 25:
            shift = reach + .0025 - float(np.quantile(wall, .005))
            if 0. < shift <= .020:
                yield -side * shift


def fit_cavity(bot, move, cloud, cup, height, neighbours, reserve, *, capability=None, ranking_mode=None):
    """Select a jamb-clear cavity path through the shared carried_planner pipeline."""
    use_planner = all(hasattr(bot, key) for key in ("p", "R", "q", "limit"))
    if use_planner and ranking_mode not in RANKING_MODES:
        raise ValueError("cavity planning requires an explicit ranking mode")
    cap = capability or resolve_bot_capability(bot)
    specs: list[CandidateSpec] = []
    sweep_cache: dict[str, Any] = {}
    dy_candidates = (0.0, -0.006, -0.009, -0.012, -0.015) if move.part == "handle" else (0.0,)
    has_oven_bounds = hasattr(move.fixture, "shelf") and hasattr(move.fixture, "hinge")
    if has_oven_bounds:
        shelf_y = float(move.fixture.shelf[1])
        panel_edge_y = max(float(move.fixture.hinge[1]) + 0.010, shelf_y - 0.082)
    else:
        shelf_y = float(move.release[1])
        panel_edge_y = -np.inf
    idx = 0
    for dy in dy_candidates:
        candidate_release_y = float(move.release[1]) + dy
        if dy < 0.0 and move.closure_depth > 0.0 and move.closure_depth + dy < 0.003:
            bot.event("cavity_rejected", lateral_m=0.0, depth_m=dy, reason="closure_depth_margin")
            continue
        if dy < 0.0 and has_oven_bounds:
            # Keep the mug seated within safe tray support depth and handle behind door panel.
            if (
                candidate_release_y - shelf_y < -0.075
                or candidate_release_y < panel_edge_y + 0.010
                or (move.closure_depth > 0.0 and candidate_release_y < shelf_y - 0.082 + 0.003)
            ):
                bot.event("cavity_rejected", lateral_m=0.0, depth_m=dy, reason="tray_or_panel_margin")
                continue
        for dx in _jamb_offsets(move, cloud, capability=cap):
            trial = replace(
                move,
                entry=move.entry + [dx, 0.0, 0.0],
                release=move.release + [dx, dy, 0.0],
            )
            try:
                trial = avoid_neighbours(trial, cup, neighbours)
                hits = cavity_sweep(trial, cloud, cup, height, capability=cap)
                bot.event("cavity_sweep", lateral_m=dx, depth_m=dy, segments=hits)
            except Unresolved as exc:
                bot.event("cavity_rejected", lateral_m=dx, depth_m=dy, reason=str(exc))
                continue
            legs = [((above(trial.pick, trial.pick[2] + trial.approach), trial.pick, trial.lift), trial.jaw)]
            if trial.mid_rot is not None:
                legs.append(((trial._midpoint(),), trial.mid_rot))
            cavity_pts = tuple(trial._cavity_points())
            legs.append((cavity_pts, trial.final))
            ret_legs = (
                ((tuple(cavity_pts[-2::-1]), trial.final),) if trial.part == "handle" else ()
            )
            cid = f"cavity_{idx}_dx{dx:+.4f}_dy{dy:+.4f}"
            idx += 1
            sweep_cache[cid] = hits
            specs.append(
                CandidateSpec(
                    candidate_id=cid,
                    caller="cavity_insertion",
                    goal_keys=(f"cavity:{trial.part}",),
                    order=(trial.part,),
                    method=f"{trial.part}_cavity",
                    legs=tuple(legs),
                    escape_legs=((tuple(trial._escape()), trial.final),),
                    return_legs=ret_legs,
                    return_from_leg=len(legs) - 1 if ret_legs else None,
                    nominal_margin_m=max(0.0, 0.020 - abs(dx) - 0.5 * abs(dy)),
                    overhead_ticks=50,
                    closure_reserve_ticks=int(reserve),
                    return_reserve_ticks=21,
                    successor_constraints={
                        "reserve_closure": bool(reserve),
                        "lateral_shift_m": float(dx),
                        "depth_shift_m": float(dy),
                    },
                    required_observations=("cavity:jamb", "post_lift:rim", "post_release:exposed_handle"),
                    require_cloud=True,
                    payload=(dx, trial, hits),
                )
            )

    if not specs:
        raise Unresolved("no clear cavity path and withdrawal")

    # Preserve historical exact predict() semantics when a caller replaces predict (e.g. unit tests)
    if not use_planner:
        for spec in specs:
            dx, trial, hits = spec.payload
            if any(any(h.values()) for h in hits):
                continue
            try:
                trial.predict(bot, reserve)
                return trial
            except Unresolved as exc:
                bot.event("cavity_rejected", lateral_m=dx, reason=str(exc))
        raise Unresolved("no clear cavity path and withdrawal")

    selection = select_candidate(
        specs,
        Route.start(bot, capability=cap),
        cloud,
        caller="cavity_insertion",
        remaining_ticks=int(bot.limit - bot.steps),
        ranking_mode=ranking_mode,
        sweep_fn=lambda spec: sweep_cache.get(spec.candidate_id),
        require_loaded_return=any(s.return_legs for s in specs),
        emit=getattr(bot, "event", None),
    )
    for ev in selection.evaluations:
        if not ev.feasible:
            dx, _, _ = ev.candidate.payload
            bot.event("cavity_rejected", lateral_m=dx, reason=ev.rejection_reason, stage=ev.rejection_stage)
    if selection.chosen is None:
        raise Unresolved("no clear cavity path and withdrawal")
    dx, trial, _ = selection.chosen.candidate.payload
    trial.predict(bot, reserve, capability=cap)
    return trial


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
    brace_book: bool = False

    def _midpoint(self):
        mid = 0.5 * (self.lift + self.entry)
        mid[2] = max(self.lift[2], self.entry[2]) + 0.02
        mid[0] += 0.5 * self.bypass
        return mid

    def _check_return(self, bot, route):
        # A kinematic escape option with the load before seating. Do not
        # execute it blindly after contact or loss of payload evidence.
        if self.part != "handle":
            return
        reverse = route.extend(self._cavity_points()[-2::-1], self.final)
        if reverse is None or reverse.ticks + 21 > bot.limit - bot.steps:
            raise Unresolved("no loaded return to entrance")

    def predict(self, bot, reserve, *, capability=None):
        path = Route.start(bot, capability=capability or resolve_bot_capability(bot))
        legs = [([above(self.pick, self.pick[2] + self.approach), self.pick, self.lift], self.jaw)]
        if self.mid_rot is not None:
            mid_pt = self._midpoint()
            legs.append(([mid_pt], self.mid_rot))
        legs.append((self._cavity_points(), self.final))
        for points, rotation in legs:
            path = path.extend(points, rotation)
            if path is None:
                raise Unresolved("insertion or withdrawal unreachable")
        self._check_return(bot, path)
        path = path.extend(self._escape(), self.final)
        if path is None:
            raise Unresolved("withdrawal unreachable")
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

    def refit(self, bot, offset, *, capability=None):
        """Propagate a measured, rotated handle displacement to entry and withdrawal."""
        offset = np.asarray(offset, dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > 0.008:
            raise Unresolved("uncertain load transform")
        correction = np.where(abs(offset) > 0.002, -offset, 0.0)
        moved = replace(self, entry=self.entry + correction, release=self.release + correction)
        route = Route.start(bot, capability=capability) if capability is not None else Route.start(bot)
        if moved.mid_rot is not None:
            route = route.extend([moved._midpoint()], moved.mid_rot)
        if route is not None:
            route = route.extend(moved._cavity_points(), moved.final)
        if route is not None:
            moved._check_return(bot, route)
            route = route.extend(moved._escape(), moved.final)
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

    def execute(self, bot, *, on_lift=None, check_loaded=None, contact_state=None, capability=None):
        if contact_state is not None:
            if not contact_state.can_regrasp():
                raise Unresolved("uncertain contact before insertion")
            contact_state.transition(ContactPhase.POSSIBLE_HOLD, step=bot.steps, target_role=self.part)
        pinch(bot, self.pick, self.jaw, approach=self.approach)
        goto(bot, self.lift, self.jaw, self.exit_speed)
        if not .035 <= bot.width <= 1.:
            if contact_state is not None:
                contact_state.transition(ContactPhase.EVIDENCE_UNKNOWN, step=int(bot.steps), reason="lost_payload_at_lift")
            raise Unresolved("lost payload")
        if on_lift:
            offset = on_lift()
            if self.part == "handle":
                fitted = self.refit(bot, offset, capability=capability)
                if contact_state is not None:
                    contact_state.transition(ContactPhase.VERIFIED_HOLD, step=bot.steps,
                                             reason="lift_fit", evidence={"object_evidence": True})
                if check_loaded:
                    check_loaded(fitted, offset)
                return fitted._place(bot, verify_load=True, contact_state=contact_state)
        return self._place(bot, verify_load=on_lift is not None, contact_state=contact_state)

    def _place(self, bot, *, verify_load, contact_state=None):
        if self.mid_rot is not None:
            mid_pt = self._midpoint()
            goto(bot, mid_pt, self.mid_rot, 0.006)
        for segment, point in enumerate(self._cavity_points()[:-1]):
            try:
                goto(bot, point, self.final, 0.006)
            except Unresolved:
                if contact_state is not None:
                    contact_state.transition(
                        ContactPhase.STALLED_OR_BLOCKED, step=int(bot.steps),
                        reason=f"entry_interrupted:seg_{segment}",
                    )
                bot.event(
                    "entry_interrupted", segment=segment, target=point, residual=point - bot.p,
                    release_residual=self.release - bot.p, width=bot.width
                )
                raise
        if self.part == "handle":
            reached = bot.move(self.release, self.final, speed=0.0015, tol=0.002, max_steps=290)
            residual = self.release - bot.p
            bot.event("seating", residual=residual, arrived=reached, width=bot.width)
            if not reached and np.linalg.norm(residual) > self.tolerance:
                # Unload the position servo at the measured joints. Do not
                # advance, open, or retreat with an unverified payload.
                if contact_state is not None:
                    contact_state.transition(ContactPhase.PENDING_UNLOAD, step=int(bot.steps), reason="seating_interrupted")
                bot.hold(1)
                if contact_state is not None:
                    contact_state.transition(ContactPhase.STALLED_OR_BLOCKED, step=int(bot.steps), reason="loaded_descent_stopped")
                raise Unresolved("loaded descent interrupted")
        else:
            guided = self.brace_book
            goto(bot, self.release, self.final, .0015 if guided else .003,
                 tol=.0008 if guided else .002, contact=self.tolerance)
        if verify_load and not .035 <= bot.width <= 1.:
            raise Unresolved("payload slipped before release")
        if self.part == "handle":
            bot.event("cavity_entry", actual=bot.p, expected=self.release, width=bot.width)
            bot.hold(4)
            released_at = bot.p.copy()
            if contact_state is not None:
                contact_state.transition(ContactPhase.OPEN_UNCONFIRMED, step=bot.steps,
                                         reason="await_open_and_object_evidence")
            if not release_for_retreat(bot, empty=getattr(bot, "empty_opening", None), ticks=18):
                raise Unresolved("release opening unconfirmed")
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
        if self.brace_book:
            # A bright page edge close to the middle of the opening can be
            # an upright book that sprang back instead of resting on the divider.
            pages = ((abs(scene.x - f.bay[0]) < .05) & (abs(scene.y - f.bay[1]) < .056)
                     & (scene.z > f.divider + .012) & (scene.z < f.rim + .016) & (scene.red > 70))
            top = scene.xyz[pages]
            if len(top) < 60 or np.ptp(top[:, 1]) < .072:
                return False
            lean = float(np.median(top[:, 0]) - f.bay[0])
            bot.event("book_brace", offset_m=lean, samples=len(top))
            if lean < .019:
                return False
        return source_count < 40 and len(points) > 25


def _book_release(scene, rack, length, release, pitch):
    """Fit both the book and the opening fingers between the measured walls."""
    relative = scene.xyz - rack.bay
    inside = (abs(relative[:, :, 0]) < .08) & (abs(relative[:, :, 1]) < .04)
    walls = relative[inside & (scene.h > .055) & (scene.h < .19)]
    back = walls[walls[:, 0] < 0., 0]
    front = walls[walls[:, 0] > 0., 0]
    if min(len(back), len(front)) < 45:
        raise Unresolved("book bay not measured")

    def clear(center, axes):
        local = (walls - (center - rack.bay)) @ axes
        travel = np.array([0., 0., .23]) @ axes
        for sign in (-1, 1):
            for mesh in (_FINGER, _PAD):
                opened = (mesh + [0., .041, 0.]) * [sign, sign, 1.]
                closed = (mesh + [0., .012, 0.]) * [sign, sign, 1.]
                hull = np.vstack((opened, closed, opened + travel, closed + travel))
                planes = ConvexHull(hull).equations
                if np.any(np.all(local @ planes[:, :3].T + planes[:, 3] <= .002, axis=1)):
                    return False
        return True

    if clear(release, turn("y", pitch) @ down(0.)):
        return release, pitch, length
    spine = scene.xyz[(abs(scene.z - rack.book[2]) < .008)
                      & (abs(scene.y - rack.book[1]) < .08) & (abs(scene.x - rack.book[0]) < .08)]
    if len(spine) < 50:
        raise Unresolved("missing book thickness")
    half = np.ptp((spine - rack.book) @ down(rack.jaw), axis=0)[1] / 2
    if not .012 <= half < .024:
        raise Unresolved("ambiguous book thickness")
    # Grip near the upper edge. Search low to high: accepting the first
    # feasible steep pitch leaves the book hanging above the floor and
    # it rebounds upright on the divider when the fingers open.
    def options():
        for rise in np.arange(0., .024, .00025):
            for angle in (17., 16.75, 17.25, 16.5, 17.5, 17.75, 18., 16., 18.5, 15.5, 19., 20., 21.):
                yield length + .013, angle, rise
        # A thick spine may need the original lower grip for full jaw clearance.
        for angle in (17., 18., pitch, 19., 20., 21.):
            for rise in np.arange(0., .024, .0005):
                yield length + .007, angle, rise

    for grip_height, angle, rise in options():
        a = np.deg2rad(angle)
        z = release[2] + rise
        # Rear lower corner and forward face at the top of the divider.
        lo = back.max() + grip_height * np.sin(a) + half * np.cos(a) + .002
        hi = front.min() + (z - rack.divider) * np.tan(a) - half / np.cos(a) - .002
        if lo > hi or z - grip_height * np.cos(a) + half * np.sin(a) >= rack.divider:
            continue
        for offset in (lo, (lo + hi) / 2, hi):
            center = np.array([rack.bay[0] + offset, rack.bay[1], z])
            if clear(center, turn("y", angle) @ down(0.)):
                return center, angle, grip_height
    raise Unresolved("book and finger clearance incompatible")


def edge_insertion(scene):
    f = caddy(scene)
    p = f.book - [0.0, 0.0, 0.016]
    # Enter parallel to the long walls and tip towards the lower divider.
    # Keep the bottom edge in the back half of the measured bay.
    pitch = 16.5
    length = p[2] - scene.table
    # Place the lower edge in the bay before opening. On a free drop,
    # sliding past the pads can rotate the book away from the divider.
    release = above(f.bay, max(scene.table + length, f.divider + 0.038))
    release[0] += length * np.sin(np.deg2rad(pitch)) - 0.013
    release, pitch, length = _book_release(scene, f, length, release, pitch)
    guided = length > p[2] - scene.table
    if guided:
        p[2] = scene.table + length
    height = f.rim + p[2] - scene.table + .061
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
        brace_book=guided,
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


def swing_margin(offset, radius, reach, angle, *, guard=0.025, end_angle=0.0):
    """Clearance to the sector swept by a hinged leaf, including its handle."""
    phase = np.arctan2(offset[1], offset[0])
    if angle <= phase <= end_angle:
        return float(np.linalg.norm(offset) - reach - radius - guard)
    gaps = []
    for ray in (angle, end_angle):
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
