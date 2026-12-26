"""Bowl-rim transfers and prismatic cabinet operations from public observations.

The same approach, carry, and release skills operate on named support roles.
Only the task program below binds role names to benchmark instructions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .bowls_reacquire import acquire_pair, detections, displaced_receiver, right_and_place
from .bowls_vision import cabinet, choose_bowl, find_plate, find_stove, rail, rims
from .experience import RIM_SLIP_M
from .motion import cartesian_path, down, release_for_retreat

PROGRAMS = {
    8: ("only", "bottom_and_close"),
    10: ("only", "plate"),
    12: ("only", "open_top_and_place"),
    17: ("only", "stove"),
    18: ("only", "cabinet"),
    19: (None, "open_middle"),
}

# Named spatial roles learned from the public layouts. The first role is
# manipulated. Its partner must be identified separately and kept still.
SPATIAL = {
    30: ("cookies", "stove"),
    31: ("drawer", "cabinet"),
    32: ("ramekin", "on_cookies"),
    33: ("stove", "cabinet"),
    34: ("between", "by_ramekin"),
    35: ("cookies", "cabinet"),
    36: ("plate", "by_ramekin"),
    37: ("ramekin", "by_cookies"),
    38: ("center", "by_plate"),
    39: ("cabinet", "stove"),
}
PROGRAMS.update({index: (relation, "plate") for index, (relation, _) in SPATIAL.items()})
_Z = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Transfer:
    R: np.ndarray
    grip: np.ndarray
    release: np.ndarray
    high: float
    risk: int
    entry_offset: float = 0.0
    staging_height: float = 0.0
    rail_setback: float = 0.0

    @property
    def approach(self):
        return np.r_[self.grip[:2], self.high]

    @property
    def transit(self):
        return np.r_[self.release[0], self.release[1] - self.entry_offset, self.high]

    @property
    def descent(self):
        if self.staging_height:
            # Clear the front lip before crossing, then lower into the seat.
            high = self.release + self.staging_height * _Z
            crossing = high - [0., self.rail_setback, 0.]
            low = self.release - [0., self.rail_setback, 0.]
            return high - [0., self.entry_offset, 0.], crossing, low, self.release
        if self.entry_offset:
            return (self.release - [0.0, self.entry_offset, 0.0], self.release)
        return (self.release,)


def _hand_risk(points, p, R):
    """Swept open fingers and palm. The intended rim passes between the fingers."""
    delta = points - p
    x, y, z = (delta @ R).T
    fingers = (abs(x) < 0.015) & (abs(abs(y) - 0.045) < 0.013) & (z < 0.009)
    palm = (abs(x) < 0.035) & (abs(y) < 0.10) & (z < -0.042)
    return int(fingers.sum() + 2 * palm.sum())


def _nearby(frame, center, p):
    xyz = frame.xyz
    # Exclude the robot already visible in this frame, not the cabinet edge.
    mask = (xyz[:, :, 0] - center[0]) ** 2 + (xyz[:, :, 1] - center[1]) ** 2 < 0.165**2
    points = xyz[mask & (xyz[:, :, 2] > 0.004)]
    return points[
        (points[:, 2] < p[2] - 0.016) | (np.linalg.norm(points[:, :2] - p[:2], axis=1) > 0.122)
    ]


def _reachable(bot, transfer):
    p, R, q = bot.p, bot.R, bot.q
    for goal in (
        transfer.approach,
        transfer.grip,
        transfer.approach,
        transfer.transit,
        *transfer.descent,
    ):
        path = cartesian_path(p, R, q, goal, transfer.R)
        if path is None:
            return False
        p, R, q = goal, transfer.R, path[-1]
    return True


def _plan(bot, frame, rim, target, *, facing=0, avoid=None, entry_offset=0.0, accept=None, transit_floor=0.0, grip_depth=0.009):
    src = _nearby(frame, rim.center, bot.p)
    dst = _nearby(frame, target, bot.p)
    # The destination specifies a bottom height. The exposed lip is about
    # 51 mm above the table. Reserve another 13 mm for slip during a carry.
    angles = [90, -90, 135, 45, -135, -45, 180, 0]
    if facing:
        angles.sort(key=lambda angle: -facing * np.sin(np.radians(angle)))
    candidates = []
    for angle in angles:
        yaw = np.radians(angle)
        radial = np.array([np.cos(yaw), np.sin(yaw)])
        if avoid is not None and radial @ avoid > 0.99:
            continue
        offset = (rim.radius - 0.010) * radial
        xy = rim.center[:2] + offset
        grip = np.r_[xy, rim.height_at(xy) - grip_depth]
        # Symmetric finger order keeps the wrist close to the home roll.
        R = down(yaw % np.pi)
        nominal = target + np.r_[offset, 0.051 + grip[2] - rim.center[2]]
        high = max(0.225, grip[2] + 0.077, nominal[2] + 0.088, transit_floor)
        release = nominal + RIM_SLIP_M * _Z
        risk = _hand_risk(src, grip, R) + _hand_risk(dst, release, R)
        candidates.append(Transfer(R, grip, release, high, risk, entry_offset))
    for plan in sorted(candidates, key=lambda item: item.risk):
        if _reachable(bot, plan) and (accept is None or accept(plan)):
            return plan
    return None


def _move(bot, p, R, **kwargs):
    if bot.move(p, R, **kwargs):
        return True
    bot.event("bowl_motion_blocked", p=bot.p, target=p)
    return False


def transfer(bot, frame, rim, target, *, facing=0, entry_offset=0.0, plate=None, accept=None,
             on_lift=None, transit_floor=0.0, on_transit=None):
    """Preflight the whole path, then lift vertically before horizontal transit."""
    avoid = None
    grip_depth = 0.009
    for attempt in range(2):
        plan = _plan(
            bot, frame, rim, target, facing=facing, avoid=avoid, entry_offset=entry_offset,
            accept=accept, transit_floor=transit_floor, grip_depth=grip_depth,
        )
        if plan is None:
            bot.event("rim_route_unavailable", rim=rim.center, target=target)
            if not attempt and plate is not None and rim.normal[2] > 0.98 and not transit_floor:
                return right_and_place(bot, frame, rim, plate, extend=True)
            return False
        bot.event(
            "rim_plan",
            rim=rim.center,
            normal=rim.normal,
            grip=plan.grip,
            release=plan.release,
            high=plan.high,
            risk=plan.risk,
            attempt=attempt,
        )
        R = plan.R
        if not _move(bot, plan.approach, R):
            return False
        if not _move(bot, plan.grip, R, speed=0.005, tol=0.0014):
            return False
        empty = getattr(bot, "width", None)
        bot.close()
        if not _move(bot, plan.approach, R, speed=0.005):
            return False
        if 0.032 <= bot.width < 0.45:
            break
        slipped = bot.width < 0.032
        bot.event("rim_aperture_inconsistent", width=bot.width)
        if attempt or bot.steps > 1550:
            return False
        # An empty pinch permits a fresh localization before changing the side.
        if not release_for_retreat(bot, empty=empty):
            return False
        frame = bot.observe()
        fresh = [b for b in rims(frame) if np.linalg.norm(b.center - rim.center) < 0.055]
        if not fresh:
            # A high wrist can still occlude the original spot in the outer view.
            if not _move(bot, bot.p - np.array([0.108, 0.0, 0.0]), R):
                return False
            frame = bot.observe()
            fresh = [b for b in rims(frame) if np.linalg.norm(b.center - rim.center) < 0.055]
        if len(fresh) != 1:
            return False
        avoid = plan.grip[:2] - rim.center[:2]
        avoid = avoid / np.linalg.norm(avoid)
        if slipped:
            # A slip to empty pinch after closing on a tapered or heavier rim retries deeper.
            grip_depth = 0.013
        rim = fresh[0]
    if on_lift is not None:
        plan = on_lift(rim, plan)
        if plan is None:
            return False
    if not _move(bot, plan.transit, R, speed=0.007):
        return False
    if on_transit is not None:
        on_transit()
    bot.event("descent", target=plan.release)
    for point in plan.descent[:-1]:
        if not _move(bot, point, R, speed=0.005, tol=0.0015 if plan.staging_height else 0.003):
            return False
    if not bot.move(plan.release, R, speed=0.005, tol=0.003):
        # A seated payload can block the last millimetres of descent. Only
        # open near the planned footprint and inside its bounded drop height.
        if plan.staging_height:
            return False
        residual = bot.p - plan.release
        if np.linalg.norm(residual[:2]) > 0.006 or not -0.003 <= residual[2] <= 0.010:
            return False
        bot.event("rim_contact_release", residual=residual)
    if not release_for_retreat(bot, empty=empty):
        return False
    if not _move(bot, plan.transit, R, speed=0.006):
        return False
    bot.hold()
    return True


def _open_drawer(bot, roof, handle, level):
    """Close around the bar along its short vertical axis. Move along the rail."""
    axis = np.array([0.0, 1.0, 0.0])
    R = Rotation.from_euler("x", -83.0, degrees=True).as_matrix() @ down(np.pi / 2)
    touch = handle - 0.003 * axis
    pre = touch + 0.097 * axis + 0.014 * _Z
    high = pre + 0.135 * _Z
    for goal in (high, pre, touch):
        if not _move(bot, goal, R, speed=0.006):
            return None
    width = bot.close()
    start = bot.p.copy()
    bot.move(touch + 0.171 * axis, R, speed=0.004, tol=0.002, max_steps=95)
    motion = (bot.p - start) @ axis
    bot.event("drawer_pull", level=level, width_start=width, width_end=bot.width, travel=motion)
    bot.open()
    clear = bot.p + 0.079 * axis + 0.010 * _Z
    if not _move(bot, clear, R) or not _move(bot, clear + 0.15 * _Z, R):
        return None
    bot.hold()
    end = rail(bot.observe(), roof, level)
    distance = None if end is None else (end - handle) @ axis
    bot.event("rail_after_pull", handle=end, travel=distance)
    if distance is None or distance < 0.135:
        return None
    return end


def _drawer_target(handle, closed_handle, roof, facing):
    """Aim at the middle of the exposed floor, clear of the face and drawer lip."""
    front = handle[1] - 0.026 * facing
    back = closed_handle[1] - 0.012 * facing
    return np.array([roof[0], (front + back) / 2, handle[2] + 0.031])


def _bottom_entry(handle, closed, roof, radius):
    """Separate the overhanging rail clearance from the low release footprint."""
    target = _drawer_target(handle, closed, roof, -1)
    # On descent allow a measured radius plus the rail's 8 mm half-depth
    # and 6 mm for tracking error. Below it, centre over the exposed floor
    # while keeping the bowl's near rim clear of the open front panel.
    passing = closed[1] - radius - 0.014
    front = handle[1] + 0.026
    target[1] = max(front + radius + 0.004, min(target[1], closed[1] - radius - 0.006))
    return target, max(0.0, target[1] - passing)


def refine_drawer_release(frame, handle, closed, radius, target, offset):
    """Maintain a measured lip clearance below the overhang, keeping the entry line."""
    x, y, z = frame.xyz.transpose(2, 0, 1)
    band = (
        (abs(x - target[0]) < radius + 0.015)
        & (y > handle[1] + 0.010) & (y < handle[1] + 0.052)
        & (z > handle[2] + 0.018) & (z < handle[2] + 0.050)
    )
    if band.sum() < 60 or np.ptp(x[band]) < 1.5 * radius:
        return target, offset
    face = float(np.quantile(y[band], 0.98))
    desired = face + radius + 0.004
    # Preserve the original descent corridor. Bound the final horizontal
    # correction by the remaining visible floor in front of the closed rail.
    shift = max(0.0, min(desired, closed[1] - radius) - float(target[1]))
    refined = target + [0.0, shift, 0.0]
    if shift > 0:
        # Free fall can erase the entire horizontal clearance. Only shorten
        # the drop if the exposed floor beneath the bowl is directly visible.
        floor = z[(abs(x - refined[0]) < radius / 2) & (abs(y - refined[1]) < radius / 2)]
        if len(floor) >= 100 and np.ptp(floor) < 0.003:
            height = float(np.median(floor))
            if 0.01 < handle[2] - height < 0.04:
                refined[2] = max(handle[2], height + 0.024)
    return refined, offset + shift


def _close_drawer(
    bot,
    roof,
    open_handle,
    closed_handle,
    *,
    at_approach=False,
    level="bottom",
    require_bowl_inside=True,
    state_machine=None,
):
    """Use a closed jaw as a pusher and inspect residual travel after withdrawal.

    Routes stalled/interrupted rail pushes through the shared safe_contact_unload
    helper (second independent contact surface alongside dish corridor pushing).
    """
    from .contact_state import ContactPhase, ContactStateMachine, safe_contact_unload
    from .kitchen_vision import Unresolved

    sm = state_machine or ContactStateMachine(phase=ContactPhase.EMPTY_HAND, target_role=f"{level}_drawer")
    if not sm.can_regrasp():
        return False
    # A vertical wrist puts the palm into the open panel before either
    # fingertip reaches the rail. Tip the hand to clear the panel
    # and keep both closed jaws at the same height along the bar.
    # Limit the backwards wrist sweep toward the opposite counter. The
    # outer half of the bar also leaves the forearm room by the bottle.
    R = Rotation.from_euler("x", 33.0, degrees=True).as_matrix() @ down()
    across = np.array([0.0, 1.0, 0.0])
    behind = open_handle - 0.029 * across + np.array([0.014, 0.0, 0.0])
    if not at_approach and not _move(bot, behind + 0.15 * _Z, R):
        return False
    if require_bowl_inside:
        bowl = rims(bot.observe())
        interior = _drawer_target(open_handle, closed_handle, roof, -1)
        inside = any(np.linalg.norm(b.center - interior) < 0.052 for b in bowl)
        bot.event("drawer_before_push", rims=[b.center for b in bowl], inside=inside)
        if not inside:
            return False
    bot.close()
    if not _move(bot, behind, R, speed=0.005):
        return False
    # Final contact tolerates a stalled endpoint. Retreat in the same
    # orientation before checking the bar against its closed neighbours.
    reference = closed_handle[1]
    for attempt in range(2):
        poke = np.array([behind[0], reference - 0.010 + 0.004 * attempt, behind[2]])
        if sm.phase in (ContactPhase.EMPTY_HAND, ContactPhase.CONFIRMED_RELEASED):
            sm.transition(
                ContactPhase.CONTACT_ADVANCING,
                step=int(bot.steps),
                target_role=f"{level}_drawer",
                reason=f"drawer_push_attempt_{attempt}",
            )
        reached = bot.move(poke, R, speed=0.004, tol=0.0009, max_steps=95)
        res_m = float(np.linalg.norm(bot.p - poke))
        stalled = not reached
        if stalled:
            sm.transition(
                ContactPhase.STALLED_OR_BLOCKED,
                step=int(bot.steps),
                reason="drawer_push_incomplete",
                evidence={"residual_m": res_m, "attempt": attempt},
            )
            retreat_pt = bot.p - 0.062 * across
            def _rail_localize(b):
                seen = rail(b.observe(), roof, level)
                if seen is None or not np.isfinite(seen).all():
                    return None
                return {"xyz": seen, "source": "rgb_d_rail"}

            def _rail_confirmation(b, measured):
                # This is the primary fixed camera, never a wrist confirmation.
                return {"camera": "agentview", "source": measured["source"],
                        "confirmed": True, "xyz": measured["xyz"].tolist()}

            def _rail_post(b, before_handle):
                after = rail(b.observe(), roof, level)
                residual = None if after is None else reference - after[1]
                b.event(
                    "rail_after_push",
                    handle=after,
                    residual=residual,
                    attempt=attempt,
                    level=level,
                    pre_retreat_source=before_handle["source"],
                )
                return (
                    after is not None and bool(np.isfinite(after).all()),
                    {
                        "handle": None if after is None else after.tolist(),
                        "residual": residual,
                        "pre_retreat_source": before_handle["source"],
                    },
                )

            try:
                outcome = safe_contact_unload(
                    bot,
                    target=poke,
                    localize_fn=_rail_localize,
                    retreat_pose=retreat_pt,
                    retreat_rotation=R,
                    confirm_view_fn=_rail_confirmation,
                    post_check_fn=_rail_post,
                    min_budget_ticks=40,
                    require_open_jaw=False,
                    require_downward_wrist=False,
                    max_contact_z=None,
                    state_machine=sm,
                    event_name="drawer_push_unload",
                    role=f"{level}_drawer",
                    goto_fn=lambda b, p, rot, _spd: _move(b, p, rot, max_steps=b.limit - b.steps - 8),
                    route_fn=lambda b, poses: all(
                        cartesian_path(b.p, b.R, b.q, pt, rot) is not None for pt, rot in poses
                    ),
                )
            except Unresolved:
                return False
            residual = outcome["post_check"].get("residual")
        else:
            bot.hold(6)
            if not _move(bot, bot.p - 0.062 * across, R):
                return False
            end = rail(bot.observe(), roof, level)
            residual = None if end is None else reference - end[1]
            bot.event("rail_after_push", handle=end, residual=residual, attempt=attempt, level=level)
            if end is None or not np.isfinite(end).all():
                sm.transition(ContactPhase.EVIDENCE_UNKNOWN, step=bot.steps, reason="rail_missing")
                return False
            sm.transition(
                ContactPhase.EMPTY_HAND,
                step=int(bot.steps),
                reason="drawer_push_reached_and_retreated",
                evidence={"retreated": True, "reobserved": True},
            )
        if residual is None or residual < 0.0008 or residual > 0.025:
            break
    if not _move(bot, bot.p + 0.125 * _Z, R):
        return False
    bot.open()
    return True


def _park(frame, bowl, handle):
    """Look for a bowl-sized free patch beyond the swept drawer corridor."""
    pts = frame.xyz
    points = pts[((pts[:, :, 2] > -0.006) & (pts[:, :, 2] < 0.24))]
    target = np.r_[bowl.center[0], handle[1] + 0.38, -0.004]
    candidates = []
    for dx in (0.0, -0.055, 0.055, 0.11, -0.11):
        for dy in (0.0, 0.045, 0.085, -0.04):
            dest = target + [dx, dy, 0.0]
            if np.linalg.norm(dest[:2]) > 0.74 or dest[1] < 0.16 or dest[1] > 0.335:
                continue
            clearance = np.linalg.norm(points[:, :2] - dest[:2], axis=1).min(initial=0.2)
            if clearance > 0.078:
                candidates.append((min(0.11, clearance) - np.hypot(dx, dy) / 5, dest))
    return max(candidates, key=lambda pair: pair[0])[1] if candidates else None


def _open_and_place(bot, frame, rim, roof, handle):
    # Keep the bowl available for regrasp after opening the drawer.
    parking = _park(frame, rim, handle)
    bot.event("drawer_clearance", parking=parking)
    if parking is None or not transfer(bot, frame, rim, parking):
        return False
    end = _open_drawer(bot, roof, handle, "top")
    if end is None:
        return False
    if not _move(bot, bot.p, down(np.pi / 2)):
        return False
    frame = bot.observe()
    parked = [b for b in rims(frame) if np.linalg.norm(b.center[:2] - parking[:2]) < 0.07]
    if len(parked) != 1:
        bot.event("parked_bowl_unresolved", candidates=len(parked))
        return False
    return transfer(bot, frame, parked[0], _drawer_target(end, handle, roof, 1), facing=1)


def _after_empty_lift(bot, frame, rim, plate, guard, clear):
    """When a tilted bowl rolls upright before the pinch, recover its new pose."""
    if bot.steps > 1300 or bot.p[2] < 0.18 or bot.width >= 0.032:
        return False
    bot.open()
    if not _move(bot, *clear, tol=0.004):
        return False
    fresh = bot.observe()
    _, before = detections(frame, guard)
    measured, current = detections(fresh, guard)
    if measured is None or np.linalg.norm(measured - plate) > 0.02:
        return False
    if len(before) != len(current) or len(current) != (2 if guard else 1):
        return False
    if guard:
        others = [old for old in before if np.linalg.norm(old.center - rim.center) > rim.radius]
        if len(others) != 1:
            return False
        fixed = [
            item
            for item in current
            if np.linalg.norm(item.center - others[0].center) < 0.006
            and item.normal @ others[0].normal > 0.993
        ]
        if len(fixed) != 1:
            return False
        current = [item for item in current if item is not fixed[0]]
    found = current[0]
    if (
        np.linalg.norm(found.center - rim.center) > 2.5 * rim.radius
        or found.normal[2] < 0.98
        or not 0.024 < found.center[2] < 0.056
    ):
        return False
    bot.event("upright_after_miss", previous=rim.center, measured=found.center)
    return transfer(bot, fresh, found, measured + 0.006 * _Z, plate=measured)


def _place_on_plate(bot, frame, rim, plate, guard):
    clear = bot.p.copy(), bot.R.copy()
    overlap = np.linalg.norm(plate[:2] - rim.center[:2]) < rim.radius + 0.058
    target = plate + 0.006 * _Z
    outcome = None
    if rim.normal[2] < 0.925:
        outcome = right_and_place(bot, frame, rim, plate)
        if outcome is False:
            _after_empty_lift(bot, frame, rim, plate, guard, clear)
            return
        if outcome is None:
            if rim.normal[2] < 0.75:
                return
            # The visible normal predicts the offset from lip to foot.
            target[:2] += 0.051 * rim.normal[:2]
            bot.event("tilted_foot_offset", offset=target[:2] - plate[:2])
    if outcome is None:
        outcome = transfer(bot, frame, rim, target, plate=plate)
    if not outcome or not overlap or bot.steps > 1400:
        return

    # A hooked plate can leave the table with the bowl. Move the empty hand
    # clear to check where both landed before planning a second transfer.
    if not _move(bot, *clear, tol=0.004):
        return
    _, before = detections(frame, guard)
    fresh = bot.observe()
    measured, current = detections(fresh, guard)
    found = displaced_receiver(before, current, rim, plate, measured)
    bot.event(
        "check_receiver",
        previous=plate,
        measured=measured,
        lips=[r.center for r in current],
        regrasp=found.center if found else None,
    )
    if found and len(before) == (2 if guard else 1):
        transfer(bot, fresh, found, measured + 0.006 * _Z, plate=measured)


def run(bot, index):
    relation, receiver = PROGRAMS[index]
    frame = bot.observe()
    bot.open(5)
    if receiver == "open_middle":
        roof = cabinet(frame)
        handle = rail(frame, roof, "middle") if roof is not None else None
        if handle is not None:
            _open_drawer(bot, roof, handle, "middle")
        return
    if index in SPATIAL:
        frame, plate, rim = acquire_pair(bot, frame, *SPATIAL[index])
    else:
        plate = find_plate(frame) if receiver == "plate" else None
        if receiver == "plate" and plate is None:
            bot.event("plate_unresolved")
            return
        candidates = rims(frame)
        rim = choose_bowl(frame, candidates, relation, plate)
        bot.event(
            "bind_bowl",
            relation=relation,
            centers=[b.center for b in candidates],
            selected=rim.center if rim else None,
            receiver=receiver,
        )
    if rim is None:
        return
    if receiver == "plate":
        _place_on_plate(bot, frame, rim, plate, SPATIAL[index][1] if index in SPATIAL else None)
    elif receiver == "stove":
        stove = find_stove(frame)
        if stove is not None:
            transfer(bot, frame, rim, stove + 0.010 * _Z)
    else:
        roof = cabinet(frame)
        if roof is None:
            return
        if receiver == "cabinet":
            transfer(bot, frame, rim, roof + 0.010 * _Z)
        elif receiver == "open_top_and_place":
            handle = rail(frame, roof, "top")
            if handle is not None:
                _open_and_place(bot, frame, rim, roof, handle)
        elif receiver == "bottom_and_close":
            handle = rail(frame, roof, "bottom")
            closed = rail(frame, roof, "middle")
            if handle is None or closed is None:
                return
            destination, offset = _bottom_entry(handle, closed, roof, rim.radius)
            bot.event(
                "drawer_entry",
                opening=closed[1] - handle[1],
                radius=rim.radius,
                release=destination,
                low_advance=offset,
            )
            if transfer(bot, frame, rim, destination, facing=-1, entry_offset=offset):
                _close_drawer(bot, roof, handle, closed)
