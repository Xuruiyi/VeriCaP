"""Guide a plate past an adjacent carton to the stove front."""

from __future__ import annotations

import numpy as np

from .kitchen_common import OPEN_Y, above, execute, goto, route, turn
from .kitchen_vision import Scene, Unresolved, bounds, components
from .motion import down


def carton_extent(scene):
    # The blue package borders the plate's travel corridor. Plan for the
    # outer edge, not the centre of the food package.
    mask = (
        scene.room
        & (scene.blue > scene.red + 10)
        & (scene.blue > scene.green + 7)
        & (scene.h > 0.013)
        & (scene.h < 0.035)
    )
    for region in components(mask, 90):
        lo, hi = bounds(scene.xyz[region])
        if 0.05 < hi[0] - lo[0] < 0.10 and 0.020 < hi[1] - lo[1] < 0.06:
            return hi[:2]
    raise Unresolved("plate clearance")


def plate_center(bot):
    observed = Scene(bot.observe()).plates()
    if len(observed) != 1:
        raise Unresolved("post-slide plate")
    return observed[0].xy


def clear_near_edge(scene, plate):
    """Centre the open fingertips while keeping the palm clear of the cabinet.

    The side of the palm extends past the fingers. Estimate its free corridor
    from the frontmost elevated points in the approach strip. The pad must
    still fit inside the visible lip on the far side of the plate.
    """
    x, y = plate.xy
    strip = (
        scene.room
        & (scene.x > x - 0.135)
        & (scene.x < x + 0.065)
        & (scene.y < y - plate.radius - 0.006)
        & (scene.h > 0.050)
        & (scene.h < 0.245)
    )
    edges = scene.y[strip]
    if len(edges) < 80:
        raise Unresolved("plate approach clearance")
    front = float(np.quantile(edges, 0.999))
    near = max(y, front + 0.103)
    return min(near, y + max(0.0, plate.radius - 0.046)), front


def reposition(bot, R, center, height):
    contact = np.r_[center, height]
    goto(bot, above(contact, 0.15), R)
    goto(bot, contact, R, 0.0035, contact=0.012)
    return contact


def wrist_rim(wrist, dish):
    """Confirm both sides of the rim in the same base frame as the outer view."""
    delta = wrist.xyz - np.r_[dish.xy, dish.z]
    annulus = abs(np.linalg.norm(delta[:, :, :2], axis=2) - dish.radius) < .008
    red = (wrist.red > 85) & (wrist.red > wrist.green + 18) & (abs(wrist.green - wrist.blue) < 16)
    points = delta[annulus & red & (delta[:, :, 2] > 0) & (delta[:, :, 2] < .03)]
    return len(points) >= 80 and np.ptp(points[:, :2], axis=0).max() > 1.5 * dish.radius


def unload_push(bot, target, *, state_machine=None):
    """Stop advancing. Only lift an open hand vertically over the observed dish.

    Delegates to the reusable contact_state.safe_contact_unload helper so dish
    pushing and drawer rail pushing share identical unload/re-observe barriers.
    """
    from .contact_state import ContactPhase, ContactStateMachine, safe_contact_unload

    sm = state_machine or ContactStateMachine(phase=ContactPhase.CONTACT_ADVANCING, target_role="plate")

    def _localize(b):
        dishes = Scene(b.observe()).plates()
        if len(dishes) != 1 or np.linalg.norm(dishes[0].xy - b.p[:2]) >= dishes[0].radius:
            return None
        return dishes[0]

    def _confirm(b, dish):
        confirmed = wrist_rim(Scene(b.observe("robot0_eye_in_hand")), dish)
        return {"confirmed": confirmed, "camera": "robot0_eye_in_hand", "center": dish.xy.tolist()}

    def _post(b, dish):
        center = plate_center(b)
        b.event("push_reobserved", center=center, observed_at=b.steps)
        return (bool(np.linalg.norm(center - dish.xy) <= 0.02), {"center": center.tolist()})

    return safe_contact_unload(
        bot,
        target=target,
        localize_fn=_localize,
        confirm_view_fn=_confirm,
        post_check_fn=_post,
        retreat_pose=above(bot.p, 0.164),
        retreat_rotation=bot.R.copy(),
        min_budget_ticks=299,
        require_open_jaw=True,
        require_downward_wrist=True,
        max_contact_z=0.05,
        state_machine=sm,
        event_name="push_unload",
        role="plate",
        goto_fn=goto,
        route_fn=route,
    )


def _push_segment(bot, point, rotation, tolerance, *, state_machine=None):
    from .contact_state import ContactPhase

    start = bot.steps
    if state_machine is not None and not state_machine.can_regrasp() and state_machine.phase is not ContactPhase.CONTACT_ADVANCING:
        raise Unresolved("unresolved contact before push")
    if state_machine is not None and state_machine.phase in (
        ContactPhase.EMPTY_HAND,
        ContactPhase.CONFIRMED_RELEASED,
    ):
        state_machine.transition(ContactPhase.CONTACT_ADVANCING, step=start, target_role="plate", reason="push_segment")
    try:
        goto(bot, point, rotation, .0035, tol=tolerance, contact=.012)
    except Unresolved:
        if bot.steps == start:
            raise
        if state_machine is not None:
            state_machine.transition(ContactPhase.STALLED_OR_BLOCKED, step=bot.steps, reason="push_stalled")
        unload_push(bot, point, state_machine=state_machine)
        return False
    return True


def push_along_corridor(bot, scene, *, state_machine=None, follow_contact=False):
    plates = scene.plates()
    if len(plates) != 1:
        raise Unresolved("plate")
    stove = scene.stove()
    plate = plates[0]
    edge = carton_extent(scene)
    goal = stove.burner[:2] + [0.193, 0.038]
    goal[1] = max(goal[1], edge[1] + 0.095)
    R = turn("y", -16.0) @ down(OPEN_Y)
    # The starting palm must fit beside the near face of the cabinet.
    # Minimise y offset so both fingers remain inside the plate.
    p = np.r_[plate.xy, plate.z + 0.008]
    p[1], near_edge = clear_near_edge(scene, plate)
    outer_x = max(p[0] + 0.032, edge[0] + plate.radius + 0.021)
    way = [p, np.r_[outer_x, goal[1], p[2]], np.r_[goal, p[2]]]
    # An off-centre approach can also leave one pad near the edge, where a
    # continuous sweep is liable to slip. Re-centre as soon as there is room.
    offset = p[1] - plate.xy[1]
    if p[0] - edge[0] < plate.radius or offset > 0.1 * plate.radius:
        way.insert(1, np.r_[outer_x, edge[1] - 0.089, p[2]])
    bot.event("plate_corridor", carton=edge, way=np.array(way), near_edge=near_edge)
    goto(bot, above(p, 0.149), R)
    contact_z = p[2]
    for i, waypoint in enumerate(way):
        point = waypoint
        early = len(way) == 4 and i == 1
        if follow_contact and i:
            # Use the measured height at the end of the loaded descent.
            # Keep light pressure without accumulating vertical error on lateral legs.
            if i == 1 or (len(way) == 4 and i == 2):
                contact_z = float(np.clip(bot.p[2] - .0015, p[2], p[2] + .007))
            # Turning inward across the plate needs more vertical preload
            # than the straight traverse to keep the pad inside the lip.
            point = above(point, (contact_z + p[2]) / 2 if i == len(way) - 1 else contact_z)
        if not _push_segment(bot, point, R, .012 if early else .002, state_machine=state_machine):
            if i != len(way) - 1:
                raise Unresolved("interrupted before final push")
            residual = plate_center(bot) - goal - np.array([.023, -.019])
            if np.linalg.norm(residual) > .023:
                raise Unresolved("interrupted push missed target")
            return goal
        if early:
            # Turning with both pads still pressed down can climb the rim.
            # Lift and measure the dish after the diagonal part of the detour.
            goto(bot, above(point, 0.15), R)
            center = plate_center(bot)
            bot.event("plate_corner", center=center)
            reposition(bot, R, center, p[2])
    goto(bot, above(way[-1], 0.164), R)
    bot.hold()
    # A finger may have climbed out of the lip. After withdrawing,
    # recapture the plate in the public view and recenter on its floor.
    center = plate_center(bot)
    residual = center - goal - np.array([0.023, -0.019])
    bot.event("plate_offset", center=center, residual=residual)
    if np.linalg.norm(residual) <= 0.023:
        return goal
    where = np.r_[center, p[2]]
    # Once centred, the short correction has very little lateral slip.
    # Remove the lateral lead used to keep the rim engaged in the long arc.
    target = way[-1] - [0.0, 0.016, 0.0]
    bot.event("plate_recenter", start=where, target=target)
    reposition(bot, R, center, p[2])
    if not _push_segment(bot, target, R, .002, state_machine=state_machine):
        if np.linalg.norm(plate_center(bot) - goal - [.023, -.019]) > .023:
            raise Unresolved("interrupted correction missed target")
        return goal
    goto(bot, above(target, 0.164), R)
    bot.hold()
    return goal

def slide(bot, scene, _index):
    push_along_corridor(bot, scene)


def run(bot, index):
    if index != 15:
        raise ValueError("unexpected task")
    execute(bot, index, slide)
