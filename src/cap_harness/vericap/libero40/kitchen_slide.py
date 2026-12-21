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


def unload_push(bot, target):
    """Stop advancing. Only lift an open hand vertically over the observed dish."""
    if (bot.grip != 1. or not .90 <= bot.width <= 1. or bot.limit - bot.steps < 299
            or not np.isfinite(bot.p).all() or not np.isfinite(bot.R).all()
            or bot.R[2, 2] > -.9 or not bot.p[2] < .05):
        raise Unresolved("push unload unavailable")
    bot.hold(1)
    dishes = Scene(bot.observe()).plates()
    if len(dishes) != 1 or np.linalg.norm(dishes[0].xy - bot.p[:2]) >= dishes[0].radius:
        raise Unresolved("push contact not localized")
    dish = dishes[0]
    confirmed = wrist_rim(Scene(bot.observe("robot0_eye_in_hand")), dish)
    bot.event("push_unload", wrist_confirmed=confirmed, center=dish.xy, residual=target - bot.p)
    lift, rotation = above(bot.p, .164), bot.R.copy()
    if (not confirmed or not .90 <= bot.width <= 1. or not route(bot, [(lift, rotation)])):
        raise Unresolved("push withdrawal unavailable")
    goto(bot, lift, rotation, .004)
    bot.hold()
    center = plate_center(bot)
    bot.event("push_reobserved", center=center, observed_at=bot.steps)
    if np.linalg.norm(center - dish.xy) > .02:
        raise Unresolved("dish moved during withdrawal")


def _push_segment(bot, point, rotation, tolerance):
    start = bot.steps
    try:
        goto(bot, point, rotation, .0035, tol=tolerance, contact=.012)
    except Unresolved:
        if bot.steps == start:
            raise
        unload_push(bot, point)
        return False
    return True


def push_along_corridor(bot, scene):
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
    for i, point in enumerate(way):
        early = len(way) == 4 and i == 1
        if not _push_segment(bot, point, R, .012 if early else .002):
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
    if not _push_segment(bot, target, R, .002):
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
