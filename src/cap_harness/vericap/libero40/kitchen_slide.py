"""Guide a plate past an adjacent carton to the stove front."""

from __future__ import annotations

import numpy as np

from .kitchen_common import OPEN_Y, above, execute, goto, turn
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
        goto(bot, point, R, 0.0035, tol=0.012 if early else 0.002, contact=0.012)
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
    goto(bot, target, R, 0.0035, contact=0.012)
    goto(bot, above(target, 0.164), R)
    bot.hold()
    return goal

def slide(bot, scene, _index):
    push_along_corridor(bot, scene)


def run(bot, index):
    if index != 15:
        raise ValueError("unexpected task")
    execute(bot, index, slide)
