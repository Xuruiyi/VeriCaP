"""Tableware, stove and wine programs for the familiar LIBERO study."""

from __future__ import annotations

import numpy as np

from .kitchen_common import (
    OPEN_X,
    OPEN_Y,
    above,
    execute,
    goto,
    let_go,
    pinch,
    route,
    transfer,
    turn,
)
from .kitchen_vision import Scene, Unresolved
from .motion import down


def cup_to_plate(bot, cup, plate, table, side):
    # Use the rim opposite the handle. Absolute wrist position is derived
    # from both measured centres and the elevation of the plate floor.
    wall = np.array([0.0, side * (cup.radius - 0.0035)])
    start = np.r_[cup.xy + wall, cup.z - 0.024]
    end = np.r_[plate.xy + wall, start[2] + plate.z - table + 0.004]
    transfer(bot, start, end, down(OPEN_Y), max(end[2] + 0.078, 0.198))


def tableware(bot, scene, two):
    mugs = scene.mugs()
    plates = scene.plates()
    if len(plates) != (2 if two else 1) or "white" not in mugs or (two and "yellow" not in mugs):
        raise Unresolved("tableware")
    # Lay down the low package first; otherwise its descending palm
    # sweeps through the rim of the cup that is already on the plate.
    if not two:
        lid = scene.pudding()
        start = lid - [0.0, 0.0, 0.013]
        end = start.copy()
        end[:2] = plates[0].xy + [-0.009, 0.137]
        end[1] = min(end[1], 0.134)
        end[2] += 0.004
        transfer(bot, start, end, down(OPEN_Y), 0.202, approach=0.174)
    cup_to_plate(bot, mugs["white"], plates[0], scene.table, -1)
    if two:
        cup_to_plate(bot, mugs["yellow"], plates[1], scene.table, 1)


def activate(bot, stove):
    p, yaw = stove.dial, stove.yaw + OPEN_Y
    bot.event("dial", p=p, yaw=yaw, burner=stove.burner)
    for tilt in (0.0, 10.0, 20.0):
        approach = turn("y", tilt) @ down(yaw)
        target = turn("z", 66.0) @ approach
        if route(bot, ((above(p, p[2] + 0.105), approach), (p, approach), (p, target))):
            break
    else:
        raise Unresolved("dial approach")
    pinch(bot, p, approach, approach=0.105)
    goto(bot, p, target, 0.003, contact=0.014)
    bot.open(18)
    clear = above(p, p[2] + 0.184)
    if route(bot, [(clear, target)]):
        goto(bot, clear, target)
    else:
        # Near the base the elbow can fold to a singularity on a long
        # vertical exit. Lift clear of the bar before rotating away.
        goto(bot, p + [0.0, 0.0, 0.04], target)
        goto(bot, clear + [0.085, -0.12, 0.0], down(OPEN_Y))
    lit = Scene(bot.observe()).lit(stove.burner)
    bot.event("burner", lit=lit)
    if not lit:
        raise Unresolved("unlit burner")


def kettle(bot, pot, landing, table, *, prior=None):
    cap, grip = pot
    start = grip - [0.0, 0.0, 0.009]
    end = start + landing - np.r_[cap[:2], table]
    end[2] += 0.010
    height = end[2] + 0.090
    if prior is not None:
        # Clear the previously measured lid throughout transit, including the
        # hanging load below the pinch. Use the ordered-transfer carry margin.
        height = max(height, float(np.max(prior[:, 2])) + start[2] - table + .050)
    poses = [above(start, start[2] + 0.093), start, above(start, height), above(end, height), end]
    for yaw in (0.0, OPEN_X):
        for pitch, reach in ((22.0, 9.0), (19.0, 17.0), (29.0, 17.0), (18.0, 26.0)):
            R = turn("y", -reach) @ turn("x", pitch) @ down(yaw)
            # Correct the repeatable tip of a hanging load before descending.
            final = turn("x", 43.0) @ down(yaw)
            if route(bot, [(pt, R if i < 3 else final) for i, pt in enumerate(poses)]):
                transfer(bot, start, end, R, height, approach=0.093, final=final, pot_support=landing, prior=prior)
                return
    raise Unresolved("pot reach")


def cook(bot, scene, index):
    stove = scene.stove()
    if index != 6:
        activate(bot, stove)
    if index == 16:
        return
    pots = scene.pots()
    if len(pots) != (2 if index == 6 else 1):
        raise Unresolved("pot count")
    offsets = ((-0.044, -0.024), (0.044, 0.024)) if len(pots) == 2 else ((0.0, 0.0),)
    for pot, offset in zip(pots, offsets, strict=True):
        kettle(bot, pot, stove.burner + [*offset, 0.0], scene.table)


def wine(bot, scene, sloped):
    # Side route and jaw checks follow the familiar B wine parent. Use the
    # upper neck to estimate the axis without a front-surface centroid bias.
    cap = scene.bottle()
    pick = cap - [0.0, 0.0, 0.079]
    R = turn("x", -70.0) @ down(OPEN_X)
    high = pick + [0.0, 0.085, 0.19]
    near = pick + [0.0, 0.085, 0.035]
    goto(bot, high, R)
    goto(bot, near, R)
    goto(bot, pick, R, 0.004)
    bot.close(18)
    if not 0.06 <= bot.width <= 0.78:
        raise Unresolved("wine pinch")
    goto(bot, above(pick, 0.36), R, 0.005)
    if sloped:
        shelf = scene.rack()
        tilt = np.degrees(np.arctan(1.0 / abs(shelf.slope)))
        final = turn("x", tilt) @ R
        target = shelf.center + [shelf.width * 0.21, 0.002, 0.032]
        height = 0.40
    else:
        surface = scene.cabinet()
        final = R
        target = surface + [-0.035, 0.015, pick[2] - scene.table + 0.006]
        height = target[2] + 0.068
    bot.event("wine", target=target, width=bot.width, tilt=sloped)
    goto(bot, above(target, height), final, 0.005)
    if bot.width < 0.06:
        raise Unresolved("wine hold")
    goto(bot, target, final, 0.003, contact=0.015)
    let_go(bot, above(target, height), final)


def _serve(bot, scene, index):
    if index in (0, 1):
        tableware(bot, scene, index == 0)
    elif index in (3, 6, 16):
        cook(bot, scene, index)
    elif index in (11, 14):
        wine(bot, scene, index == 11)
    else:
        raise ValueError("not a kitchen program")


def run(bot, index):
    execute(bot, index, _serve)
