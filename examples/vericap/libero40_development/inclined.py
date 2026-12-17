"""Test a two-surface rest for a dry, empty cup held by its handle."""

import numpy as np

from .kitchen_common import OPEN_Y, above, execute, goto, let_go, pinch, route, turn
from .kitchen_vision import Unresolved
from .motion import down
from .oven_support import close_door, door_angle, measure_oven, sweep_door


def place(bot, scene, _index):
    oven = measure_oven(scene)
    mug = scene.mugs().get("yellow")
    if mug is None:
        raise Unresolved("oven cup")
    angle = door_angle(scene, oven)
    if angle > -2.0:
        sweep_door(bot, oven, angle, opening=True)

    # Carry a quadrant of the rim beside the handle. A diagonal approach through the
    # opening leaves room for the rim to turn as the fingers open.
    tilt = 142.0
    p = np.r_[mug.xy + [mug.radius - 0.004, 0.0], mug.z - 0.018]
    lift = above(p, 0.22)
    jaw = turn("x", -42.0) @ down(np.pi)
    side = turn("x", 24.0) @ down(np.pi)
    roll = turn("x", tilt) @ jaw
    turn_point = above(p + [-0.035, -0.065, 0.0], 0.258)
    entry = oven.shelf + [0.008, -0.062, 0.048]
    inside = entry + [0.0, -0.006, 0.008]
    pre = inside - [0.0, 0.167, 0.0]
    high = above(pre, lift[2])
    exit_top = above(pre, oven.top + 0.09)
    route_in = [
        (above(p, p[2] + 0.105), jaw),
        (p, jaw),
        (lift, jaw),
        (turn_point, side),
        (high, roll),
        (pre, roll),
        (inside, roll),
        (entry, roll),
        (pre, roll),
        (exit_top, roll),
    ]
    if not route(bot, route_in):
        raise Unresolved("inverted route")
    bot.event("inclined", approach=p, entry=entry, lift=lift, tilt=tilt)
    if not bot.move(above(p, p[2] + 0.105), jaw):
        raise Unresolved("overhead approach")
    pinch(bot, p, jaw, approach=0.105)
    goto(bot, lift, jaw, 0.004)
    for point, R in ((turn_point, side), (high, roll), (pre, roll)):
        if not bot.move(point, R, speed=0.005):
            raise Unresolved("inversion")
    bot.observe()
    goto(bot, inside, roll, 0.0035, contact=0.01)
    goto(bot, entry, roll, 0.002, contact=0.01)
    let_go(bot, pre, roll)
    if not bot.move(exit_top, roll, speed=0.005):
        raise Unresolved("oven withdrawal")
    # The return rotation can exceed the 290-tick single-segment allowance.
    if not bot.move(exit_top, down(OPEN_Y)):
        raise Unresolved("recover heading")
    bot.observe()
    close_door(bot, oven)


def run(bot, index):
    if index != 2:
        raise ValueError("unexpected task")
    execute(bot, index, place)
