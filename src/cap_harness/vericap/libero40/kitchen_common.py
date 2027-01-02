"""Reusable grasp, transfer and recovery primitives for public kitchen tasks."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .kitchen_vision import Scene, Unresolved
from .motion import cartesian_path, release_for_retreat

OPEN_Y = np.pi / 2
OPEN_X = np.pi


def turn(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


def above(p, height):
    return np.array([p[0], p[1], height])


def route(bot, poses):
    """Test an entire intended transfer, including insertion and withdrawal."""
    p, R, q = bot.p, bot.R, bot.q
    for target, rot in poses:
        path = cartesian_path(p, R, q, target, rot)
        if path is None:
            return False
        p, R, q = target, rot, path[-1]
    return True


def goto(bot, target, R, speed=0.008, *, tol=0.002, contact=0.0):
    target = np.asarray(target, dtype=float)
    ok = bot.move(target, R, speed=speed, tol=tol, max_steps=290)
    if not ok and np.linalg.norm(bot.p - target) > contact:
        raise Unresolved("motion")


def pinch(bot, p, R, *, approach=0.086):
    """Settle the wrist before loading the jaws."""
    high = p + np.array([0.0, 0.0, approach])
    goto(bot, high, R)
    goto(bot, p, R, 0.004)
    bot.hold(3)
    bot.empty_opening = getattr(bot, "width", None)
    bot.close(18)
    bot.event("pinch", width=bot.width, p=bot.p, target=p)
    if bot.width < 0.04:
        bot.open()
        goto(bot, high, R)
        raise Unresolved("empty grasp")


def let_go(bot, retreat, R):
    bot.hold(4)
    if not release_for_retreat(bot, empty=getattr(bot, "empty_opening", None), ticks=18):
        raise Unresolved("release opening unconfirmed")
    goto(bot, retreat, R, 0.005, contact=0.009)
    bot.hold(7)


def transfer(bot, start, end, R, height, *, final=None, approach=0.086, pot_support=None, prior=None,
             via=None, rim_seat=None):
    """Upright lift, free carry and guided entry. Height clears the payload."""
    final = R if final is None else final
    bot.event("transfer", pick=start, release=end, travel=height)
    pinch(bot, start, R, approach=approach)
    pinch_width = bot.width
    goto(bot, above(start, height), R, 0.005)
    if bot.width < 0.035:
        raise Unresolved("lost lift")
    if via is not None:
        goto(bot, via, R, 0.006)
        if bot.width < 0.035:
            raise Unresolved("lost carry")
    goto(bot, above(end, height), final, 0.006)
    if bot.width < 0.035:
        raise Unresolved("lost carry")
    if pot_support is not None:
        from .kettle_release import seat_and_release

        seat_and_release(bot, end, height, final, pot_support, prior)
        return
    goto(bot, end + [0, 0, 0.036], final, 0.006)
    if rim_seat is not None:
        # A rim that rolls in the fingers can leave the base high. Remove only
        # the hover allowance after significant closure (1 mm on an 80 mm jaw).
        contraction = pinch_width - bot.width
        lower = contraction >= max(0.0125, 0.10 * pinch_width)
        if lower:
            end = rim_seat
        bot.event("rim_landing", pinch=pinch_width, carried=bot.width, lowered=lower, target=end)
    goto(bot, end, final, 0.0028, contact=0.013)
    let_go(bot, above(end, height), final)


def execute(bot, index, program):
    """End an unresolved attempt with the observed failure and a terminal view."""
    try:
        program(bot, Scene(bot.observe()), index)
    except Unresolved as exc:
        bot.event("unresolved", reason=str(exc))
    bot.observe()
