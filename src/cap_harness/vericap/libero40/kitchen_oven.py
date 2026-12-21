"""Insert a handled cup, release it, and swing a hinged door shut."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kitchen_common import OPEN_Y, above, execute, goto, let_go, pinch, route, turn
from .kitchen_vision import Scene, Unresolved, bounds, midpoint, plane, require
from .motion import down


@dataclass(frozen=True)
class Oven:
    shelf: np.ndarray
    hinge: np.ndarray
    door: np.ndarray
    top: float


def measure_oven(scene):
    upper = scene.room & (scene.h > 0.185) & (scene.h < 0.23) & (scene.red < 103)
    top = plane(scene.z[upper])
    body = scene.xyz[upper & (abs(scene.z - top) < 0.002) & (scene.y > 0.23)]
    low, high = bounds(require(body, 500, "oven roof"), 0.004)
    hinge = np.array([low[0], low[1]])
    door = scene.xyz[upper & (scene.x < hinge[0] + 0.05) & (scene.y < hinge[1] - 0.035)]
    if len(door) < 70:
        raise Unresolved("oven door")
    tip = door[door[:, 1] <= np.quantile(door[:, 1], 0.1)]
    shelf = scene.xyz[
        scene.room
        & (scene.x > hinge[0] + 0.06)
        & (scene.x < high[0] - 0.085)
        & (scene.y > hinge[1])
        & (scene.h > 0.03)
        & (scene.h < 0.06)
    ]
    lip = np.quantile(require(shelf, 50, "oven tray")[:, 1], 0.02)
    floor = plane(shelf[:, 2])
    target = np.array([hinge[0] + 0.40 * (high[0] - hinge[0]), lip + 0.082, floor])
    return Oven(target, hinge, midpoint(tip)[:2], top)


def handle_arc(start, depth, rise, angles_deg):
    """Trace the lower bar as the load pivots on its far edge in the Y-Z plane.

    The pivot is depth metres beyond the initial tool point and rise metres
    below it. Return references relative to the actual placement surface.
    """
    points = []
    for angle in np.deg2rad(angles_deg):
        dy = depth * (1.0 - np.cos(angle)) + rise * np.sin(angle)
        height = depth * np.sin(angle) - rise * (1.0 - np.cos(angle))
        points.append(start + [0.0, dy, height])
    return np.asarray(points)


def exposed_handle(scene, entry, floor, *, color_key="yellow"):
    """Confirm an exposed mug handle with space to engage from below (yellow, white, or red)."""
    near = (abs(scene.x - entry[0]) < 0.047) & (abs(scene.y - entry[1]) < 0.047)
    if color_key == "white":
        color_mask = (scene.red > 80) & (scene.green > 80) & (scene.blue > 80) & (abs(scene.red - scene.blue) < 35)
    elif color_key == "red":
        color_mask = (scene.red > 75) & (scene.red > scene.blue + 25)
    else:
        color_mask = (scene.red > scene.blue + 35) & (scene.green > scene.blue + 25)
    level = (scene.z > floor + 0.008) & (scene.z < floor + 0.103)
    pts = require(scene.xyz[near & color_mask & level], 40, "cup handle obscured")
    lo, hi = bounds(pts, 0.02)
    center = (hi + lo) / 2
    if (
        not 0.032 < hi[2] - lo[2] < 0.085
        or hi[0] - lo[0] > 0.036
        or np.linalg.norm(center[:2] - entry[:2]) > 0.013
        or lo[2] - floor < 0.016
    ):
        raise Unresolved("cup handle not clear")
    return lo, hi


def oven_cup(bot, scene, _index):
    oven = measure_oven(scene)
    mug = scene.mugs().get("yellow")
    if mug is None:
        raise Unresolved("oven cup")
    angle = door_angle(scene, oven)
    if angle > -2.0:
        sweep_door(bot, oven, angle, opening=True)
    # Place upright on the visible shelf, with the handle towards the opening.
    p = np.r_[mug.xy + [0.0, -0.069], mug.z - 0.034]
    jaw = turn("x", 46.0) @ down(0.0)
    entry = oven.shelf + [0.0, -0.074, p[2] - scene.table + 0.005]
    pre = entry + [0.0, -0.151, 0.006]
    lift = above(p, pre[2])
    approach = [
        (above(p, p[2] + 0.09), jaw),
        (p, jaw),
        (lift, jaw),
        (pre, jaw),
        (entry, jaw),
        (pre, jaw),
    ]
    if not route(bot, approach):
        raise Unresolved("oven approach")
    bot.event("oven_insert", start=p, end=entry, hinge=oven.hinge)
    pinch(bot, p, jaw, approach=0.09)
    goto(bot, lift, jaw, 0.004)
    goto(bot, pre, jaw, 0.006)
    goto(bot, entry, jaw, 0.0035, contact=0.010)
    let_go(bot, pre, jaw)
    low, high = exposed_handle(Scene(bot.observe()), entry, oven.shelf[2])
    bot.event("exposed_handle", low=low, high=high)
    raise_handle(bot, oven, entry, jaw)
    close_door(bot, oven)


def raise_handle(bot, oven, entry, exit_rotation, *, approach_pitch=80.0, yaw=0.0, angles=(9., 18., 27., 36., 44.)):
    # Use a closed pair of fingers below the exposed lower bar. Follow
    # the handle's arc as the mug rolls over the far side of the base.
    inward = turn("z", yaw) @ turn("x", approach_pitch) @ down(0.0)
    floor = oven.shelf[2]
    start = np.array([entry[0], entry[1] - 0.012, floor + 0.011])
    outer = start - [0.0, 0.068, 0.0]
    high = above(outer, 0.133)
    bot.close(18)
    goto(bot, high, inward)
    goto(bot, outer, inward, 0.004)
    goto(bot, start, inward, 0.003, contact=0.006)
    # The measured cup-to-handle span and finger pad offset give a
    # nominal rolling radius of 94 mm and a 14 mm vertical offset.
    points = handle_arc(start, 0.094, 0.014, angles)
    bot.event("lower_handle", initial=start, points=points)
    for point in points:
        reached = bot.move(point, inward, speed=0.0018, tol=0.0015, max_steps=35)
        if not reached and np.linalg.norm(bot.p - point) > 0.007:
            # End the assisting stroke at contact. The cup settles on its
            # own after the fingers have cleared the handle.
            bot.event("handle_contact_stop", measured=bot.p, reference=point)
            # At the top of the arc, relieve inward pressure without immediately
            # pulling the handle down. Never extend beyond the planned rise.
            if point[2] == points[-1, 2]:
                lift = min(0.0025, float(point[2] - bot.p[2]))
                if lift > 0.001 and point[1] - bot.p[1] > 0.006:
                    start_release = bot.p.copy()
                    bot.move(
                        start_release + [0.0, -0.003, lift],
                        inward,
                        speed=0.0007,
                        tol=0.0008,
                        max_steps=12,
                    )
                    bot.event("handle_unload", offset=bot.p - start_release)
            break
    bot.hold(4)
    goto(bot, bot.p - [0.0, 0.072, 0.010], inward, 0.004)
    goto(bot, above(outer, oven.top + 0.09), exit_rotation, 0.006)
    bot.open()


def door_angle(seen, oven):
    """Read the radial outer frame, including when the arm hides its top edge."""
    dx, dy = seen.x - oven.hinge[0], seen.y - oven.hinge[1]
    ring = np.hypot(dx, dy)
    frame = (seen.z > seen.table + 0.02) & (seen.z < oven.top + 0.003)
    mask = (
        frame
        & (seen.red < 78)
        & (abs(seen.red - seen.blue) < 12)
        & (dx < 0.1)
        & (dy < -0.042)
        & (ring > 0.142)
        & (ring < 0.24)
    )
    rays = np.arctan2(dy[mask], dx[mask])
    return float(np.median(require(rays, 25, "open door edge")))


def sweep_door(bot, oven, angle, *, opening):
    radius = np.linalg.norm(oven.door - oven.hinge) * 0.74
    bot.event("door_edge", angle=angle, radius=radius, opening=opening)
    R = down(OPEN_Y)
    z = oven.top - 0.017
    start, end, count = (angle + 0.39, -2.06, 7) if opening else (angle - 0.44, -0.04, 11)
    arc = [
        np.r_[oven.hinge + radius * np.array([np.cos(t), np.sin(t)]), z]
        for t in np.linspace(start, end, count)
    ]
    goto(bot, above(arc[0], oven.top + 0.065), R)
    bot.close()
    goto(bot, arc[0], R)
    for pt in arc[1:]:
        goto(bot, pt, R, 0.004, contact=0.018)
    bot.hold(6)
    withdraw = arc[-1] + ([0.065, -0.024, 0.0] if opening else [0.0, -0.065, 0.0])
    goto(bot, withdraw, R)
    goto(bot, above(bot.p, oven.top + 0.065), R)
    bot.open()


def close_door(bot, oven):
    sweep_door(bot, oven, door_angle(Scene(bot.observe()), oven), opening=False)


def run(bot, index):
    if index != 2:
        raise ValueError("unexpected task")
    execute(bot, index, oven_cup)


def seat_handle(bot, oven, low, high, edge, exit_rotation, pitch, yaw):
    """Seat an exposed loop from the front without hooking underneath it."""
    axis = turn("z", yaw) @ turn("x", pitch) @ down(0.0)
    # The lower end of the bar is above the sill. Stay on its outer face.
    center = (low + high) / 2
    center[2] = max(low[2] + .009, center[2] - .012)
    outer = np.array([center[0], low[1] - .068, center[2]])
    target = np.array([center[0], edge + .002, center[2]])
    bot.event("handle_stroke", outer=outer, target=target)
    bot.close(18)
    goto(bot, above(outer, .14), axis, .005)
    goto(bot, outer, axis, .004)
    reached = bot.move(target, axis, speed=0.002, tol=0.0015, max_steps=60)
    bot.event("handle_stroke_end", actual=bot.p, reached=reached)
    goto(bot, outer, axis, 0.004)
    goto(bot, above(outer, oven.top + 0.09), exit_rotation, 0.006)
    bot.open()
