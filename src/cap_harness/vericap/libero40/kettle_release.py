"""Observe a side-handled pot throughout unloading, using only the current RGB-D view."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .finger_sweep import plate_finger_sweep
from .kitchen_common import above, goto, route, turn
from .kitchen_vision import Unresolved, components
from .motion import ReleaseUnconfirmed, release_for_retreat


class JawGeometry(NamedTuple):
    envelope_source: str
    gripper_span_m: float


# A LIBERO Robot without an explicit embodiment uses the standard Panda.
PANDA_JAWS = JawGeometry("panda_calibrated", .080)


def jaw_geometry(bot):
    """Use only the calibrated jaw dimensions, never the planner or its state."""
    capability = getattr(bot, "capability", None)
    if capability is None and getattr(bot, "arm_spec", None) is None:
        return PANDA_JAWS
    span = getattr(capability, "gripper_span_m", None)
    if (getattr(capability, "envelope_source", None) != "panda_calibrated"
            or span is None or not np.isfinite(span) or span <= 0):
        raise Unresolved("missing calibrated finger geometry")
    return JawGeometry(capability.envelope_source, span)


def landing_pair(second_pot):
    """Keep the second handle and opening jaws on the outside of the two landings."""
    lid, handle = second_pot
    offset = np.asarray(handle)[:2] - np.asarray(lid)[:2]
    if not np.isfinite(offset).all() or np.linalg.norm(offset) < .04:
        raise Unresolved("missing second handle direction")
    pockets = ((-.044, -.024), (.044, .024))
    return tuple(sorted(pockets, key=lambda point: np.dot(point, offset)))


def lid_pose(frame, landing, *, suspended=False):
    """Localize the dark knob, then estimate the slope of its bright surrounding lid."""
    rgb = frame.rgb
    xyz = frame.xyz
    x, y, z = np.moveaxis(xyz, 2, 0)
    valid = np.isfinite(frame.depth) & (frame.depth > 0)
    dark = valid & (abs(x - landing[0]) < .027) & (abs(y - landing[1]) < .050)
    dark &= (z < landing[2] + .170) & (rgb.max(axis=2) < 75)
    patches = list(components(dark & (z > landing[2] + .138), 18))
    if not patches and suspended:
        # At carry height the body can hang below the nominal rigid handle pose.
        # Search the top of the knob only. The seated release checks stay fixed.
        patches = list(components(dark & (z > landing[2] + .132), 18))
    if len(patches) != 1:
        raise Unresolved("missing distinct pot knob during unloading")
    cap = xyz[patches[0]]
    if np.max(np.ptp(cap, axis=0)) > .029:
        raise Unresolved("ambiguous pot knob during unloading")
    center = np.median(cap, axis=0)
    radius = np.hypot(x - center[0], y - center[1])
    ring = valid & (radius > .013) & (radius < .038) & (abs(z - center[2] + .017) < .012)
    metal = (rgb.min(axis=2) > 130) & (np.ptp(rgb, axis=2) < 35)
    points = xyz[ring & metal] - center
    for _ in range(3):
        if len(points) < 90 or np.any(np.ptp(points[:, :2], axis=0) < .040):
            raise Unresolved("insufficient pot lid coverage during unloading")
        design = np.c_[points[:, :2], np.ones(len(points))]
        plane = np.linalg.lstsq(design, points[:, 2], rcond=None)[0]
        points = points[np.abs(points[:, 2] - design @ plane) < .002]
    tilt = float(np.degrees(np.arctan(np.linalg.norm(plane[:2]))))
    return center, tilt


def occupied_envelope(frame, center, support_z):
    x, y, z = np.moveaxis(frame.xyz, 2, 0)
    valid = (frame.depth > 0) & np.isfinite(frame.depth)
    disk = np.hypot(x - center[0], y - center[1]) < .049
    ring = disk & (abs(z - center[2] + .017) < .009)
    rim = frame.xyz[valid & ring & (frame.rgb.min(axis=2) > 110)]
    if len(rim) < 90 or np.min(np.ptp(rim[:, :2], axis=0)) < .040:
        raise Unresolved("unresolved adjacent lid during pot release")
    radius = np.quantile(np.linalg.norm(rim[:, :2] - center[:2], axis=1), .95)
    a, h = np.meshgrid(np.linspace(0., 2*np.pi, 80), np.linspace(-.075, -.012, 30))
    shell = np.stack((radius*np.cos(a), radius*np.sin(a), h), axis=-1)
    visible = valid & disk & (z < center[2] + .005) & (z > support_z)
    return np.vstack((frame.xyz[visible], center + shell.reshape(-1, 3)))


def prior_envelope(frame, placed_xy, support_z):
    """Reserve the previously seated body before the next carry can hide it."""
    center, _ = lid_pose(frame, np.r_[placed_xy, support_z])
    return occupied_envelope(frame, center, support_z)


def neighbor_clearance(frame, landing, target, wrist, height, width, capability, prior=None):
    """Clear the loaded descent, full jaw opening and vertical exit beside a seated pot."""
    x, y, z = np.moveaxis(frame.xyz, 2, 0)
    valid = (frame.depth > 0) & np.isfinite(frame.depth)
    near = (abs(x - landing[0]) > .050) & (abs(x - landing[0]) < .135)
    near &= (abs(y - landing[1]) < .127) & (abs(z - landing[2] - .154) < .016)
    obstacles = [] if prior is None else [prior]
    for region in components(near & valid & (frame.rgb.max(axis=2) < 75), 18):
        top = frame.xyz[region]
        if np.max(np.ptp(top, axis=0)) > .029:
            continue
        center = np.median(top, axis=0)
        obstacles.append(occupied_envelope(frame, center, landing[2]))
    if not obstacles:
        return np.zeros(3)
    cloud = np.vstack(obstacles)
    # Search inside the existing placement tolerance, moving toward the handle
    # and away from the occupied side. Both parts of the sweep count as contact.
    side = np.sign(target[0] - np.median(cloud[:, 0]))
    offsets = sorted((i*i+j*j, i, j) for i in range(5) for j in range(5) if i*i+j*j <= 22)
    for _, i, j in offsets:
        shift = .004 * np.array([side*i, -j, 0.])
        low = target + shift
        hits = plate_finger_sweep(cloud, above(low, height), low, wrist,
                                  width*capability.gripper_span_m, landing, .049, capability,
                                  clearance=.003)
        if hits is not None and not any(hits.values()):
            return shift
    raise Unresolved("no clear pot opening and withdrawal sweep")


def seat_and_release(bot, end, height, final, landing, prior=None):
    """Correct a hanging pot before contact. Only a shallow hang needs extra descent."""
    try:
        projected = np.asarray(landing) + [0., 0., bot.p[2] - end[2]]

        frame = bot.observe()
        _, tilt = lid_pose(frame, projected, suspended=True)
        # The handle is on the negative Y side of the observed lid. A roll
        # towards level also raises the base on a nearly upright load.
        lower = .005 if tilt <= 10. else 0.
        # A six-degree roll cannot level a steeply hanging load within the
        # eight-degree release limit. Keep two degrees for settling error.
        roll = min(12., tilt - 6.) if tilt > 14. else 6.
        wrist = turn("x", roll) @ final
        shift = neighbor_clearance(frame, landing, end - [0., 0., lower], wrist, height,
                                   bot.width, jaw_geometry(bot), prior)
        end = end + shift
        landing = landing + shift
        approach = end + [0., 0., .036]
        target = end - [0., 0., lower]
        retreat = above(end, height)
        if not route(bot, [(p, wrist) for p in (approach, target, retreat)]):
            raise Unresolved("no seated pot path")
        bot.event("pot_seating", tilt_deg=tilt, roll_deg=roll, lower_m=lower, target=target, clearance_shift=shift)
        goto(bot, approach, wrist, .006)
        goto(bot, target, wrist, .0028, contact=.013)
        unload(bot, landing)
    except (Unresolved, ReleaseUnconfirmed):
        bot.release_unconfirmed = True
        raise
    goto(bot, retreat, wrist, .005, contact=.009)
    bot.hold(7)


def unload(bot, landing):
    """Latch missing evidence or visible rocking, even if a later frame looks stable."""
    prior = bot.after_control
    origin = None
    previous = None

    def sample():
        nonlocal origin, previous
        try:
            center, tilt = lid_pose(bot.observe(), landing)
        except Unresolved as exc:
            bot.event("pot_unload_gap", reason=str(exc))
            bot.release_unconfirmed = True
            raise ReleaseUnconfirmed("missing release observation") from exc
        if origin is None:
            origin = previous = center
        drift = float(np.linalg.norm(center - origin))
        rise = float(center[2] - previous[2])
        previous = center
        bot.event("pot_unload_observation", center=center, tilt_deg=tilt, drift_m=drift, rise_m=rise,
                  width=bot.width)
        if tilt > 8.0 or drift > .018 or rise > .003:
            bot.release_unconfirmed = True
            raise ReleaseUnconfirmed("unstable pot during unloading")

    def monitor():
        if prior is not None:
            prior()
        sample()

    bot.hold(4)
    sample()
    try:
        bot.after_control = monitor
        if not release_for_retreat(bot, empty=bot.empty_opening, ticks=18, settle=True):
            raise ReleaseUnconfirmed("unverified pot release")
    finally:
        bot.after_control = prior
