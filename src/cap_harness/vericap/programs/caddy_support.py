"""Same-tick, calibrated table support for an empty-hand caddy approach."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..libero40.kitchen_vision import Scene, Unresolved, components, midpoint
from ..libero40.motion import kinematics
from .landmark_profile import FixedRays


def support_samples(radius):
    n = int(np.ceil(radius / .003))
    grid = np.mgrid[-n:n+1, -n:n+1].reshape(2, -1).T * .003
    theta = np.arange(0., 2*np.pi, .003/radius)
    boundary = radius * np.c_[np.cos(theta), np.sin(theta)]
    return np.vstack((grid[np.linalg.norm(grid, axis=1) <= radius], boundary))


def _mount(frame, q):
    """Check optical axes, focal length and camera centre against the public Panda mount."""
    rays = FixedRays.recover(frame)
    p, r, _ = kinematics(q)
    nominal = p + r @ [.050, 0., -.097]
    axes = r @ np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    focal = .5 * rays.shape[0] / np.tan(np.deg2rad(75.) / 2)
    estimated = (rays.basis * np.array([[focal], [focal], [1.]])).T
    if (not np.isfinite(nominal).all() or not np.isfinite(axes).all()
            or np.linalg.norm(nominal-rays.origin) > .00025 or np.max(abs(estimated-axes)) > .00025):
        raise Unresolved("wrist extrinsics or focal length disagree with public robot state")
    return rays


def _side(scene, anchor):
    mask = (scene.room & (scene.h > .160) & (scene.h < .190) & (scene.red < 94)
            & (abs(scene.y-anchor.edge_y) < .010) & (abs(scene.x-anchor.center[0]) < .09))
    pts = scene.xyz[mask]
    if len(pts) < 30 or np.ptp(pts[:, 0]) < .025:
        raise Unresolved("missing corresponding caddy wall")
    return pts


def _book_position(scene):
    matches = []
    for region in components(scene.room & (scene.h > .122) & (scene.h < .150), 80):
        points = scene.xyz[region]
        top = np.quantile(points[:, 2], .98)
        edge = points[points[:, 2] > top - .008]
        if len(edge) < 50:
            continue
        axes = np.linalg.eigh(np.cov(edge[:, :2].T))[1]
        short, long = np.ptp(edge[:, :2] @ axes, axis=0)
        if .015 < short < .047 and .084 < long < .136:
            matches.append(np.r_[midpoint(edge)[:2], top])
    if len(matches) != 1:
        raise Unresolved("ambiguous upright book in support view")
    return matches[0]


def _points(scene, rays, aim, radius):
    delta = np.hypot(scene.x-aim[0], scene.y-aim[1])
    envelope = delta < radius + .048
    footprint = delta < radius + .010
    if (np.any(envelope & (scene.h >= .004) & (scene.h < .300))
            or np.any(footprint & (scene.h <= -.004))):
        raise Unresolved("caddy landing or handle corridor obstructed")
    ix = np.nonzero((delta <= radius + .014) & (abs(scene.h) < .004))
    if len(ix[0]) < 60:
        raise Unresolved("missing table surface")
    rays.verify(scene.frame, ix)
    return scene.xyz[ix]


def stereo_target(scene, wrist, anchor, cup, book, q):
    """Only fuse actually observed table points at a common visible support."""
    main = FixedRays.recover(scene.frame)
    hand = _mount(wrist.frame, q)
    if (np.linalg.norm(hand.origin-main.origin) < .05
            or abs(scene.table-wrist.table) > .002):
        raise Unresolved("inconsistent main and wrist table references")
    shared = cKDTree(_side(scene, anchor)).query(_side(wrist, anchor))[0]
    if np.mean(shared <= .004) < .80:
        raise Unresolved("inconsistent caddy wall")
    for view in (scene, wrist):
        if np.linalg.norm(_book_position(view) - book) > .006:
            raise Unresolved("moving or mismatched book")
        mugs = view.mugs()
        if (len(mugs) != 1 or any(np.linalg.norm(m.xy - cup.xy) > .006
                                 or abs(m.z-cup.z) > .006 or abs(m.radius-cup.radius) > .006
                                 for m in mugs.values())):
            raise Unresolved("moving or mismatched mug")
    if scene.mugs().keys() != wrist.mugs().keys():
        raise Unresolved("mug color disagreement")
    aim = np.array([anchor.center[0], anchor.edge_y+cup.radius+.052, scene.table])
    samples = support_samples(cup.radius+.010) + aim[:2]
    first = _points(scene, main, aim, cup.radius)
    second = _points(wrist, hand, aim, cup.radius)
    d0, i0 = cKDTree(first[:, :2]).query(samples)
    d1, i1 = cKDTree(second[:, :2]).query(samples)
    overlap = (d0 <= .004) & (d1 <= .004)
    if (overlap.mean() < .50 or np.max(abs(first[i0[overlap], 2]-second[i1[overlap], 2])) > .002
            or np.max(abs(second[:, 2]-scene.table)) >= .004):
        raise Unresolved("conflicting or unregistered table samples")
    fused = np.minimum(d0, d1)
    if np.any(fused > .004):
        raise Unresolved("unobserved support under cup")
    return aim, dict(samples=len(samples), primary_missing=int((d0 > .004).sum()),
                     wrist_missing=int((d1 > .004).sum()), overlap=int(overlap.sum()),
                     fused_max_m=float(fused.max()), wrist_fill_max_m=float(d1[d0 > .004].max(initial=0.)),
                     table_delta_m=abs(float(scene.table-wrist.table)))


def stationary_support(solver, scene, anchor, cup):
    """Acquire from the current hand pose once. Never cache observations across actions."""
    bot = solver.bot
    tick = bot.steps
    if (tick != solver.frame_step or getattr(scene, "frame", None) is not solver.frame
            or "book" not in solver.protected_baselines or not hasattr(bot, "q")
            or getattr(bot, "grip", None) != 1. or not (.90 <= bot.width <= 1.)):
        raise Unresolved("support check requires a current open-hand book scene")
    q = bot.q.copy()
    camera = bot.observe("robot0_eye_in_hand")
    if (camera is None or camera.depth is None or not np.all(np.isfinite(camera.depth) & (camera.depth > 0))
            or not np.isfinite(camera.xyz).all() or bot.steps != tick or not np.array_equal(bot.q, q)):
        raise Unresolved("missing or stale wrist support")
    wrist = Scene(camera)
    wrist.frame = camera
    aim, evidence = stereo_target(scene, wrist, anchor, cup, solver.protected_baselines["book"], q)
    bot.event("stereo_support", observed_at=tick, target=aim, **evidence)
    return aim
