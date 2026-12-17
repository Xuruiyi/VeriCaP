"""Public geometric progress and suffix tests for development-only manipulation routes."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class LoadRoute:
    index: int
    margin_m: float
    ticks: int


def choose_load_route(
    payload, obstacles, candidates, remaining, *, uncertainty, reserve=35, spacing=0.012
):
    """Compare swept translations of an observed load, before the intended touch.

    Candidates are (IK cost, wrist displacement waypoints). Sample only free motion.
    Unknown backsides, rotations and intentional support contacts are not certified.
    """
    if not candidates or remaining <= reserve:
        return None
    if spacing <= 0 or uncertainty < 0 or not np.isfinite([spacing, uncertainty]).all():
        raise ValueError("invalid geometric bound")
    points = np.asarray(payload, dtype=float)
    scene = np.asarray(obstacles, dtype=float)
    for cloud in (points, scene):
        if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < 8 or not np.isfinite(cloud).all():
            return None
    tree = cKDTree(scene)
    points = points[:: max(1, len(points) // 500)]
    ranked = []
    for i, (cost, path) in enumerate(candidates):
        ticks = int(np.ceil(cost / 0.015)) + 10 * len(path) + reserve
        if ticks > remaining or not path:
            continue
        start = np.zeros(3)
        gap = np.inf
        for end in path:
            n = max(1, int(np.ceil(np.linalg.norm(end - start) / spacing)))
            offsets = np.linspace(start, end, n + 1)
            swept = points[None, :, :] + offsets[:, None, :]
            gap = min(gap, float(tree.query(swept.reshape(-1, 3))[0].min()))
            start = end
        # This is a sampled margin used to prioritize alternatives, not a collision certificate.
        ranked.append(LoadRoute(i, gap - uncertainty - spacing / 2, ticks))
    return max(ranked, key=lambda x: (min(x.margin_m, 0.025), -x.ticks), default=None)


def phase_response(
    *, terminated, preserved, relation, observed, progressed, remaining, reserve, tried
):
    """Return one decision. Never infer task success from actuator status alone."""
    if terminated or preserved is False or (relation is False and remaining <= reserve):
        return "stop"
    if relation is True and preserved is True:
        return "advance"
    if remaining <= reserve or tried:
        return "unresolved"
    if not observed or preserved is None:
        return "observe"
    return "finish" if progressed else "change_contact"


def coupled_progress(wrist_travel, object_travel, min_motion=0.003):
    """Visible articulation must follow the commanded direction before a longer pull."""
    if object_travel is None or not np.isfinite([wrist_travel, object_travel]).all():
        return None
    if wrist_travel < min_motion:
        return None
    return bool(object_travel >= min_motion and object_travel >= 0.25 * wrist_travel)


def closure_decision(residual, travel, minimum, tolerance, *, remaining, retried=False):
    """Only a visible gap beyond the dead band can justify one new approach."""
    if residual is None or not np.isfinite([residual, travel, minimum, tolerance]).all():
        return "unknown"
    if travel < minimum or tolerance <= 0:
        return "unknown"
    if abs(residual) <= tolerance:
        return "closed"
    if not retried and remaining >= 800 and 1.5 * tolerance < residual <= 0.008:
        return "recontact"
    return "unresolved"


def initial_handle_visible(bounds, points):
    """Check the top rail before any motion. A partial end view can be sufficient."""
    if bounds is None or points < 200:
        return False
    low, center, high = np.asarray(bounds)
    return bool(
        np.isfinite(bounds).all()
        and 0.166 <= center[2] <= high[2] <= 0.200
        and high[2] >= 0.178
        and high[1] - low[1] >= 0.012
    )


def external_handle(camera):
    """Find a unique, horizontal grey bar at the top rail's height in public RGB-D."""
    depth = camera.depth_m
    rgb = camera.rgb.astype(float)
    yy, xx = np.nonzero(
        (rgb.max(axis=2) < 155) & (np.ptp(rgb, axis=2) < 24) & np.isfinite(depth) & (depth > 0)
    )
    z = depth[yy, xx]
    k = camera.intrinsics
    rays = np.column_stack(((xx - k[0, 2]) * z / k[0, 0], (yy - k[1, 2]) * z / k[1, 1], z))
    transform = camera.camera_pose.as_matrix()
    xyz = rays @ transform[:3, :3].T + transform[:3, 3]
    within = (
        (xyz[:, 2] > 0.165)
        & (xyz[:, 2] < 0.194)
        & (xyz[:, 0] > 0.05)
        & (np.linalg.norm(xyz, axis=1) < 1.1)
    )
    visible = np.zeros(depth.shape, dtype=bool)
    visible[yy[within], xx[within]] = True
    groups, count = label(visible, structure=np.ones((3, 3)))
    membership = groups[yy, xx]
    candidates = []
    for group in range(1, count + 1):
        points = xyz[membership == group]
        if len(points) < 80:
            continue
        low, high = np.quantile(points, (0.05, 0.95), axis=0)
        width, length, height = high - low
        if (
            0.060 <= width <= 0.110
            and 0.006 <= length <= 0.048
            and height <= 0.025
            and 0.178 <= high[2] <= 0.193
        ):
            # Match the near end contact used by the partially visible wrist view.
            candidates.append(np.array([np.quantile(points[:, 0], 0.10), low[1] + 0.010, high[2]]))
    return candidates[0] if len(candidates) == 1 else None


def measured_closure(residual, travel, minimum, *, far_gap, handle_width, remaining, allow_retry):
    """Classify a registered handle/face observation, not the simulator joint."""
    values = (residual, travel, minimum, far_gap, handle_width)
    if any(v is None for v in values) or not np.isfinite(values).all():
        return "unknown"
    if travel < minimum or not 0.065 <= handle_width <= 0.090:
        return "unknown"
    # The front quantile also moves as the drawer closes. Require agreement
    # with the opposite end of the mask before accepting or acting again.
    if abs(residual) <= 0.00030 and 0.202 <= far_gap <= 0.2048:
        return "closed"
    if (
        allow_retry
        and remaining >= 800
        and 0.00055 <= residual <= 0.008
        and 0.2055 <= far_gap <= 0.214
    ):
        return "recontact"
    return "unresolved"


def rim_adjustment(expected, original_span, low, high):
    """Use only a plausible external view of a lifted rim to offset lateral slip."""
    if not np.isfinite([expected, low, high, original_span]).all():
        return None
    span = high - low
    if not (
        0.075 <= original_span[0] <= 0.12
        and 0.8 <= span[0] / original_span[0] <= 1.2
        and 0.055 <= span[1] <= 0.125
        and 0.02 <= span[2] <= 0.095
    ):
        return None
    error = expected - (low + high) / 2
    if abs(error[0]) > 0.018 or abs(error[1]) > 0.025 or abs(error[2]) > 0.035:
        return None
    if abs(error[0]) < 0.003:
        return 0.0
    return float(np.clip(error[0] / 2, -0.004, 0.004))


def track_segment(profile, segment):
    """Independent switches for a specific contact segment, excluding retreat."""
    return segment in {
        "drawer_lower": ("drawer_lower",),
        "nested_grip": ("nested_grip",),
        "nested_lift": ("nested_lift",),
        "nested_lower": ("nested_lower",),
        "pan_grip": ("pan_grip",),
        "entry_track": ("pan_entry",),
        "pan_both": ("pan_grip", "pan_entry"),
    }.get(profile, ())
