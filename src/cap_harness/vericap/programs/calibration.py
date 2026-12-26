"""Public RGB-D calibration, pick-place, and dual-arm handover skills (table-centre metres)."""

from dataclasses import dataclass

import numpy as np


def locate_block_geometry(rgb, depth, K, T, *, table_z=0.0, min_z=0.008, max_z=0.22):
    """Measure a tabletop red block's center, top Z, height, and XY span strictly from public RGB-D.

    Re-solves dynamically when object size or target placement changes without relying on
    a hardcoded `half_height` constant.
    """
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    v, u = np.where((red > 90) & (red > green * 2) & (red > blue * 2) & (depth > 0))
    if len(u) < 30:
        raise ValueError(f"block unresolved: {len(u)} red pixels")
    rays = np.stack([u + 0.5, v + 0.5, np.ones(len(u))], 1) @ np.linalg.inv(K).T
    world = rays * depth[v, u, None] @ T[:3, :3].T + T[:3, 3]
    above = world[(world[:, 2] >= table_z + min_z) & (world[:, 2] <= table_z + max_z)]
    if len(above) < 30:
        raise ValueError(f"block surface unresolved: {len(above)} points")
    top_z = float(np.quantile(above[:, 2], 0.96))
    top = above[abs(above[:, 2] - top_z) < 0.008]
    if len(top) < 25:
        raise ValueError(f"block top face unresolved: {len(top)} pixels")
    lo, hi = np.quantile(top[:, :2], [0.04, 0.96], axis=0)
    height = max(0.016, float(top_z - table_z))
    half_h = 0.5 * height
    center_xy = np.median(top[:, :2], axis=0)
    center = np.array([float(center_xy[0]), float(center_xy[1]), float(table_z + half_h)], dtype=float)
    return {
        "center": center,
        "top_z": top_z,
        "height_m": height,
        "half_height_m": half_h,
        "span_xy_m": (hi - lo).tolist(),
        "point_count": int(len(top)),
    }


def locate(rgb, depth, K, T, *, expected_top_z=0.05, half_height=0.025):
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    v, u = np.where((red > 90) & (red > green * 2) & (red > blue * 2) & (depth > 0))
    rays = np.stack([u + 0.5, v + 0.5, np.ones(len(u))], 1) @ np.linalg.inv(K).T
    world = rays * depth[v, u, None] @ T[:3, :3].T + T[:3, 3]
    top = world[abs(world[:, 2] - expected_top_z) < 0.008]
    if len(top) < 30:
        raise ValueError(f"calibration surface unresolved: {len(top)} pixels")
    return np.median(top, axis=0) - [0.0, 0.0, half_height]


def locate_bar_ends(rgb, depth, K, T, *, z_min=0.10, z_max=0.35, half_height=0.022):
    """Locate a suspended red bar's center and XY bounds strictly from public RGB-D."""
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    v, u = np.where((red > 90) & (red > green * 2) & (red > blue * 2) & (depth > 0))
    if len(u) < 30:
        raise ValueError(f"elevated object unresolved: {len(u)} red pixels")
    rays = np.stack([u + 0.5, v + 0.5, np.ones(len(u))], 1) @ np.linalg.inv(K).T
    world = rays * depth[v, u, None] @ T[:3, :3].T + T[:3, 3]
    elev = world[(world[:, 2] >= z_min) & (world[:, 2] <= z_max)]
    if len(elev) < 30:
        raise ValueError(f"elevated object unresolved in z=[{z_min},{z_max}]: {len(elev)} pixels")
    top_z = float(np.quantile(elev[:, 2], 0.94))
    top = elev[elev[:, 2] >= top_z - 0.012]
    if len(top) < 20:
        raise ValueError(f"elevated top face unresolved: {len(top)} pixels")
    lo, hi = np.quantile(top[:, :2], [0.03, 0.97], axis=0)
    center_xy = (lo + hi) / 2.0
    center = np.array([center_xy[0], center_xy[1], top_z - half_height], dtype=float)
    return {
        "center": center,
        "x_min": float(lo[0]),
        "x_max": float(hi[0]),
        "y_min": float(lo[1]),
        "y_max": float(hi[1]),
        "top_z": top_z,
        "point_count": int(len(top)),
    }


def locate_elevated(rgb, depth, K, T, *, z_min=0.10, z_max=0.35, half_height=0.022):
    """Locate a red object suspended above the table strictly from public RGB-D (no simulator truth)."""
    return locate_bar_ends(
        rgb, depth, K, T, z_min=z_min, z_max=z_max, half_height=half_height
    )["center"]


def push_path(center, direction, travel, half_extent, pad):
    """Move behind a measured face, sweep, disengage and lift."""
    axis = np.asarray(direction, float)
    axis /= np.linalg.norm(axis)
    if abs(axis[2]) > 1e-6 or not 0 < travel < 0.2:
        raise ValueError("expected horizontal displacement")
    contact = center - axis * (half_extent + pad) + [0, 0, 0.004]
    start = contact - axis * 0.036
    end = contact + axis * travel
    out = end - axis * 0.045
    return [start + [0, 0, 0.125], start, contact, end, out, out + [0, 0, 0.125]]


@dataclass(frozen=True)
class WaypointStep:
    stage: str
    xyz: np.ndarray
    grip: float  # 1.0 open, 0.0 closed
    hold_ticks: int = 0


def pick_place_plan(
    center,
    target,
    *,
    lift_z=0.145,
    grasp_z_offset=0.0,
    release_z_offset=0.008,
    settle_ticks=10,
):
    """Shared upper-level pick-transport-release-retreat trajectory across engines & arms."""
    c = np.asarray(center, dtype=float)
    t = np.asarray(target, dtype=float)
    pick_pt = c + np.array([0.0, 0.0, grasp_z_offset])
    place_pt = t + np.array([0.0, 0.0, release_z_offset])
    high_pick = np.array([pick_pt[0], pick_pt[1], max(lift_z, pick_pt[2] + 0.11)])
    high_place = np.array([place_pt[0], place_pt[1], max(lift_z, place_pt[2] + 0.11)])
    return [
        WaypointStep("approach_open", high_pick, 1.0, 0),
        WaypointStep("descend_open", pick_pt, 1.0, 0),
        WaypointStep("close_grasp", pick_pt, 0.0, 28),
        WaypointStep("lift_carry", high_pick, 0.0, 0),
        WaypointStep("transit_above", high_place, 0.0, 0),
        WaypointStep("lower_place", place_pt, 0.0, 6),
        WaypointStep("open_release", place_pt, 1.0, 24),
        WaypointStep("retreat_clear", high_place, 1.0, settle_ticks),
    ]


@dataclass
class Possession:
    owner: str | None = None
    last_visual_error_m: float | None = None
    last_held_drift_m: float | None = None

    def acquire(
        self,
        arm,
        *,
        both_pads,
        rise,
        drift=None,
        visual_error=None,
        held_drift=None,
        max_visual_error=0.025,
        max_held_drift=0.010,
    ):
        """Acquire ownership while strictly separating visual estimation error from held-object drift.

        Never clamps or fabricates errors, and NEVER accepts missing held_drift (e.g. missing
        micro-probe second frame) as holding evidence!
        """
        if self.owner is not None or not both_pads or rise < 0.03:
            return False
        if visual_error is not None or held_drift is not None:
            self.last_visual_error_m = None if visual_error is None else float(visual_error)
            self.last_held_drift_m = None if held_drift is None else float(held_drift)
            # BOTH visual error AND micro-probe held_drift must be measured & finite!
            if visual_error is None or held_drift is None:
                return False
            if not (np.isfinite(visual_error) and np.isfinite(held_drift)):
                return False
            if float(visual_error) > max_visual_error:
                return False
            if float(held_drift) > max_held_drift:
                return False
        elif drift is not None:
            if not np.isfinite(drift):
                return False
            self.last_held_drift_m = float(drift)
            if float(drift) > max_held_drift:
                return False
        else:
            return False
        self.owner = arm
        return True

    def handoff(self, giver, receiver, *, receiver_supported, giver_clear):
        if self.owner != giver or giver == receiver or not receiver_supported or not giver_clear:
            return False
        self.owner = receiver
        return True


def transfer_route(center, target, width, *, jaw_span, base_offset=None, **geometry):
    """Plan grasp and retreat in world space, with optional mobile standoff."""
    if not np.isfinite([*center, *target, width, jaw_span]).all() or not 0 < width < jaw_span:
        raise ValueError("payload beyond jaw travel or missing geometry")
    steps = pick_place_plan(center, target, **geometry)
    result = {"steps": steps}
    if base_offset is not None:
        result.update(
            pick_base=steps[1].xyz[:2] - base_offset, drop_base=steps[5].xyz[:2] - base_offset
        )
    return result


def measure_guide(frame, axis):
    """Fit four blue wall tops in table coordinates. Reject a clipped or missing edge."""
    red, green, blue = frame.rgb.astype(float).transpose(2, 0, 1)
    v, u = np.where((blue > 1.6 * red) & (blue > 1.6 * green) & (blue > 50) & (frame.depth > 0))
    rays = np.stack([u + 0.5, v + 0.5, np.ones(len(u))], axis=1) @ np.linalg.inv(frame.K).T
    pts = rays * frame.depth[v, u, None] @ frame.T[:3, :3].T + frame.T[:3, 3]
    pts = pts[
        (np.linalg.norm(pts[:, :2] - axis[:2], axis=1) < 0.09)
        & (pts[:, 2] > 0.004)
        & (pts[:, 2] < 0.05)
    ]
    if len(pts) < 80:
        return None
    height = float(np.median(pts[:, 2]))
    xy = pts[abs(pts[:, 2] - height) < 0.001, :2]
    if len(xy) < 80:
        return None
    center = (xy.min(0) + xy.max(0)) / 2
    radii = []
    for i in range(2):
        for sign in (-1, 1):
            rim = (xy[:, i] - center[i]) * sign
            cross = xy[:, 1 - i] - center[1 - i]
            edge = (abs(cross) < 0.022) & (rim > 0.010)
            if edge.sum() < 15 or np.ptp(cross[edge]) < 0.035:
                return None
            radii.append(float(np.min(rim[edge])))
    if np.ptp(radii) > 0.003:
        return None
    pixel = float(np.median(frame.depth[v, u]) / frame.K[0, 0])
    return dict(center=center, half=min(radii) - 0.5 * pixel, depth=height, pixel=pixel)


def _frame_is_valid(frame) -> tuple[bool, str | None]:
    if frame is None:
        return False, "missing_frame"
    for attr in ("rgb", "depth", "K", "T"):
        if getattr(frame, attr, None) is None:
            return False, f"missing_{attr}"
    rgb = np.asarray(frame.rgb)
    depth = np.asarray(frame.depth, dtype=float)
    K = np.asarray(frame.K, dtype=float)
    T = np.asarray(frame.T, dtype=float)
    if rgb.ndim != 3 or rgb.shape[2] < 3 or depth.ndim != 2 or rgb.shape[:2] != depth.shape:
        return False, f"bad_shape_rgb_{rgb.shape}_depth_{depth.shape}"
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        return False, "invalid_intrinsics"
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False, "invalid_extrinsics"
    if not np.any(np.isfinite(depth) & (depth > 0)):
        return False, "empty_or_nonfinite_depth"
    return True, None


def _count_red_pixels(frame) -> int:
    red, green, blue = np.asarray(frame.rgb, dtype=float).transpose(2, 0, 1)
    depth = np.asarray(frame.depth, dtype=float)
    return int(np.count_nonzero((red > 90) & (red > green * 2) & (red > blue * 2) & np.isfinite(depth) & (depth > 0)))


def _point_to_segment_distance(point: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> float:
    ab = seg_b - seg_a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(point - seg_a))
    t = float(np.clip((point - seg_a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (seg_a + t * ab)))


def _segment_to_segment_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Closest distance between two 3D segments (conservative forearm vs sightline check)."""
    ts = np.linspace(0.0, 1.0, 17)
    pts_a = a0[None, :] + ts[:, None] * (a1 - a0)[None, :]
    pts_b = b0[None, :] + ts[:, None] * (b1 - b0)[None, :]
    d_ab = np.min([_point_to_segment_distance(p, b0, b1) for p in pts_a])
    d_ba = np.min([_point_to_segment_distance(p, a0, a1) for p in pts_b])
    return float(min(d_ab, d_ba))


def _target_ray_diagnostics(frame, target_xy: np.ndarray, expected_top_z: float) -> dict:
    """Project target top center into camera RGB-D and measure ray clearance / occlusion."""
    cam_pos = np.asarray(frame.T[:3, 3], dtype=float)
    R = np.asarray(frame.T[:3, :3], dtype=float)
    K = np.asarray(frame.K, dtype=float)
    depth = np.asarray(frame.depth, dtype=float)
    h, w = depth.shape
    world_pt = np.array([float(target_xy[0]), float(target_xy[1]), float(expected_top_z)], dtype=float)
    cam_pt = (world_pt - cam_pos) @ R
    expected_depth = float(cam_pt[2])
    if not np.isfinite(expected_depth) or expected_depth <= 1e-4:
        return {
            "in_bounds": False,
            "expected_depth_m": expected_depth,
            "measured_depth_m": None,
            "depth_delta_m": None,
            "uv": None,
            "occluded": True,
            "reason": "behind_camera",
        }
    px = K @ (cam_pt / expected_depth)
    u, v = int(round(float(px[0] - 0.5))), int(round(float(px[1] - 0.5)))
    in_bounds = 0 <= u < w and 0 <= v < h
    if not in_bounds:
        return {
            "in_bounds": False,
            "expected_depth_m": expected_depth,
            "measured_depth_m": None,
            "depth_delta_m": None,
            "uv": [u, v],
            "occluded": True,
            "reason": "out_of_frame",
        }
    patch = depth[max(0, v - 1) : min(h, v + 2), max(0, u - 1) : min(w, u + 2)]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if len(valid) == 0:
        return {
            "in_bounds": True,
            "expected_depth_m": expected_depth,
            "measured_depth_m": None,
            "depth_delta_m": None,
            "uv": [u, v],
            "occluded": True,
            "reason": "missing_depth_on_ray",
        }
    measured_depth = float(np.median(valid))
    delta = measured_depth - expected_depth
    # Measured depth significantly closer than expected top (>30 mm) indicates foreground occlusion on the ray.
    occluded = bool(delta < -0.030)
    return {
        "in_bounds": True,
        "expected_depth_m": expected_depth,
        "measured_depth_m": measured_depth,
        "depth_delta_m": delta,
        "uv": [u, v],
        "occluded": occluded,
        "reason": "foreground_occlusion" if occluded else "clear",
    }


def _choose_clear_view(target: np.ndarray, measured_h: float, frame, capability, bot) -> tuple[np.ndarray, dict]:
    """Select a camera-clearing retreat pose anchored to arm base direction, workspace bounds, and sightline."""
    raw_T = getattr(frame, "T", None)
    try:
        arr_T = np.asarray(raw_T, dtype=float)
        cam_pos = arr_T[:3, 3] if arr_T.shape == (4, 4) and np.isfinite(arr_T).all() else None
    except (TypeError, ValueError):
        cam_pos = None
    top_pt = np.array([float(target[0]), float(target[1]), float(measured_h)], dtype=float)
    z_clear = max(0.17, measured_h + 0.12)
    cap_base = getattr(capability, "base_xy", None)
    if cap_base is not None:
        base_xy = np.asarray(cap_base, dtype=float)
        base_source = "capability"
    else:
        base_xy = None
        base_source = "unspecified_camera_away"
    bounds = getattr(capability, "workspace_xy_bounds", None)
    if bounds is not None:
        (x_lo, x_hi), (y_lo, y_hi) = bounds
    else:
        x_lo, x_hi, y_lo, y_hi = -0.18, 0.16, -0.24, 0.24

    if base_xy is not None:
        base_vec = base_xy - target[:2]
        n = float(np.linalg.norm(base_vec))
        base_dir = base_vec / n if n > 1e-6 else np.array([-1.0, 0.0])
        base_3d = np.array([float(base_xy[0]), float(base_xy[1]), max(0.24, z_clear + 0.05)], dtype=float)
    elif cam_pos is not None:
        away = target[:2] - cam_pos[:2]
        n = float(np.linalg.norm(away))
        base_dir = away / n if n > 1e-6 else np.array([-1.0, 0.0])
        base_3d = None
    else:
        base_dir = np.array([-1.0, 0.0], dtype=float)
        base_3d = None
    if cam_pos is None:
        cam_pos = np.array([0.0, -0.14, 0.78], dtype=float)
    perp = np.array([-base_dir[1], base_dir[0]], dtype=float)

    raw_offsets = [
        ("base_lat_neg", base_dir - 0.75 * perp, 0.25),
        ("base_lat_pos", base_dir + 0.75 * perp, 0.25),
        ("base_diag_neg", base_dir - 0.50 * perp, 0.22),
        ("base_diag_pos", base_dir + 0.50 * perp, 0.22),
        ("side_lat_neg", -perp, 0.20),
        ("side_lat_pos", perp, 0.20),
        ("base_direct", base_dir, 0.22),
        ("base_short", base_dir, 0.16),
    ]
    reachable_fn = getattr(bot, "is_reachable", None)
    candidates = []
    seen = set()
    for label, dvec, radius in raw_offsets:
        unit = dvec / max(1e-6, float(np.linalg.norm(dvec)))
        xy = np.array(
            [
                float(np.clip(target[0] + unit[0] * radius, x_lo, x_hi)),
                float(np.clip(target[1] + unit[1] * radius, y_lo, y_hi)),
            ],
            dtype=float,
        )
        key = (round(xy[0], 4), round(xy[1], 4))
        if key in seen:
            continue
        seen.add(key)
        pt = np.array([xy[0], xy[1], z_clear], dtype=float)
        if reachable_fn is not None:
            try:
                if not bool(reachable_fn(pt)):
                    candidates.append({"label": label, "xyz": pt.tolist(), "reachable": False, "sightline_clearance_m": None})
                    continue
            except Exception as exc:
                candidates.append({"label": label, "xyz": pt.tolist(), "reachable": False, "error": f"{type(exc).__name__}: {exc}"})
                continue
        if base_3d is not None:
            clearance = _segment_to_segment_distance(base_3d, pt, cam_pos, top_pt)
        else:
            clearance = _point_to_segment_distance(pt, cam_pos, top_pt)
        # Mild preference for keeping TCP >= 0.14 m laterally away from target top so jaws stay clear of block shadow
        xy_dist = float(np.linalg.norm(xy - target[:2]))
        candidates.append(
            {
                "label": label,
                "xyz": pt.tolist(),
                "reachable": True,
                "sightline_clearance_m": round(clearance, 5),
                "xy_distance_m": round(xy_dist, 5),
            }
        )
    viable = [c for c in candidates if c.get("reachable")]
    if viable:
        best = max(viable, key=lambda c: (float(c["sightline_clearance_m"]), float(c["xy_distance_m"])))
        chosen = np.asarray(best["xyz"], dtype=float)
        best_clearance = best["sightline_clearance_m"]
        best_label = best["label"]
    else:
        chosen = np.array([float(np.clip(target[0] + base_dir[0] * 0.22, x_lo, x_hi)), float(np.clip(target[1] + base_dir[1] * 0.22, y_lo, y_hi)), z_clear], dtype=float)
        best_clearance = None
        best_label = "fallback_unverified"
    meta = {
        "clear_view_xyz": chosen.tolist(),
        "clear_view_label": best_label,
        "base_xy_used": None if base_xy is None else base_xy.tolist(),
        "base_xy_source": base_source,
        "base_dir_xy": base_dir.tolist(),
        "sightline_clearance_m": best_clearance,
        "candidates_checked": candidates,
    }
    return chosen, meta


def execute_shared_block_transfer(
    bot,
    frame,
    *,
    target_zone,
    half_height: float | None = None,
    settle_ticks: int = 10,
    target_radius: float = 0.03,
    guide=None,
) -> dict:
    """Shared observation-driven block pick-transport-release-retreat component invoked by SolverV5.

    Measures object height/center dynamically from public RGB-D (adapting grasp, lift, release,
    and camera-clearing retreat automatically when object size or target zone changes).
    """
    target = np.asarray(target_zone, dtype=float)
    geom = locate_block_geometry(frame.rgb, frame.depth, frame.K, frame.T)
    center = geom["center"]
    measured_half_h = float(geom["half_height_m"])
    measured_h = float(geom["height_m"])
    # Place target center at measured half-height so larger/smaller blocks land cleanly on table!
    place_target = np.array([float(target[0]), float(target[1]), measured_half_h], dtype=float)
    lift_z = max(0.145, measured_h + 0.105)
    # Grasp slightly below mid-top so both tall and short blocks stay securely centered in pads
    grasp_z_off = max(-0.006, min(0.004, 0.025 - measured_half_h))

    bot.public_measurements["initial_rgbd_center"] = center.tolist()
    bot.public_measurements["measured_height_m"] = measured_h
    bot.public_measurements["measured_span_xy_m"] = geom["span_xy_m"]
    bot.public_measurements["recomputed_lift_z_m"] = lift_z
    bot.event(
        "public_locate",
        role="red_block",
        center=center,
        measured_height_m=measured_h,
        measured_span_xy_m=geom["span_xy_m"],
        lift_z_m=lift_z,
    )

    if guide is not None:
        from .insertion import axial_insertion

        observed = measure_guide(frame, target)
        camera = "bench"
        if observed is None and getattr(bot, "guide_view", None):
            camera = bot.guide_view
            alternate = bot.observe(camera)
            if alternate is not None:
                observed = measure_guide(alternate, target)
        if observed is None:
            return dict(verdict=None, diagnosis="guide_unresolved", camera="bench")
        guide = {**guide, **observed}
        bot.event("guide_rgbd", camera=camera, **observed)
        half = max(max(geom["span_xy_m"]) / 2, guide["stock_half"])
        fit = axial_insertion(
            target[:2] - guide["center"],
            half,
            guide["half"],
            guide["depth"],
            error_m=guide["tracking"],
            step_m=0.004,
        )
        bot.event("axial_fit", fit=fit, guide=guide, half=half)
        if not fit["commands"]:
            bot.public_measurements["rejected_before_pick"] = True
            return dict(verdict=False, diagnosis="misaligned", camera="bench")
        target_radius = min(target_radius, guide["half"] - half)
        guide = dict(guide, depths=fit["commands"])

    steps = transfer_route(
        center,
        place_target,
        max(geom["span_xy_m"]),
        jaw_span=getattr(getattr(bot, "capability", None), "gripper_span_m", 0.08),
        lift_z=lift_z,
        grasp_z_offset=grasp_z_off,
        release_z_offset=0.002 if guide else 0.008,
        settle_ticks=settle_ticks,
    )["steps"]
    if not follow_transfer(bot, steps, guide=guide):
        return dict(verdict=None, diagnosis="load_or_alignment_unresolved", camera="bench")

    # Choose retreat toward the robot's actual base direction & check forearm vs overhead camera sightline.
    clear_view, retreat_meta = _choose_clear_view(
        target, measured_h, frame, getattr(bot, "capability", None), bot
    )
    bot.public_measurements.update(retreat_meta)
    bot.event("retreat_plan", **retreat_meta)
    if retreat_meta.get("clear_view_label") == "fallback_unverified":
        bot.public_measurements["retreat_error"] = "all oblique retreat candidates unreachable"
        bot.event("retreat_failed", target=clear_view, error="retreat_unreachable")
        return dict(verdict=None, diagnosis="retreat_unreachable", camera="bench")
    try:
        drive_res = bot.drive(clear_view, 1.0, arm_i=0)
        if drive_res is False:
            raise RuntimeError("drive returned False")
    except Exception as exc:
        err_str = f"{type(exc).__name__}: {exc}"
        bot.public_measurements["retreat_error"] = err_str
        bot.event("retreat_failed", target=clear_view, error=err_str)
        return dict(verdict=None, diagnosis="retreat_failed", camera="bench", error=err_str)

    after = bot.observe("bench")
    ok_frame, frame_err = _frame_is_valid(after)
    bot.public_measurements["final_frame_present"] = after is not None
    if not ok_frame:
        bot.public_measurements["final_frame_error"] = frame_err
        bot.event("release_frame_invalid", camera="bench", reason=frame_err)
        diag = "missing_release_frame" if after is None else "invalid_release_frame"
        return dict(verdict=None, diagnosis=diag, camera="bench", error=frame_err)

    save_fn = getattr(bot, "save_frame", None)
    if save_fn is not None:
        save_fn("final_view", after)
    target_ray = _target_ray_diagnostics(after, target[:2], measured_h)
    red_pixels = _count_red_pixels(after)
    bot.public_measurements["final_calibration"] = {
        "K": np.asarray(after.K, dtype=float).tolist(),
        "T": np.asarray(after.T, dtype=float).tolist(),
        "rgb_shape": list(np.asarray(after.rgb).shape),
        "depth_shape": list(np.asarray(after.depth).shape),
    }
    bot.public_measurements["final_target_ray"] = target_ray
    bot.public_measurements["final_red_pixels"] = red_pixels

    try:
        end_geom = locate_block_geometry(after.rgb, after.depth, after.K, after.T)
        end_obs = end_geom["center"]
    except ValueError as exc:
        err_str = f"{type(exc).__name__}: {exc}"
        bot.public_measurements["final_locate_error"] = err_str
        bot.public_measurements["final_top_points"] = 0
        bot.event("release_view_unresolved", camera="bench", reason=err_str, target_ray=target_ray, red_pixels=red_pixels)
        return dict(verdict=None, diagnosis="occluded_after_release", camera="bench", error=err_str)

    xy_err = float(np.linalg.norm(end_obs[:2] - target[:2]))
    ap_end = float(bot.aperture(0))
    released_pub = ap_end > 0.70
    retreat_clear = float(bot.tcp(0)[2] - end_geom["top_z"]) >= 0.075
    span_delta = float(np.max(np.abs(np.asarray(end_geom["span_xy_m"]) - np.asarray(geom["span_xy_m"]))))
    height_ok = abs(end_geom["height_m"] - measured_h) <= 0.010
    top_z_ok = abs(end_geom["top_z"] - measured_h) <= 0.012
    span_ok = span_delta <= 0.018
    ray_ok = not bool(target_ray.get("occluded", False))
    bot.public_measurements["final_rgbd_center"] = end_obs.tolist()
    bot.public_measurements["final_rgbd_xy_error_m"] = xy_err
    bot.public_measurements["final_aperture"] = ap_end
    bot.public_measurements["final_top_points"] = end_geom["point_count"]
    bot.public_measurements["final_height_m"] = end_geom["height_m"]
    bot.public_measurements["final_span_delta_m"] = span_delta
    bot.public_measurements["final_retreat_clearance_m"] = float(bot.tcp(0)[2] - end_geom["top_z"])
    if guide is not None:
        seated = bool(
            abs(end_geom["top_z"] - measured_h) < 0.004
            and np.max(abs(end_obs[:2] - guide["center"])) < target_radius
            and span_ok
            and ray_ok
        )
    else:
        seated = bool(height_ok and top_z_ok and span_ok and ray_ok)
    ok = bool(xy_err < target_radius and released_pub and retreat_clear and seated)
    if ok:
        diag = "confirmed"
    elif not released_pub:
        diag = "not_released"
    elif not retreat_clear:
        diag = "retreat_failed"
    elif not ray_ok:
        diag = "occluded_after_release"
    elif not (height_ok and top_z_ok and span_ok):
        diag = "geometry_mismatch"
    else:
        diag = "wrong_support"
    return {
        "verdict": None if diag == "occluded_after_release" else ok,
        "diagnosis": diag,
        "camera": "bench",
        "measured_center": end_obs.tolist(),
        "measured_height_m": end_geom["height_m"],
        "target_xy_error_m": xy_err,
        "aperture": ap_end,
        "target_ray": target_ray,
        "span_delta_m": span_delta,
    }


def execute_shared_dual_arm_handover(
    bot,
    frame,
    *,
    handover_zone,
    half_height: float,
    settle_ticks: int = 10,
    receiver_approach_offset=None,
    spoof_receiver_aperture: float | None = None,
    drop_primary_probe_frame: bool = False,
    drop_receiver_probe_frame: bool = False,
    receiver_loose_grip: bool = False,
    receiver_probe_stroke_limit_m: float | None = None,
) -> dict:
    """Shared dual-arm handover with un-clamped visual/drift separation & true load-coupled multi-cue probe.

    NEVER treats missing probe frames, prediction alone, or unloaded stroke limits as holding evidence!
    """
    hz = np.asarray(handover_zone, dtype=float)
    center = locate(
        frame.rgb,
        frame.depth,
        frame.K,
        frame.T,
        expected_top_z=2.0 * half_height,
        half_height=half_height,
    )
    bot.public_measurements["initial_rgbd_center"] = center.tolist()
    bot.event("public_locate", role="red_bar", center=center)

    own = Possession()
    p_pick = center + np.array([-0.052, 0.0, 0.0])
    p_above = p_pick + np.array([0.0, 0.0, 0.12])
    p_handover = hz + np.array([-0.052, 0.0, 0.0])
    q1_rest = bot.joints(1)

    # Phase 1: Primary grasps near -X end of bar and lifts
    bot.drive(p_above, 1.0, arm_i=0, other_q=q1_rest, other_grip=1.0)
    bot.drive(p_pick, 1.0, arm_i=0, other_q=q1_rest, other_grip=1.0)
    bot.hold_arm(grip0=0.0, grip1=1.0, ticks=28, q1_override=q1_rest)

    bar_in_tcp0 = center - bot.tcp(0)
    ap0_pick = float(bot.aperture(0))
    primary_clamped = 0.20 <= ap0_pick <= 0.85
    bot.event(
        "attachment_handoff",
        arm="primary",
        bar_in_tcp0=bar_in_tcp0,
        aperture=ap0_pick,
        clamped=primary_clamped,
    )
    if not primary_clamped:
        return {"verdict": False, "diagnosis": "primary_missed_grasp", "camera": "bench"}

    bot.drive(p_handover, 0.0, arm_i=0, other_q=q1_rest, other_grip=1.0)

    # Phase 1b: Separate visual estimation error from genuine held-object drift (12 mm micro-probe, ZERO clamping!)
    lifted_frame_1 = bot.observe("bench")
    tcp0_before_probe = bot.tcp(0).copy()
    predicted_bar_1 = tcp0_before_probe + bar_in_tcp0
    try:
        obs_info_1 = locate_bar_ends(
            lifted_frame_1.rgb,
            lifted_frame_1.depth,
            lifted_frame_1.K,
            lifted_frame_1.T,
            z_min=0.12,
            z_max=0.34,
            half_height=half_height,
        )
        observed_bar_1 = obs_info_1["center"]
    except ValueError:
        obs_info_1 = None
        observed_bar_1 = None

    visual_error_m = (
        float(np.linalg.norm(observed_bar_1 - predicted_bar_1))
        if observed_bar_1 is not None
        else None
    )

    # Controlled +12 mm micro-probe to measure held-object slip/drift independently of static visual bias
    probe_target = tcp0_before_probe + np.array([0.0, 0.0, 0.012])
    bot.drive(probe_target, 0.0, arm_i=0, other_q=q1_rest, other_grip=1.0)
    bot.hold_arm(grip0=0.0, grip1=1.0, ticks=6, q1_override=q1_rest)
    tcp0_after_probe = bot.tcp(0).copy()
    lifted_frame_2 = bot.observe("bench")
    predicted_bar_2 = tcp0_after_probe + bar_in_tcp0
    if drop_primary_probe_frame:
        obs_info_2 = None
        observed_bar_2 = None
    else:
        try:
            obs_info_2 = locate_bar_ends(
                lifted_frame_2.rgb,
                lifted_frame_2.depth,
                lifted_frame_2.K,
                lifted_frame_2.T,
                z_min=0.12,
                z_max=0.36,
                half_height=half_height,
            )
            observed_bar_2 = obs_info_2["center"]
        except ValueError:
            obs_info_2 = None
            observed_bar_2 = None

    primary_probe_frames_complete = observed_bar_1 is not None and observed_bar_2 is not None
    if primary_probe_frames_complete:
        tcp_delta = tcp0_after_probe - tcp0_before_probe
        bar_delta = observed_bar_2 - observed_bar_1
        held_drift_m = float(np.linalg.norm(bar_delta - tcp_delta))
        bar_pose_public = (
            observed_bar_2
            if (visual_error_m is not None and visual_error_m <= 0.025)
            else predicted_bar_2
        )
        pose_source = "public_rgbd_verified_with_micro_probe"
    else:
        # Missing second frame: NEVER fabricate drift or treat prediction as holding proof!
        held_drift_m = None
        bar_pose_public = observed_bar_2 if observed_bar_2 is not None else predicted_bar_2
        pose_source = "primary_probe_frame_missing"

    ap0_lifted = float(bot.aperture(0))
    rise_pub = float(bar_pose_public[2] - center[2])
    acquired = own.acquire(
        "primary",
        both_pads=(0.20 <= ap0_lifted <= 0.85),
        rise=rise_pub,
        visual_error=visual_error_m,
        held_drift=held_drift_m,
        max_visual_error=0.025,
        max_held_drift=0.010,
    )
    unsupported_rejected = not own.handoff(
        "primary", "secondary", receiver_supported=False, giver_clear=False
    )
    bot.public_measurements.update(
        predicted_bar=predicted_bar_2.tolist(),
        observed_lifted_bar=observed_bar_2.tolist() if observed_bar_2 is not None else None,
        visual_estimation_error_m=visual_error_m,
        held_object_drift_m=held_drift_m,
        primary_probe_frames_complete=primary_probe_frames_complete,
        handoff_discrepancy_clamped=False,
        receiver_pose_source=pose_source,
        unsupported_handoff_rejected=unsupported_rejected,
    )
    bot.event(
        "lifted_bar_public_estimate",
        predicted=predicted_bar_2,
        observed=observed_bar_2,
        chosen=bar_pose_public,
        visual_estimation_error_m=visual_error_m,
        held_object_drift_m=held_drift_m,
        primary_probe_frames_complete=primary_probe_frames_complete,
        source=pose_source,
        acquired=acquired,
        unsupported_handoff_rejected=unsupported_rejected,
    )
    if not acquired or not unsupported_rejected:
        # Safe refusal: primary keeps holding the bar; never proceed to blind handover!
        bot.public_measurements.update(
            giver_release_refused=True,
            primary_retained_public=bool(0.20 <= float(bot.aperture(0)) <= 0.85),
            handed_over_public=False,
        )
        return {
            "verdict": None if not primary_probe_frames_complete else False,
            "diagnosis": "primary_probe_frame_missing" if not primary_probe_frames_complete else "primary_lift_unconfirmed",
            "camera": "bench",
            "giver_release_refused": True,
            "visual_estimation_error_m": visual_error_m,
            "held_object_drift_m": held_drift_m,
            "primary_probe_frames_complete": primary_probe_frames_complete,
        }

    # Phase 2: Secondary approaches free +X end strictly from public RGB-D estimate
    q0_hold = bot.joints(0)
    offset = np.zeros(3) if receiver_approach_offset is None else np.asarray(receiver_approach_offset, dtype=float)
    s_grasp = bar_pose_public + np.array([0.052, 0.0, 0.0]) + offset
    s_above = s_grasp + np.array([0.0, 0.0, 0.12])
    bot.drive(s_above, 1.0, arm_i=1, other_q=q0_hold, other_grip=0.0)
    bot.drive(s_grasp, 1.0, arm_i=1, other_q=q0_hold, other_grip=0.0)
    q1_grip = bot.joints(1)
    rx_grip_cmd = 1.0 if receiver_loose_grip else 0.0
    bot.hold_arm(grip0=0.0, grip1=rx_grip_cmd, ticks=30, q0_override=q0_hold, q1_override=q1_grip)

    # Phase 2b: Multi-cue receiver support verification BEFORE primary releases!
    # Requires ALL FOUR:
    #   (1) both pre- and post-probe RGB-D frames observed (NO missing second frame!),
    #   (2) secondary jaw aperture in clamped range both before and after probe,
    #   (3) public RGB-D bar-to-receiver geometric alignment, AND
    #   (4) physical rigid-body load coupling evidenced by bar co-motion AND/OR primary coupled reaction
    #       (NEVER accepting unloaded actuator stroke restriction alone!).
    ap0_overlap = float(bot.aperture(0))
    ap1_raw = float(bot.aperture(1))
    ap1_overlap = float(spoof_receiver_aperture) if spoof_receiver_aperture is not None else ap1_raw
    aperture_ok = 0.20 <= ap1_overlap <= 0.85

    overlap_frame = bot.observe("bench")
    tcp0_before = bot.tcp(0).copy()
    tcp1_before = bot.tcp(1).copy()
    q0_before = bot.joints(0).copy()
    try:
        bar_ov = locate_bar_ends(
            overlap_frame.rgb,
            overlap_frame.depth,
            overlap_frame.K,
            overlap_frame.T,
            z_min=0.12,
            z_max=0.36,
            half_height=half_height,
        )
    except ValueError:
        bar_ov = None

    if bar_ov is not None:
        dy_align = abs(float(tcp1_before[1] - bar_ov["center"][1]))
        dz_align = abs(float(tcp1_before[2] - bar_ov["center"][2]))
        in_x_span = (bar_ov["x_min"] - 0.015) <= float(tcp1_before[0]) <= (bar_ov["x_max"] + 0.025)
        rgbd_align_ok = bool(in_x_span and dy_align <= 0.025 and dz_align <= 0.028)
    else:
        dy_align = None
        dz_align = None
        in_x_span = False
        rgbd_align_ok = False

    # Non-destructive support-coupling micro-probe: command secondary +12 mm in Z while primary holds steady.
    # If receiver_probe_stroke_limit_m is set (adversarial stroke-limited empty gripper), cap target dz to test
    # that stroke insufficiency WITHOUT bar/primary load coupling is REJECTED!
    probe_cmd_dz = (
        min(0.012, float(receiver_probe_stroke_limit_m))
        if receiver_probe_stroke_limit_m is not None
        else 0.012
    )
    s_probe = tcp1_before + np.array([0.0, 0.0, probe_cmd_dz])
    bot.drive(s_probe, rx_grip_cmd, arm_i=1, other_q=q0_hold, other_grip=0.0, tol=0.002, max_iters=14)
    tcp0_after_probe = bot.tcp(0).copy()
    tcp1_after_probe = bot.tcp(1).copy()
    q0_after_probe = bot.joints(0).copy()
    ap1_after_raw = float(bot.aperture(1))
    ap1_after_checked = float(spoof_receiver_aperture) if spoof_receiver_aperture is not None else ap1_after_raw
    tcp0_dz = float(tcp0_after_probe[2] - tcp0_before[2])
    tcp1_dz = float(tcp1_after_probe[2] - tcp1_before[2])
    q0_delta_norm = float(np.linalg.norm(q0_after_probe - q0_before))

    probe_frame = bot.observe("receiver_probe")
    if probe_frame is None or drop_receiver_probe_frame:
        bar_pr = None
    else:
        try:
            bar_pr = locate_bar_ends(
                probe_frame.rgb,
                probe_frame.depth,
                probe_frame.K,
                probe_frame.T,
                z_min=0.12,
                z_max=0.36,
                half_height=half_height,
            )
        except ValueError:
            bar_pr = None

    probe_frames_complete = bool(bar_ov is not None and bar_pr is not None)
    bar_dz = (
        float(bar_pr["center"][2] - bar_ov["center"][2])
        if probe_frames_complete
        else None
    )
    bar_d3d = (
        float(np.linalg.norm(bar_pr["center"] - bar_ov["center"]))
        if probe_frames_complete
        else None
    )
    # Return secondary cleanly to grasp pose before decision
    bot.drive(tcp1_before, rx_grip_cmd, arm_i=1, other_q=q0_hold, other_grip=0.0, tol=0.003, max_iters=20)
    q1_grip = bot.joints(1)

    aperture_still_ok = 0.20 <= ap1_after_checked <= 0.85
    loaded_resistance = tcp1_dz < 0.0095
    # Genuine physical coupling requires BOTH probe frames AND measurable bar co-motion AND primary load reaction!
    bar_co_moved = bool(
        probe_frames_complete
        and bar_dz is not None
        and bar_dz >= 0.0020
        and abs(bar_dz - tcp1_dz) <= 0.0080
    )
    primary_load_coupled = bool(tcp0_dz >= 0.0008 or q0_delta_norm >= 0.0015)
    coupling_ok = bool(probe_frames_complete and bar_co_moved and primary_load_coupled)
    receiver_supported_verified = bool(
        probe_frames_complete and aperture_ok and aperture_still_ok and rgbd_align_ok and coupling_ok
    )

    support_evidence = {
        "primary_aperture": ap0_overlap,
        "secondary_aperture_raw": ap1_raw,
        "secondary_aperture_after_raw": ap1_after_raw,
        "secondary_aperture_checked": ap1_overlap,
        "aperture_spoofed": spoof_receiver_aperture is not None,
        "aperture_ok": bool(aperture_ok and aperture_still_ok),
        "rgbd_align_ok": rgbd_align_ok,
        "rgbd_dy_m": dy_align,
        "rgbd_dz_m": dz_align,
        "rgbd_in_x_span": in_x_span,
        "probe_frames_complete": probe_frames_complete,
        "probe_cmd_dz_m": probe_cmd_dz,
        "probe_tcp1_dz_m": tcp1_dz,
        "probe_tcp0_dz_m": tcp0_dz,
        "probe_q0_delta_rad": q0_delta_norm,
        "probe_bar_dz_m": bar_dz,
        "probe_bar_d3d_m": bar_d3d,
        "probe_loaded_resistance": loaded_resistance,
        "probe_co_moved": bar_co_moved,
        "probe_primary_load_coupled": primary_load_coupled,
        "coupling_ok": coupling_ok,
        "receiver_supported_verified": receiver_supported_verified,
    }
    bot.public_measurements["support_verification"] = support_evidence
    bot.event("dual_support_public_check", **support_evidence)

    if not receiver_supported_verified:
        # SAFE REFUSAL: keep primary closed so the bar is NOT dropped; open and retreat secondary!
        bot.hold_arm(grip0=0.0, grip1=1.0, ticks=16, q0_override=q0_hold, q1_override=q1_grip)
        bot.drive(s_above, 1.0, arm_i=1, other_q=q0_hold, other_grip=0.0)
        bot.public_measurements.update(
            giver_release_refused=True,
            primary_retained_public=bool(0.20 <= float(bot.aperture(0)) <= 0.85),
            handed_over_public=False,
        )
        diag = (
            "receiver_probe_frame_missing"
            if not probe_frames_complete
            else "receiver_support_unconfirmed"
        )
        return {
            "verdict": None if not probe_frames_complete else False,
            "diagnosis": diag,
            "camera": "bench",
            "giver_release_refused": True,
            "support_verification": support_evidence,
        }

    # Phase 3: Primary opens and retreats upward while secondary holds steady
    bot.hold_arm(grip0=1.0, grip1=0.0, ticks=24, q0_override=q0_hold, q1_override=q1_grip)
    p_retreat = bot.tcp(0) + np.array([-0.03, 0.0, 0.13])
    bot.drive(p_retreat, 1.0, arm_i=0, other_q=q1_grip, other_grip=0.0)

    # Phase 4: Settle 10 ticks under secondary arm alone & re-observe PUBLIC RGB-D!
    q0_done = bot.joints(0)
    bot.hold_arm(grip0=1.0, grip1=0.0, ticks=settle_ticks, q0_override=q0_done, q1_override=q1_grip)

    after_frame = bot.observe("bench")
    try:
        final_bar_obs = locate_elevated(
            after_frame.rgb,
            after_frame.depth,
            after_frame.K,
            after_frame.T,
            z_min=0.12,
            z_max=0.36,
            half_height=half_height,
        )
    except ValueError:
        final_bar_obs = None

    ap0_final = float(bot.aperture(0))
    ap1_final = float(bot.aperture(1))
    receiver_holds_pub = 0.20 <= ap1_final <= 0.85
    giver_clear_pub = ap0_final > 0.80
    handed = own.handoff(
        "primary",
        "secondary",
        receiver_supported=receiver_holds_pub,
        giver_clear=giver_clear_pub,
    )
    elevated_ok = final_bar_obs is not None and float(final_bar_obs[2]) >= 0.14
    drift_after = (
        float(np.linalg.norm(final_bar_obs - bar_pose_public))
        if final_bar_obs is not None
        else None
    )
    bot.public_measurements.update(
        final_rgbd_bar=final_bar_obs.tolist() if final_bar_obs is not None else None,
        final_drift_rgbd_m=drift_after,
        primary_aperture_final=ap0_final,
        secondary_aperture_final=ap1_final,
        handed_over_public=handed,
        giver_release_refused=False,
    )
    ok = bool(handed and receiver_holds_pub and giver_clear_pub and elevated_ok)
    return {
        "verdict": ok if final_bar_obs is not None else None,
        "diagnosis": "confirmed" if ok else "handover_unconfirmed",
        "camera": "bench",
        "receiver_aperture": ap1_final,
        "giver_aperture": ap0_final,
        "final_rgbd_bar": final_bar_obs.tolist() if final_bar_obs is not None else None,
    }


def execute_mobile_transfer(bot):
    """Solve scan, parking, carry and withdrawal from public measurements."""
    # 1. Open gripper & observe public multi-view RGB-D
    bot.hold(gripper=-1.0, ticks=6)
    obs, cams = bot.views()
    locs = bot.locate(obs, cams)

    # If shifted starting pose cannot see red block or blue pad yet, scan along counter aisle!
    if locs["red_block"] is None or locs["blue_pad"] is None:
        pr0 = bot.proprio()
        scan_x = bot.scan_center_x
        if not bot.drive_base_to(np.array([scan_x, float(pr0["base_pos"][1])]), gripper=-1.0, tol=0.04, max_ticks=90):
            return False
        bot.hold(gripper=-1.0, ticks=4)
        obs, cams = bot.views()
        locs = bot.locate(obs, cams)

    block_xyz = locs["red_block"]
    pad_xyz = locs["blue_pad"]
    if block_xyz is None or pad_xyz is None:
        bot.event("locate_failed", red_seen=block_xyz is not None, blue_seen=pad_xyz is not None)
        return False
    bot.public_measurements["initial_rgbd_block"] = block_xyz.tolist()
    bot.public_measurements["initial_rgbd_pad"] = pad_xyz.tolist()
    bot.event("public_locate_initial", red_block=block_xyz.tolist(), blue_pad=pad_xyz.tolist())

    # 2. Drive mobile base into comfortable workspace directly in front of red block
    def solve_transfer():
        return transfer_route(
            block_xyz, pad_xyz + [0., 0., bot.half_height], bot.width_m,
            jaw_span=bot.capability.gripper_span_m, base_offset=[.02, .50],
            lift_z=max(block_xyz[2], pad_xyz[2]) + .16,
            grasp_z_offset=-.004, release_z_offset=.012,
        )

    base_pick_xy = solve_transfer()["pick_base"]
    if not bot.drive_base_to(base_pick_xy, gripper=-1.0, tol=0.025, max_ticks=140):
        return False
    bot.hold(gripper=-1.0, ticks=5)

    # 3. Re-observe public RGB-D close-up after stopping mobile base
    obs, cams = bot.views()
    locs2 = bot.locate(obs, cams)
    if locs2["red_block"] is not None:
        block_xyz = locs2["red_block"]
    if locs2["blue_pad"] is not None:
        pad_xyz = locs2["blue_pad"]
    bot.public_measurements["closeup_rgbd_block"] = block_xyz.tolist()
    bot.event("public_locate_closeup", red_block=block_xyz.tolist(), blue_pad=pad_xyz.tolist())

    if locs2["red_block"] is None:
        return False
    route = solve_transfer()

    def repark():
        nonlocal pad_xyz
        if not bot.drive_base_to(route["drop_base"],gripper=1.0,tol=.025,max_ticks=190):
            return None
        bot.hold(gripper=1.0, ticks=5)
        measured = bot.locate(*bot.views())["blue_pad"]
        if measured is None or not 0.015 <= bot.proprio()["gripper_width"] <= 0.072:
            return None
        pad_xyz = measured
        bot.public_measurements["closeup_rgbd_pad"] = pad_xyz.tolist()
        revised = solve_transfer()["steps"]
        bot.event(
            "resolved_transfer",
            pick_base=base_pick_xy.tolist(),
            drop_base=route["drop_base"].tolist(),
            place_pt=revised[5].xyz.tolist(),
            lift=route["steps"][3].xyz.tolist(),
        )
        return revised

    if not follow_transfer(bot, route["steps"], repark=repark, source=block_xyz):
        return False

    # 7. Public post-placement RGB-D verification
    obs_after, cams_after = bot.views()
    locs_after = bot.locate(obs_after, cams_after)
    after_block = locs_after["red_block"]
    bot.public_measurements["final_rgbd_block"] = (
        None if after_block is None else after_block.tolist()
    )
    pub_xy_err = (
        float(np.linalg.norm(after_block[:2] - pad_xyz[:2])) if after_block is not None else None
    )
    bot.public_measurements["public_final_xy_to_pad_m"] = pub_xy_err
    bot.event(
        "public_postcheck",
        final_red_block=None if after_block is None else after_block.tolist(),
        pad_xyz=pad_xyz.tolist(),
        xy_err_m=pub_xy_err,
    )
    return bool(
        pub_xy_err is not None
        and pub_xy_err <= 0.065
        and bot.proprio()["gripper_width"] > 0.072
        and bot.p[2] > after_block[2] + 0.075
    )


def follow_transfer(bot, steps, *, guide=None, repark=None, source=None):
    """One ordered execution loop. Rebind the unexecuted suffix after moving the base."""
    mobile = repark is not None
    for index in range(len(steps)):
        wp = steps[index]
        if wp.stage == "transit_above" and mobile:
            steps = repark()
            if steps is None:
                return False
            wp = steps[index]
        bot.event("transfer_stage", stage=wp.stage, goal=wp.xyz, grip=wp.grip)
        closing = wp.stage == "close_grasp"
        if closing or wp.stage == "open_release":
            if mobile:
                bot.hold(gripper=1.0 if closing else -1.0, ticks=22 if closing else 18)
            else:
                bot.hold_arm(grip0=wp.grip, ticks=wp.hold_ticks)
            if closing:
                ap = float(bot.proprio()["gripper_width"] if mobile else bot.aperture(0))
                bot.event("public_grasp_check", aperture=ap)
            continue
        if mobile:
            if not bot.drive(wp.xyz, wp.grip, stage=wp.stage):
                return False
        elif guide and wp.stage == "lower_place":
            # Guard the loaded vertical stroke, including the lip crossing.
            for z in [
                guide["depth"] + 0.006,
                guide["depth"],
                *(guide["depth"] - d for d in guide["depths"]),
            ]:
                goal = wp.xyz + [0.0, 0.0, z]
                bot.drive(goal, wp.grip, arm_i=0, tol=0.0015)
                drift = float(np.max(abs(bot.tcp(0)[:2] - wp.xyz[:2])))
                bot.event("axial_step", goal=goal, lateral_error=drift, aperture=bot.aperture(0))
                if (
                    drift > guide["tracking"]
                    or abs(bot.aperture(0) - ap) > 0.15
                    or np.linalg.norm(bot.tcp(0) - goal) > 0.004
                ):
                    return False
        else:
            bot.drive(wp.xyz, wp.grip, arm_i=0)
        if wp.stage in ("lift_carry", "transit_above"):
            if mobile:
                width = float(bot.proprio()["gripper_width"])
                if not 0.015 <= width <= 0.072:
                    return False
                if wp.stage == "lift_carry":
                    bot.public_measurements["lifted_gripper_width"] = width
                    lifted = bot.locate(*bot.views())["red_block"]
                    ok = bool(
                        lifted is not None
                        and lifted[2] - source[2] > 0.055
                        and np.linalg.norm(lifted[:2] - bot.p[:2]) < 0.05
                    )
                    bot.event("load_check", lifted=lifted, aperture=width, confirmed=ok)
                    if not ok:
                        return False
            else:
                opening = float(bot.aperture(0))
                error = float(np.linalg.norm(bot.tcp(0) - wp.xyz))
                valid = bool(0.10 < opening < 0.92 and abs(opening - ap) <= 0.15 and error <= 0.012)
                bot.event(
                    "carry_check", stage=wp.stage, aperture=opening, error_m=error, valid=valid
                )
                if not valid:
                    return False
        if wp.hold_ticks:
            if not mobile:
                bot.hold_arm(grip0=wp.grip, ticks=wp.hold_ticks)
            elif wp.stage == "retreat_clear":
                bot.hold(gripper=-1.0, ticks=wp.hold_ticks)
    return True
