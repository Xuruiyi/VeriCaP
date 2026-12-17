"""Public attachment geometry and paired outcome consumers."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np

from cap_harness.contracts import Pose
from cap_harness.geometry import invert_transform, matrix_to_pose, pose_to_matrix

Verdict = Literal[True, False] | None
CHECKER_VERSION = "rgbd-attachment-v2"
PLACER_VERSION = "attachment-place-v1"
SCHEMA_VERSION = 1
DAG_PROTOCOL = "vericap-dag-v1"
DAG_CHECKER = "rgbd-stage-dag-v2"
LEGACY_DAG_CHECKER = "rgbd-stage-dag-v1"
DECISION_PROTOCOLS = {"pick-place-v3", DAG_PROTOCOL}


@dataclass(frozen=True)
class AttachmentHandoff:
    role: str
    arm: str
    mode: str
    frame: str
    step: int
    valid_until: int
    evidence_ref: str
    wrist: tuple[float, ...]
    eef_to_bottom_m: float
    error_m: float
    lateral_offset_m: tuple[float, float]
    unobserved_dof: tuple[str, ...] = ("object_orientation",)
    object_in_eef: Pose | None = None
    angular_error_rad: float | None = None
    schema_version: int = SCHEMA_VERSION

    def usable(self, role: str, arm: str, frame: str, tick: int, tolerance: float) -> bool:
        return (
            self.schema_version == SCHEMA_VERSION
            and (self.role, self.arm, self.frame) == (role, arm, frame)
            and self.step <= tick <= self.valid_until
            and 0 <= self.error_m <= tolerance
        )

    def placement_pose(
        self, position: tuple[float, float, float], gap_m: float, *,
        object_goal: Pose | None = None, angular_tolerance_rad: float = 0.0,
    ) -> Pose | None:
        if object_goal is not None:
            if (
                self.object_in_eef is None or object_goal.frame != self.frame
                or self.angular_error_rad is None
                or self.angular_error_rad > angular_tolerance_rad
            ):
                return None
            return matrix_to_pose(
                pose_to_matrix(object_goal) @ invert_transform(pose_to_matrix(self.object_in_eef)),
                frame=self.frame,
            )
        x, y, surface = position
        return Pose(
            position=(x - self.lateral_offset_m[0], y - self.lateral_offset_m[1],
                      surface + self.eef_to_bottom_m + gap_m),
            quaternion_wxyz=self.wrist, frame=self.frame,
        )


@dataclass(frozen=True)
class Requirement:
    handoff_error_m: float
    protect: bool
    remaining_ticks: int
    suffix_ticks: int
    protected_role: str | None = None
    protection_window: str = "boundary"
    handoff_kind: str = "vertical"
    target_relation: str = "support"

    def acceptable(self, outcome: dict) -> Verdict:
        """Conjoin verdicts on the same physical rollout."""
        ticks = outcome.get("ticks")
        handoff = outcome.get("handoff")
        geometry_ok = None
        if handoff is not None and (
            self.handoff_kind == "vertical" or handoff.get("object_in_eef") is not None
        ):
            geometry_ok = handoff["error_m"] <= self.handoff_error_m
        protection = True
        if self.protect:
            protection = outcome.get("stage_protected")
            if (
                outcome.get("protection_window") != self.protection_window
                or (self.protected_role is not None
                    and outcome.get("protected_role") != self.protected_role)
            ):
                protection = None
        checks = (
            outcome.get("holding"), geometry_ok, protection,
            None if ticks is None else ticks + self.suffix_ticks <= self.remaining_ticks,
        )
        return False if False in checks else None if None in checks else True


def interval(value: Verdict) -> tuple[int, int]:
    return (0, 1) if value is None else (int(value), int(value))


def paired_statistics(pairs: list[tuple[dict, dict]], requirement: Requirement) -> dict:
    """Layout-level differences with incomplete observations kept in the denominator."""
    cells = dict.fromkeys(("00", "01", "10", "11", "unknown"), 0)
    lower, upper, tau_lower, tau_upper = [], [], [], []
    for old, new in pairs:
        y0, y1 = old.get("evaluation_terminal"), new.get("evaluation_terminal")
        t0, t1 = interval(y0), interval(y1)
        tau_lower.append(t1[0] - t0[1])
        tau_upper.append(t1[1] - t0[0])
        cells["unknown" if y0 is None or y1 is None else f"{int(y0)}{int(y1)}"] += 1
        a0, a1 = interval(requirement.acceptable(old)), interval(requirement.acceptable(new))
        lower.append(a1[0] - a0[1])
        upper.append(a1[1] - a0[0])
    n = len(pairs)
    return {
        "n": n, "terminal_cells": cells,
        "tau": (cells["01"] - cells["10"]) / n if n and not cells["unknown"] else None,
        "tau_bounds": [sum(tau_lower) / n, sum(tau_upper) / n] if n else [-1, 1],
        "acceptability_bounds": [sum(lower) / n, sum(upper) / n] if n else [-1, 1],
    }


def choose_mode(
    strategy: str, requirement: Requirement, preflight: dict, pairs: list[tuple[dict, dict]],
    *, min_support: int, min_gain: float = 0.0, calibrated: bool = False,
    rank_candidate_cost: bool = False,
) -> tuple[str | None, str]:
    """All policies share the preflight and abstain on insufficient evidence."""
    feasible = {
        mode: total for mode, prediction in preflight.items()
        if (total := predicted_total(prediction, requirement)) is not None
        and total <= requirement.remaining_ticks
    }
    if not feasible:
        return None, "hard_preflight_failed"
    if "old" not in feasible:
        return "new", "only_feasible"
    if "new" not in feasible:
        return "old", "only_feasible"
    if strategy == "forelook":
        if rank_candidate_cost:
            feasible = {mode: candidate_ticks(preflight[mode], requirement) for mode in feasible}
        return ("new", "predicted_ticks") if feasible["new"] < feasible["old"] else (
            "old", "reference_tie" if feasible["old"] == feasible["new"] else "predicted_ticks",
        )
    stats = paired_statistics(pairs, requirement)
    if stats["n"] < min_support:
        return "old", "insufficient_support"
    if strategy == "direct_tau":
        gain = stats["tau_bounds"][0]
    elif strategy == "outcome_reuse":
        if not calibrated:
            return "old", "uncalibrated_suffix"
        if any(old.get("stage_protected") is True and new.get("stage_protected") is not True for old, new in pairs):
            return "old", "protection_regressed_or_unknown"
        gain = stats["acceptability_bounds"][0]
    else:
        raise ValueError(f"unknown strategy: {strategy}")
    return ("new", "estimated_gain") if gain > min_gain else ("old", "reference")



def predicted_total(prediction: dict | int | None, requirement: Requirement) -> float | None:
    if prediction is None:
        return None
    if isinstance(prediction, dict):
        grasp = prediction["grasp_ticks"]
        suffix = max(prediction["suffix_ticks"], requirement.suffix_ticks)
    else:
        grasp, suffix = prediction, requirement.suffix_ticks
    return grasp + suffix if isfinite(grasp) and isfinite(suffix) else None


def candidate_ticks(prediction: dict | int, requirement: Requirement) -> float:
    """Expected duration after feasibility has been checked with the reserve."""
    if isinstance(prediction, dict):
        return prediction["grasp_ticks"] + prediction["suffix_ticks"]
    return prediction + requirement.suffix_ticks


def point_bounds(cloud):
    """Quantiles reduce the effect of stray mask pixels at a depth edge."""
    points = cloud.points
    if len(points) < 40:
        return None
    low, center, high = np.quantile(points, (0.05, 0.5, 0.95), axis=0)
    return low, center, high


def robust_points(points, *, floor=.004):
    center = np.median(points, axis=0)
    mad = np.median(np.abs(points - center), axis=0)
    return points[np.all(np.abs(points - center) <= 4.5 * np.maximum(mad, floor), axis=1)]


def visible_surface_fraction(cloud, frame, *, exclude_near=None):
    """Return reference surface support and visible coverage in a calibrated RGB-D view."""
    if cloud.frame != frame.camera_pose.frame:
        return 0., 0.
    transform = invert_transform(frame.camera_pose.as_matrix())
    xyz = cloud.points @ transform[:3, :3].T + transform[:3, 3]
    ids = np.flatnonzero(xyz[:, 2] > 0)
    pixels = xyz[ids] @ frame.intrinsics.T
    x, y = np.rint(pixels[:, :2] / pixels[:, 2, None]).astype(int).T
    h, w = frame.depth_m.shape
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ids, x, y = ids[valid], x[valid], y[valid]
    depth = frame.depth_m[y, x]
    expected = xyz[ids, 2]
    exposed = np.isfinite(depth) & (depth > 0) & (depth >= expected - .009)
    if exclude_near is not None:
        rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(frame.intrinsics).T
        base = rays * depth[:, None] @ transform[:3, :3] - transform[:3, 3] @ transform[:3, :3]
        exposed &= np.linalg.norm(base - exclude_near, axis=1) >= .045
    supported = exposed & (np.abs(depth - expected) <= .009)
    if cloud.colors is not None:
        scale = 255. if np.issubdtype(frame.rgb.dtype, np.integer) else 1.
        supported &= np.max(np.abs(frame.rgb[y, x].astype(float) - cloud.colors[ids]), axis=1) <= .12 * scale
    return float(np.sum(supported) / len(xyz)), float(np.sum(exposed) / len(xyz))


def depth_patch_offset(cloud, reference, current, axis):
    """Locate a bound surface along its rail in the same calibrated view."""
    if (
        cloud.colors is None or reference.frame != current.frame
        or cloud.frame != current.camera_pose.frame
        or not np.allclose(reference.camera_pose.as_matrix(), current.camera_pose.as_matrix(), atol=1e-5)
        or not np.array_equal(reference.intrinsics, current.intrinsics)
        or reference.depth_m.shape != current.depth_m.shape
    ):
        return None
    camera_from_base = invert_transform(current.camera_pose.as_matrix())
    template = cloud.points @ camera_from_base[:3, :3].T + camera_from_base[:3, 3]
    camera_axis = camera_from_base[:3, :3] @ axis
    scale = 1. / 255 if np.issubdtype(current.rgb.dtype, np.integer) else 1.
    height, width = current.depth_m.shape

    def support(offset):
        points = template + offset * camera_axis
        if np.any(points[:, 2] <= 0):
            return 0.
        pixels = points @ current.intrinsics.T
        x, y = np.rint(pixels[:, :2] / pixels[:, 2, None]).astype(int).T
        if np.any((x < 0) | (x >= width) | (y < 0) | (y >= height)):
            return 0.
        color = current.rgb[y, x].astype(float)
        depth_matches = np.abs(current.depth_m[y, x] - points[:, 2]) <= .006
        matches = depth_matches & (np.max(np.abs(color - cloud.colors), axis=1) * scale <= .12)
        # A single visible edge cannot establish the position of the handle.
        return min(float(np.mean(matches[part])) for part in np.array_split(np.argsort(x), 3))

    if len(template) < 36:
        return None
    if support(0.) >= .65:
        return 0.
    offsets = np.arange(-.06, .0601, .003)
    result = max(((support(offset), float(offset)) for offset in offsets), key=lambda pair: pair[0])
    return result[1] if result[0] >= .65 else None


def observed_cylinder_handoff(
    role, wrist, external, closeup, label, camera_pose, *, step, valid_until, depth_floor_m,
):
    """Fit a labelled cylinder in the wrist view and compare its support in RGB-D views."""
    if (
        len({wrist.frame, external.frame, closeup.frame, label.frame, camera_pose.frame}) != 1
        or min(len(cloud.points) for cloud in (external, closeup, label)) < 80
    ):
        return None, {"reason": "cross_view_missing"}
    points = robust_points(closeup.points)
    outside = robust_points(external.points)
    lettering = robust_points(label.points)
    if min(map(len, (points, outside, lettering))) < 60:
        return None, {"reason": "cross_view_missing"}
    center = np.median(points, axis=0)
    label_center = np.median(lettering, axis=0)
    if np.linalg.norm(label_center - center) > .085:
        return None, {"reason": "label_outside_object"}
    # The body in the external view usually spans more of the axis. Fit the
    # two clouds independently so different viewing angles cannot tilt the axis.
    axes = []
    for cloud in (outside, points):
        values, vectors = np.linalg.eigh(np.cov(cloud.T))
        if values[-1] >= 1.5 * values[-2]:
            axes.append((float(values[-1]), vectors[:, -1]))
    if not axes:
        return None, {"reason": "cylinder_axis_ambiguous"}
    _, axis = max(axes, key=lambda pair: pair[0])
    if axis[2] < 0:
        axis = -axis
    _, normals = np.linalg.eigh(np.cov(lettering.T))
    normal = normals[:, 0] - axis * (normals[:, 0] @ axis)
    if np.linalg.norm(normal) < .5:
        return None, {"reason": "label_normal_ambiguous"}
    normal /= np.linalg.norm(normal)
    if normal @ (camera_pose.position - center) < 0:
        normal = -normal
    rotation = np.column_stack((normal, np.cross(axis, normal), axis))
    local = (points - center) @ rotation
    # Estimate the radius from the curved wrist-view surface. A shallow
    # patch has little curvature information, so constrain the fit by width.
    radial = local[:, :2]
    rhs = np.sum(radial ** 2, axis=1)
    fit = np.linalg.lstsq(np.column_stack((2 * radial, np.ones(len(radial)))), rhs, rcond=None)[0]
    lo, hi = np.quantile(radial[:, 1], [.025, .975])
    width = float(hi - lo)
    if width < .006:
        return None, {"reason": "cylinder_radius_ambiguous"}
    radius = float(np.clip(np.sqrt(max(0., fit[2] + fit[:2] @ fit[:2])), width * .5, width))
    transverse = float(np.clip(fit[1], lo, hi))
    front = float(np.quantile(radial[:, 0], .92))
    radial_center = np.array([front - radius, transverse])

    outside_local = (external.points - center) @ rotation
    distances = np.linalg.norm(outside_local[:, :2] - radial_center, axis=1)
    close_axial = np.quantile(local[:, 2], [.02, .98])
    near = (distances < radius + .025) & (np.abs(outside_local[:, 2]) < .16)
    if np.count_nonzero(near) < 60:
        return None, {"reason": "cross_view_disagreement", "cross_view_points": int(near.sum())}
    outside_axial = np.quantile(outside_local[near, 2], [.02, .98])
    # Axial occlusion can shift one view's centroid without moving the axis.
    axial_gap = max(0., close_axial[0] - outside_axial[1], outside_axial[0] - close_axial[1])
    cross_delta = float(np.median(np.abs(distances[near] - radius)))
    if axial_gap > .020 or cross_delta > .025:
        return None, {"reason": "cross_view_disagreement", "radial_residual_m": cross_delta,
                      "axial_gap_m": axial_gap}
    low = min(outside_axial[0], close_axial[0])
    high = max(outside_axial[1], close_axial[1])
    center = center + rotation @ (*radial_center, (low + high) / 2)
    half_height = float((high - low) / 2)
    bottom = center - half_height * axis
    # Use the base of the cylinder as the object-frame origin so a placement
    # can target the support directly, including under axial occlusion.
    body = np.eye(4)
    body[:3, :3], body[:3, 3] = rotation, bottom
    relative = invert_transform(pose_to_matrix(wrist)) @ body
    feature_span = 2 * half_height
    surface_error = float(np.median(np.abs(np.linalg.norm(radial - radial_center, axis=1) - radius)))
    error = float(depth_floor_m + max(cross_delta, surface_error) + axial_gap)
    angular_error = float(.04 + np.arctan2(error, feature_span))
    metrics = {
        "cross_view_center_delta_m": cross_delta, "cross_view_points": int(near.sum()),
        "depth_floor_m": depth_floor_m, "label_points": len(label.points),
        "half_height_m": half_height, "fitted_center_m": center.tolist(), "fitted_bottom_m": bottom.tolist(),
        "axial_feature_span_m": feature_span, "angular_error_rad": angular_error,
        "radius_m": radius, "axial_gap_m": axial_gap, "surface_error_m": surface_error,
    }
    return AttachmentHandoff(
        role, "primary", "side", wrist.frame, step, valid_until, f"step:{step}/agentview+wrist_label",
        tuple(wrist.quaternion_wxyz), float(wrist.position[2] - bottom[2]),
        error, tuple((bottom - wrist.position)[:2]), (),
        matrix_to_pose(relative, frame="primary_eef"), angular_error,
    ), metrics
