"""Shared endpoint checks for planned robot motion."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from cap_harness.contracts import Pose, RobotState
from cap_harness.errors import ApiError, ErrorCode

POSE_ORIENTATION_TOLERANCE_RAD = float(np.deg2rad(10.0))


def measure_pose(
    current: Pose, target: Pose, tolerance_m: float,
) -> tuple[dict[str, float], ApiError | None]:
    if current.frame != target.frame:
        return {}, ApiError(
            ErrorCode.CONTROLLER_FAILED, "final end-effector pose frame does not match target frame",
        )
    position = float(np.linalg.norm(current.position - target.position))
    dot = abs(np.dot(current.quaternion_wxyz, target.quaternion_wxyz))
    orientation = float(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))
    measured = {"position_error_m": position, "orientation_error_rad": orientation}
    if position <= tolerance_m and orientation <= POSE_ORIENTATION_TOLERANCE_RAD:
        return measured, None
    return measured, ApiError(
        ErrorCode.CONTROLLER_FAILED,
        "final end-effector pose is outside target tolerance",
        details={
            **measured,
            "position_tolerance_m": tolerance_m,
            "orientation_tolerance_rad": POSE_ORIENTATION_TOLERANCE_RAD,
        },
    )


@dataclass(frozen=True, slots=True)
class PoseConvergence:
    targets: Mapping[str, Pose]
    tolerance_m: float
    track_path: bool = False

    def check(self, state: RobotState) -> tuple[dict[str, float], ApiError | None]:
        errors = {}
        for arm, target in self.targets.items():
            measured, error = measure_pose(state.end_effector_poses[arm], target, self.tolerance_m)
            if "position_error_m" in measured:
                errors[arm] = measured["position_error_m"]
            if error is not None:
                return errors, ApiError(error.code, error.message, details={**error.details, "arm": arm})
        return errors, None
