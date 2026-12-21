"""Portable RobotAction to Robosuite 1.4 joint-controller actions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from cap_harness.contracts import RobotAction, RobotState


class RobosuiteActionCodec:
    """Encode all arms into one native action for one synchronized simulator tick."""

    def __init__(
        self,
        arms: Sequence[str],
        *,
        control_frequency: float = 20.0,
        action_spec: Sequence[Any] | None = None,
        arm_action_dimensions: Sequence[int] | None = None,
    ) -> None:
        self.arms = tuple(arms)
        if self.arms not in (("primary",), ("primary", "secondary")):
            raise ValueError("arms must be ('primary',) or ('primary', 'secondary')")
        self.control_frequency = float(control_frequency)
        if not np.isfinite(self.control_frequency) or self.control_frequency <= 0:
            raise ValueError("control_frequency must be positive and finite")
        self.arm_action_dimensions = tuple(arm_action_dimensions or (8,) * len(self.arms))
        if len(self.arm_action_dimensions) != len(self.arms) or any(
            dimension not in (6, 7, 8) for dimension in self.arm_action_dimensions
        ):
            raise ValueError("each Robosuite arm action dimension must be 6, 7 or 8")
        self.dimension = sum(self.arm_action_dimensions)
        self._bounds = self.validate_action_spec(action_spec) if action_spec is not None else None

    def validate_action_spec(self, action_spec: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        if len(action_spec) != 2:
            raise ValueError("action_spec must contain (low, high)")
        low = np.asarray(action_spec[0], dtype=np.float64)
        high = np.asarray(action_spec[1], dtype=np.float64)
        if low.shape != (self.dimension,) or high.shape != (self.dimension,):
            raise ValueError(f"Robosuite action bounds must have shape ({self.dimension},)")
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)) or np.any(low > high):
            raise ValueError("Robosuite action bounds must be finite and ordered")
        return low.copy(), high.copy()

    @staticmethod
    def normalized_gripper_to_native(position: float) -> float:
        value = float(position)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("gripper position must be in [0, 1]")
        return 1.0 - 2.0 * value

    def encode(
        self,
        action: RobotAction,
        current_state: RobotState,
        *,
        joint_targets: dict[str, np.ndarray] | None = None,
        gripper_targets: dict[str, float] | None = None,
        action_spec: Sequence[Any] | None = None,
    ) -> np.ndarray:
        if not isinstance(action, RobotAction) or not isinstance(current_state, RobotState):
            raise ValueError("action and current_state must be typed contract values")
        unknown = set(action.arms) - set(self.arms)
        if unknown:
            raise ValueError(f"unknown Robosuite arms: {sorted(unknown)}")
        targets = gripper_targets or {}
        arm_targets = joint_targets or {}
        native: list[float] = []
        for arm, dimension in zip(self.arms, self.arm_action_dimensions):
            current = current_state.joint_positions[arm]
            command = action.arms.get(arm)
            target = arm_targets.get(arm, current) if command is None else command.target
            gripper = (
                targets.get(arm, current_state.gripper_positions[arm])
                if command is None or command.gripper_position is None
                else command.gripper_position
            )
            if target.shape != current.shape or dimension - len(current) not in (0, 1):
                raise ValueError("command does not match robot joint channels")
            spec = (current_state.arm_specs or {}).get(arm)
            if spec and dimension != spec.width:
                raise ValueError("installed gripper does not match action bounds")
            native.extend(((target - current) * self.control_frequency).tolist())
            if dimension == len(current) + 1:
                native.append(
                    spec.grip(gripper) if spec else self.normalized_gripper_to_native(gripper)
                )
            elif command is not None and command.gripper_position is not None:
                raise ValueError("fixed tool has no gripper channel")
        encoded = np.asarray(native, dtype=np.float64)
        bounds = self._bounds if action_spec is None else self.validate_action_spec(action_spec)
        if bounds is None:
            raise ValueError("Robosuite action bounds are required")
        return np.clip(encoded, bounds[0], bounds[1])


__all__ = ["RobosuiteActionCodec"]


def channel_counts(robot):
    """Query installed arm and tool separately, including six-axis manipulators."""
    arm = getattr(robot, "robot_model", None)
    count = getattr(arm, "dof", None)
    width = int(robot.action_dim)
    if count is None:
        if hasattr(robot, "_joint_positions"):
            count = len(robot._joint_positions)
        elif hasattr(robot.gripper, "dof"):
            count = width - robot.gripper.dof
        elif type(robot.gripper).__name__ == "WipingGripper":
            count = width
        elif width == 8:
            count = 7
        else:
            raise ValueError("ambiguous joint/tool split")
    tool = (
        getattr(robot.gripper, "dof", width - count) if getattr(robot, "has_gripper", True) else 0
    )
    if count not in (6, 7) or tool not in (0, 1) or count + tool != width:
        raise ValueError("inconsistent Robosuite joint/tool layout")
    return count, tool


def gripper_offsets(robots):
    offsets = []
    cursor = 0
    for robot in robots:
        n, jaw = channel_counts(robot)
        if jaw:
            offsets.append(cursor + n)
        cursor += n + jaw
    return offsets


def opening(robot, qpos):
    """Calibrated first driven joint for Robosuite 1.4 parallel grippers."""
    if not len(qpos):
        return 1.0
    span = {"Robotiq85Gripper": 0.8, "Robotiq140Gripper": 0.7}.get(type(robot.gripper).__name__)
    return float(np.clip(qpos[0] / 0.04 if span is None else 1 - qpos[0] / span, 0, 1))


def arm_spec(robot, period, frame="base"):
    from cap_harness.arm_spec import ArmSpec

    n, tool = channel_counts(robot)
    low, high = robot.sim.model.jnt_range[robot.joint_indexes].T
    return ArmSpec(
        tuple(robot.robot_model.joints),
        tuple(zip(low.tolist(), high.tolist(), strict=True)),
        type(robot.gripper).__name__,
        frame,
        period,
        (n,) if tool else (),
        hold="current_joint_position",
    )
