"""Per-arm layout. Indices are local to an arm's native command vector."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArmSpec:
    joints: tuple[str, ...]
    limits: tuple[tuple[float, float], ...]
    tool: str
    frame: str
    period_s: float
    gripper_indices: tuple[int, ...]
    open_command: float = -1.0
    closed_command: float = 1.0
    hold: str = "zero_velocity"

    def __post_init__(self):
        n = len(self.joints)
        if (
            not n
            or len(set(self.joints)) != n
            or len(self.limits) != n
            or not all(a < b for a, b in self.limits)
            or self.gripper_indices not in ((), (n,))
            or not np.isfinite(self.period_s)
            or self.period_s <= 0
        ):
            raise ValueError("inconsistent arm channels or limits")

    @property
    def arm_joint_indices(self):
        return tuple(range(len(self.joints)))

    @property
    def width(self):
        return len(self.joints) + len(self.gripper_indices)

    def grip(self, opening):
        if not self.gripper_indices or not 0 <= opening <= 1:
            raise ValueError("invalid gripper request")
        return self.closed_command + opening * (self.open_command - self.closed_command)
