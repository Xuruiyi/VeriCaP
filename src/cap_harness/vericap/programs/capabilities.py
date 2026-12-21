"""Embodiment capability abstraction decoupled from any fixed robot or engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from cap_harness.arm_spec import ArmSpec


@dataclass(frozen=True)
class EmbodimentCapability:
    """Public robot capabilities provided by an adapter or runtime wrapper."""

    arm_spec: ArmSpec
    max_joint_step_rad: float
    ik_solver: Callable[..., np.ndarray | None] | None = None
    path_planner: Callable[..., np.ndarray | None] | None = None
    collision_checker: Callable[..., bool] | None = None
    tool_envelope_m: tuple[float, float, float] = (0.036, 0.108, 0.090)
    gripper_span_m: float = 0.080
    supported_primitives: tuple[str, ...] = ("cartesian_path", "joint_position", "gripper_binary")
    forearm_overlap: Callable[[np.ndarray, np.ndarray], int] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.max_joint_step_rad) or self.max_joint_step_rad <= 0:
            raise ValueError("max_joint_step_rad must be positive and finite")
        if any(not np.isfinite(v) or v <= 0 for v in self.tool_envelope_m):
            raise ValueError("tool_envelope_m values must be positive and finite")
        if not np.isfinite(self.gripper_span_m) or self.gripper_span_m < 0:
            raise ValueError("gripper_span_m must be non-negative and finite")

    @property
    def dof(self) -> int:
        return len(self.arm_spec.joints)

    @property
    def has_gripper(self) -> bool:
        return bool(self.arm_spec.gripper_indices)

    @property
    def period_s(self) -> float:
        return self.arm_spec.period_s

    @property
    def frame(self) -> str:
        return self.arm_spec.frame

    @property
    def hold_mode(self) -> str:
        return self.arm_spec.hold

    def supports(self, requirement: str) -> bool:
        if requirement == "gripper":
            return self.has_gripper
        if requirement == "cartesian_ik":
            return self.path_planner is not None or self.ik_solver is not None
        if requirement == "hold":
            return bool(self.hold_mode)
        return requirement in self.supported_primitives

    def plan_cartesian(
        self,
        p0: np.ndarray,
        R0: np.ndarray,
        q0: np.ndarray,
        p: np.ndarray,
        R: np.ndarray,
    ) -> np.ndarray | None:
        if self.path_planner is None:
            return None
        return self.path_planner(p0, R0, q0, p, R)

    def estimate_ticks(self, path: np.ndarray) -> int:
        if path is None or len(path) < 2:
            return 0
        diffs = np.max(np.abs(np.diff(path, axis=0)), axis=1)
        return int(np.ceil(float(diffs.sum()) / self.max_joint_step_rad))

    def to_public_dict(self) -> dict[str, Any]:
        return {
            **asdict(self.arm_spec),
            "dof": self.dof,
            "has_gripper": self.has_gripper,
            "max_joint_step_rad": self.max_joint_step_rad,
            "tool_envelope_m": list(self.tool_envelope_m),
            "gripper_span_m": self.gripper_span_m,
            "supported_primitives": list(self.supported_primitives),
        }


def libero_panda_capability() -> EmbodimentCapability:
    """Default calibrated Panda capability for the LIBERO simulator."""
    from ..libero40.motion import HIGH, LOW, cartesian_path, solve_ik
    from .transfer_evidence import link5_overlap

    spec = ArmSpec(
        tuple(f"robot0_joint{i + 1}" for i in range(7)),
        tuple(zip(LOW.tolist(), HIGH.tolist(), strict=True)),
        "parallel_jaw",
        "base",
        0.05,
        (7,),
        hold="current_joint_position",
    )
    return EmbodimentCapability(
        arm_spec=spec,
        max_joint_step_rad=0.0075,
        ik_solver=solve_ik,
        path_planner=cartesian_path,
        tool_envelope_m=(0.036, 0.108, 0.090),
        gripper_span_m=0.080,
        forearm_overlap=link5_overlap,
    )


def capability_from_arm_spec(
    arm_spec: ArmSpec,
    *,
    max_joint_step_rad: float = 0.025,
    ik_solver: Callable[..., np.ndarray | None] | None = None,
    path_planner: Callable[..., np.ndarray | None] | None = None,
    tool_envelope_m: tuple[float, float, float] = (0.036, 0.108, 0.090),
    gripper_span_m: float = 0.080,
) -> EmbodimentCapability:
    """Build an EmbodimentCapability from any adapter-provided ArmSpec."""
    primitives = ["joint_position"]
    if path_planner is not None or ik_solver is not None:
        primitives.append("cartesian_path")
    if arm_spec.gripper_indices:
        primitives.append("gripper_binary")
    return EmbodimentCapability(
        arm_spec=arm_spec,
        max_joint_step_rad=max_joint_step_rad,
        ik_solver=ik_solver,
        path_planner=path_planner,
        tool_envelope_m=tool_envelope_m,
        gripper_span_m=gripper_span_m if arm_spec.gripper_indices else 0.0,
        supported_primitives=tuple(primitives),
    )


def resolve_bot_capability(bot: Any) -> EmbodimentCapability:
    """Obtain an EmbodimentCapability from a robot wrapper, falling back only when omitted."""
    cap = getattr(bot, "capability", None)
    if isinstance(cap, EmbodimentCapability):
        return cap
    spec = getattr(bot, "arm_spec", None)
    if isinstance(spec, ArmSpec):
        return capability_from_arm_spec(
            spec,
            ik_solver=getattr(bot, "ik", None),
            path_planner=getattr(bot, "cartesian_path", None),
        )
    return libero_panda_capability()
