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
    # Calibrated palm/jamb envelope in the right_hand frame (defaults match Panda hand.stl).
    palm_local_lo: tuple[float, float, float] = (-0.032, -0.104, -0.123)
    palm_local_hi: tuple[float, float, float] = (0.032, 0.1005, -0.031)
    palm_taper_slope: float = 0.26
    palm_taper_bounds: tuple[float, float] = (-0.065, 0.0086)
    asymmetric_palm_reach: tuple[float, float] = (0.1005, 0.104)
    jaw_local_half: tuple[float, float, float] = (0.013, 0.069, 0.030)
    envelope_source: str = "panda_default"
    base_xy: tuple[float, float] | None = None
    workspace_xy_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.max_joint_step_rad) or self.max_joint_step_rad <= 0:
            raise ValueError("max_joint_step_rad must be positive and finite")
        if len(self.tool_envelope_m) != 3 or any(not np.isfinite(v) or v <= 0 for v in self.tool_envelope_m):
            raise ValueError("tool_envelope_m values must be positive and finite")
        if (not isinstance(self.envelope_source,str) or not self.envelope_source.strip()
                or any(np.shape(v) != (3,) or not np.isfinite(v).all()
                       for v in (self.palm_local_lo,self.palm_local_hi,self.jaw_local_half))
                or np.any(np.array(self.palm_local_lo) >= self.palm_local_hi)
                or np.any(np.array(self.jaw_local_half) <= 0)):
            raise ValueError("invalid tool envelope source or palm/jaw geometry")
        if not np.isfinite(self.gripper_span_m) or self.gripper_span_m < 0:
            raise ValueError("gripper_span_m must be non-negative and finite")
        if self.base_xy is not None and (
            len(self.base_xy) != 2 or not all(np.isfinite(v) for v in self.base_xy)
        ):
            raise ValueError("base_xy must be a finite 2-tuple when provided")
        if self.workspace_xy_bounds is not None:
            if len(self.workspace_xy_bounds) != 2 or any(
                len(pair) != 2 or not all(np.isfinite(v) for v in pair) or pair[0] >= pair[1]
                for pair in self.workspace_xy_bounds
            ):
                raise ValueError("workspace_xy_bounds must be ((x_lo, x_hi), (y_lo, y_hi)) with lo < hi")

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
            **({"base_xy": list(self.base_xy)} if self.base_xy is not None else {}),
            **(
                {"workspace_xy_bounds": [list(p) for p in self.workspace_xy_bounds]}
                if self.workspace_xy_bounds is not None
                else {}
            ),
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
        envelope_source="panda_calibrated",
    )


def require_calibrated_capability(
    cap: EmbodimentCapability,
    *,
    platform_name: str,
    requirements: tuple[str, ...] = (),
    require_custom_geometry: bool = False,
) -> None:
    """Reject missing capabilities or silent Panda envelope reuse on non-Panda platforms."""
    is_panda = platform_name.lower().split("_")[0] == "panda"
    if require_custom_geometry and not is_panda and cap.envelope_source.strip().lower() in ("panda_default","panda_calibrated"):
        raise ValueError(
            f"non-Panda platform {platform_name!r} must supply explicitly calibrated tool/palm/jaw geometry"
        )
    for req in requirements:
        if not cap.supports(req) or (req == "gripper" and cap.gripper_span_m <= 0):
            raise ValueError(f"platform {platform_name!r} lacks required capability {req!r}")


def capability_from_arm_spec(
    arm_spec: ArmSpec,
    *,
    max_joint_step_rad: float = 0.025,
    ik_solver: Callable[..., np.ndarray | None] | None = None,
    path_planner: Callable[..., np.ndarray | None] | None = None,
    tool_envelope_m: tuple[float, float, float] = (0.036, 0.108, 0.090),
    gripper_span_m: float = 0.080,
    envelope_source: str = "panda_default",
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
        envelope_source=envelope_source,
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
