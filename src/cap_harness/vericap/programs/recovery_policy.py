"""Layered recovery coordinator preserving verified progress, losses, and remaining budget.

Strict priority order:
1. LOCAL_ADJUST (in-skill local correction / stationary reread / safe unload)
2. REMEASURE_AND_RESOLVE (fresh observation / alternate view / deterministic re-solve)
3. CHANGE_METHOD_OR_ORDER (alternate feasible skill / grasp / order)
4. MODEL_PATCH (bounded model revision using latest public evidence)
5. SAFE_STOP (stop cleanly retaining all verified progress, losses, and consumed budget)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class RecoveryLayer(str, Enum):
    LOCAL_ADJUST = "local_adjust"
    REMEASURE_AND_RESOLVE = "remeasure_and_resolve"
    CHANGE_METHOD_OR_ORDER = "change_method_or_order"
    MODEL_PATCH = "model_patch"
    SAFE_STOP = "safe_stop"


@dataclass(frozen=True)
class RecoveryDecision:
    layer: RecoveryLayer
    action: str
    reason: str
    category: str
    new_evidence_required: bool
    blocked_by_barrier: str | None = None
    repeat_blocked: bool = False
    remaining_ticks: int = 0
    preserved_completed: tuple[str, ...] = ()
    historical_losses: tuple[str, ...] = ()

    def to_event(self) -> dict[str, Any]:
        return {
            "layer": self.layer.value,
            "action": self.action,
            "reason": self.reason,
            "category": self.category,
            "new_evidence_required": self.new_evidence_required,
            "blocked_by_barrier": self.blocked_by_barrier,
            "repeat_blocked": self.repeat_blocked,
            "remaining_ticks": self.remaining_ticks,
            "preserved_completed": list(self.preserved_completed),
            "historical_losses": list(self.historical_losses),
        }


def select_recovery_decision(
    *,
    reason: str,
    category: str,
    barrier: str | None,
    recoverable: bool,
    digest: str,
    seen_digests: set[str],
    steps_before: int,
    steps_now: int,
    remaining_ticks: int,
    completed_keys: tuple[str, ...] = (),
    historical_losses: tuple[str, ...] = (),
    observation_retry_available: bool = False,
    has_alternative_candidate: bool = False,
    deterministic_resolve_available: bool = False,
    allow_model_recovery: bool = False,
    author_channel_available: bool = True,
    alternatives: tuple[str, ...] = (),
) -> RecoveryDecision:
    """Choose the lowest-cost safe recovery layer without retrying unchanged failures."""
    # Hard safety barriers and prior protection breaches ALWAYS stop cleanly.
    if barrier is not None or category == "protection_violated" or historical_losses:
        return RecoveryDecision(
            RecoveryLayer.SAFE_STOP,
            "halt_barrier",
            reason,
            category,
            False,
            blocked_by_barrier=barrier or "protection_lost",
            remaining_ticks=remaining_ticks,
            preserved_completed=completed_keys,
            historical_losses=historical_losses,
        )

    if not recoverable:
        return RecoveryDecision(
            RecoveryLayer.SAFE_STOP,
            "halt_terminal",
            reason,
            category,
            False,
            remaining_ticks=remaining_ticks,
            preserved_completed=completed_keys,
            historical_losses=historical_losses,
        )

    if remaining_ticks < 50:
        return RecoveryDecision(
            RecoveryLayer.SAFE_STOP,
            "halt_budget",
            "insufficient budget for recovery",
            "budget_exhausted",
            False,
            remaining_ticks=remaining_ticks,
            preserved_completed=completed_keys,
            historical_losses=historical_losses,
        )

    # No repeated retries with identical evidence digest
    if digest in seen_digests:
        return RecoveryDecision(
            RecoveryLayer.SAFE_STOP,
            "halt_repeat_digest",
            reason,
            category,
            True,
            repeat_blocked=True,
            remaining_ticks=remaining_ticks,
            preserved_completed=completed_keys,
            historical_losses=historical_losses,
        )

    # Layer 1: pre-motion local reread / adjustment
    if category == "sensor_unavailable" and steps_now == steps_before and observation_retry_available:
        return RecoveryDecision(
            RecoveryLayer.LOCAL_ADJUST,
            "stationary_reread",
            reason,
            category,
            True,
            remaining_ticks=remaining_ticks,
            preserved_completed=completed_keys,
            historical_losses=historical_losses,
        )

    # Layer 2: deterministic fresh re-observation / alternate view / re-solve
    if deterministic_resolve_available and category in (
        "insufficient_evidence",
        "sensor_unavailable",
        "geometric_conflict",
    ):
        return RecoveryDecision(
            RecoveryLayer.REMEASURE_AND_RESOLVE,
            "refresh_and_resolve",
            reason,
            category,
            True,
            remaining_ticks=remaining_ticks,
            preserved_completed=completed_keys,
            historical_losses=historical_losses,
        )

    # Layer 3 (pre-motion backtrack when another ranked candidate exists before issuing motion)
    if steps_now == steps_before and has_alternative_candidate:
        return RecoveryDecision(
            RecoveryLayer.CHANGE_METHOD_OR_ORDER,
            "backtrack_candidate",
            reason,
            category,
            False,
            remaining_ticks=remaining_ticks,
            preserved_completed=completed_keys,
            historical_losses=historical_losses,
        )

    # Layer 4: bounded model patch (ONLY when permitted, eligible, and alternatives exist)
    if allow_model_recovery and author_channel_available and alternatives:
        return RecoveryDecision(
            RecoveryLayer.MODEL_PATCH,
            "bounded_model_patch",
            reason,
            category,
            True,
            remaining_ticks=remaining_ticks,
            preserved_completed=completed_keys,
            historical_losses=historical_losses,
        )

    # Layer 5: clean stop
    return RecoveryDecision(
        RecoveryLayer.SAFE_STOP,
        "halt_exhausted",
        reason,
        category,
        False,
        remaining_ticks=remaining_ticks,
        preserved_completed=completed_keys,
        historical_losses=historical_losses,
    )
