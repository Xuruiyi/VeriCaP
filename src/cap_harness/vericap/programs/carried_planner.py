"""Shared loaded-transfer candidate generation, hard-constraint screening, ranking, and attribution.

Explicitly separates four concerns across ALL callers (bin packing, bowl/drawer transfer,
mug rim/handle transfer, cavity insertion, and cross-platform block transfer):
1. Candidate generation (caller-supplied CandidateSpec list).
2. Hard-constraint screening (support, conservative error margin, cloud visibility,
   segmented load/palm/finger/forearm sweep, forward IK, loaded return IK, escape IK, budget).
3. Objective ranking (successor_aware, current_only, or fixed_baseline) over ONLY feasible items.
4. Structured failure attribution (never claims physical impossibility from bounded search failure).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

RANKING_MODES: tuple[str, ...] = ("successor_aware", "current_only", "fixed_baseline")


def conservative_clearance(
    nominal_margin_m: float,
    *,
    trans_err_m: float = 0.003,
    angular_err_rad: float = 0.0,
    load_radius_m: float = 0.0,
    tracking_err_m: float = 0.002,
    discretization_err_m: float = 0.001,
) -> tuple[float, float]:
    """Compute conservative signed clearance after subtracting same-direction error bounds.

    signed = nominal - trans_err - load_radius * |angular_err| - tracking_err - discretization_err
    """
    error_budget = (
        abs(float(trans_err_m))
        + abs(float(load_radius_m)) * abs(float(angular_err_rad))
        + abs(float(tracking_err_m))
        + abs(float(discretization_err_m))
    )
    signed = float(nominal_margin_m) - error_budget
    return signed, error_budget


@dataclass(frozen=True)
class CandidateSpec:
    """Caller-agnostic candidate description consumed by the shared hard-screening pipeline."""

    candidate_id: str
    caller: str
    goal_keys: tuple[str, ...]
    order: tuple[str, ...]
    method: str
    # Each leg is (sequence_of_xyz_points, 3x3_rotation_matrix)
    legs: tuple[tuple[tuple[np.ndarray, ...], np.ndarray], ...]
    escape_legs: tuple[tuple[tuple[np.ndarray, ...], np.ndarray], ...] = ()
    return_legs: tuple[tuple[tuple[np.ndarray, ...], np.ndarray], ...] = ()
    # Optional index in `legs` whose end state is the loaded pre-seating state for return IK.
    return_from_leg: int | None = None
    nominal_margin_m: float = 0.0
    successor_margin_m: float | None = None
    trans_err_m: float = 0.003
    angular_err_rad: float = 0.0
    load_radius_m: float = 0.0
    tracking_err_m: float = 0.002
    discretization_err_m: float = 0.001
    apply_error_margin: bool = False
    # Ranking score without metric units (e.g. RGB-D corridor pixel count).
    ordering_score: float | None = None
    clearance_kind: str = "metric"  # metric | non_metric_pixel_count | non_metric_stroke
    visibility_risk: float = 0.0
    grasp_risk: int = 0
    overhead_ticks: int = 30
    closure_reserve_ticks: int = 0
    return_reserve_ticks: int = 21
    successor_constraints: dict[str, Any] = field(default_factory=dict)
    required_observations: tuple[str, ...] = ()
    require_cloud: bool = True
    payload: Any = None


@dataclass(frozen=True)
class CandidateEvaluation:
    """Complete feasibility, margin, cost, and rejection record for one candidate."""

    candidate: CandidateSpec
    feasible: bool
    rejection_stage: str  # none, support, margin_uncertainty, occlusion, entry_sweep, exit_sweep, forward_ik, loaded_return_ik, escape_ik, budget, invalid
    rejection_reason: str
    failure_category: str  # none, geometric_conflict, insufficient_evidence, budget_exhausted
    nominal_margin_m: float
    error_budget_m: float
    signed_margin_m: float
    estimated_ticks: int | None
    remaining_ticks: int
    sweep_summary: Any = None
    rank_tuple: tuple[Any, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.candidate.candidate_id,
            "caller": self.candidate.caller,
            "order": list(self.candidate.order),
            "method": self.candidate.method,
            "feasible": self.feasible,
            "rejection_stage": self.rejection_stage,
            "rejection_reason": self.rejection_reason,
            "failure_category": self.failure_category,
            "nominal_margin_m": round(self.nominal_margin_m, 6) if self.candidate.apply_error_margin else None,
            "error_budget_m": round(self.error_budget_m, 6) if self.candidate.apply_error_margin else None,
            "signed_margin_m": round(self.signed_margin_m, 6) if self.candidate.apply_error_margin else None,
            "margin_enforced": self.candidate.apply_error_margin,
            "clearance_kind": self.candidate.clearance_kind,
            "sweep": self.sweep_summary,
            "visibility_risk": round(float(self.candidate.visibility_risk), 4),
            "grasp_risk": int(self.candidate.grasp_risk),
            "estimated_ticks": self.estimated_ticks,
            "remaining_ticks": self.remaining_ticks,
            "rank_tuple": list(self.rank_tuple) if self.rank_tuple is not None else None,
            "required_observations": list(self.candidate.required_observations),
            "successor_constraints": dict(self.candidate.successor_constraints),
        }


@dataclass(frozen=True)
class PlanSelection:
    """Outcome of screening + ranking a frozen candidate pool."""

    caller: str
    ranking_mode: str
    chosen: CandidateEvaluation | None
    evaluations: tuple[CandidateEvaluation, ...]
    feasible_count: int
    rejected_by_stage: dict[str, int]
    failure_attribution: dict[str, Any]

    def to_event(self) -> dict[str, Any]:
        return {
            "caller": self.caller,
            "ranking_mode": self.ranking_mode,
            "chosen_id": self.chosen.candidate.candidate_id if self.chosen else None,
            "chosen_method": self.chosen.candidate.method if self.chosen else None,
            "chosen_order": list(self.chosen.candidate.order) if self.chosen else None,
            "chosen_ticks": self.chosen.estimated_ticks if self.chosen else None,
            "total_candidates": len(self.evaluations),
            "feasible_count": self.feasible_count,
            "rejected_by_stage": dict(self.rejected_by_stage),
            "failure_attribution": dict(self.failure_attribution),
            "candidates": [ev.to_dict() for ev in self.evaluations],
        }


def _finite_cloud(cloud: Any) -> bool:
    if cloud is None:
        return False
    arr = np.asarray(cloud)
    return bool(arr.ndim == 2 and arr.shape[1] == 3 and len(arr) > 0 and np.isfinite(arr).all(axis=1).any())


def _extend_legs(route: Any, legs: tuple[tuple[tuple[np.ndarray, ...], np.ndarray], ...]) -> Any:
    cur = route
    for points, rotation in legs:
        if cur is None:
            return None
        for pt in points:
            if np.shape(pt) != (3,) or not np.isfinite(pt).all():
                return None
        if not len(points) or np.shape(rotation) != (3, 3) or not np.isfinite(rotation).all():
            return None
        cur = cur.extend(list(points), rotation)
    return cur


def _classify_sweep(sweep: Any) -> tuple[str | None, str]:
    """Return (rejection_stage_or_None, reason) for a segment sweep output."""
    if sweep is None or not isinstance(sweep, (list, tuple)) or not sweep:
        return "occlusion", "missing or empty sweep evidence"
    last_idx = len(sweep) - 1
    for i, leg in enumerate(sweep):
        if not isinstance(leg, dict) or not leg:
            return "occlusion", f"malformed sweep segment {i}"
        if any(not isinstance(v, (int, np.integer)) or v < 0 for v in leg.values()):
            return "occlusion", f"invalid sweep counts in segment {i}"
        hits = {k: int(v) for k, v in leg.items() if v}
        if hits:
            # Final segment in multi-segment carry+escape sweeps is empty withdrawal.
            stage = "exit_sweep" if (len(sweep) >= 3 and i == last_idx) else "entry_sweep"
            return stage, f"segment {i} collision hits={hits}"
    return None, ""


def evaluate_candidate(
    cand: CandidateSpec,
    start_route: Any,
    cloud: Any,
    *,
    remaining_ticks: int,
    sweep_fn: Callable[[CandidateSpec], Any] | None = None,
    suffix: tuple[tuple[np.ndarray, np.ndarray], ...] = (),
    require_loaded_return: bool = False,
) -> CandidateEvaluation:
    """Run the identical hard-constraint screening pipeline on one candidate."""
    nominal = cand.nominal_margin_m
    if cand.apply_error_margin and cand.successor_margin_m is not None:
        nominal = min(nominal, cand.successor_margin_m)
    signed_m, err_budget = conservative_clearance(
        nominal,
        trans_err_m=cand.trans_err_m,
        angular_err_rad=cand.angular_err_rad,
        load_radius_m=cand.load_radius_m,
        tracking_err_m=cand.tracking_err_m,
        discretization_err_m=cand.discretization_err_m,
    )
    budgets = (remaining_ticks, cand.overhead_ticks, cand.closure_reserve_ticks, cand.return_reserve_ticks)
    if (not all(isinstance(t, (int, np.integer)) and t >= 0 for t in budgets)
            or not np.isfinite([cand.nominal_margin_m, signed_m, err_budget, cand.visibility_risk,
                                cand.successor_margin_m or 0., cand.ordering_score or 0.]).all()
            or not cand.legs or (cand.return_from_leg is not None
                and not 0 <= cand.return_from_leg < len(cand.legs))):
        remaining = int(remaining_ticks) if isinstance(remaining_ticks, (int, np.integer)) else 0
        return CandidateEvaluation(
            cand, False, "invalid", "non-finite parameters or empty legs", "geometric_conflict",
            0., 0., 0., None, remaining,
        )

    overhead = int(cand.overhead_ticks) + int(cand.closure_reserve_ticks)
    if cand.apply_error_margin and cand.clearance_kind != "metric":
        return CandidateEvaluation(
            cand, False, "invalid",
            f"non-metric clearance_kind={cand.clearance_kind!r} cannot be enforced as metric margin",
            "geometric_conflict", 0.0, 0.0, 0.0, None, int(remaining_ticks),
        )
    if require_loaded_return and not cand.return_legs:
        return CandidateEvaluation(cand, False, "loaded_return_ik", "missing return legs",
                                   "geometric_conflict", nominal, err_budget, signed_m, None, remaining_ticks)
    if cand.require_cloud and sweep_fn is None:
        return CandidateEvaluation(cand, False, "occlusion", "missing sweep evaluator",
                                   "insufficient_evidence", nominal, err_budget, signed_m, None, remaining_ticks)
    if cand.apply_error_margin and signed_m <= 0.0:
        return CandidateEvaluation(
            cand,
            False,
            "margin_uncertainty",
            f"signed margin {signed_m:.4f}m <= 0 (nominal={nominal:.4f}m, err={err_budget:.4f}m)",
            "geometric_conflict",
            float(nominal),
            err_budget,
            signed_m,
            None,
            int(remaining_ticks),
        )

    sweep_summary = None
    if sweep_fn is not None:
        if cand.require_cloud and not _finite_cloud(cloud):
            return CandidateEvaluation(
                cand, False, "occlusion", "missing or non-finite point cloud (conservative unknown)",
                "insufficient_evidence", float(nominal), err_budget, signed_m,
                None, int(remaining_ticks),
            )
        try:
            sweep_summary = sweep_fn(cand)
        except Exception as exc:
            return CandidateEvaluation(
                cand, False, "occlusion", f"sweep unavailable: {exc}",
                "insufficient_evidence", float(nominal), err_budget, signed_m,
                None, int(remaining_ticks),
            )
        bad_stage, bad_reason = _classify_sweep(sweep_summary)
        if bad_stage is not None:
            cat = "insufficient_evidence" if bad_stage == "occlusion" else "geometric_conflict"
            return CandidateEvaluation(
                cand, False, bad_stage, bad_reason, cat,
                float(nominal), err_budget, signed_m, None, int(remaining_ticks),
                sweep_summary=sweep_summary,
            )

    # Forward IK across legs, optionally snapshotting loaded return branch point
    cur = start_route
    return_anchor = None
    for idx, leg in enumerate(cand.legs):
        cur = _extend_legs(cur, (leg,))
        if cur is None:
            return CandidateEvaluation(
                cand, False, "forward_ik", f"unreachable leg {idx}", "geometric_conflict",
                float(nominal), err_budget, signed_m, None, int(remaining_ticks),
                sweep_summary=sweep_summary,
            )
        if cand.return_from_leg is not None and idx == cand.return_from_leg:
            return_anchor = cur

    if require_loaded_return or cand.return_legs:
        anchor = return_anchor if return_anchor is not None else cur
        ret_route = _extend_legs(anchor, cand.return_legs) if cand.return_legs else anchor
        if ret_route is None:
            return CandidateEvaluation(
                cand, False, "loaded_return_ik", "no loaded return path to entrance",
                "geometric_conflict", float(nominal), err_budget, signed_m,
                None, int(remaining_ticks), sweep_summary=sweep_summary,
            )
        if ret_route.ticks + cand.return_reserve_ticks > remaining_ticks:
            return CandidateEvaluation(
                cand, False, "budget",
                f"loaded return requires {ret_route.ticks + cand.return_reserve_ticks} > {remaining_ticks} ticks",
                "budget_exhausted", float(nominal), err_budget, signed_m,
                int(ret_route.ticks + cand.return_reserve_ticks), int(remaining_ticks),
                sweep_summary=sweep_summary,
            )

    if cand.escape_legs:
        cur = _extend_legs(cur, cand.escape_legs)
        if cur is None:
            return CandidateEvaluation(
                cand, False, "escape_ik", "unreachable empty withdrawal", "geometric_conflict",
                float(nominal), err_budget, signed_m, None, int(remaining_ticks),
                sweep_summary=sweep_summary,
            )

    for s_idx, (xyz, rot) in enumerate(suffix):
        if not np.isfinite(xyz).all() or not np.isfinite(rot).all():
            return CandidateEvaluation(
                cand, False, "invalid", f"non-finite suffix waypoint {s_idx}", "geometric_conflict",
                float(nominal), err_budget, signed_m, None, int(remaining_ticks),
                sweep_summary=sweep_summary,
            )
        cur = cur.extend([xyz], rot)
        if cur is None:
            return CandidateEvaluation(
                cand, False, "forward_ik", f"unreachable successor suffix {s_idx}", "geometric_conflict",
                float(nominal), err_budget, signed_m, None, int(remaining_ticks),
                sweep_summary=sweep_summary,
            )

    total_ticks = int(cur.ticks) + overhead
    if total_ticks > remaining_ticks:
        return CandidateEvaluation(
            cand, False, "budget",
            f"requires {total_ticks} ticks > remaining {remaining_ticks}",
            "budget_exhausted", float(nominal), err_budget, signed_m,
            total_ticks, int(remaining_ticks), sweep_summary=sweep_summary,
        )

    return CandidateEvaluation(
        cand, True, "none", "", "none",
        float(nominal), err_budget, signed_m, total_ticks, int(remaining_ticks),
        sweep_summary=sweep_summary,
    )


def _rank_key(ev: CandidateEvaluation, idx: int, ranking_mode: str) -> tuple[Any, ...]:
    c = ev.candidate
    ticks = int(ev.estimated_ticks or 0)
    if ranking_mode == "fixed_baseline":
        return (idx,)
    if c.ordering_score is not None:
        if ranking_mode == "successor_aware":
            return (round(float(c.visibility_risk), 4), -c.ordering_score, ticks, idx)
        return (-c.ordering_score, 0., ticks, idx)
    if ranking_mode == "current_only":
        return (-round(float(c.nominal_margin_m), 6), int(c.grasp_risk), ticks, idx)
    # successor_aware: consider successor margin AND neighbor visibility risk before ticks
    eff_margin = float(c.successor_margin_m if c.successor_margin_m is not None else c.nominal_margin_m)
    return (-round(eff_margin, 6), round(float(c.visibility_risk), 4), int(c.grasp_risk), ticks, idx)


def select_candidate(
    candidates: list[CandidateSpec] | tuple[CandidateSpec, ...],
    start_route: Any,
    cloud: Any,
    *,
    caller: str,
    remaining_ticks: int,
    ranking_mode: str = "successor_aware",
    sweep_fn: Callable[[CandidateSpec], Any] | None = None,
    suffix: tuple[tuple[np.ndarray, np.ndarray], ...] = (),
    require_loaded_return: bool = False,
    emit: Callable[..., Any] | None = None,
) -> PlanSelection:
    """Screen all candidates under identical hard constraints, then rank only feasible ones."""
    if ranking_mode not in RANKING_MODES:
        raise ValueError(f"unsupported ranking_mode: {ranking_mode!r}")

    raw_evals = [
        evaluate_candidate(
            cand,
            start_route,
            cloud,
            remaining_ticks=remaining_ticks,
            sweep_fn=sweep_fn,
            suffix=suffix,
            require_loaded_return=require_loaded_return,
        )
        for cand in candidates
    ]

    rejected_counts = Counter(ev.rejection_stage for ev in raw_evals if not ev.feasible)
    feasible_indexed = [(idx, ev) for idx, ev in enumerate(raw_evals) if ev.feasible]

    # Attach rank tuples cleanly without altering feasibility
    ranked_evals: list[CandidateEvaluation] = []
    if feasible_indexed:
        ranked_pairs = sorted(
            ((_rank_key(ev, idx, ranking_mode), idx, ev) for idx, ev in feasible_indexed),
            key=lambda item: item[0],
        )
        chosen_idx = ranked_pairs[0][1]
        key_by_idx = {idx: key for key, idx, _ in ranked_pairs}
        for idx, ev in enumerate(raw_evals):
            if idx in key_by_idx:
                ranked_evals.append(CandidateEvaluation(**{**ev.__dict__, "rank_tuple": key_by_idx[idx]}))
            else:
                ranked_evals.append(ev)
        chosen = ranked_evals[chosen_idx]
        attribution = {"status": "selected", "chosen_id": chosen.candidate.candidate_id}
    else:
        ranked_evals = raw_evals
        chosen = None
        if not raw_evals:
            status = "no_candidates_generated"
        elif any(ev.failure_category == "insufficient_evidence" for ev in raw_evals):
            status = "insufficient_observation"
        else:
            # Never claim physical impossibility from bounded sampling failure!
            status = "no_feasible_in_budget"
        attribution = {
            "status": status,
            "candidates_evaluated": len(raw_evals),
            "rejected_by_stage": dict(sorted(rejected_counts.items())),
            "proves_physical_impossibility": False,
        }

    selection = PlanSelection(
        caller=caller,
        ranking_mode=ranking_mode,
        chosen=chosen,
        evaluations=tuple(ranked_evals),
        feasible_count=len(feasible_indexed),
        rejected_by_stage=dict(sorted(rejected_counts.items())),
        failure_attribution=attribution,
    )
    if emit is not None:
        emit("carried_plan_selection", **selection.to_event())
    return selection
