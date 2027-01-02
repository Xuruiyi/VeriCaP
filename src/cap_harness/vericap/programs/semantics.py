"""Stage 5 language obligation extraction, restricted DSL AST verification, and goal compilation.

Separates three independent checks:
1. Program permissions & AST safety (never execs model code).
2. Semantic goal coverage against the public language instruction (allows equivalent
   call spellings, unconstrained permutations, multi-step directives, and bounded
   conditionals; rejects omissions, unauthorized additions, relation mismatches,
   swapped pairings, and dropped spatial referents).
3. Skill & embodiment feasibility (distinguishes "understood goal, missing skill"
   from "ambiguous referent" and "program error").
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import re
from typing import Any

from .capabilities import EmbodimentCapability, libero_panda_capability
from .program import InvalidProgram

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpatialRef:
    """Initial spatial referent anchoring one physical instance among siblings."""

    predicate: str  # next_to, between, on, in, from, left_of, right_of
    anchors: tuple[str, ...]

    @property
    def spec(self) -> str:
        return f"{self.predicate}({','.join(self.anchors)})"

    @classmethod
    def parse(cls, text: str) -> SpatialRef:
        cleaned = text.strip().lower()
        match = re.fullmatch(r"([a-z_]+)\(([^()]+)\)", cleaned)
        if not match:
            raise InvalidProgram(
                f"invalid spatial reference syntax: {text!r} "
                "(use 'pred(anchor)' e.g. 'from(table_center)', 'on(stove)', 'in(top_drawer)')"
            )
        pred = _normalize_spatial_predicate(match.group(1))
        anchors = tuple(_normalize_role(part.strip()) for part in match.group(2).split(","))
        if pred in ("between", "not_between"):
            if len(anchors) != 2 or anchors[0] == anchors[1]:
                raise InvalidProgram(f"between() requires two distinct anchors: {text!r}")
            anchors = tuple(sorted(anchors))
        elif len(anchors) != 1 or not anchors[0]:
            raise InvalidProgram(f"{pred}() requires one anchor: {text!r}")
        return cls(pred, anchors)


@dataclass(frozen=True)
class EntityRef:
    """Semantic role with optional instance slot, qualifiers, and initial spatial referent."""

    role: str
    instance_slot: int | None = None
    spatial_ref: SpatialRef | None = None
    qualifiers: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        base = self.role if self.instance_slot is None else f"{self.role}#{self.instance_slot}"
        if self.qualifiers:
            base = f"{base}[{','.join(self.qualifiers)}]"
        if self.spatial_ref is None:
            return base
        return f"{base}@{self.spatial_ref.spec}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "instance_slot": self.instance_slot,
            "qualifiers": list(self.qualifiers),
            "spatial_ref": asdict(self.spatial_ref) if self.spatial_ref else None,
            "label": self.label,
        }


@dataclass(frozen=True)
class ConditionExpr:
    """Safe public predicate condition evaluated by the solver (never exec'd)."""

    predicate: str  # clear, occluded, blocked, holds, is_open, is_closed
    args: tuple[str, ...]
    negated: bool = False

    def canonical_form(self) -> tuple[str, tuple[str, ...], bool]:
        """Normalize logically equivalent state predicates (e.g. not is_closed(x) == is_open(x))."""
        if self.predicate == "is_closed":
            return ("is_open", self.args, not self.negated)
        return (self.predicate, self.args, self.negated)

    def to_dict(self) -> dict[str, Any]:
        return {"predicate": self.predicate, "args": list(self.args), "negated": self.negated}


@dataclass(frozen=True)
class TaskCondition:
    """Structured conditional clause extracted from public language (e.g. 'only if ...', 'unless ...')."""

    polarity: str  # only_if, if, unless, when
    raw_text: str
    expected_condition: ConditionExpr | None = None
    supported: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "polarity": self.polarity,
            "raw_text": self.raw_text,
            "expected_condition": self.expected_condition.to_dict() if self.expected_condition else None,
            "supported": self.supported,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GoalSpec:
    """Normalized physical goal obligation."""

    verb: str  # place, open, close, turn_on, push
    subject: EntityRef
    target: EntityRef | None = None
    relation: str = ""  # in, on, right_of, left_of, front_of, open, shut, active
    lifetime: str = "final"  # final, maintain, temporary
    evidence_span: str = ""
    condition: ConditionExpr | None = None

    @property
    def key(self) -> str:
        if self.verb == "place":
            assert self.target is not None
            rel = self.relation or "on"
            return f"place:{rel}({self.subject.label},{self.target.label})"
        if self.verb == "push":
            assert self.target is not None
            return f"push({self.subject.label},{self.target.label})"
        if self.verb == "turn_on":
            return f"turn_on({self.subject.label})"
        if self.verb == "open":
            return f"open({self.subject.label})"
        if self.verb == "close":
            return f"close({self.subject.label})"
        return f"{self.verb}({self.subject.label})"

    @property
    def legacy_key(self) -> str:
        """Backward-compatible key format matching Stage 1-4 logs where applicable."""
        if self.verb == "place" and self.target is not None:
            return f"place({self.subject.role},{self.target.role})"
        if self.verb == "push" and self.target is not None:
            return f"push({self.subject.role},{self.target.role})"
        if self.verb == "turn_on":
            return f"rotate({self.subject.role},on)"
        if self.verb == "open":
            return f"open({self.subject.role},access)"
        if self.verb == "close":
            return f"close({self.subject.role},shut)"
        return self.key

    def to_dict(self) -> dict[str, Any]:
        return {
            "verb": self.verb,
            "subject": self.subject.to_dict(),
            "target": self.target.to_dict() if self.target else None,
            "relation": self.relation,
            "lifetime": self.lifetime,
            "key": self.key,
            "evidence_span": self.evidence_span,
            "condition": self.condition.to_dict() if self.condition else None,
        }


@dataclass(frozen=True)
class Directive:
    """Checked geometric, ordering, observation, or recovery directive."""

    kind: str  # clearance, approach, grasp_side, avoid_side, prefer_order, park, rescan, observe
    args: tuple[Any, ...]
    condition: ConditionExpr | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "args": list(self.args),
            "condition": self.condition.to_dict() if self.condition else None,
        }


def classify_failure_kind(category: str) -> str:
    """Map internal error categories to the canonical four-way WP-B1 failure taxonomy."""
    cat = (category or "none").strip().lower()
    if cat == "none":
        return "none"
    if cat in (
        "invalid_program",
        "understanding_error",
        "semantic_conflict",
        "contradiction",
        "invalid_recovery",
        "explicit_refusal",
    ):
        return "semantic_mismatch"
    if cat in ("capability_missing", "missing_capability", "missing_skill", "unsupported_action"):
        return "capability_missing"
    if cat in (
        "insufficient_evidence",
        "sensor_unavailable",
        "unresolvable_binding",
        "ambiguous_referent",
    ):
        return "insufficient_observation"
    if cat in ("geometric_conflict", "motion_stalled", "budget_exhausted", "search_exhausted"):
        return "geometric_infeasible"
    if cat in ("protection_violated", "verification_failed"):
        return cat
    return "semantic_mismatch"


def _required_measurements_for_goal(goal: GoalSpec) -> list[str]:
    reqs = [f"{goal.subject.role}:pose"]
    if goal.subject.spatial_ref is not None:
        reqs.extend(f"{a}:anchor_pose" for a in goal.subject.spatial_ref.anchors)
    if goal.target is not None:
        reqs.append(f"{goal.target.role}:surface_or_entry")
    if goal.verb == "place":
        reqs.extend(["gripper:release_aperture", f"{goal.subject.role}:post_release_support"])
    elif goal.verb in ("open", "close"):
        reqs.append(f"{goal.subject.role}:rail_or_hinge_displacement")
    elif goal.verb == "push":
        reqs.extend([f"{goal.subject.role}:post_push_center", "gripper:unloaded_retreat"])
    elif goal.verb == "turn_on":
        reqs.append(f"{goal.subject.role}:dial_yaw_and_indicator")
    elif goal.verb == "handover":
        reqs.extend(["receiver:load_coupling", "giver:release_clearance"])
    return reqs


MEASUREMENT_CONSUMERS: dict[str, dict[str, str]] = {
    "pose": {
        "status": "verified",
        "consumer": "solver_v5.measure / SceneState.measure / calibration.locate_block_geometry",
    },
    "anchor_pose": {
        "status": "verified",
        "consumer": "solver_v5._resolve_flat_receiver / bowls_vision / kitchen_vision",
    },
    "surface_or_entry": {
        "status": "verified",
        "consumer": "carried_planner / geometry.pack_general / insertion.fit_cavity / calibration.measure_guide",
    },
    "release_aperture": {
        "status": "verified",
        "consumer": "solver_v5.verify_goal / contact_state.ContactStateMachine / calibration.execute_shared_block_transfer",
    },
    "post_release_support": {
        "status": "verified",
        "consumer": "solver_v5.verify_goal / validation.evaluators.development.review_development",
    },
    "rail_or_hinge_displacement": {
        "status": "verified",
        "consumer": "bowls._open_drawer / bowls._close_drawer / kitchen_oven.door_angle / development.py fixture-roles-1",
    },
    "post_push_center": {
        "status": "verified",
        "consumer": "kitchen_slide.plate_center / solver_v5._execute_corridor_push",
    },
    "unloaded_retreat": {
        "status": "verified",
        "consumer": "contact_state.safe_contact_unload / kitchen_slide.unload_push",
    },
    "dial_yaw_and_indicator": {
        "status": "partial",
        "consumer": "solver_v5._execute_rotary_dial_activate (public indicator/motion check; direct dial angle encoder absent)",
    },
    "load_coupling": {
        "status": "verified",
        "consumer": "calibration.execute_shared_dual_arm_handover (micro-probe bar co-motion + primary reaction)",
    },
    "release_clearance": {
        "status": "verified",
        "consumer": "calibration.execute_shared_dual_arm_handover (giver retreat + aperture + independent replay)",
    },
    "baseline_and_continuous_check": {
        "status": "verified",
        "consumer": "SceneState.set_baseline / motion.py protected check / development.py continuous window",
    },
}


def audit_obligation_measurement_consumers(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit whether every required_measurement emitted by compile_records has a consumer."""
    seen: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    partial: list[str] = []
    for rec in records:
        for req in rec.get("required_measurements", ()):
            suffix = str(req).split(":", 1)[1] if ":" in str(req) else str(req)
            info = MEASUREMENT_CONSUMERS.get(suffix)
            if info is None:
                missing.append(str(req))
                seen[str(req)] = {"status": "missing", "consumer": None}
            else:
                if info["status"] == "partial":
                    partial.append(str(req))
                seen[str(req)] = dict(info)
    return {
        "total_unique": len(seen),
        "verified": sum(1 for v in seen.values() if v["status"] == "verified"),
        "partial": sorted(set(partial)),
        "missing": sorted(set(missing)),
        "all_mapped": not missing,
        "details": seen,
    }


@dataclass(frozen=True)
class TaskObligation:
    """Independent semantic obligations extracted strictly from public language."""

    instruction: str
    goals: tuple[GoalSpec, ...]
    ordered: bool = False
    causal_edges: tuple[tuple[str, str], ...] = ()
    protect: tuple[str, ...] = ("established placements", "uninvolved objects")
    status: str = "ok"  # ok, unsupported_scope, ambiguous
    reason: str = ""
    unknown_roles: tuple[str, ...] = ()
    unexplained_tokens: tuple[str, ...] = ()
    clause_spans: tuple[dict[str, Any], ...] = ()
    conditions: tuple[TaskCondition, ...] = ()

    def compile_records(self) -> list[dict[str, Any]]:
        """Compile normalized obligations with provenance, lifecycle, and required measurements."""
        records: list[dict[str, Any]] = []
        for idx, goal in enumerate(self.goals):
            prereqs = [b for b, a in self.causal_edges if a == goal.key]
            records.append(
                {
                    "id": f"ob_{idx}",
                    "kind": "conditional_action" if goal.condition else "action",
                    "key": goal.key,
                    "verb": goal.verb,
                    "subject": goal.subject.label,
                    "target": goal.target.label if goal.target else None,
                    "relation": goal.relation,
                    "lifetime": goal.lifetime,
                    "count": 1,
                    "evidence_span": goal.evidence_span,
                    "condition": goal.condition.to_dict() if goal.condition else None,
                    "required_measurements": _required_measurements_for_goal(goal),
                    "causal_prereqs": prereqs,
                }
            )
        for p_idx, item in enumerate(self.protect):
            records.append(
                {
                    "id": f"prot_{p_idx}",
                    "kind": "protect",
                    "key": item,
                    "verb": "preserve",
                    "subject": item.removeprefix("preserve:") if item.startswith("preserve:") else item,
                    "target": None,
                    "relation": "unchanged",
                    "lifetime": "maintain",
                    "count": 1,
                    "evidence_span": "",
                    "condition": None,
                    "required_measurements": [f"{item}:baseline_and_continuous_check"],
                    "causal_prereqs": [],
                }
            )
        return records

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "goals": [g.to_dict() for g in self.goals],
            "ordered": self.ordered,
            "causal_edges": [list(e) for e in self.causal_edges],
            "protect": list(self.protect),
            "status": self.status,
            "reason": self.reason,
            "unknown_roles": list(self.unknown_roles),
            "unexplained_tokens": list(self.unexplained_tokens),
            "clause_spans": list(self.clause_spans),
            "conditions": [c.to_dict() for c in self.conditions],
        }


@dataclass(frozen=True)
class ProgramPlan:
    """Verified executable plan produced by Stage 5 compilation."""

    instruction: str
    goals: tuple[GoalSpec, ...]
    ordered: bool
    causal_edges: tuple[tuple[str, str], ...] = ()
    directives: tuple[Directive, ...] = ()
    clearance_m: float = 0.0
    preferred_order: tuple[str, ...] = ()
    avoid_sides: dict[str, tuple[str, ...]] = field(default_factory=dict)
    grasp_sides: dict[str, str] = field(default_factory=dict)
    approaches: dict[str, str] = field(default_factory=dict)
    park_roles: tuple[str, ...] = ()
    rescan_ticks: int | None = None
    observe_cameras: tuple[str, ...] = ()
    protect: tuple[str, ...] = ("established placements", "uninvolved objects")
    is_recovery: bool = False

    def pending(self, completed_keys: set[str] | dict[str, Any]) -> list[GoalSpec]:
        done = set(completed_keys)
        return [g for g in self.goals if g.key not in done and g.legacy_key not in done]

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "goals": [g.to_dict() for g in self.goals],
            "ordered": self.ordered,
            "causal_edges": [list(e) for e in self.causal_edges],
            "directives": [d.to_dict() for d in self.directives],
            "clearance_m": self.clearance_m,
            "preferred_order": list(self.preferred_order),
            "avoid_sides": {k: list(v) for k, v in self.avoid_sides.items()},
            "grasp_sides": dict(self.grasp_sides),
            "approaches": dict(self.approaches),
            "park_roles": list(self.park_roles),
            "rescan_ticks": self.rescan_ticks,
            "observe_cameras": list(self.observe_cameras),
            "protect": list(self.protect),
            "is_recovery": self.is_recovery,
        }


@dataclass(frozen=True)
class ProgramVerification:
    """Separates permission safety, semantic goal coverage, and skill feasibility."""

    permission_ok: bool
    coverage_ok: bool
    skill_status: str  # supported, missing_skill, ambiguous_referent, rejected
    plan: ProgramPlan | None = None
    obligation: TaskObligation | None = None
    permission_errors: tuple[str, ...] = ()
    coverage_errors: tuple[str, ...] = ()
    missing_goals: tuple[str, ...] = ()
    extra_goals: tuple[str, ...] = ()
    relation_mismatches: tuple[str, ...] = ()
    referent_mismatches: tuple[str, ...] = ()
    order_errors: tuple[str, ...] = ()
    missing_skills: tuple[str, ...] = ()
    ungrounded_roles: tuple[str, ...] = ()
    explicit_refusal: str | None = None
    error_category: str = "none"  # none, invalid_program, understanding_error, missing_capability, unresolvable_binding, explicit_refusal
    conflict_report: dict[str, Any] | None = None
    resolution: str = "rule_agreement"
    goal_evidence: tuple[dict[str, Any], ...] = ()

    @property
    def ok_to_execute(self) -> bool:
        return self.permission_ok and self.coverage_ok and self.skill_status == "supported"

    @property
    def failure_kind(self) -> str:
        return classify_failure_kind(self.error_category)

    @property
    def goal_understood(self) -> bool:
        return self.permission_ok and self.coverage_ok and self.plan is not None

    def summary_error(self) -> str:
        parts = [
            *self.permission_errors,
            *self.coverage_errors,
            *self.missing_goals,
            *self.extra_goals,
            *self.relation_mismatches,
            *self.referent_mismatches,
            *self.order_errors,
            *self.missing_skills,
        ]
        if self.explicit_refusal:
            parts.append(self.explicit_refusal)
        return "; ".join(parts) or self.skill_status

    def to_dict(self) -> dict[str, Any]:
        return {
            "permission_ok": self.permission_ok,
            "coverage_ok": self.coverage_ok,
            "skill_status": self.skill_status,
            "error_category": self.error_category,
            "failure_kind": self.failure_kind,
            "obligations": self.obligation.compile_records() if self.obligation else [],
            "ok_to_execute": self.ok_to_execute,
            "goal_understood": self.goal_understood,
            "permission_errors": list(self.permission_errors),
            "coverage_errors": list(self.coverage_errors),
            "missing_goals": list(self.missing_goals),
            "extra_goals": list(self.extra_goals),
            "relation_mismatches": list(self.relation_mismatches),
            "referent_mismatches": list(self.referent_mismatches),
            "order_errors": list(self.order_errors),
            "missing_skills": list(self.missing_skills),
            "ungrounded_roles": list(self.ungrounded_roles),
            "explicit_refusal": self.explicit_refusal,
            "conflict_report": dict(self.conflict_report) if self.conflict_report else None,
            "resolution": self.resolution,
            "goal_evidence": list(self.goal_evidence),
            "plan": self.plan.to_dict() if self.plan else None,
        }


# ---------------------------------------------------------------------------
# Role & phrase ontology (physical object / fixture classes, never task IDs)
# ---------------------------------------------------------------------------

# Ordered longest/most-specific aliases first within matching logic.
ROLE_ALIASES: dict[str, tuple[str, ...]] = {
    # Specific fixtures / drawer levels / surfaces (checked before generic nouns)
    "top_drawer": (
        "top layer of the wooden cabinet",
        "top layer of the white cabinet",
        "top layer of the cabinet",
        "top layer of the drawer",
        "top drawer of the wooden cabinet",
        "top drawer of the white cabinet",
        "top drawer of the cabinet",
        "upper drawer of the cabinet",
        "top drawer",
        "upper drawer",
        "highest drawer",
        "top layer",
    ),
    "middle_drawer": (
        "middle layer of the wooden cabinet",
        "middle layer of the white cabinet",
        "middle layer of the cabinet",
        "middle layer of the drawer",
        "middle drawer of the wooden cabinet",
        "middle drawer of the white cabinet",
        "middle drawer of the cabinet",
        "middle drawer",
        "middle layer",
    ),
    "bottom_drawer": (
        "bottom layer of the wooden cabinet",
        "bottom layer of the white cabinet",
        "bottom layer of the cabinet",
        "bottom layer of the drawer",
        "bottom drawer of the wooden cabinet",
        "bottom drawer of the white cabinet",
        "bottom drawer of the cabinet",
        "lower drawer of the cabinet",
        "bottom drawer",
        "lower drawer",
        "lowest drawer",
        "bottom layer",
    ),
    "cabinet_top": (
        "top surface of the wooden cabinet",
        "top surface of the white cabinet",
        "top surface of the cabinet",
        "top surface of the drawer",
        "top of the wooden cabinet",
        "top of the white cabinet",
        "top of the cabinet",
        "top of the drawer",
        "cabinet top",
        "wooden cabinet",
        "white cabinet",
        "cabinet",
    ),
    "back_compartment": (
        "back compartment of the caddy",
        "back compartment of the desk caddy",
        "rear compartment of the caddy",
        "rear compartment of the desk caddy",
        "back slot of the caddy",
        "back compartment",
        "rear compartment",
        "back bay",
    ),
    "caddy": ("desk caddy", "caddy"),
    "stove_front": (
        "front of the stove",
        "stove front",
    ),
    "wine_rack": (
        "wine rack",
        "rack",
    ),
    "microwave": (
        "microwave oven",
        "microwave",
        "oven",
    ),
    "stove": (
        "flat stove",
        "stove",
        "burner",
        "cooktop",
    ),
    "left_plate": (
        "plate on the left",
        "dish on the left",
        "left plate",
        "left dish",
    ),
    "right_plate": (
        "plate on the right",
        "dish on the right",
        "right plate",
        "right dish",
    ),
    "plate": (
        "plate",
        "dish",
    ),
    "basket": (
        "wicker basket",
        "wire basket",
        "basket",
        "bin",
    ),
    "wooden_tray": (
        "wooden tray",
        "tray",
    ),
    "ramekin": (
        "porcelain ramekin",
        "ramekin",
        "small dish",
    ),
    "cookies_box": (
        "box of cookies",
        "cookies box",
        "cookie box",
    ),
    "table_center": (
        "center of the table",
        "centre of the table",
        "middle of the table",
        "table center",
        "table centre",
    ),
    # Movable objects (specific before generic)
    "yellow_white_mug": (
        "yellow and white coffee mug",
        "yellow and white mug",
        "white and yellow mug",
        "yellow and white cup",
        "yellow white mug",
        "yellow mug",
        "yellow cup",
    ),
    "white_mug": (
        "porcelain white mug",
        "white porcelain mug",
        "white coffee mug",
        "porcelain mug",
        "white mug",
        "white cup",
        "ceramic cup",
    ),
    "red_mug": (
        "red coffee mug",
        "red mug",
        "red cup",
    ),
    "mug": (
        "coffee mug",
        "mug",
        "cup",
    ),
    "moka_pot": (
        "moka pots",
        "moka pot",
        "coffee pots",
        "coffee pot",
        "espresso pot",
        "kettle",
    ),
    "alphabet_soup": (
        "alphabet soup can",
        "alphabet soup",
        "can of soup",
        "soup can",
    ),
    "tomato_sauce": (
        "tomato sauce can",
        "tomato sauce",
        "can of tomato sauce",
        "sauce can",
    ),
    "cream_cheese": (
        "cream cheese box",
        "cream cheese",
        "cheese box",
    ),
    "butter": (
        "stick of butter",
        "butter box",
        "butter",
    ),
    "chocolate_pudding": (
        "chocolate pudding box",
        "chocolate pudding",
        "pudding box",
        "pudding",
    ),
    "orange_juice": (
        "carton of orange juice",
        "orange juice carton",
        "orange juice",
        "juice carton",
    ),
    "ketchup": (
        "bottle of ketchup",
        "ketchup bottle",
        "ketchup",
    ),
    "bbq_sauce": (
        "barbecue sauce bottle",
        "bbq sauce bottle",
        "barbecue sauce",
        "bbq sauce",
    ),
    "milk": (
        "carton of milk",
        "milk carton",
        "milk",
    ),
    "salad_dressing": (
        "bottle of salad dressing",
        "salad dressing bottle",
        "salad dressing",
    ),
    "wine_bottle": (
        "bottle of wine",
        "wine bottle",
    ),
    "bowl": (
        "akita black bowls",
        "akita black bowl",
        "black bowls",
        "black bowl",
        "bowls",
        "bowl",
    ),
    "book": (
        "black book",
        "notebook",
        "book",
    ),
    # Generic cross-platform calibration / migration physical roles
    "red_block": (
        "red block",
        "red cube",
        "probe block",
        "probe cube",
        "block",
        "cube",
    ),
    "red_bar": (
        "red bar",
        "probe bar",
        "bar",
        "rod",
    ),
    "square_socket": ("square socket",),
    "target_zone": (
        "target zone",
        "target area",
        "target pad",
        "target spot",
        "goal zone",
    ),
    "secondary_arm": (
        "secondary arm",
        "second arm",
        "other arm",
        "receiving arm",
    ),
}

CANONICAL_ROLES = frozenset(ROLE_ALIASES)

MOVABLE_ROLES = frozenset(
    {
        "white_mug",
        "yellow_white_mug",
        "red_mug",
        "mug",
        "moka_pot",
        "alphabet_soup",
        "tomato_sauce",
        "cream_cheese",
        "butter",
        "chocolate_pudding",
        "orange_juice",
        "ketchup",
        "bbq_sauce",
        "milk",
        "salad_dressing",
        "wine_bottle",
        "bowl",
        "book",
        "plate",
        "red_block",
        "red_bar",
    }
)

FIXTURE_ROLES = frozenset(
    {
        "top_drawer",
        "middle_drawer",
        "bottom_drawer",
        "cabinet_top",
        "back_compartment",
        "caddy",
        "stove_front",
        "wine_rack",
        "microwave",
        "stove",
        "left_plate",
        "right_plate",
        "plate",
        "basket",
        "wooden_tray",
        "ramekin",
        "cookies_box",
        "table_center",
        "bowl",
        "target_zone",
        "square_socket",
        "secondary_arm",
    }
)

DRAWER_ROLES = frozenset({"top_drawer", "middle_drawer", "bottom_drawer"})
CLOSABLE_ROLES = frozenset({"top_drawer", "middle_drawer", "bottom_drawer", "microwave"})
OPENABLE_ROLES = frozenset({"top_drawer", "middle_drawer", "bottom_drawer", "microwave"})

_ALIAS_INDEX: tuple[tuple[str, str], ...] = tuple(
    sorted(
        ((alias, role) for role, aliases in ROLE_ALIASES.items() for alias in aliases),
        key=lambda item: (-len(item[0]), item[0]),
    )
)

_ROLE_SYNONYM_NORMALIZE: dict[str, str] = {
    "cookie_box": "cookies_box",
    "table_centre": "table_center",
    "tray": "wooden_tray",
    "rack": "wine_rack",
    "oven": "microwave",
    "porcelain_mug": "white_mug",
    "white_yellow_mug": "yellow_white_mug",
    "akita_black_bowl": "bowl",
    "black_bowl": "bowl",
    "black_book": "book",
    "flat_stove": "stove",
    "cream_cheese_box": "cream_cheese",
    "top_of_drawer": "cabinet_top",
    "top_of_cabinet": "cabinet_top",
    "wooden_cabinet_top": "cabinet_top",
    "wooden_cabinet": "cabinet_top",
    "white_cabinet": "cabinet_top",
    "cabinet": "cabinet_top",
    "dish": "plate",
}

_SPATIAL_SYNONYMS: dict[str, str] = {
    "next_to": "next_to",
    "beside": "next_to",
    "near": "next_to",
    "by": "next_to",
    "adjacent_to": "next_to",
    "between": "between",
    "not_between": "not_between",
    "on": "on",
    "onto": "on",
    "atop": "on",
    "on_top_of": "on",
    "in": "in",
    "inside": "in",
    "into": "in",
    "within": "in",
    "from": "from",
    "at": "from",
    "right_of": "right_of",
    "to_the_right_of": "right_of",
    "left_of": "left_of",
    "to_the_left_of": "left_of",
    "front_of": "front_of",
    "to_the_front_of": "front_of",
    "in_front_of": "front_of",
}


_RESERVED_NON_ROLES = frozenset(
    {
        "",
        "it",
        "them",
        "this",
        "that",
        "the",
        "a",
        "an",
        "and",
        "or",
        "then",
        "none",
        "null",
        "true",
        "false",
    }
)


def _normalize_role(raw: str, *, allow_unknown: bool = False) -> str:
    key = re.sub(r"[^a-z0-9_]+", "_", raw.strip().lower()).strip("_")
    if key in CANONICAL_ROLES:
        return key
    if key in _ROLE_SYNONYM_NORMALIZE:
        return _ROLE_SYNONYM_NORMALIZE[key]
    # Try space-form alias lookup
    spaced = key.replace("_", " ")
    for alias, role in _ALIAS_INDEX:
        if spaced == alias:
            return role
    if (
        allow_unknown
        and key not in _RESERVED_NON_ROLES
        and re.fullmatch(r"[a-z][a-z0-9_]{0,31}", key)
    ):
        return key
    raise InvalidProgram(f"unknown role: {raw!r}")


def _normalize_spatial_predicate(raw: str) -> str:
    key = re.sub(r"[^a-z0-9_]+", "_", raw.strip().lower()).strip("_")
    if key in _SPATIAL_SYNONYMS:
        return _SPATIAL_SYNONYMS[key]
    raise InvalidProgram(f"unknown spatial relation: {raw!r}")


def _normalize_relation(raw: str) -> str:
    pred = _normalize_spatial_predicate(raw)
    if pred in ("in", "on", "right_of", "left_of", "front_of"):
        return pred
    raise InvalidProgram(f"unsupported placement relation: {raw!r}")


# ---------------------------------------------------------------------------
# Independent Language Obligation Extractor
# ---------------------------------------------------------------------------

_NEGATION_WORDS = frozenset(
    {"not", "never", "except", "without", "instead", "neither", "dont", "cannot"}
)

_ACTION_START_RE = re.compile(
    r"\b(?:put|place|move|set|drop|transfer|store|pick|grab|take|lift|"
    r"open|close|shut|turn|activate|deactivate|switch|push|slide|hand|handover|"
    r"keep|leave|protect|preserve|wipe|clean|pour|stir|cut|slice|flip|press|pull|"
    r"twist|rotate|stack|unstack|shake|hang|plug|unplug|throw|toss|heat|cook|wash|"
    r"rinse|remove|fetch|bring|carry|hold|rest|lay|deposit|insert|load|ignite|light|start)\b"
)

_GERUND_TO_VERB: dict[str, str] = {
    "closing": "close",
    "shutting": "shut",
    "opening": "open",
    "putting": "put",
    "placing": "place",
    "moving": "move",
    "setting": "set",
    "dropping": "drop",
    "transferring": "transfer",
    "storing": "store",
    "turning": "turn",
    "switching": "switch",
    "activating": "activate",
    "deactivating": "deactivate",
    "pushing": "push",
    "sliding": "slide",
    "picking": "pick",
    "grabbing": "grab",
    "taking": "take",
    "lifting": "lift",
    "handing": "hand",
    "keeping": "keep",
    "leaving": "leave",
    "protecting": "protect",
    "preserving": "preserve",
    "wiping": "wipe",
    "cleaning": "clean",
    "pouring": "pour",
    "resting": "rest",
    "inserting": "insert",
    "stacking": "stack",
}

_PLACEMENT_VERBS = frozenset(
    {"put", "place", "move", "set", "drop", "transfer", "store", "rest", "lay", "deposit", "insert"}
)
_PUSH_VERBS = frozenset({"push", "slide"})
_PICK_VERBS = frozenset({"pick", "grab", "take", "lift"})

_ORDINAL_SPATIAL_QUALIFIERS = frozenset(
    {
        "leftmost",
        "rightmost",
        "nearest",
        "closest",
        "farthest",
        "furthest",
        "frontmost",
        "backmost",
        "innermost",
        "outermost",
        "uppermost",
        "lowermost",
        "highest",
        "lowest",
        "largest",
        "biggest",
        "smallest",
        "tallest",
        "shortest",
        "widest",
        "narrowest",
        "other",
        "another",
        "remaining",
        "second",
        "third",
        "left",
        "right",
        "rear",
        "front",
    }
)

_COLOR_VISUAL_QUALIFIERS = frozenset(
    {
        "blue",
        "green",
        "purple",
        "pink",
        "brown",
        "cyan",
        "teal",
        "violet",
        "magenta",
        "maroon",
        "navy",
        "silver",
        "gold",
        "golden",
        "grey",
        "gray",
        "beige",
        "tan",
        "orange",
        "red",
        "white",
        "yellow",
        "black",
        "striped",
        "spotted",
        "transparent",
        "metallic",
        "metal",
        "glass",
        "plastic",
        "wooden",
        "wood",
        "ceramic",
        "porcelain",
        "tiny",
        "huge",
        "large",
        "big",
        "small",
        "tall",
        "short",
        "wide",
        "narrow",
        "heavy",
        "light",
        "empty",
        "full",
        "dirty",
        "clean",
        "broken",
        "dark",
        "bright",
    }
)

_QUALIFIER_WORDS = _ORDINAL_SPATIAL_QUALIFIERS | _COLOR_VISUAL_QUALIFIERS
_GROUNDED_QUALIFIERS = frozenset({"leftmost", "rightmost"})

# Inherent synonym attributes of canonical roles: ONLY normalizable when NOT distinguishing
# multiple instances of the same noun class in the instruction! Never stripped globally.
_INHERENT_ROLE_ATTRIBUTES: dict[str, frozenset[str]] = {
    "white_mug": frozenset({"porcelain", "white", "ceramic"}),
    "yellow_white_mug": frozenset({"yellow", "white"}),
    "red_mug": frozenset({"red"}),
    "bowl": frozenset({"black", "akita_black"}),
    "book": frozenset({"black"}),
    "ramekin": frozenset({"porcelain"}),
}

_CONTRASTIVE_NOUN_FAMILIES: dict[str, tuple[str, ...]] = {
    "bowl": ("bowl", "bowls"),
    "mug": ("mug", "mugs", "cup", "cups"),
    "book": ("book", "books"),
    "ramekin": ("ramekin", "ramekins"),
    "plate": ("plate", "plates", "dish", "dishes"),
}

_CONDITIONAL_MARKER_RE = re.compile(
    r"\b(?:only if|unless|provided that|as long as|in case|whenever|if|when)\b"
)


def _detect_contrastive_families(clean_text: str) -> dict[str, set[str]]:
    """Detect noun families where color/material modifiers distinguish >=2 instances in the instruction.

    Each noun mention contributes ONE modifier set (so 'porcelain white mug' alone is 1 mention,
    not 2 conflicting colors). Standard LIBERO canonical mug pairs ('porcelain white mug' +
    'yellow and white mug') are distinguished by their canonical color roles rather than 'porcelain',
    whereas 'porcelain mug' + 'glass mug' or 'black bowl' + 'white bowl' genuinely contrast attributes
    and MUST preserve 'porcelain' / 'black'.
    """
    tokens = clean_text.split()
    mentions_by_fam: dict[str, list[frozenset[str]]] = {}
    noun_to_family: dict[str, str] = {
        noun: fam for fam, nouns in _CONTRASTIVE_NOUN_FAMILIES.items() for noun in nouns
    }
    for idx, tok in enumerate(tokens):
        fam = noun_to_family.get(tok)
        if fam is None:
            continue
        mods: list[str] = []
        for back in range(1, 5):
            if idx - back < 0:
                break
            prev = tokens[idx - back]
            if prev in _COLOR_VISUAL_QUALIFIERS:
                mods.append(prev)
            elif prev in ("and", "akita", "coffee"):
                continue
            else:
                break
        if mods:
            mentions_by_fam.setdefault(fam, []).append(frozenset(mods))

    canonical_mug_colors = frozenset({"white", "yellow", "red", "porcelain"})
    contrastive: dict[str, set[str]] = {}
    for fam, mod_sets in mentions_by_fam.items():
        unique_sets = set(mod_sets)
        if len(unique_sets) < 2:
            continue
        union_mods = set().union(*unique_sets)
        if fam == "mug":
            # Only treat mugs as attribute-contrastive if a non-canonical material/color appears
            # (e.g. 'glass', 'ceramic', 'metal', 'blue') OR two mentions differ ONLY by material (e.g. porcelain vs ceramic)
            non_canonical = union_mods - canonical_mug_colors
            if non_canonical:
                contrastive[fam] = union_mods
        else:
            contrastive[fam] = union_mods
    return contrastive


def _extract_conditional_clauses(
    clean_with_commas: str,
) -> tuple[str, list[TaskCondition]]:
    """Extract leading or trailing conditional clauses ('only if', 'unless', 'if', 'when', 'provided that').

    Returns (remaining_action_text, extracted_conditions). Never silently drops conditions.
    """
    raw = clean_with_commas.strip()
    conditions: list[TaskCondition] = []

    def _parse_cond_body(polarity: str, cond_body: str, raw_span: str) -> TaskCondition:
        body = _clean_text(cond_body)
        # Supported grounded condition: "<specific drawer/microwave> is [not] open/closed"
        m_state = re.fullmatch(r"(?:the\s+)?(.+?)\s+is\s+(not\s+)?(open|opened|closed|shut)", body)
        if m_state:
            subj_phrase = m_state.group(1).strip()
            inner_neg = bool(m_state.group(2))
            state_word = m_state.group(3)
            mentions = _find_role_mentions(subj_phrase)
            if len(mentions) == 1 and mentions[0][2] in OPENABLE_ROLES:
                role = mentions[0][2]
                pred = "is_open" if state_word in ("open", "opened") else "is_closed"
                negated = inner_neg
                if polarity == "unless":
                    negated = not negated
                expr = ConditionExpr(pred, (role,), negated=negated)
                return TaskCondition(
                    polarity=polarity,
                    raw_text=raw_span,
                    expected_condition=expr,
                    supported=True,
                )
            # e.g. "the drawer is open" without specifying top/middle/bottom -> ambiguous referent!
            return TaskCondition(
                polarity=polarity,
                raw_text=raw_span,
                expected_condition=None,
                supported=False,
                reason=f"ambiguous or ungrounded conditional subject {subj_phrase!r} in {raw_span!r}",
            )
        return TaskCondition(
            polarity=polarity,
            raw_text=raw_span,
            expected_condition=None,
            supported=False,
            reason=f"unsupported conditional predicate in {raw_span!r}",
        )

    # 1. Trailing conditional markers: "<actions> only if|unless|provided that|if|when <cond>"
    m_trail = re.search(
        r"(?:,\s*)?\b(only if|unless|provided that|as long as|in case|whenever|if|when)\b\s+(.+)$",
        raw,
    )
    if m_trail and m_trail.start() > 0:
        marker = m_trail.group(1)
        polarity = "only_if" if marker == "only if" else ("unless" if marker == "unless" else "if")
        cond_body = m_trail.group(2).strip(" ,")
        main_part = raw[: m_trail.start()].strip(" ,")
        conditions.append(_parse_cond_body(polarity, cond_body, f"{marker} {cond_body}"))
        return main_part, conditions

    # 2. Leading conditional markers: "if|unless|only if|when <cond> , <actions>"
    m_lead = re.match(
        r"^(only if|unless|provided that|as long as|in case|whenever|if|when)\s+([^,]+),\s*(.+)$",
        raw,
    )
    if m_lead:
        marker = m_lead.group(1)
        polarity = "only_if" if marker == "only if" else ("unless" if marker == "unless" else "if")
        cond_body = m_lead.group(2).strip()
        main_part = m_lead.group(3).strip()
        conditions.append(_parse_cond_body(polarity, cond_body, f"{marker} {cond_body}"))
        return main_part, conditions

    return raw, conditions

_MANNER_ADVERBS = frozenset(
    {
        "carefully",
        "gently",
        "slowly",
        "neatly",
        "safely",
        "firmly",
        "directly",
        "upright",
        "straight",
        "completely",
        "fully",
        "tightly",
        "still",
        "untouched",
        "stationary",
    }
)

_PROTECTION_VERBS = frozenset(
    {"moving", "touching", "disturbing", "knocking", "tipping", "dropping", "hitting", "bumping",
     "move", "touch", "disturb", "knock", "tip", "drop", "hit", "bump"}
)

_CARDINAL_WORDS: dict[str, int] = {
    "one": 1,
    "1": 1,
    "two": 2,
    "2": 2,
    "both": 2,
    "three": 3,
    "3": 3,
    "four": 4,
    "4": 4,
    "five": 5,
    "5": 5,
    "six": 6,
    "6": 6,
}

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "to",
        "up",
        "down",
        "all",
        "both",
        "each",
        "every",
        "please",
        "now",
        "first",
        "then",
        "and",
        "over",
        "this",
        "that",
        "these",
        "those",
        "my",
        "its",
        "some",
        "just",
        "also",
    }
)


def _clean_text(instruction: str) -> str:
    text = instruction.lower().replace("'", "")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _clean_text_with_commas(instruction: str) -> str:
    text = instruction.lower().replace("'", "").replace(";", ",")
    tokens = re.findall(r"[a-z0-9]+|,", text)
    return " ".join(tokens)


def _find_role_mentions(fragment: str) -> list[tuple[int, int, str, str]]:
    """Non-overlapping longest-match role spans inside a normalized fragment."""
    padded = f" {fragment} "
    occupied = [False] * len(padded)
    hits: list[tuple[int, int, str, str]] = []
    for alias, role in _ALIAS_INDEX:
        needle = f" {alias} "
        start = 0
        while True:
            idx = padded.find(needle, start)
            if idx < 0:
                break
            span_start = idx + 1
            span_end = idx + 1 + len(alias)
            if not any(occupied[span_start:span_end]):
                for pos in range(span_start, span_end):
                    occupied[pos] = True
                hits.append((span_start - 1, span_end - 1, role, alias))
            start = idx + 1
    hits.sort(key=lambda item: item[0])
    return hits


def _and_positions_outside_spans(fragment: str) -> list[tuple[int, int]]:
    """Find character (start, end) spans of ' and ' that lie outside role aliases & between..and."""
    role_spans = [(s, e) for s, e, _, _ in _find_role_mentions(fragment)]
    # Protect 'between ... and ...' pairs
    between_spans: list[tuple[int, int]] = []
    for m in re.finditer(r"\bbetween\b", fragment):
        m_and = re.search(r"\band\b", fragment[m.end() :])
        if m_and:
            between_spans.append((m.start(), m.end() + m_and.end()))
    positions: list[tuple[int, int]] = []
    for m in re.finditer(r"\band\b", fragment):
        s, e = m.start(), m.end()
        if any(rs <= s and e <= re_ for rs, re_ in role_spans):
            continue
        if any(bs <= s and e <= be for bs, be in between_spans):
            continue
        positions.append((s, e))
    return positions


def _expand_gapped_clause(connector: str, clause: str) -> list[tuple[str, str]]:
    """Expand verb-gapped coordinated placement/push clauses.

    Example: 'put the white mug on the left plate and the yellow and white mug on the right plate'
    -> [('','put the white mug on the left plate'), ('and','put the yellow and white mug on the right plate')]
    """
    tokens = clause.split()
    if len(tokens) < 6:
        return [(connector, clause)]
    lead_idx = 1 if tokens[0] in ("first", "please", "now") and len(tokens) > 2 else 0
    lead_verb = tokens[lead_idx]
    if lead_verb not in (_PLACEMENT_VERBS | _PUSH_VERBS):
        return [(connector, clause)]

    for s, e in _and_positions_outside_spans(clause):
        left_part = clause[:s].strip()
        right_part = clause[e:].strip()
        if not left_part or not right_part:
            continue
        # Only split when BOTH sides are complete subject + target-prep + destination clauses
        left_split = _split_target_prep(left_part)
        right_split = _split_target_prep(right_part)
        if left_split is None or right_split is None:
            continue
        # Ensure the left side actually has a subject before its target preposition
        l_body = re.sub(
            r"^(?:(?:first|please|now)\s+)?(?:put|place|move|set|drop|transfer|store|push|slide)\s+",
            "",
            left_split[0],
        ).strip()
        r_subj = right_split[0].strip()
        if not l_body or not r_subj:
            continue
        # Guard against splitting a single subject's spatial modifier like
        # "put the bowl on the stove and on the plate" -> right_split[0] would be empty anyway.
        left_has_entity = bool(_find_role_mentions(l_body)) or bool(_residual_unknown_slug(l_body))
        right_has_entity = bool(_find_role_mentions(r_subj)) or bool(_residual_unknown_slug(r_subj))
        if left_has_entity and right_has_entity:
            return [(connector, left_part), *_expand_gapped_clause("and", f"{lead_verb} {right_part}")]
    return [(connector, clause)]


def _normalize_leading_gerund(clause: str) -> str:
    tokens = clause.split()
    if not tokens:
        return clause
    if tokens[0] in _GERUND_TO_VERB:
        return " ".join([_GERUND_TO_VERB[tokens[0]], *tokens[1:]])
    return clause


def _split_clauses(text: str) -> list[tuple[str, str]]:
    """Split on clause conjunctions, temporal markers ('before'), protection clauses, and gapping.

    Preserves compound noun modifiers ('yellow and white mug'), binary spatial
    prepositions ('between the plate and the ramekin'), and coordinated objects
    ('both the alphabet soup and the cream cheese box').
    """
    tokens = text.split()
    if not tokens:
        return []

    # Handle leading temporal inversion: "before closing the top drawer , put the bowl on the plate"
    if tokens[0] == "before" and "," in tokens:
        comma_idx = tokens.index(",")
        first_raw = " ".join(tokens[1:comma_idx]).strip()
        second_raw = " ".join(tokens[comma_idx + 1 :]).strip()
        if first_raw and second_raw:
            first_norm = _normalize_leading_gerund(re.sub(r"^you\s+", "", first_raw))
            later = _split_clauses(first_norm)
            earlier = _split_clauses(second_raw)
            if earlier and later:
                reordered = list(earlier)
                first_later_conn, first_later_cl = later[0]
                reordered.append(("before", first_later_cl))
                reordered.extend(later[1:])
                return reordered

    clauses: list[tuple[str, str]] = []
    start = 0
    connector = ""
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # 1. Temporal "before <gerund|verb>" mid-sentence
        if tok == "before" and i > start:
            next_idx = i + 1
            if next_idx < len(tokens) and tokens[next_idx] == "you":
                next_idx += 1
            if next_idx < len(tokens) and (
                tokens[next_idx] in _GERUND_TO_VERB or _ACTION_START_RE.fullmatch(tokens[next_idx])
            ):
                chunk = " ".join(t for t in tokens[start:i] if t != ",")
                if chunk:
                    clauses.append((connector, chunk))
                connector = "before"
                start = next_idx
                i = next_idx
                continue

        # 2. Continuous protection clauses: "without moving X", "while keeping X still"
        if tok == "without" and i > start and i + 1 < len(tokens) and tokens[i + 1] in _PROTECTION_VERBS:
            chunk = " ".join(t for t in tokens[start:i] if t != ",")
            if chunk:
                clauses.append((connector, chunk))
            connector = "protect"
            start = i
            i += 1
            continue
        if tok == "while" and i > start and i + 1 < len(tokens) and (
            tokens[i + 1] in ("keeping", "leaving", "protecting", "preserving")
        ):
            chunk = " ".join(t for t in tokens[start:i] if t != ",")
            if chunk:
                clauses.append((connector, chunk))
            connector = "protect"
            start = i + 1
            i += 1
            continue

        # 3. Conjunctions "and", "then", "," followed by action verb or "do not <protect_verb>"
        if tok in ("and", "then", ",") and i > start:
            next_idx = i + 1
            link = "and" if tok == "," else tok
            while next_idx < len(tokens) and tokens[next_idx] in (",", "and", "then"):
                if tokens[next_idx] == "then":
                    link = "then"
                next_idx += 1
            # Handle "and do not move/touch/disturb X" / "and dont move X" as protection clause
            if (
                next_idx + 2 < len(tokens)
                and tokens[next_idx] == "do"
                and tokens[next_idx + 1] == "not"
                and tokens[next_idx + 2] in _PROTECTION_VERBS
            ) or (
                next_idx + 1 < len(tokens)
                and tokens[next_idx] == "dont"
                and tokens[next_idx + 1] in _PROTECTION_VERBS
            ):
                chunk = " ".join(t for t in tokens[start:i] if t != ",")
                if chunk:
                    clauses.append((connector, chunk))
                connector = "protect"
                start = next_idx
                i = next_idx
                continue

            if next_idx < len(tokens) and (
                _ACTION_START_RE.fullmatch(tokens[next_idx]) or tokens[next_idx] in _GERUND_TO_VERB
            ):
                prev_window = " ".join(tokens[max(start, i - 4) : i])
                if "between" not in prev_window:
                    chunk = " ".join(t for t in tokens[start:i] if t != ",")
                    if chunk:
                        clauses.append((connector, chunk))
                    connector = link
                    start = next_idx
                    i = next_idx
                    continue
        i += 1
    tail = " ".join(t for t in tokens[start:] if t != ",")
    if tail:
        clauses.append((connector, tail))

    expanded: list[tuple[str, str]] = []
    for conn, cl in clauses:
        norm_cl = _normalize_leading_gerund(cl) if conn != "protect" else cl
        expanded.extend(_expand_gapped_clause(conn, norm_cl))
    return expanded


def _parse_spatial_modifier(
    tail: str,
) -> tuple[SpatialRef | None, int]:
    """Parse a spatial modifier immediately attached to a source object noun phrase.

    Returns (SpatialRef | None, consumed_end_index).
    """
    stripped = tail.lstrip()
    lead_pad = len(tail) - len(stripped)
    patterns: tuple[tuple[str, str], ...] = (
        (r"^not between\s+(?:the\s+)?(.+?)\s+and\s+(?:the\s+)?(.+)$", "not_between"),
        (r"^between\s+(?:the\s+)?(.+?)\s+and\s+(?:the\s+)?(.+)$", "between"),
        (r"^(?:next to|beside|near|adjacent to|by)\s+(?:the\s+)?(.+)$", "next_to"),
        (r"^(?:to the right of|right of)\s+(?:the\s+)?(.+)$", "right_of"),
        (r"^(?:to the left of|left of)\s+(?:the\s+)?(.+)$", "left_of"),
        (r"^(?:in front of|to the front of)\s+(?:the\s+)?(.+)$", "front_of"),
        (r"^(?:inside|in|into|within)\s+(?:the\s+)?(.+)$", "in"),
        (r"^(?:on top of|onto|on|atop)\s+(?:the\s+)?(.+)$", "on"),
        (r"^(?:from|at)\s+(?:the\s+)?(.+)$", "from"),
    )
    for regex, pred in patterns:
        match = re.match(regex, stripped)
        if not match:
            continue
        if pred in ("between", "not_between"):
            left_hits = _find_role_mentions(match.group(1))
            right_hits = _find_role_mentions(match.group(2))
            if left_hits and right_hits:
                anchors = tuple(sorted((left_hits[0][2], right_hits[0][2])))
                return SpatialRef(pred, anchors), len(tail)
        else:
            hits = _find_role_mentions(match.group(1))
            if hits:
                anchor = hits[0][2]
                # Preserve exact surface vs interior distinction:
                # "on the wooden cabinet" -> cabinet_top; "in the top layer of the wooden cabinet" -> top_drawer
                if pred == "on" and anchor == "top_drawer":
                    # Wait: "on the top of the drawer" already matched cabinet_top;
                    # if someone wrote "on top of the top drawer", keep anchor.
                    pass
                return SpatialRef(pred, (anchor,)), lead_pad + match.start(1) + hits[0][1]
    return None, 0


def _unresolved_receiver(phrase: str, mentions: list[tuple[int, int, str, str]]) -> bool:
    # A receiver anchored to another instance needs a physical selector. The
    # current executors support named sides, but not arbitrary receiver anchors.
    if len(mentions) > 1 or any(
        token.isdigit() or token in _CARDINAL_WORDS or token in ("first", "number")
        for token in phrase.split()
    ):
        return True
    tail = phrase[mentions[0][1]:].strip() if mentions else phrase
    return bool(re.search(r"\b(next to|near|beside|adjacent to|by|between|behind)\b", tail))


def _split_target_prep(clause: str) -> tuple[str, str, str] | None:
    """Split a placement clause into (subject_part, relation, target_part).

    Uses the LAST valid target preposition so source spatial modifiers like
    'the black bowl on the stove' in 'put the black bowl on the stove on the plate'
    stay attached to the subject while the final 'on the plate' becomes the destination.
    """
    # Order matters: multi-word prepositions first.
    prep_patterns = (
        (r"\bto the right of\b", "right_of"),
        (r"\bright of\b", "right_of"),
        (r"\bto the left of\b", "left_of"),
        (r"\bleft of\b", "left_of"),
        (r"\bto the front of\b", "front_of"),
        (r"\bin front of\b", "front_of"),
        (r"\bon the top of\b", "on"),
        (r"\bon top of\b", "on"),
        (r"\batop\b", "on"),
        (r"\binside of\b", "in"),
        (r"\binside\b", "in"),
        (r"\binto\b", "in"),
        (r"\bonto\b", "on"),
        (r"\bin\b", "in"),
        (r"\bon\b", "on"),
    )
    candidates: list[tuple[int, int, str]] = []
    for regex, rel in prep_patterns:
        for m in re.finditer(regex, clause):
            # Ignore 'on' inside 'turn on' or 'switch on'
            prefix = clause[: m.start()].rstrip()
            if rel == "on" and re.search(r"\b(?:turn|switch)$", prefix):
                continue
            # Ignore 'on' inside 'plate on the left' / 'dish on the right' (not 'on the left plate')
            suffix = clause[m.end() :].lstrip()
            if rel == "on" and re.match(r"^the\s+(?:left|right)(?:\s*$|\s+(?:and|then)\b)", suffix):
                continue
            candidates.append((m.start(), m.end(), rel))

    # Remove overlapping shorter matches (e.g. 'on' inside 'on top of' or 'on the top of')
    filtered: list[tuple[int, int, str]] = []
    for start, end, rel in sorted(candidates, key=lambda x: (x[0], -(x[1] - x[0]))):
        if any(s <= start and end <= e for s, e, _ in filtered):
            continue
        filtered.append((start, end, rel))

    # Pick the rightmost preposition whose right side contains a target role or pronoun ('it'/'inside')
    for start, end, rel in reversed(filtered):
        left = clause[:start].strip()
        right = clause[end:].strip()
        # Preserve compound target phrases like "top of the drawer" -> cabinet_top
        # and "front of the stove" -> stove_front.
        matched_text = clause[start:end]
        if matched_text in ("on the top of", "on top of"):
            right = "top of " + right
        elif matched_text in ("to the front of", "in front of"):
            right = "front of " + right
        if not left:
            continue
        has_target = (
            bool(_find_role_mentions(right))
            or bool(re.search(r"\b(?:it|them)\b", right))
            or (rel == "in" and not right)
            or bool(_residual_unknown_slug(right))
        )
        if has_target:
            return left, rel, right
    return None


def _residual_unknown_slug(fragment: str) -> str | None:
    """Extract a normalized content-noun slug when no known role alias matched."""
    cleaned = [
        tok
        for tok in fragment.split()
        if tok not in _STOPWORDS
        and tok not in _CARDINAL_WORDS
        and tok not in _RESERVED_NON_ROLES
        and tok not in ("in", "on", "into", "onto", "inside", "from", "at", "by", "near", "beside")
    ]
    if not cleaned:
        return None
    slug = "_".join(cleaned)
    if re.fullmatch(r"[a-z][a-z0-9_]{0,31}", slug):
        return slug
    return None


def _split_coordinated_phrases(text: str) -> list[str]:
    """Split coordinated noun phrases on 'and' outside alias spans and 'between..and'."""
    splits = _and_positions_outside_spans(text)
    if not splits:
        return [text.strip()] if text.strip() else []
    parts: list[str] = []
    prev = 0
    for s, e in splits:
        chunk = text[prev:s].strip()
        if chunk:
            parts.append(chunk)
        prev = e
    tail = text[prev:].strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_count_prefix(phrase: str, *, allow_both: bool) -> int:
    tokens = phrase.split()
    for tok in tokens[:3]:
        if tok in _CARDINAL_WORDS:
            if tok == "both" and not allow_both:
                continue
            return _CARDINAL_WORDS[tok]
    return 1


def _extract_unconsumed_qualifiers(
    fragment: str, consumed_spans: list[tuple[int, int]]
) -> tuple[tuple[str, ...], list[str]]:
    """Return (qualifiers, unexplained_content_tokens) outside matched role/spatial spans."""
    chars = list(fragment)
    for s, e in consumed_spans:
        for idx in range(max(0, s), min(len(chars), e)):
            chars[idx] = " "
    residual = "".join(chars)
    qualifiers: list[str] = []
    unexplained: list[str] = []
    ignorable = (
        _STOPWORDS
        | _CARDINAL_WORDS.keys()
        | _RESERVED_NON_ROLES
        | _MANNER_ADVERBS
        | {"in", "on", "into", "onto", "inside", "from", "at", "by", "near", "beside", "between", "atop", "within"}
    )
    for tok in residual.split():
        if tok in ignorable:
            continue
        if tok in _QUALIFIER_WORDS:
            if tok not in qualifiers:
                qualifiers.append(tok)
        else:
            unexplained.append(tok)
    return tuple(sorted(qualifiers)), unexplained


def _extract_subject_entities(
    subject_text: str,
    last_movables: list[EntityRef],
    unknown_roles: list[str] | None = None,
    unexplained_tokens: list[str] | None = None,
) -> list[EntityRef]:
    """Extract subject EntityRefs preserving counts, plural 'them', qualifiers, unknown roles, and spatial refs."""
    phrases = _split_coordinated_phrases(subject_text)
    if not phrases:
        return []

    entities: list[EntityRef] = []
    correlative_both = len(phrases) > 1
    for part in phrases:
        mentions = _find_role_mentions(part)
        if not mentions:
            if re.search(r"\bthem\b", part) or part.strip() in ("both", "both of them", "all", "all of them"):
                if last_movables:
                    entities.extend(last_movables)
                    continue
            if re.search(r"\bit\b", part) and last_movables:
                entities.append(last_movables[-1])
                continue
            slug = _residual_unknown_slug(part)
            if slug:
                count = _extract_count_prefix(part, allow_both=not correlative_both)
                if unknown_roles is not None and slug not in unknown_roles:
                    unknown_roles.append(slug)
                if count > 1:
                    entities.extend(EntityRef(slug, instance_slot=k) for k in range(1, count + 1))
                else:
                    entities.append(EntityRef(slug))
            continue

        # Count the subject before consuming its spatial reference.
        first_start, first_end, first_role, _ = mentions[0]
        count = _extract_count_prefix(part[:first_start], allow_both=not correlative_both)
        after_first = part[first_end:].strip()
        if after_first and re.match(
            r"^(?:not between|between|next to|beside|near|adjacent to|by|on|onto|in|inside|from|at|to the right of|to the left of)\b",
            after_first,
        ):
            spatial_ref, consumed_tail = _parse_spatial_modifier(after_first)
            if spatial_ref is not None:
                # Preserve any qualifiers BEFORE the first mention (e.g. "leftmost bowl on the table")
                quals, unexp = _extract_unconsumed_qualifiers(
                    part, [(first_start, first_end + (len(part[first_end:]) - len(after_first)) + consumed_tail)]
                )
                if unexplained_tokens is not None:
                    unexplained_tokens.extend(unexp)
                entities.extend(
                    EntityRef(first_role, instance_slot=i if count > 1 else None,
                              spatial_ref=spatial_ref, qualifiers=quals)
                    for i in range(1, count + 1)
                )
                continue

        consumed = [(s, e) for s, e, _, _ in mentions]
        quals, unexp = _extract_unconsumed_qualifiers(part, consumed)
        if unexplained_tokens is not None:
            unexplained_tokens.extend(unexp)
        if len(mentions) == 1:
            if count > 1:
                entities.extend(
                    EntityRef(first_role, instance_slot=k, qualifiers=quals)
                    for k in range(1, count + 1)
                )
            else:
                entities.append(EntityRef(first_role, qualifiers=quals))
        else:
            entities.extend(EntityRef(role, qualifiers=quals) for _, _, role, _ in mentions)
    return entities


def _extract_fixture_targets(
    body: str,
    last_fixtures: list[EntityRef],
    unknown_roles: list[str],
    unexplained_tokens: list[str] | None = None,
) -> list[EntityRef]:
    """Extract one or more coordinated fixture targets preserving qualifiers and plural 'them'."""
    # Expand shorthand like "the top and bottom drawers" -> "the top drawer and the bottom drawer"
    expanded = re.sub(
        r"\b(top|upper|middle|bottom|lower)\s+and\s+(top|upper|middle|bottom|lower)\s+(?:drawers?|layers?)\b",
        r"\1 drawer and \2 drawer",
        body,
    )
    phrases = _split_coordinated_phrases(expanded)
    targets: list[EntityRef] = []
    for part in phrases:
        mentions = _find_role_mentions(part)
        if mentions:
            consumed = [(s, e) for s, e, _, _ in mentions]
            quals, unexp = _extract_unconsumed_qualifiers(part, consumed)
            if unexplained_tokens is not None:
                unexplained_tokens.extend(unexp)
            targets.extend(EntityRef(role, qualifiers=quals) for _, _, role, _ in mentions)
        elif re.search(r"\bthem\b", part) and last_fixtures:
            targets.extend(last_fixtures)
        elif re.search(r"\bit\b", part) and last_fixtures:
            targets.append(last_fixtures[-1])
        else:
            slug = _residual_unknown_slug(part)
            if slug:
                if slug not in unknown_roles:
                    unknown_roles.append(slug)
                targets.append(EntityRef(slug))
    return targets


def _pick_consumed_by_next(next_clause: tuple[str, str] | None, picked: list[EntityRef]) -> bool:
    """Return True if a 'pick up X [and Y]' clause is the lead-in for an immediately following 'place it/them ...'."""
    if next_clause is None or not picked:
        return False
    _, clause = next_clause
    tokens = clause.split()
    if not tokens:
        return False
    verb = tokens[0]
    if verb in ("first", "please", "now") and len(tokens) > 1:
        verb = tokens[1]
    if verb not in (_PLACEMENT_VERBS | _PUSH_VERBS):
        return False
    split = _split_target_prep(clause)
    if split is None:
        return False
    left_body = re.sub(
        r"^(?:(?:first|please|now)\s+)?(?:put|place|move|set|drop|transfer|store|rest|lay|deposit|insert|push|slide)\s+",
        "",
        split[0],
    ).strip()
    if len(picked) == 1:
        if re.search(r"\b(?:it|them)\b", left_body) and not _find_role_mentions(left_body):
            return True
        next_mentions = _find_role_mentions(left_body)
        return len(next_mentions) == 1 and next_mentions[0][2] == picked[0].role
    # Plural pick lead-in: "pick up the butter and the milk and place them in the basket"
    return not _find_role_mentions(left_body) and bool(
        re.search(r"\bthem\b", left_body)
        or left_body in ("both", "both of them", "all", "all of them")
    )


def _is_pure_protection_clause(connector: str, clause: str) -> bool:
    if connector == "protect":
        return True
    toks = clause.split()
    if not toks:
        return False
    if toks[0] == "without" and len(toks) > 1 and toks[1] in _PROTECTION_VERBS:
        return True
    if toks[0] in ("protect", "preserve"):
        return True
    return toks[0] in ("keep", "leave") and any(
        w in toks[1:] for w in ("still", "untouched", "stationary", "upright", "place")
    )


def extract_obligations(instruction: str) -> TaskObligation:
    """Independently parse public language into structured physical task obligations."""
    text = _clean_text(instruction)
    words = set(text.split())
    if not words:
        return TaskObligation(instruction, (), status="ambiguous", reason="empty instruction")
    # Numbered scene instances require a public numbering convention. Cardinal
    # counts before nouns are different from IDs, including in protection clauses.
    if (re.search(r"#\s*\d", instruction)
            or any(re.match(r"\s+(?:number\s+|no\s+)?(?:\d+|one|two|three|four|five|six)\b",
                            text[end:]) for _, end, _, _ in _find_role_mentions(text))
            or any(token.isdigit() and token not in _CARDINAL_WORDS for token in words)):
        return TaskObligation(instruction, (), status="unsupported_scope",
                              reason="unresolved instance number or unsupported quantity")
    if "after" in words:
        return TaskObligation(
            instruction,
            (),
            status="unsupported_scope",
            reason="reversed 'after' temporal ordering is unsupported",
        )

    contrastive_families = _detect_contrastive_families(text)
    clean_commas = _clean_text_with_commas(instruction)
    action_text, extracted_conditions = _extract_conditional_clauses(clean_commas)
    # Catch any residual conditional marker that did not match leading/trailing patterns
    if not extracted_conditions and _CONDITIONAL_MARKER_RE.search(_clean_text(action_text)):
        return TaskObligation(
            instruction,
            (),
            status="unsupported_scope",
            reason=f"unparsed conditional constraint in instruction: {instruction!r}",
        )

    # Preserve unsupported/ambiguous conditions explicitly rather than silently dropping them
    unsupported_conds = [c for c in extracted_conditions if not c.supported]
    if unsupported_conds:
        c0 = unsupported_conds[0]
        st = "ambiguous" if "ambiguous" in c0.reason else "unsupported_scope"
        return TaskObligation(
            instruction,
            (),
            status=st,
            reason=c0.reason,
            conditions=tuple(extracted_conditions),
        )

    action_words = set(_clean_text(action_text).split())
    ordered = bool(action_words & {"then", "first", "before"})
    clauses = _split_clauses(action_text)

    # Only a complete binary source modifier may negate a spatial relation.
    # Keep action negations and unparsed exclusions outside this exception.
    non_protect_words: set[str] = set()
    for conn, cl in clauses:
        if not _is_pure_protection_clause(conn, cl):
            checked = cl
            match = re.fullmatch(
                r"((?:pick up|pick|take|lift|grab) (?:the )?(?:akita )?(?:black )?bowl) not between "
                r"(?:the )?(plate|ramekin) and (?:the )?(plate|ramekin)", cl,
            )
            if match and match[2] != match[3]:
                checked = cl.replace(" not between ", " between ")
            non_protect_words.update(checked.split())
    if non_protect_words & _NEGATION_WORDS:
        return TaskObligation(
            instruction,
            (),
            status="unsupported_scope",
            reason="negative or exclusive scope requires explicit handling",
            conditions=tuple(extracted_conditions),
        )

    # In "take X and place on Y", the second verb inherits the single picked object.
    for i in range(1, len(clauses)):
        conn, clause = clauses[i]
        verb, _, rest = clause.partition(" ")
        previous = clauses[i-1][1]
        if (conn in ("and", "then") and previous.split()[0] in _PICK_VERBS
                and verb in _PLACEMENT_VERBS and (split := _split_target_prep(clause))
                and split[0] == verb):
            subject = re.sub(r"^(?:pick up|pick|grab|take|lift)\s+", "", previous)
            if len(_extract_subject_entities(subject, [])) == 1:
                clauses[i] = conn, f"{verb} it {rest}"

    active_condition = extracted_conditions[0].expected_condition if extracted_conditions else None

    def _preserve_contrastive_entity(ent: EntityRef, source_fragment: str) -> EntityRef:
        """Preserve 'black' / 'porcelain' when the instruction contrasts instances of the same noun family."""
        frag_words = set(_clean_text(source_fragment).split())
        if ent.role == "bowl" and "bowl" in contrastive_families:
            if "black" in frag_words and "black" not in ent.qualifiers:
                return EntityRef(
                    ent.role,
                    instance_slot=ent.instance_slot,
                    spatial_ref=ent.spatial_ref,
                    qualifiers=tuple(sorted((*ent.qualifiers, "black"))),
                )
        if ent.role == "book" and "book" in contrastive_families:
            if "black" in frag_words and "black" not in ent.qualifiers:
                return EntityRef(
                    ent.role,
                    instance_slot=ent.instance_slot,
                    spatial_ref=ent.spatial_ref,
                    qualifiers=tuple(sorted((*ent.qualifiers, "black"))),
                )
        if ent.role == "white_mug" and "mug" in contrastive_families:
            mug_mods = contrastive_families["mug"]
            # If instruction contrasts 'porcelain mug' with e.g. 'glass mug' / 'ceramic mug'
            if "porcelain" in frag_words and bool(mug_mods - {"porcelain", "white", "yellow_white", "red"}):
                return EntityRef(
                    "mug",
                    instance_slot=ent.instance_slot,
                    spatial_ref=ent.spatial_ref,
                    qualifiers=tuple(sorted((*ent.qualifiers, "porcelain"))),
                )
        return ent

    goals: list[GoalSpec] = []
    causal_edges: list[tuple[str, str]] = []
    unknown_roles: list[str] = []
    unexplained_tokens: list[str] = []
    clause_spans: list[dict[str, Any]] = []
    protect_items: list[str] = ["established placements", "uninvolved objects"]
    protected_roles: set[str] = set()
    last_movables: list[EntityRef] = []
    last_fixtures: list[EntityRef] = []
    opened_goals: dict[str, int] = {}
    kept_open: set[str] = set()
    placed_into: dict[str, list[str]] = {}
    turn_on_indices: list[int] = []

    for clause_idx, (connector, raw_clause) in enumerate(clauses):
        clause = raw_clause
        prev_goal_count = len(goals)
        if connector in ("then", "before"):
            ordered = True
        tokens = clause.split()
        if not tokens:
            continue

        # -1. Continuous protection clauses ("without moving X", "keep X still", "do not disturb X", "protect X")
        if _is_pure_protection_clause(connector, clause):
            # "while keeping the top drawer open" -> keep_open goal
            if tokens[0] in ("keeping", "keep", "leaving", "leave") and "open" in tokens[1:]:
                body = re.sub(r"^(?:keeping|keep|leaving|leave)\s+", "", clause)
                body = re.sub(r"\bopen\b", "", body).strip()
                targets = _extract_fixture_targets(body, last_fixtures, unknown_roles, unexplained_tokens)
                if not targets:
                    return TaskObligation(
                        instruction, (), status="ambiguous", reason=f"unresolved keep-open target: {clause!r}"
                    )
                for target in targets:
                    kept_open.add(target.role)
                    if target.role not in opened_goals:
                        opened_goals[target.role] = len(goals)
                        goals.append(
                            GoalSpec("open", target, None, "open", "maintain", evidence_span=clause)
                        )
                    last_fixtures = targets
                clause_spans.append({"clause": clause, "verb": "keep_open", "targets": [t.label for t in targets]})
                continue
            body = re.sub(
                r"^(?:without\s+(?:moving|touching|disturbing|knocking|tipping|dropping|hitting|bumping)|"
                r"(?:do\s+not|dont)\s+(?:move|touch|disturb|knock|tip|drop|hit|bump)|"
                r"(?:keeping|keep|leaving|leave|protecting|protect|preserving|preserve))\s+",
                "",
                clause,
            ).strip()
            body = re.sub(r"\b(?:still|untouched|in\s+place|stationary|upright)\b", "", body).strip()
            p_entities = _extract_subject_entities(body, last_movables, unknown_roles, unexplained_tokens)
            if not p_entities:
                p_entities = _extract_fixture_targets(body, last_fixtures, unknown_roles, unexplained_tokens)
            if not p_entities:
                return TaskObligation(
                    instruction, (), status="ambiguous", reason=f"unresolved protection target: {clause!r}"
                )
            for ent in p_entities:
                protected_roles.add(ent.label if ent.role == "moka_pot" else ent.role)
                tag = f"preserve:{ent.label}"
                if tag not in protect_items:
                    protect_items.append(tag)
            clause_spans.append({"clause": clause, "verb": "protect", "targets": [e.label for e in p_entities]})
            continue

        verb_word = tokens[0]
        if verb_word in ("first", "please", "now") and len(tokens) > 1:
            if verb_word == "first":
                ordered = True
            tokens = tokens[1:]
            clause = " ".join(tokens)
            verb_word = tokens[0]

        # 0. Explicit keep/leave open constraint ("keep the top drawer open")
        if verb_word in ("keep", "leave") and "open" in tokens[1:]:
            body = re.sub(r"^(?:keep|leave)\s+", "", clause)
            body = re.sub(r"\bopen\b", "", body).strip()
            targets = _extract_fixture_targets(body, last_fixtures, unknown_roles, unexplained_tokens)
            if not targets:
                return TaskObligation(
                    instruction, (), status="ambiguous", reason=f"unresolved keep-open target: {clause!r}"
                )
            for target in targets:
                kept_open.add(target.role)
                if target.role not in opened_goals:
                    opened_goals[target.role] = len(goals)
                    goals.append(
                        GoalSpec("open", target, None, "open", "maintain", evidence_span=clause)
                    )
            last_fixtures = targets
            clause_spans.append({"clause": clause, "verb": "keep_open", "targets": [t.label for t in targets]})
            continue

        # 1. Turn on / turn off / switch ... on / switch ... off / activate / deactivate
        is_contiguous_switch = verb_word in ("turn", "switch") and len(tokens) > 1 and tokens[1] in ("on", "off")
        is_separable_switch = verb_word in ("turn", "switch") and len(tokens) >= 3 and tokens[-1] in ("on", "off")
        if is_contiguous_switch or is_separable_switch or verb_word in ("activate", "deactivate"):
            if is_contiguous_switch:
                is_off = tokens[1] == "off"
                body = re.sub(r"^(?:turn|switch)\s+(?:on|off)\s+", "", clause)
            elif is_separable_switch:
                is_off = tokens[-1] == "off"
                body = " ".join(tokens[1:-1]).strip()
            else:
                is_off = verb_word == "deactivate"
                body = re.sub(r"^(?:activate|deactivate)\s+", "", clause)
            targets = _extract_fixture_targets(body, last_fixtures, unknown_roles, unexplained_tokens)
            if not targets:
                return TaskObligation(
                    instruction, (), status="ambiguous", reason=f"unresolved target in {clause!r}"
                )
            for subj in targets:
                g_verb = "turn_off" if is_off else "turn_on"
                g_rel = "inactive" if is_off else "active"
                goal = GoalSpec(g_verb, subj, None, g_rel, "final", evidence_span=clause)
                if not is_off:
                    turn_on_indices.append(len(goals))
                goals.append(goal)
            last_fixtures = targets
            if connector == "before" and prev_goal_count > 0:
                for prev_g in goals[:prev_goal_count]:
                    for curr_g in goals[prev_goal_count:]:
                        causal_edges.append((prev_g.key, curr_g.key))
            clause_spans.append({"clause": clause, "verb": "turn_off" if is_off else "turn_on", "targets": [t.label for t in targets]})
            continue

        # 2. Handover ("hand over the red bar to the secondary arm")
        if verb_word in ("hand", "handover"):
            body = re.sub(r"^(?:hand\s+over|handover|hand)\s+", "", clause)
            m_to = re.search(r"\bto\b", body)
            if m_to:
                left = body[: m_to.start()].strip()
                right = body[m_to.end() :].strip()
                subjs = _extract_subject_entities(left, last_movables, unknown_roles, unexplained_tokens)
                dsts = _extract_fixture_targets(right, last_fixtures, unknown_roles, unexplained_tokens)
                if len(subjs) == 1 and len(dsts) == 1:
                    goals.append(
                        GoalSpec("handover", subjs[0], dsts[0], "held_by", "final", evidence_span=clause)
                    )
                    last_movables = subjs
                    last_fixtures = dsts
                    clause_spans.append(
                        {"clause": clause, "verb": "handover", "subject": subjs[0].label, "target": dsts[0].label}
                    )
                    continue
            return TaskObligation(
                instruction, (), status="ambiguous", reason=f"ambiguous handover clause: {clause!r}"
            )

        # 3. Push / slide
        if verb_word in _PUSH_VERBS:
            split = _split_target_prep(clause)
            if split is not None:
                left, rel, right = split
                body_left = re.sub(r"^(?:push|slide)\s+", "", left).strip()
                subjs = _extract_subject_entities(body_left, last_movables, unknown_roles, unexplained_tokens)
                dsts = _extract_fixture_targets(right, last_fixtures, unknown_roles, unexplained_tokens)
                if len(subjs) == 1 and dsts:
                    dst = dsts[0]
                    goals.append(
                        GoalSpec("push", subjs[0], dst, rel, "final", evidence_span=clause)
                    )
                    last_movables = subjs
                    last_fixtures = [dst]
                    if connector == "before" and prev_goal_count > 0:
                        for prev_g in goals[:prev_goal_count]:
                            causal_edges.append((prev_g.key, goals[-1].key))
                    clause_spans.append({"clause": clause, "verb": "push", "subject": subjs[0].label, "target": dst.label})
                    continue
            mentions = _find_role_mentions(clause)
            if len(mentions) >= 2:
                subj = EntityRef(mentions[0][2])
                dst = EntityRef(mentions[-1][2])
                goals.append(
                    GoalSpec("push", subj, dst, "front_of", "final", evidence_span=clause)
                )
                last_movables = [subj]
                last_fixtures = [dst]
                clause_spans.append({"clause": clause, "verb": "push", "subject": subj.label, "target": dst.label})
                continue
            return TaskObligation(
                instruction, (), status="ambiguous", reason=f"ambiguous push clause: {clause!r}"
            )

        # 4. Open (supports coordinated multiple targets like "open the top drawer and the bottom drawer")
        if verb_word == "open" or clause.startswith("pull open "):
            body = re.sub(r"^(?:pull\s+)?open\s+", "", clause).strip()
            targets = _extract_fixture_targets(body, last_fixtures, unknown_roles, unexplained_tokens)
            if not targets:
                return TaskObligation(
                    instruction, (), status="ambiguous", reason=f"unresolved open target: {clause!r}"
                )
            for target in targets:
                if target.role in CANONICAL_ROLES and target.role not in OPENABLE_ROLES:
                    return TaskObligation(
                        instruction,
                        (),
                        status="ambiguous",
                        reason=f"cannot open non-articulated target: {target.role}",
                    )
                opened_goals[target.role] = len(goals)
                goals.append(GoalSpec("open", target, None, "open", "final", evidence_span=clause))
            last_fixtures = targets
            if connector == "before" and prev_goal_count > 0:
                for prev_g in goals[:prev_goal_count]:
                    for curr_g in goals[prev_goal_count:]:
                        causal_edges.append((prev_g.key, curr_g.key))
            clause_spans.append({"clause": clause, "verb": "open", "targets": [t.label for t in targets]})
            continue

        # 5. Close / shut (supports coordinated targets & temporary open -> place -> close)
        if verb_word in ("close", "shut"):
            body = re.sub(r"^(?:close|shut)\s+", "", clause).strip()
            targets = _extract_fixture_targets(body, last_fixtures, unknown_roles, unexplained_tokens)
            if not targets:
                return TaskObligation(
                    instruction, (), status="ambiguous", reason=f"unresolved close target: {clause!r}"
                )
            for target in targets:
                if target.role in CANONICAL_ROLES and target.role not in CLOSABLE_ROLES:
                    return TaskObligation(
                        instruction,
                        (),
                        status="ambiguous",
                        reason=f"cannot close non-articulated target: {target.role}",
                    )
                if target.role in kept_open:
                    return TaskObligation(
                        instruction,
                        (),
                        status="unsupported_scope",
                        reason=f"conflicting keep-open and close requirement on {target.role}",
                    )
                close_goal = GoalSpec("close", target, None, "shut", "final", evidence_span=clause)
                # Distinguish temporary access opening from final closure!
                if target.role in opened_goals:
                    open_idx = opened_goals[target.role]
                    open_goal = goals[open_idx]
                    goals[open_idx] = GoalSpec(
                        open_goal.verb,
                        open_goal.subject,
                        open_goal.target,
                        open_goal.relation,
                        "temporary",
                        open_goal.evidence_span,
                    )
                    causal_edges.append((open_goal.key, close_goal.key))
                for placed_key in placed_into.get(target.role, ()):
                    causal_edges.append((placed_key, close_goal.key))
                goals.append(close_goal)
            last_fixtures = targets
            if connector == "before" and prev_goal_count > 0:
                for prev_g in goals[:prev_goal_count]:
                    for curr_g in goals[prev_goal_count:]:
                        causal_edges.append((prev_g.key, curr_g.key))
            clause_spans.append({"clause": clause, "verb": "close", "targets": [t.label for t in targets]})
            continue

        # 6. Pick / grab / take / lift
        if verb_word in _PICK_VERBS:
            body = re.sub(r"^(?:pick up|pick|grab|take|lift)\s+", "", clause)
            subjs = _extract_subject_entities(body, last_movables, unknown_roles, unexplained_tokens)
            if not subjs:
                return TaskObligation(
                    instruction,
                    (),
                    status="ambiguous",
                    reason=f"unresolved pick subject: {clause!r}",
                )
            next_cl = clauses[clause_idx + 1] if clause_idx + 1 < len(clauses) else None
            if _pick_consumed_by_next(next_cl, subjs):
                last_movables = list(subjs)
                clause_spans.append({"clause": clause, "verb": "pick_leadin", "subjects": [s.label for s in subjs]})
            else:
                for subj in subjs:
                    goals.append(
                        GoalSpec("pick", subj, None, "held", "final", evidence_span=clause)
                    )
                last_movables = list(subjs)
                if connector == "before" and prev_goal_count > 0:
                    for prev_g in goals[:prev_goal_count]:
                        for curr_g in goals[prev_goal_count:]:
                            causal_edges.append((prev_g.key, curr_g.key))
                clause_spans.append({"clause": clause, "verb": "pick", "subjects": [s.label for s in subjs]})
            continue

        # 7. Place / put / move / set / drop / transfer / store / rest / lay / deposit / insert
        if verb_word in _PLACEMENT_VERBS:
            split = _split_target_prep(clause)
            if split is None:
                return TaskObligation(
                    instruction,
                    (),
                    status="ambiguous",
                    reason=f"missing target relation in clause: {clause!r}",
                )
            left, rel, right = split
            body_left = re.sub(
                r"^(?:put|place|move|set|drop|transfer|store|rest|lay|deposit|insert)\s+", "", left
            ).strip()
            subjs = [
                _preserve_contrastive_entity(s, body_left)
                for s in _extract_subject_entities(body_left, last_movables, unknown_roles, unexplained_tokens)
            ]
            if not subjs:
                return TaskObligation(
                    instruction,
                    (),
                    status="ambiguous",
                    reason=f"unresolved placement subject in clause: {clause!r}",
                )
            dst_mentions = _find_role_mentions(right)
            if _unresolved_receiver(right, dst_mentions):
                return TaskObligation(
                    instruction, (), status="unsupported_scope",
                    reason=f"unresolved receiver reference: {right!r}",
                )
            if dst_mentions:
                dst_quals, dst_unexp = _extract_unconsumed_qualifiers(
                    right, [(s, e) for s, e, _, _ in dst_mentions]
                )
                unexplained_tokens.extend(dst_unexp)
                dst = _preserve_contrastive_entity(EntityRef(dst_mentions[0][2], qualifiers=dst_quals), right)
            elif (not right and rel == "in") or re.search(r"\b(?:it|inside)\b", right):
                if not last_fixtures:
                    return TaskObligation(
                        instruction,
                        (),
                        status="ambiguous",
                        reason=f"dangling referent in clause: {clause!r}",
                    )
                dst = last_fixtures[-1]
            else:
                slug = _residual_unknown_slug(right)
                if slug:
                    if slug not in unknown_roles:
                        unknown_roles.append(slug)
                    dst = EntityRef(slug)
                else:
                    return TaskObligation(
                        instruction,
                        (),
                        status="ambiguous",
                        reason=f"unresolved placement target in clause: {clause!r}",
                    )
            for subj in subjs:
                g = GoalSpec("place", subj, dst, rel, "final", evidence_span=clause)
                goals.append(g)
                placed_into.setdefault(dst.role, []).append(g.key)
                if dst.role in opened_goals:
                    open_idx = opened_goals[dst.role]
                    open_goal = goals[open_idx]
                    goals[open_idx] = GoalSpec(
                        open_goal.verb,
                        open_goal.subject,
                        open_goal.target,
                        open_goal.relation,
                        "maintain",
                        open_goal.evidence_span,
                    )
                    causal_edges.append((open_goal.key, g.key))
            last_movables = list(subjs)
            last_fixtures = [dst]
            if connector == "before" and prev_goal_count > 0:
                for prev_g in goals[:prev_goal_count]:
                    for curr_g in goals[prev_goal_count:]:
                        causal_edges.append((prev_g.key, curr_g.key))
            clause_spans.append(
                {
                    "clause": clause,
                    "verb": "place",
                    "subjects": [s.label for s in subjs],
                    "relation": rel,
                    "target": dst.label,
                }
            )
            continue

        unexplained_tokens.append(clause)
        return TaskObligation(
            instruction,
            (),
            status="ambiguous",
            reason=f"unrecognized action clause: {clause!r}",
            unknown_roles=tuple(unknown_roles),
            unexplained_tokens=tuple(unexplained_tokens),
            clause_spans=tuple(clause_spans),
        )

    if not goals:
        return TaskObligation(instruction, (), status="ambiguous", reason="no actionable goal found")

    # Reject contradiction when an explicit protection target is also moved/manipulated as a goal
    for g in goals:
        if (g.subject.role in protected_roles or g.subject.label in protected_roles) and g.verb in (
            "place", "pick", "push", "handover"
        ):
            return TaskObligation(
                instruction,
                (),
                status="unsupported_scope",
                reason=f"conflicting goal and protection requirement on {g.subject.role}",
                protect=tuple(protect_items),
            )

    # Promote turn_on lifetime to 'maintain' if other actions follow/co-exist
    if len(goals) > 1:
        for idx in turn_on_indices:
            g = goals[idx]
            goals[idx] = GoalSpec(
                g.verb, g.subject, g.target, g.relation, "maintain", g.evidence_span
            )

    # Check duplicate goals
    if len({g.key for g in goals}) != len(goals):
        return TaskObligation(
            instruction, (), status="ambiguous", reason="duplicate goal extracted"
        )

    if active_condition is not None:
        goals = [
            GoalSpec(g.verb, g.subject, g.target, g.relation, g.lifetime, g.evidence_span, condition=active_condition)
            for g in goals
        ]

    return TaskObligation(
        instruction=instruction,
        goals=tuple(goals),
        ordered=ordered,
        causal_edges=tuple(dict.fromkeys(causal_edges)),
        protect=tuple(protect_items),
        status="ok",
        unknown_roles=tuple(unknown_roles),
        unexplained_tokens=tuple(unexplained_tokens),
        clause_spans=tuple(clause_spans),
        conditions=tuple(extracted_conditions),
    )


# ---------------------------------------------------------------------------
# Restricted Stage 5 DSL Parser & Safety Auditor (AST-only, never exec'd)
# ---------------------------------------------------------------------------

ORIGINAL_PROMPT_V5 = """Write a short Python-subset program using only the allowed calls below.
Output only executable DSL lines, starting with the first call or assignment. Omit all prose and Markdown.
Use straight ASCII double quotes around every literal role, relation, and side.
Only a name assigned by select may appear as an unquoted entity argument.
No imports, loops, lambdas, attributes, subscripts, or arbitrary expressions.
Goal calls (optional evidence="<exact instruction span>" and qualifier="..."):
- place(item, target) or place(item, target, relation="on"|"in"|"right_of"|"left_of", source="pred(anchor)")
  (source example: source="from(table_center)", not bare "table_center"; omit source= when item came from select())
- Equivalents: put_on(item, target), put_in(item, target), place_right_of(item, target), place_left_of(item, target)
- Spatial / qualifier binding:
  b = select("bowl", "between", "plate", "ramekin"); place(b, "plate")
  b = select("bowl", "leftmost"); place(b, "plate")
  (spatial predicates: next_to, between, on, in, from; qualifiers: left, right, leftmost, rightmost, color/size adjectives)
- Articulation & contact: open_drawer(target), close_drawer(target), close_door(target),
  turn_on("stove"), turn_off("stove"), push("plate", "stove_front")
Optional planning/geometry/protection directives (base frame only):
- clearance("base", "N") (0..25 mm)
- prefer_order(role1, role2, ...)
- approach(role, "top"|"side"|"front"|"tilted")
- grasp_side(role, side) / avoid_side(role, side)
- park(role) / protect(role)
- Conditional guard (max depth 2):
  if not clear("drawer_corridor", "bowl"):
      park("bowl")
Roles:
- Movables: white_mug, yellow_white_mug, red_mug, moka_pot, alphabet_soup, tomato_sauce,
  cream_cheese, butter, chocolate_pudding, orange_juice, ketchup, bbq_sauce,
  milk, salad_dressing, wine_bottle, bowl, book, plate
- Receivers/Landmarks: basket, plate, left_plate, right_plate, cabinet_top,
  top_drawer, middle_drawer, bottom_drawer, caddy, back_compartment, microwave, stove,
  stove_front, wine_rack, ramekin, cookies_box, table_center
Never drop qualifiers, unfamiliar colors, trailing actions, or replace receivers.
For two identical objects use two calls or role#1 / role#2.
Use unsupported("reason") or ambiguous("reason") if the request cannot be grounded.
Return plain code only."""

PROMPT_V5 = ORIGINAL_PROMPT_V5.replace(
    "next_to, between, on, in, from;",
    "next_to, between, not_between, on, in, from;",
).replace("Never drop qualifiers", """Use positional arguments for select. Both between and not_between need two distinct anchors.
Preserve explicit source wording such as from, on, or in. An omitted object after a pick refers to the picked item.
Never drop qualifiers""")

RECOVERY_PROMPT_V5 = """The previous attempt stopped with a public failure.
Return DSL lines only. Use straight ASCII double quotes around literal roles and arguments.
Omit descriptions and comments. Use positional arguments for select.
Write a short recovery program for the REMAINING uncompleted goals only (do NOT drop
remaining goals and do NOT redo completed goals).
Allowed recovery directives:
- rescan("base", "5") or rescan("base", "10")  (only if perception/occlusion failed)
- avoid_side(role, side)  (side in "+x", "-x", "+y", "-y", "left", "right", "front", "back")
- grasp_side(role, side)
- approach(role, "top"|"side"|"front"|"tilted")
- park(role)  (temporarily park an obstructing object before continuing)
- prefer_order(role1, role2, ...)
- clearance("base", "N")  (0..25 mm)
- observe("agentview"|"robot0_eye_in_hand")
Goal calls: place(item, target), put_on(item, target), put_in(item, target),
open_drawer(target), close_drawer(target), close_door(target), turn_on(target), push(item, target).
Follow directives with the remaining goal calls (or standalone rescan("base", "5") if only rescanning).
No imports, loops, attributes, or resets. Return plain code only."""

_ALLOWED_GOAL_FUNCS = frozenset(
    {
        "place",
        "put",
        "put_on",
        "put_in",
        "place_right_of",
        "place_left_of",
        "open_drawer",
        "open",
        "close_drawer",
        "close_door",
        "close",
        "turn_on",
        "activate",
        "turn_off",
        "deactivate",
        "push",
        "slide",
        "pick",
        "grab",
        "take",
        "lift",
        "handover",
    }
)

_ALLOWED_DIRECTIVE_FUNCS = frozenset(
    {
        "clearance",
        "approach",
        "grasp_side",
        "avoid_side",
        "prefer_order",
        "reorder",
        "park",
        "protect",
        "keep_still",
        "rescan",
        "observe",
    }
)

_ALLOWED_PREDICATE_FUNCS = frozenset({"clear", "occluded", "blocked", "holds", "is_open", "is_closed"})
_ALLOWED_REFUSAL_FUNCS = frozenset({"unsupported", "ambiguous"})
_ALLOWED_SIDES = frozenset({"+x", "-x", "+y", "-y", "left", "right", "front", "back", "top", "handle", "rim"})
_ALLOWED_APPROACHES = frozenset({"top", "side", "front", "left", "right", "back", "tilted"})
_ALLOWED_CAMERAS = frozenset({"agentview", "robot0_eye_in_hand"})


def _strip_code_fences(source: str) -> str:
    text = source.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def normalize_author_literals(source: str) -> str:
    """Repair literal spelling at delivery, without selecting a snippet or adding goals.

    The result is still untrusted input to verify_program. In particular, never
    infer an entity for an unknown name or modify a select binding.
    """
    if not isinstance(source, str) or len(source) > 4096:
        return source
    cleaned = source
    if "“" in source and not any(ch in source for ch in ("'", '"', "\\")):
        cleaned = re.sub(r"“([a-zA-Z0-9_ #@(),.+-]+)”", r'"\1"', source)
    try:
        tree = ast.parse(cleaned)
    except (ValueError, SyntaxError, RecursionError):
        return source
    # Bare identifiers are only unambiguous in a flat sequence with no bindings.
    changed = False
    for stmt in tree.body:
        if not (
            isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name) and stmt.value.func.id in _ALLOWED_GOAL_FUNCS
        ):
            return cleaned
        for i, arg in enumerate(stmt.value.args):
            if isinstance(arg, ast.Name) and arg.id in CANONICAL_ROLES:
                stmt.value.args[i] = ast.Constant(value=arg.id)
                changed = True
    if not changed:
        return cleaned
    try:
        return ast.unparse(tree)
    except RecursionError:
        return source


def _eval_entity_arg(node: ast.AST, env: dict[str, EntityRef]) -> EntityRef:
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise InvalidProgram(f"unbound variable: {node.id!r}")
        return env[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is str:
        return _parse_entity_string(node.value)
    raise InvalidProgram("entity argument must be a string literal or select() binding")


def _eval_str_arg(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and type(node.value) is str:
        return node.value
    raise InvalidProgram("expected string literal argument")


def _eval_int_arg(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Constant) and type(node.value) is str and node.value.isdigit():
        return int(node.value)
    raise InvalidProgram("expected non-negative integer literal")


def _parse_entity_string(raw: str) -> EntityRef:
    text = raw.strip()
    spatial = None
    if "@" in text:
        base, ref_str = text.split("@", 1)
        spatial = SpatialRef.parse(ref_str)
    else:
        base = text
    qualifiers: tuple[str, ...] = ()
    if "[" in base and base.endswith("]"):
        base, qual_part = base[:-1].split("[", 1)
        quals = tuple(
            sorted(
                {
                    re.sub(r"[^a-z0-9_]+", "_", q.strip().lower()).strip("_")
                    for q in qual_part.split(",")
                    if q.strip()
                }
            )
        )
        if not quals or any(not re.fullmatch(r"[a-z][a-z0-9_]{0,23}", q) for q in quals):
            raise InvalidProgram(f"invalid qualifier syntax in {raw!r}")
        qualifiers = quals
    slot = None
    if "#" in base:
        role_str, slot_str = base.split("#", 1)
        if not slot_str.isdigit() or int(slot_str) < 1:
            raise InvalidProgram(f"invalid instance slot in {raw!r}")
        slot = int(slot_str)
    else:
        role_str = base
    role = _normalize_role(role_str, allow_unknown=True)
    return EntityRef(role, instance_slot=slot, spatial_ref=spatial, qualifiers=qualifiers)


def _parse_condition(node: ast.AST) -> ConditionExpr:
    negated = False
    target = node
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        negated = True
        target = node.operand
    if (
        not isinstance(target, ast.Call)
        or not isinstance(target.func, ast.Name)
        or target.keywords
        or target.func.id not in _ALLOWED_PREDICATE_FUNCS
    ):
        raise InvalidProgram("only safe public condition predicates are allowed in if-statements")
    args = tuple(_eval_str_arg(a) for a in target.args)
    if not 1 <= len(args) <= 3:
        raise InvalidProgram("condition predicate requires 1 to 3 string arguments")
    return ConditionExpr(target.func.id, args, negated=negated)


@dataclass
class _ParsedProgram:
    goals: list[GoalSpec] = field(default_factory=list)
    directives: list[Directive] = field(default_factory=list)
    refusal: tuple[str, str] | None = None
    statement_count: int = 0


def parse_program_ast(source: str) -> _ParsedProgram:
    """Strictly parse and permission-check a Stage 5 program without evaluating code."""
    cleaned = _strip_code_fences(source)
    if not isinstance(cleaned, str) or not 0 < len(cleaned) <= 4096:
        raise InvalidProgram("empty or overlong program")
    try:
        tree = ast.parse(cleaned)
    except (SyntaxError, ValueError) as exc:
        raise InvalidProgram(f"invalid syntax: {exc}") from exc
    if not tree.body:
        raise InvalidProgram("empty program")

    parsed = _ParsedProgram()
    env: dict[str, EntityRef] = {}
    role_counts: dict[tuple[str, str, str], int] = {}

    def walk(stmts: list[ast.stmt], condition: ConditionExpr | None, depth: int) -> None:
        if depth > 2:
            raise InvalidProgram("conditional nesting exceeds depth limit of 2")
        for stmt in stmts:
            parsed.statement_count += 1
            if parsed.statement_count > 24:
                raise InvalidProgram("program exceeds 24-statement limit")

            if isinstance(stmt, ast.If):
                cond = _parse_condition(stmt.test)
                if condition is not None:
                    raise InvalidProgram("nested conditionals with outer guard are not supported")
                walk(stmt.body, cond, depth + 1)
                if stmt.orelse:
                    neg_cond = ConditionExpr(cond.predicate, cond.args, negated=not cond.negated)
                    walk(stmt.orelse, neg_cond, depth + 1)
                continue

            if isinstance(stmt, ast.Assign):
                if (
                    len(stmt.targets) != 1
                    or not isinstance(stmt.targets[0], ast.Name)
                    or not isinstance(stmt.value, ast.Call)
                    or not isinstance(stmt.value.func, ast.Name)
                    or stmt.value.func.id != "select"
                ):
                    raise InvalidProgram("only simple variable = select(...) bindings are allowed")
                if condition is not None:
                    raise InvalidProgram("select() binding cannot be inside a conditional branch")
                call = stmt.value
                if call.keywords:
                    raise InvalidProgram("select() does not accept keyword arguments")
                args = [_eval_str_arg(a) for a in call.args]
                if len(args) == 2:
                    role = _normalize_role(args[0], allow_unknown=True)
                    qual = re.sub(r"[^a-z0-9_]+", "_", args[1].strip().lower()).strip("_")
                    if qual not in _QUALIFIER_WORDS:
                        raise InvalidProgram(f"unknown unary select() qualifier: {args[1]!r}")
                    env[stmt.targets[0].id] = EntityRef(role, qualifiers=(qual,))
                    continue
                if len(args) < 3 or len(args) > 4:
                    raise InvalidProgram("select(role, qualifier) or select(role, predicate, anchor[, anchor2]) expected")
                role = _normalize_role(args[0], allow_unknown=True)
                pred = _normalize_spatial_predicate(args[1])
                anchors = tuple(_normalize_role(a, allow_unknown=True) for a in args[2:])
                if pred in ("between", "not_between"):
                    if len(anchors) != 2 or anchors[0] == anchors[1]:
                        raise InvalidProgram("select(..., 'between', a, b) needs two distinct anchors")
                    anchors = tuple(sorted(anchors))
                elif len(anchors) != 1:
                    raise InvalidProgram(f"select(..., {pred!r}, anchor) needs one anchor")
                env[stmt.targets[0].id] = EntityRef(role, spatial_ref=SpatialRef(pred, anchors))
                continue

            if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                raise InvalidProgram("only direct skill calls, select() bindings, and safe if-guards are allowed")
            call = stmt.value
            if not isinstance(call.func, ast.Name):
                raise InvalidProgram("attribute or dynamic calls are forbidden")
            fname = call.func.id
            kwargs = {kw.arg: kw.value for kw in call.keywords}
            if len(kwargs) != len(call.keywords):
                raise InvalidProgram("duplicate keyword argument")
            if None in kwargs:
                raise InvalidProgram("keyword unpacking (**kwargs) is forbidden")

            # Refusal calls
            if fname in _ALLOWED_REFUSAL_FUNCS:
                if kwargs or len(call.args) > 1:
                    raise InvalidProgram(f"invalid {fname}() signature")
                msg = _eval_str_arg(call.args[0]) if call.args else fname
                parsed.refusal = (fname, msg)
                continue

            # Directive calls
            if fname in _ALLOWED_DIRECTIVE_FUNCS:
                _parse_directive(fname, call.args, kwargs, env, condition, parsed)
                continue

            # Goal calls
            if fname in _ALLOWED_GOAL_FUNCS:
                if condition is not None and condition.predicate not in ("is_open", "is_closed"):
                    raise InvalidProgram("top-level goals cannot be hidden inside conditional branches")
                _parse_goal_call(fname, call.args, kwargs, env, role_counts, parsed, condition=condition)
                continue

            raise InvalidProgram(f"unauthorized or unknown call: {fname!r}")

    walk(tree.body, None, 0)
    if parsed.refusal and (parsed.goals or parsed.directives):
        raise InvalidProgram("refusal call cannot be mixed with actions")
    return parsed


def _parse_directive(
    fname: str,
    args: list[ast.expr],
    kwargs: dict[str | None, ast.expr],
    env: dict[str, EntityRef],
    condition: ConditionExpr | None,
    parsed: _ParsedProgram,
) -> None:
    if fname == "clearance":
        if kwargs or len(args) != 2:
            raise InvalidProgram("clearance(frame, mm) requires 2 positional arguments")
        frame = _eval_str_arg(args[0])
        mm = _eval_int_arg(args[1])
        if frame != "base" or not 0 <= mm <= 25:
            raise InvalidProgram("clearance frame must be 'base' and margin 0..25 mm")
        parsed.directives.append(Directive("clearance", (frame, mm), condition))
    elif fname == "rescan":
        if kwargs or len(args) != 2:
            raise InvalidProgram("rescan(frame, ticks) requires 2 positional arguments")
        frame = _eval_str_arg(args[0])
        ticks = _eval_int_arg(args[1])
        if frame != "base" or ticks not in (5, 10):
            raise InvalidProgram("rescan requires frame='base' and ticks in (5, 10)")
        parsed.directives.append(Directive("rescan", (frame, ticks), condition))
    elif fname == "observe":
        if kwargs or len(args) != 1:
            raise InvalidProgram("observe(camera) requires 1 argument")
        cam = _eval_str_arg(args[0])
        if cam not in _ALLOWED_CAMERAS:
            raise InvalidProgram(f"unknown camera: {cam!r}")
        parsed.directives.append(Directive("observe", (cam,), condition))
    elif fname == "park":
        if not 1 <= len(args) <= 2 or set(kwargs) - {"clearance_mm"}:
            raise InvalidProgram("park(role[, clearance_mm]) signature error")
        entity = _eval_entity_arg(args[0], env)
        mm = 0
        if len(args) == 2:
            mm = _eval_int_arg(args[1])
        elif "clearance_mm" in kwargs:
            mm = _eval_int_arg(kwargs["clearance_mm"])
        if not 0 <= mm <= 60:
            raise InvalidProgram("park clearance_mm must be 0..60")
        parsed.directives.append(Directive("park", (entity.role, mm), condition))
    elif fname in ("protect", "keep_still"):
        if set(kwargs) - {"evidence"} or len(args) != 1:
            raise InvalidProgram(f"{fname}(role) requires 1 positional argument")
        entity = _eval_entity_arg(args[0], env)
        parsed.directives.append(Directive("protect", (entity.label,), condition))
    elif fname in ("prefer_order", "reorder"):
        if kwargs or len(args) < 2:
            raise InvalidProgram(f"{fname}() requires at least two roles")
        roles = tuple(_eval_entity_arg(a, env).role for a in args)
        parsed.directives.append(Directive("prefer_order", roles, condition))
    elif fname == "approach":
        if kwargs or len(args) != 2:
            raise InvalidProgram("approach(role, direction) requires 2 arguments")
        entity = _eval_entity_arg(args[0], env)
        direction = _eval_str_arg(args[1]).lower()
        if direction not in _ALLOWED_APPROACHES:
            raise InvalidProgram(f"unsupported approach direction: {direction!r}")
        parsed.directives.append(Directive("approach", (entity.role, direction), condition))
    elif fname in ("grasp_side", "avoid_side"):
        if kwargs or len(args) != 2:
            raise InvalidProgram(f"{fname}(role, side) requires 2 arguments")
        entity = _eval_entity_arg(args[0], env)
        side = _eval_str_arg(args[1]).lower()
        if side not in _ALLOWED_SIDES:
            raise InvalidProgram(f"unsupported side: {side!r}")
        parsed.directives.append(Directive(fname, (entity.role, side), condition))


def _default_place_relation(target_role: str) -> str:
    if target_role in (
        "basket",
        "top_drawer",
        "middle_drawer",
        "bottom_drawer",
        "back_compartment",
        "square_socket",
        "microwave",
        "wooden_tray",
    ):
        return "in"
    return "on"


def _attach_qualifier(entity: EntityRef, raw_qual: str) -> EntityRef:
    quals = tuple(
        sorted(
            {
                *entity.qualifiers,
                *(
                    re.sub(r"[^a-z0-9_]+", "_", q.strip().lower()).strip("_")
                    for q in raw_qual.split(",")
                    if q.strip()
                ),
            }
        )
    )
    if not quals:
        raise InvalidProgram(f"invalid qualifier: {raw_qual!r}")
    return EntityRef(
        entity.role,
        instance_slot=entity.instance_slot,
        spatial_ref=entity.spatial_ref,
        qualifiers=quals,
    )


def _parse_goal_call(
    fname: str,
    args: list[ast.expr],
    kwargs: dict[str | None, ast.expr],
    env: dict[str, EntityRef],
    role_counts: dict[tuple[str, str, str], int],
    parsed: _ParsedProgram,
    *,
    condition: ConditionExpr | None = None,
) -> None:
    evidence = _eval_str_arg(kwargs["evidence"]).strip() if "evidence" in kwargs else ""
    if fname in ("place", "put", "put_on", "put_in", "place_right_of", "place_left_of"):
        allowed_kw = (
            {"relation", "source", "qualifier", "evidence"}
            if fname in ("place", "put")
            else {"source", "qualifier", "evidence"}
        )
        if set(kwargs) - allowed_kw or len(args) != 2:
            raise InvalidProgram(f"invalid {fname}() arguments")
        subj = _eval_entity_arg(args[0], env)
        dst = _eval_entity_arg(args[1], env)
        if "source" in kwargs:
            parsed_source = SpatialRef.parse(_eval_str_arg(kwargs["source"]))
            if subj.spatial_ref is not None:
                if subj.spatial_ref != parsed_source:
                    raise InvalidProgram("conflicting spatial source specification")
            else:
                subj = EntityRef(
                    subj.role,
                    instance_slot=subj.instance_slot,
                    spatial_ref=parsed_source,
                    qualifiers=subj.qualifiers,
                )
        if "qualifier" in kwargs:
            subj = _attach_qualifier(subj, _eval_str_arg(kwargs["qualifier"]))
        if fname == "put_on":
            rel = "on"
        elif fname == "put_in":
            rel = "in"
        elif fname == "place_right_of":
            rel = "right_of"
        elif fname == "place_left_of":
            rel = "left_of"
        elif "relation" in kwargs:
            rel = _normalize_relation(_eval_str_arg(kwargs["relation"]))
        else:
            rel = _default_place_relation(dst.role)

        # Support repeated identical calls for quantity >= 2 (e.g. 2 moka pots or 3 bowls)
        sig = (subj.role, dst.role, rel)
        if subj.instance_slot is None and subj.spatial_ref is None and not subj.qualifiers:
            seen_count = role_counts.get(sig, 0) + 1
            role_counts[sig] = seen_count
            if seen_count == 2:
                # Promote first occurrence to #1 and current to #2
                for idx, prev in enumerate(parsed.goals):
                    if (
                        prev.verb == "place"
                        and prev.subject.role == subj.role
                        and prev.subject.instance_slot is None
                        and not prev.subject.qualifiers
                        and prev.target == dst
                        and prev.relation == rel
                    ):
                        parsed.goals[idx] = GoalSpec(
                            prev.verb,
                            EntityRef(prev.subject.role, instance_slot=1),
                            prev.target,
                            prev.relation,
                            prev.lifetime,
                            prev.evidence_span,
                            condition=prev.condition,
                        )
                        break
                subj = EntityRef(subj.role, instance_slot=2)
            elif 3 <= seen_count <= 6:
                subj = EntityRef(subj.role, instance_slot=seen_count)
            elif seen_count > 6:
                raise InvalidProgram(f"too many repeated placements for {subj.role}")
        parsed.goals.append(GoalSpec("place", subj, dst, rel, "final", evidence_span=evidence, condition=condition))
    elif fname in ("open_drawer", "open"):
        if set(kwargs) - {"evidence", "qualifier"} or len(args) != 1:
            raise InvalidProgram(f"{fname}(target) requires 1 argument")
        dst = _eval_entity_arg(args[0], env)
        if "qualifier" in kwargs:
            dst = _attach_qualifier(dst, _eval_str_arg(kwargs["qualifier"]))
        if fname == "open_drawer" and dst.role in CANONICAL_ROLES and dst.role not in DRAWER_ROLES:
            raise InvalidProgram("open_drawer requires a drawer target")
        if dst.role in CANONICAL_ROLES and dst.role not in OPENABLE_ROLES:
            raise InvalidProgram(f"cannot open {dst.role}")
        parsed.goals.append(GoalSpec("open", dst, None, "open", "final", evidence_span=evidence, condition=condition))
    elif fname in ("close_drawer", "close_door", "close"):
        if set(kwargs) - {"evidence", "qualifier"} or len(args) != 1:
            raise InvalidProgram(f"{fname}(target) requires 1 argument")
        dst = _eval_entity_arg(args[0], env)
        if "qualifier" in kwargs:
            dst = _attach_qualifier(dst, _eval_str_arg(kwargs["qualifier"]))
        if fname == "close_drawer" and dst.role in CANONICAL_ROLES and dst.role not in DRAWER_ROLES:
            raise InvalidProgram("close_drawer requires a drawer target")
        if fname == "close_door" and dst.role != "microwave":
            raise InvalidProgram("close_door requires microwave")
        if dst.role in CANONICAL_ROLES and dst.role not in CLOSABLE_ROLES:
            raise InvalidProgram(f"cannot close {dst.role}")
        parsed.goals.append(GoalSpec("close", dst, None, "shut", "final", evidence_span=evidence, condition=condition))
    elif fname in ("turn_on", "activate"):
        if set(kwargs) - {"evidence", "qualifier"} or len(args) != 1:
            raise InvalidProgram(f"{fname}(target) requires 1 argument")
        dst = _eval_entity_arg(args[0], env)
        if "qualifier" in kwargs:
            dst = _attach_qualifier(dst, _eval_str_arg(kwargs["qualifier"]))
        parsed.goals.append(GoalSpec("turn_on", dst, None, "active", "final", evidence_span=evidence, condition=condition))
    elif fname in ("turn_off", "deactivate"):
        if set(kwargs) - {"evidence", "qualifier"} or len(args) != 1:
            raise InvalidProgram(f"{fname}(target) requires 1 argument")
        dst = _eval_entity_arg(args[0], env)
        if "qualifier" in kwargs:
            dst = _attach_qualifier(dst, _eval_str_arg(kwargs["qualifier"]))
        parsed.goals.append(GoalSpec("turn_off", dst, None, "inactive", "final", evidence_span=evidence, condition=condition))
    elif fname in ("push", "slide"):
        if set(kwargs) - {"evidence", "qualifier"} or len(args) != 2:
            raise InvalidProgram(f"{fname}(item, target) requires 2 arguments")
        subj = _eval_entity_arg(args[0], env)
        if "qualifier" in kwargs:
            subj = _attach_qualifier(subj, _eval_str_arg(kwargs["qualifier"]))
        dst = _eval_entity_arg(args[1], env)
        parsed.goals.append(GoalSpec("push", subj, dst, "front_of", "final", evidence_span=evidence, condition=condition))
    elif fname in ("pick", "grab", "take", "lift"):
        if set(kwargs) - {"evidence", "qualifier"} or len(args) != 1:
            raise InvalidProgram(f"{fname}(item) requires 1 argument")
        subj = _eval_entity_arg(args[0], env)
        if "qualifier" in kwargs:
            subj = _attach_qualifier(subj, _eval_str_arg(kwargs["qualifier"]))
        parsed.goals.append(GoalSpec("pick", subj, None, "held", "final", evidence_span=evidence, condition=condition))
    elif fname == "handover":
        if set(kwargs) - {"evidence", "qualifier"} or len(args) != 2:
            raise InvalidProgram("handover(item, target_arm) requires 2 arguments")
        subj = _eval_entity_arg(args[0], env)
        if "qualifier" in kwargs:
            subj = _attach_qualifier(subj, _eval_str_arg(kwargs["qualifier"]))
        dst = _eval_entity_arg(args[1], env)
        parsed.goals.append(GoalSpec("handover", subj, dst, "held_by", "final", evidence_span=evidence, condition=condition))


# ---------------------------------------------------------------------------
# Semantic Coverage Checker & Compiler
# ---------------------------------------------------------------------------


def _roles_compatible(
    proposed_role: str, required_role: str, *, single_mug_instruction: bool
) -> bool:
    if proposed_role == required_role:
        return True
    # Allow generic 'mug' only when there is a single mug role in the instruction
    return bool(
        single_mug_instruction
        and proposed_role == "mug"
        and required_role in ("white_mug", "yellow_white_mug", "red_mug")
    )


def _instruction_attributes(clean: str) -> frozenset[str]:
    """Ground compound attributes in a complete, unambiguous noun phrase."""
    words = frozenset(clean.split())
    bowls = [alias for _, _, role, alias in _find_role_mentions(clean) if role == "bowl"]
    if bowls and all(alias in ("akita black bowl", "akita black bowls") for alias in bowls):
        return words | {"akita_black"}
    return words


def _normalize_inherent_qualifiers(
    entity: EntityRef,
    *,
    instruction_words: frozenset[str] = frozenset(),
    contrastive_families: dict[str, set[str]] | None = None,
) -> tuple[str, ...]:
    """Strip ONLY non-contrastive inherent synonym attributes of a known role when present in the instruction.

    Never strips 'black' or 'porcelain' when they distinguish instances in the instruction or are
    not inherent to that role.
    """
    if not entity.qualifiers:
        return ()
    inherent = _INHERENT_ROLE_ATTRIBUTES.get(entity.role, frozenset())
    if not inherent:
        return entity.qualifiers
    fam = (
        "mug"
        if entity.role in ("white_mug", "yellow_white_mug", "red_mug", "mug")
        else entity.role
    )
    if contrastive_families and fam in contrastive_families:
        # Contrasting instances exist for this noun family -> keep ALL qualifiers intact!
        return entity.qualifiers
    return tuple(
        q for q in entity.qualifiers if not (q in inherent and q in instruction_words)
    )


def _entity_pair_match(
    proposed: EntityRef,
    required: EntityRef,
    *,
    single_mug_instruction: bool,
    instruction_words: frozenset[str] = frozenset(),
    contrastive_families: dict[str, set[str]] | None = None,
) -> tuple[bool, list[str]]:
    """Compare two EntityRefs including qualifiers, allowing compound slug <-> qualifier equivalence.

    Also performs context-safe inherent-attribute normalization when non-contrastive.
    """
    # Check compound form: proposed="blue_mug" (qualifiers=()) vs required="mug[blue]"
    if (
        not proposed.qualifiers
        and required.qualifiers
        and proposed.role == f"{'_'.join(required.qualifiers)}_{required.role}"
    ):
        return True, []
    if (
        not required.qualifiers
        and proposed.qualifiers
        and required.role == f"{'_'.join(proposed.qualifiers)}_{proposed.role}"
    ):
        return True, []

    if not _roles_compatible(
        proposed.role, required.role, single_mug_instruction=single_mug_instruction
    ):
        return False, []

    prop_quals = _normalize_inherent_qualifiers(
        proposed,
        instruction_words=instruction_words,
        contrastive_families=contrastive_families,
    )
    req_quals = required.qualifiers

    qual_errors: list[str] = []
    if prop_quals != req_quals:
        qual_errors.append(
            f"qualifier mismatch for {required.role}: "
            f"got {list(proposed.qualifiers)}, expected {list(required.qualifiers)}"
        )
    return True, qual_errors


def _relations_compatible(proposed_rel: str, required_rel: str, target_role: str) -> bool:
    if proposed_rel == required_rel:
        return True
    # Placing into/onto a bowl (e.g. "Put the cream cheese on/in the bowl") is physically equivalent
    return target_role == "bowl" and {proposed_rel, required_rel} <= {"in", "on"}


def _conditions_compatible(
    proposed: ConditionExpr | None, required: ConditionExpr | None
) -> bool:
    if proposed is None and required is None:
        return True
    if proposed is None or required is None:
        return False
    return proposed.canonical_form() == required.canonical_form()


def _canonicalize_goal_against_obligation(
    proposed: GoalSpec,
    required: GoalSpec,
    *,
    single_mug_instruction: bool,
    instruction_words: frozenset[str] = frozenset(),
    contrastive_families: dict[str, set[str]] | None = None,
) -> tuple[bool, list[str], list[str]]:
    """Compare one proposed GoalSpec against one required GoalSpec.

    Returns (exact_match, relation_errors, referent_errors).
    """
    if proposed.verb != required.verb:
        return False, [], []
    subj_ok, subj_qual_err = _entity_pair_match(
        proposed.subject,
        required.subject,
        single_mug_instruction=single_mug_instruction,
        instruction_words=instruction_words,
        contrastive_families=contrastive_families,
    )
    if not subj_ok:
        return False, [], []
    if proposed.subject.instance_slot != required.subject.instance_slot:
        return False, [], []
    if (proposed.target is None) != (required.target is None):
        return False, [], []

    tgt_qual_err: list[str] = []
    if proposed.target is not None and required.target is not None:
        if (proposed.target.instance_slot != required.target.instance_slot
                or proposed.target.spatial_ref != required.target.spatial_ref):
            return False, [], [
                f"receiver reference mismatch: got {proposed.target.label}, "
                f"expected {required.target.label}"
            ]
        tgt_ok, tgt_qual_err = _entity_pair_match(
            proposed.target,
            required.target,
            single_mug_instruction=False,
            instruction_words=instruction_words,
            contrastive_families=contrastive_families,
        )
        if not tgt_ok:
            return False, [], []

    rel_errors: list[str] = []
    ref_errors: list[str] = [*subj_qual_err, *tgt_qual_err]

    target_role = required.target.role if required.target else ""
    if proposed.verb == "place" and not _relations_compatible(
        proposed.relation, required.relation, target_role
    ):
        rel_errors.append(
            f"relation mismatch for {required.subject.role}->{target_role}: "
            f"got {proposed.relation!r}, expected {required.relation!r}"
        )

    if required.subject.spatial_ref != proposed.subject.spatial_ref:
        ref_errors.append(
            f"spatial referent mismatch for {required.subject.role}: "
            f"got {proposed.subject.spatial_ref.spec if proposed.subject.spatial_ref else None}, "
            f"expected {required.subject.spatial_ref.spec if required.subject.spatial_ref else None}"
        )

    if not _conditions_compatible(proposed.condition, required.condition):
        rel_errors.append(
            f"condition mismatch for {required.key}: "
            f"got {proposed.condition.to_dict() if proposed.condition else None}, "
            f"expected {required.condition.to_dict() if required.condition else None}"
        )

    return not rel_errors and not ref_errors, rel_errors, ref_errors


def other_pot_label(goals: tuple[GoalSpec, ...]) -> str | None:
    """One selected member of a visible pair leaves the other protected."""
    pots = [g for g in goals if g.subject.role == "moka_pot"]
    if len(pots) != 1:
        return None
    goal = pots[0]
    if (goal.verb != "place" or goal.relation != "on" or goal.target != EntityRef("stove")
            or goal.subject.spatial_ref or goal.subject.instance_slot is not None):
        return None
    if goal.subject.qualifiers in (("left",), ("leftmost",)):
        return "moka_pot[right]"
    if goal.subject.qualifiers in (("right",), ("rightmost",)):
        return "moka_pot[left]"
    return None


def ordered_pots(goals, ordered):
    """Two distinct opening identities, explicitly ordered on the same support."""
    return (ordered and len(goals) == 2
            and {g.subject.label for g in goals} == {"moka_pot[left]", "moka_pot[right]"}
            and all(g.condition is None and other_pot_label((g,)) is not None for g in goals))


def _build_plan_from_parsed(
    instruction: str,
    obligation: TaskObligation,
    ordered_goals: list[GoalSpec],
    directives: list[Directive],
    *,
    is_recovery: bool = False,
) -> ProgramPlan:
    clearance_m = 0.0
    preferred_order: tuple[str, ...] = ()
    avoid_sides: dict[str, list[str]] = {}
    grasp_sides: dict[str, str] = {}
    approaches: dict[str, str] = {}
    park_roles: list[str] = []
    rescan_ticks: int | None = None
    observe_cameras: list[str] = []
    protect_items: list[str] = list(obligation.protect)
    other = other_pot_label(obligation.goals)
    if other and f"preserve:{other}" not in protect_items:
        protect_items.append(f"preserve:{other}")
    if any(g.target == EntityRef("caddy") and g.relation == "right_of" for g in obligation.goals):
        if "preserve:caddy" not in protect_items:
            protect_items.append("preserve:caddy")

    for d in directives:
        if d.condition is not None:
            # Conditional directives stay in plan.directives for runtime evaluation
            continue
        if d.kind == "clearance":
            clearance_m = max(clearance_m, int(d.args[1]) / 1000.0)
        elif d.kind == "prefer_order":
            preferred_order = tuple(str(x) for x in d.args)
        elif d.kind == "avoid_side":
            avoid_sides.setdefault(str(d.args[0]), []).append(str(d.args[1]))
        elif d.kind == "grasp_side":
            grasp_sides[str(d.args[0])] = str(d.args[1])
        elif d.kind == "approach":
            approaches[str(d.args[0])] = str(d.args[1])
        elif d.kind == "park":
            role = str(d.args[0])
            if role not in park_roles:
                park_roles.append(role)
        elif d.kind == "protect":
            tag = f"preserve:{d.args[0]}"
            if tag not in protect_items:
                protect_items.append(tag)
        elif d.kind == "rescan":
            rescan_ticks = int(d.args[1])
        elif d.kind == "observe":
            observe_cameras.append(str(d.args[0]))

    return ProgramPlan(
        instruction=instruction,
        goals=tuple(ordered_goals),
        ordered=obligation.ordered,
        causal_edges=obligation.causal_edges,
        directives=tuple(directives),
        clearance_m=clearance_m,
        preferred_order=preferred_order,
        avoid_sides={k: tuple(dict.fromkeys(v)) for k, v in avoid_sides.items()},
        grasp_sides=grasp_sides,
        approaches=approaches,
        park_roles=tuple(park_roles),
        rescan_ticks=rescan_ticks,
        observe_cameras=tuple(observe_cameras),
        protect=tuple(protect_items),
        is_recovery=is_recovery,
    )


_VERB_TEXT_CUES: dict[str, frozenset[str]] = {
    "place": frozenset(
        {"put", "place", "move", "set", "drop", "transfer", "store", "rest", "lay", "deposit",
         "insert", "load", "on", "in", "into", "onto", "inside", "atop", "right", "left"}
    ),
    "open": frozenset({"open", "opening", "pull", "keep", "leave"}),
    "close": frozenset({"close", "closing", "shut", "shutting"}),
    "turn_on": frozenset({"turn", "switch", "activate", "ignite", "light", "start", "heat", "flip", "on"}),
    "turn_off": frozenset({"turn", "switch", "deactivate", "extinguish", "stop", "flip", "off"}),
    "push": frozenset({"push", "pushing", "slide", "sliding", "shove"}),
    "pick": frozenset({"pick", "picking", "grab", "grabbing", "take", "taking", "lift", "lifting"}),
    "handover": frozenset({"hand", "handover", "pass", "give"}),
}


def _entity_matches_text_role(entity: EntityRef, text_roles: set[str], clean_text: str) -> bool:
    if entity.role in text_roles:
        return True
    if entity.role == "mug" and bool(text_roles & {"white_mug", "yellow_white_mug", "red_mug"}):
        return True
    # Check compound slug like blue_mug -> "blue" and "mug" in clean_text
    parts = entity.role.split("_")
    if len(parts) >= 2 and all(re.search(rf"\b{re.escape(p)}\b", clean_text) for p in parts):
        return True
    return bool(re.search(rf"\b{re.escape(entity.role.replace('_', ' '))}\b", clean_text))


def _audit_model_plan_against_text(
    parsed: _ParsedProgram,
    instruction: str,
    obligation: TaskObligation,
) -> tuple[bool, ProgramPlan | None, dict[str, Any]]:
    """Clause-by-clause text-grounded disagreement resolver when the rule parser cannot parse an instruction.

    Strictly checks per original clause: verb, subject, target, relation/direction, qualifiers,
    quantity/count, ordering, conditions, and protection. Rejects direction reversals, swapped
    receivers, dropped conditions, fabricated spans, and ungrounded goals.
    """
    clean = _clean_text(instruction)
    words = _instruction_attributes(clean)
    contrastive_families = _detect_contrastive_families(clean)
    audit: dict[str, Any] = {
        "instruction": instruction,
        "rule_status": obligation.status,
        "rule_reason": obligation.reason,
        "proposed_goals": [g.key for g in parsed.goals],
        "unexplained_requirements": [],
        "ungrounded_proposed_goals": [],
        "evidence_checks": [],
    }

    # 1. Deterministic refusals & ungrounded/unsupported conditional instructions cannot be overridden
    if obligation.status == "unsupported_scope":
        audit["unexplained_requirements"].append(f"deterministic_scope_block:{obligation.reason}")
        return False, None, audit
    if obligation.conditions and any(not c.supported for c in obligation.conditions):
        audit["unexplained_requirements"].append(
            f"unsupported_or_ambiguous_condition:{obligation.reason}"
        )
        return False, None, audit
    action_text, raw_conds = _extract_conditional_clauses(_clean_text_with_commas(instruction))
    if raw_conds and any(not c.supported for c in raw_conds):
        audit["unexplained_requirements"].append(f"unsupported_condition:{raw_conds[0].reason}")
        return False, None, audit
    if not raw_conds and _CONDITIONAL_MARKER_RE.search(_clean_text(action_text)):
        audit["unexplained_requirements"].append("unparsed_conditional_constraint")
        return False, None, audit
    expected_cond = raw_conds[0].expected_condition if raw_conds else None

    if not parsed.goals:
        audit["unexplained_requirements"].append("no_proposed_goals")
        return False, None, audit
    if len({g.key for g in parsed.goals}) != len(parsed.goals):
        audit["unexplained_requirements"].append("duplicate_proposed_goal")
        return False, None, audit

    # 2. Validate any model-supplied evidence_span against original instruction text & condition match
    for g in parsed.goals:
        ev_clean = _clean_text(g.evidence_span) if g.evidence_span else ""
        if ev_clean and ev_clean not in clean:
            audit["ungrounded_proposed_goals"].append(
                f"fabricated evidence span for {g.key}: {g.evidence_span!r} not in instruction"
            )
        if not _conditions_compatible(g.condition, expected_cond):
            audit["unexplained_requirements"].append(
                f"condition mismatch on {g.key}: got {g.condition}, expected {expected_cond}"
            )
    if audit["ungrounded_proposed_goals"] or audit["unexplained_requirements"]:
        return False, None, audit

    # 3. Parse clauses from action_text and audit EACH clause's exact arguments, relation, count, & protection
    raw_clauses = _split_clauses(action_text)
    protect_items: list[str] = list(obligation.protect)
    protected_roles: set[str] = set()
    last_movables: list[EntityRef] = []
    last_fixtures: list[EntityRef] = []
    used_goal_indices: set[int] = set()
    clause_goal_positions: list[tuple[int, int]] = []  # (goal_idx, clause_idx)

    mentions_all = _find_role_mentions(_clean_text(action_text))
    text_roles = {role for _, _, role, _ in mentions_all}
    single_mug = len(text_roles & {"white_mug", "yellow_white_mug", "red_mug", "mug"}) == 1

    for c_idx, (c_conn, c_text) in enumerate(raw_clauses):
        cl_clean = _clean_text(c_text)
        cl_toks = cl_clean.split()
        if not cl_toks:
            continue

        # 3a. Protection clauses
        if _is_pure_protection_clause(c_conn, c_text):
            body = re.sub(
                r"^(?:without\s+(?:moving|touching|disturbing|knocking|tipping|dropping|hitting|bumping)|"
                r"(?:do\s+not|dont)\s+(?:move|touch|disturb|knock|tip|drop|hit|bump)|"
                r"(?:keeping|keep|leaving|leave|protecting|protect|preserving|preserve))\s+",
                "",
                cl_clean,
            ).strip()
            body = re.sub(r"\b(?:still|untouched|in\s+place|stationary|upright)\b", "", body).strip()
            p_ents = _extract_subject_entities(body, last_movables) or _extract_fixture_targets(body, last_fixtures, [])
            for pe in p_ents:
                protected_roles.add(pe.label if pe.role == "moka_pot" else pe.role)
                tag = f"preserve:{pe.label}"
                if tag not in protect_items:
                    protect_items.append(tag)
            continue

        lead_idx = 1 if cl_toks[0] in ("first", "please", "now") and len(cl_toks) > 1 else 0
        lead = cl_toks[lead_idx]

        # 3b. Pick lead-in consumed by immediately following placement clause
        if lead in _PICK_VERBS and c_idx + 1 < len(raw_clauses):
            pick_body = re.sub(r"^(?:(?:first|please|now)\s+)?(?:pick up|pick|grab|take|lift)\s+", "", cl_clean)
            picked = _extract_subject_entities(pick_body, last_movables)
            if _pick_consumed_by_next(raw_clauses[c_idx + 1], picked):
                last_movables = list(picked)
                continue

        # 3c. Placement / Push clause: MUST bind subject from left, target from right, AND matching relation/direction!
        split = _split_target_prep(cl_clean)
        if split is not None and (lead in (_PLACEMENT_VERBS | _PUSH_VERBS) or lead in ("rest", "lay", "deposit", "insert", "load")):
            left_part, exp_rel, right_part = split
            body_left = re.sub(
                r"^(?:(?:first|please|now)\s+)?(?:put|place|move|set|drop|transfer|store|rest|lay|deposit|insert|load|push|slide)\s+",
                "",
                left_part,
            ).strip()
            exp_subjs = _extract_subject_entities(body_left, last_movables)
            dst_mentions = _find_role_mentions(right_part)
            if _unresolved_receiver(right_part, dst_mentions):
                audit["unexplained_requirements"].append(f"unresolved_receiver:{right_part}")
                continue
            exp_dst: EntityRef | None = None
            if dst_mentions:
                dst_quals, _ = _extract_unconsumed_qualifiers(
                    right_part, [(s, e) for s, e, _, _ in dst_mentions]
                )
                exp_dst = EntityRef(dst_mentions[0][2], qualifiers=dst_quals)
            elif (not right_part and exp_rel == "in") or re.search(r"\b(?:it|inside)\b", right_part):
                if last_fixtures:
                    exp_dst = last_fixtures[-1]
            else:
                slug = _residual_unknown_slug(right_part)
                if slug:
                    exp_dst = EntityRef(slug)

            if not exp_subjs or exp_dst is None:
                audit["unexplained_requirements"].append(f"unparsed_clause_arguments:{cl_clean}")
                continue

            expected_verb = "push" if lead in _PUSH_VERBS else "place"
            for exp_s in exp_subjs:
                exp_goal = GoalSpec(expected_verb, exp_s, exp_dst, exp_rel, "final", condition=expected_cond)
                matched_idx = None
                for g_idx, g in enumerate(parsed.goals):
                    if g_idx in used_goal_indices:
                        continue
                    exact, _, _ = _canonicalize_goal_against_obligation(
                        g,
                        exp_goal,
                        single_mug_instruction=single_mug,
                        instruction_words=words,
                        contrastive_families=contrastive_families,
                    )
                    if not exact:
                        continue
                    # If evidence_span is supplied, it must not contradict this clause
                    if g.evidence_span:
                        ev_c = _clean_text(g.evidence_span)
                        if ev_c not in cl_clean and cl_clean not in ev_c:
                            continue
                    matched_idx = g_idx
                    break
                if matched_idx is None:
                    audit["unexplained_requirements"].append(
                        f"clause_argument_or_relation_mismatch:{exp_goal.key} in clause {cl_clean!r}"
                    )
                else:
                    used_goal_indices.add(matched_idx)
                    clause_goal_positions.append((matched_idx, c_idx))
                    audit["evidence_checks"].append(
                        {
                            "goal": parsed.goals[matched_idx].key,
                            "clause": cl_clean,
                            "evidence_span": parsed.goals[matched_idx].evidence_span or None,
                            "grounded": True,
                        }
                    )
            last_movables = list(exp_subjs)
            last_fixtures = [exp_dst]
            continue

        # 3d. Single-argument action clause (ignite/turn_on, extinguish/turn_off, open, close, pick)
        if lead in ("ignite", "light", "start", "activate", "heat") or (
            lead in ("turn", "switch", "flip") and "on" in cl_toks[1:]
        ):
            allowed_verbs = {"turn_on"}
            body = re.sub(
                r"^(?:(?:first|please|now)\s+)?(?:ignite|light|start|activate|heat|(?:turn|switch|flip)\s+on)\s+",
                "",
                cl_clean,
            ).strip()
            body = re.sub(r"\s+on$", "", body).strip()
            exp_targets = _extract_fixture_targets(body, last_fixtures, [])
        elif lead in ("extinguish", "deactivate", "stop") or (
            lead in ("turn", "switch", "flip") and "off" in cl_toks[1:]
        ):
            allowed_verbs = {"turn_off"}
            body = re.sub(
                r"^(?:(?:first|please|now)\s+)?(?:extinguish|deactivate|stop|(?:turn|switch|flip)\s+off)\s+",
                "",
                cl_clean,
            ).strip()
            body = re.sub(r"\s+off$", "", body).strip()
            exp_targets = _extract_fixture_targets(body, last_fixtures, [])
        elif lead in ("open", "pull"):
            allowed_verbs = {"open"}
            body = re.sub(r"^(?:(?:first|please|now)\s+)?(?:pull\s+open|open|pull)\s+", "", cl_clean).strip()
            exp_targets = _extract_fixture_targets(body, last_fixtures, [])
        elif lead in ("close", "shut"):
            allowed_verbs = {"close"}
            body = re.sub(r"^(?:(?:first|please|now)\s+)?(?:close|shut)\s+", "", cl_clean).strip()
            exp_targets = _extract_fixture_targets(body, last_fixtures, [])
        elif lead in _PICK_VERBS:
            allowed_verbs = {"pick"}
            body = re.sub(r"^(?:(?:first|please|now)\s+)?(?:pick up|pick|grab|take|lift)\s+", "", cl_clean).strip()
            exp_targets = _extract_subject_entities(body, last_movables)
        else:
            audit["unexplained_requirements"].append(f"unrecognized_action_clause:{cl_clean}")
            continue

        if not exp_targets:
            audit["unexplained_requirements"].append(f"unresolved_clause_target:{cl_clean}")
            continue

        for exp_t in exp_targets:
            matched_idx = None
            for g_idx, g in enumerate(parsed.goals):
                if g_idx in used_goal_indices:
                    continue
                if g.verb not in allowed_verbs or g.target is not None:
                    continue
                subj_ok, q_err = _entity_pair_match(
                    g.subject,
                    exp_t,
                    single_mug_instruction=single_mug,
                    instruction_words=words,
                    contrastive_families=contrastive_families,
                )
                if not subj_ok or q_err:
                    continue
                if g.evidence_span:
                    ev_c = _clean_text(g.evidence_span)
                    if ev_c not in cl_clean and cl_clean not in ev_c:
                        continue
                matched_idx = g_idx
                break
            if matched_idx is None:
                audit["unexplained_requirements"].append(
                    f"unmatched_clause_goal:{sorted(allowed_verbs)}({exp_t.label}) in {cl_clean!r}"
                )
            else:
                used_goal_indices.add(matched_idx)
                clause_goal_positions.append((matched_idx, c_idx))
                audit["evidence_checks"].append(
                    {
                        "goal": parsed.goals[matched_idx].key,
                        "clause": cl_clean,
                        "evidence_span": parsed.goals[matched_idx].evidence_span or None,
                        "grounded": True,
                    }
                )
        if "pick" in allowed_verbs:
            last_movables = list(exp_targets)
        else:
            last_fixtures = list(exp_targets)

    # 4. Reject any extra ungrounded proposed goals OR conflicts with explicit protections
    for g_idx, g in enumerate(parsed.goals):
        if g_idx not in used_goal_indices:
            audit["ungrounded_proposed_goals"].append(f"ungrounded_extra_goal:{g.key}")
        if (g.subject.role in protected_roles or g.subject.label in protected_roles) and g.verb in (
            "place", "pick", "push", "handover"
        ):
            audit["unexplained_requirements"].append(f"violates_explicit_protection:{g.subject.role}")

    # 5. Causal edges & explicit ordering verification
    causal_edges: list[tuple[str, str]] = []
    opened_pos: dict[str, int] = {}
    placed_pos: dict[str, list[tuple[int, str]]] = {}
    for idx, g in enumerate(parsed.goals):
        if g.verb == "open":
            opened_pos[g.subject.role] = idx
        elif g.verb == "place" and g.target is not None:
            placed_pos.setdefault(g.target.role, []).append((idx, g.key))
            if g.target.role in opened_pos:
                if opened_pos[g.target.role] > idx:
                    audit["unexplained_requirements"].append(
                        f"causal order violated: open({g.target.role}) must precede {g.key}"
                    )
                causal_edges.append((parsed.goals[opened_pos[g.target.role]].key, g.key))
        elif g.verb == "close":
            if g.subject.role in opened_pos:
                if opened_pos[g.subject.role] > idx:
                    audit["unexplained_requirements"].append(
                        f"causal order violated: open({g.subject.role}) must precede {g.key}"
                    )
                causal_edges.append((parsed.goals[opened_pos[g.subject.role]].key, g.key))
            for p_idx, p_key in placed_pos.get(g.subject.role, ()):
                if p_idx > idx:
                    audit["unexplained_requirements"].append(
                        f"causal order violated: {p_key} must precede {g.key}"
                    )
                causal_edges.append((p_key, g.key))

    ordered = bool(words & {"then", "first", "before"})
    if ordered and len(clause_goal_positions) >= 2:
        by_goal_idx = dict(clause_goal_positions)
        ordered_clause_indices = [by_goal_idx[i] for i in range(len(parsed.goals)) if i in by_goal_idx]
        if any(
            ordered_clause_indices[i] > ordered_clause_indices[i + 1]
            for i in range(len(ordered_clause_indices) - 1)
        ):
            audit["unexplained_requirements"].append("explicit_order_violated_against_instruction_clauses")

    if audit["ungrounded_proposed_goals"] or audit["unexplained_requirements"]:
        return False, None, audit

    # Build canonicalized goals with lifetimes preserved
    final_goals: list[GoalSpec] = []
    has_close_roles = {g.subject.role for g in parsed.goals if g.verb == "close"}
    has_place_targets = {g.target.role for g in parsed.goals if g.verb == "place" and g.target is not None}
    for g in parsed.goals:
        life = g.lifetime
        if g.verb == "open":
            if g.subject.role in has_close_roles:
                life = "temporary"
            elif g.subject.role in has_place_targets:
                life = "maintain"
        elif g.verb == "turn_on" and len(parsed.goals) > 1:
            life = "maintain"
        # Normalize non-contrastive inherent qualifiers on accepted goal entities
        subj_q = _normalize_inherent_qualifiers(
            g.subject, instruction_words=words, contrastive_families=contrastive_families
        )
        norm_subj = EntityRef(g.subject.role, g.subject.instance_slot, g.subject.spatial_ref, subj_q)
        norm_tgt = None
        if g.target is not None:
            tgt_q = _normalize_inherent_qualifiers(
                g.target, instruction_words=words, contrastive_families=contrastive_families
            )
            norm_tgt = EntityRef(g.target.role, g.target.instance_slot, g.target.spatial_ref, tgt_q)
        final_goals.append(
            GoalSpec(g.verb, norm_subj, norm_tgt, g.relation, life, evidence_span=g.evidence_span, condition=g.condition)
        )

    synthetic_ob = TaskObligation(
        instruction=instruction,
        goals=tuple(final_goals),
        ordered=ordered,
        causal_edges=tuple(dict.fromkeys(causal_edges)),
        protect=tuple(protect_items),
        status="ok",
        clause_spans=obligation.clause_spans,
        conditions=tuple(raw_conds),
    )
    plan = _build_plan_from_parsed(
        instruction, synthetic_ob, final_goals, parsed.directives, is_recovery=False
    )
    return True, plan, audit


def verify_program(
    source: str,
    instruction: str,
    *,
    skill_checker: Any | None = None,
    capability: EmbodimentCapability | None = None,
    completed: dict[str, Any] | set[str] | None = None,
    is_recovery: bool = False,
) -> ProgramVerification:
    """Run separate permission, semantic coverage, and skill feasibility verification."""
    obligation = extract_obligations(instruction)
    try:
        parsed = parse_program_ast(source)
    except InvalidProgram as exc:
        return ProgramVerification(
            permission_ok=False,
            coverage_ok=False,
            skill_status="rejected",
            obligation=obligation,
            permission_errors=(str(exc),),
            error_category="invalid_program",
            resolution="permission_rejected",
        )

    # Handle explicit refusal calls (unsupported / ambiguous)
    if parsed.refusal is not None:
        kind, msg = parsed.refusal
        if obligation.status != "ok":
            # Correctly refused an unsupported or ambiguous instruction
            return ProgramVerification(
                permission_ok=True,
                coverage_ok=True,
                skill_status="ambiguous_referent" if kind == "ambiguous" else "rejected",
                obligation=obligation,
                explicit_refusal=f"{kind}: {msg}",
                error_category="explicit_refusal",
                resolution="refusal_accepted",
            )
        return ProgramVerification(
            permission_ok=True,
            coverage_ok=False,
            skill_status="ambiguous_referent" if kind == "ambiguous" else "rejected",
            obligation=obligation,
            coverage_errors=(f"program refused valid instruction ({kind}: {msg})",),
            explicit_refusal=f"{kind}: {msg}",
            error_category="understanding_error",
            resolution="refusal_rejected",
            conflict_report={
                "instruction": instruction,
                "proposed_refusal": f"{kind}: {msg}",
                "rule_goals": [g.key for g in obligation.goals],
                "clause_spans": list(obligation.clause_spans),
                "unexplained_tokens": list(obligation.unexplained_tokens),
            },
        )

    if obligation.status != "ok":
        # Disagreement resolution: do NOT let a hand-written rule parser blindly veto a
        # complete, text-grounded model program solely on its own parse failure.
        if not is_recovery and parsed.goals:
            ok_override, override_plan, audit = _audit_model_plan_against_text(
                parsed, instruction, obligation
            )
            if ok_override and override_plan is not None:
                res = _check_skills_stage(
                    override_plan,
                    obligation,
                    skill_checker,
                    capability,
                    resolution="model_text_grounded_override",
                    conflict_report=audit,
                    goal_evidence=tuple(audit["evidence_checks"]),
                )
                return res
            return ProgramVerification(
                permission_ok=True,
                coverage_ok=False,
                skill_status="ambiguous_referent" if obligation.status == "ambiguous" else "rejected",
                obligation=obligation,
                coverage_errors=(
                    f"instruction {obligation.status}: {obligation.reason}",
                    *audit.get("ungrounded_proposed_goals", ()),
                    *audit.get("unexplained_requirements", ()),
                ),
                error_category="understanding_error",
                resolution="disagreement_rejected",
                conflict_report=audit,
            )
        return ProgramVerification(
            permission_ok=True,
            coverage_ok=False,
            skill_status="ambiguous_referent" if obligation.status == "ambiguous" else "rejected",
            obligation=obligation,
            coverage_errors=(f"instruction {obligation.status}: {obligation.reason}",),
            error_category="understanding_error",
            resolution="disagreement_rejected",
            conflict_report={
                "instruction": instruction,
                "rule_status": obligation.status,
                "rule_reason": obligation.reason,
                "proposed_goals": [g.key for g in parsed.goals],
                "clause_spans": list(obligation.clause_spans),
                "unexplained_tokens": list(obligation.unexplained_tokens),
            },
        )

    completed_keys = set(completed or ())
    required_goals = (
        [g for g in obligation.goals if g.key not in completed_keys and g.legacy_key not in completed_keys]
        if is_recovery
        else list(obligation.goals)
    )

    # Recovery rescan-only program: allowed ONLY during recovery when rescan directive is given
    if is_recovery and not parsed.goals and any(d.kind == "rescan" for d in parsed.directives):
        plan = _build_plan_from_parsed(
            instruction, obligation, required_goals, parsed.directives, is_recovery=True
        )
        return _check_skills_stage(plan, obligation, skill_checker, capability)

    # Recovery directive-only patch (e.g., avoid_side / park / prefer_order without repeating goals):
    # Still require explicit remaining goals if goals were provided; if only directives were given
    # during recovery, inherit required_goals only when directives are non-empty.
    proposed_goals = list(parsed.goals)
    if is_recovery and not proposed_goals and parsed.directives:
        proposed_goals = list(required_goals)

    # Validate any model-supplied evidence_span against the actual instruction text
    clean_instr = _clean_text(instruction)
    evidence_errors: list[str] = []
    goal_ev_records: list[dict[str, Any]] = []
    for g in proposed_goals:
        if g.evidence_span:
            ev_clean = _clean_text(g.evidence_span)
            if ev_clean and ev_clean not in clean_instr:
                evidence_errors.append(
                    f"fabricated evidence span for {g.key}: {g.evidence_span!r} not in instruction"
                )
            goal_ev_records.append({"goal": g.key, "evidence_span": g.evidence_span, "grounded": ev_clean in clean_instr})
    if evidence_errors:
        return ProgramVerification(
            permission_ok=True,
            coverage_ok=False,
            skill_status="rejected",
            obligation=obligation,
            coverage_errors=tuple(evidence_errors),
            error_category="understanding_error",
            resolution="disagreement_rejected",
            goal_evidence=tuple(goal_ev_records),
        )

    # Check duplicate proposed goals
    if len({g.key for g in proposed_goals}) != len(proposed_goals):
        return ProgramVerification(
            permission_ok=True,
            coverage_ok=False,
            skill_status="rejected",
            obligation=obligation,
            coverage_errors=("duplicate goal in program",),
            error_category="understanding_error",
            resolution="disagreement_rejected",
        )

    mug_roles = {
        g.subject.role
        for g in obligation.goals
        if g.subject.role in ("white_mug", "yellow_white_mug", "red_mug", "mug")
    }
    single_mug = len(mug_roles) == 1
    instr_words = _instruction_attributes(clean_instr)
    contrastive_families = _detect_contrastive_families(clean_instr)

    matched_req: dict[int, int] = {}  # proposed_idx -> required_idx
    used_req: set[int] = set()
    relation_mismatches: list[str] = []
    referent_mismatches: list[str] = []

    # First pass: exact matches
    for p_idx, p_goal in enumerate(proposed_goals):
        for r_idx, r_goal in enumerate(required_goals):
            if r_idx in used_req:
                continue
            exact, _, _ = _canonicalize_goal_against_obligation(
                p_goal,
                r_goal,
                single_mug_instruction=single_mug,
                instruction_words=instr_words,
                contrastive_families=contrastive_families,
            )
            if exact:
                matched_req[p_idx] = r_idx
                used_req.add(r_idx)
                break

    # Second pass: diagnose relation / spatial-referent / qualifier / target-surface mismatches cleanly
    unmatched_proposed = [i for i in range(len(proposed_goals)) if i not in matched_req]
    unmatched_required = [i for i in range(len(required_goals)) if i not in used_req]

    diagnosed_p: set[int] = set()
    diagnosed_r: set[int] = set()
    for p_idx in unmatched_proposed:
        p_goal = proposed_goals[p_idx]
        for r_idx in unmatched_required:
            if r_idx in diagnosed_r:
                continue
            r_goal = required_goals[r_idx]
            _, rel_err, ref_err = _canonicalize_goal_against_obligation(
                p_goal,
                r_goal,
                single_mug_instruction=single_mug,
                instruction_words=instr_words,
                contrastive_families=contrastive_families,
            )
            if rel_err or ref_err:
                relation_mismatches.extend(rel_err)
                referent_mismatches.extend(ref_err)
                diagnosed_p.add(p_idx)
                diagnosed_r.add(r_idx)
                break
            # Detect cabinet_top vs top_drawer or swapped receivers for same subject
            if (
                p_goal.verb == r_goal.verb == "place"
                and _roles_compatible(
                    p_goal.subject.role, r_goal.subject.role, single_mug_instruction=single_mug
                )
                and p_goal.target is not None
                and r_goal.target is not None
                and p_goal.target.role != r_goal.target.role
            ):
                relation_mismatches.append(
                    f"target mismatch for {r_goal.subject.role}: "
                    f"got {p_goal.relation}({p_goal.target.role}), "
                    f"expected {r_goal.relation}({r_goal.target.role})"
                )
                diagnosed_p.add(p_idx)
                diagnosed_r.add(r_idx)
                break

    missing_goals = tuple(
        f"missing goal: {required_goals[i].key}"
        for i in unmatched_required
        if i not in diagnosed_r
    )
    extra_goals = tuple(
        f"unrequested goal: {proposed_goals[i].key}"
        for i in unmatched_proposed
        if i not in diagnosed_p
    )

    order_errors: list[str] = []
    if not missing_goals and not extra_goals and not relation_mismatches and not referent_mismatches:
        # Preserve proposed execution order (canonicalized to obligation's GoalSpecs, retaining model evidence_span)
        canonical_ordered = []
        for i in range(len(proposed_goals)):
            req_g = required_goals[matched_req[i]]
            ev = proposed_goals[i].evidence_span or req_g.evidence_span
            canonical_ordered.append(
                GoalSpec(
                    req_g.verb,
                    req_g.subject,
                    req_g.target,
                    req_g.relation,
                    req_g.lifetime,
                    ev,
                    condition=req_g.condition,
                )
            )
        pos_by_key = {g.key: i for i, g in enumerate(canonical_ordered)}
        # Check explicit ordering if instruction specifies sequential order
        if obligation.ordered:
            expected_order = [g.key for g in required_goals]
            actual_order = [g.key for g in canonical_ordered]
            if actual_order != expected_order:
                order_errors.append(
                    f"explicit order violated: got {actual_order}, expected {expected_order}"
                )
        # Check causal edges (e.g. open before in, in before close, before-clauses)
        for before_key, after_key in obligation.causal_edges:
            if before_key in pos_by_key and after_key in pos_by_key:
                if pos_by_key[before_key] > pos_by_key[after_key]:
                    order_errors.append(f"causal order violated: {before_key} must precede {after_key}")
    else:
        canonical_ordered = []

    coverage_ok = not (
        missing_goals or extra_goals or relation_mismatches or referent_mismatches or order_errors
    )
    if not coverage_ok:
        return ProgramVerification(
            permission_ok=True,
            coverage_ok=False,
            skill_status="rejected",
            obligation=obligation,
            missing_goals=missing_goals,
            extra_goals=extra_goals,
            relation_mismatches=tuple(relation_mismatches),
            referent_mismatches=tuple(referent_mismatches),
            order_errors=tuple(order_errors),
            error_category="understanding_error",
            resolution="disagreement_rejected",
            conflict_report={
                "instruction": instruction,
                "proposed_goals": [g.key for g in proposed_goals],
                "rule_goals": [g.key for g in required_goals],
                "clause_spans": list(obligation.clause_spans),
                "unknown_roles": list(obligation.unknown_roles),
                "unexplained_tokens": list(obligation.unexplained_tokens),
                "missing_goals": list(missing_goals),
                "extra_goals": list(extra_goals),
                "relation_mismatches": list(relation_mismatches),
                "referent_mismatches": list(referent_mismatches),
                "order_errors": list(order_errors),
            },
        )

    plan = _build_plan_from_parsed(
        instruction, obligation, canonical_ordered, parsed.directives, is_recovery=is_recovery
    )
    ev_out = tuple(
        {"goal": g.key, "evidence_span": g.evidence_span, "grounded": True}
        for g in canonical_ordered
    )
    return _check_skills_stage(
        plan,
        obligation,
        skill_checker,
        capability,
        resolution="rule_agreement",
        goal_evidence=ev_out,
    )


def _check_skills_stage(
    plan: ProgramPlan,
    obligation: TaskObligation,
    skill_checker: Any | None,
    capability: EmbodimentCapability | None,
    *,
    resolution: str = "rule_agreement",
    conflict_report: dict[str, Any] | None = None,
    goal_evidence: tuple[dict[str, Any], ...] = (),
) -> ProgramVerification:
    ungrounded: list[str] = []
    protected = {k.removeprefix("preserve:") for k in plan.protect if k.startswith("preserve:")}
    other = other_pot_label(obligation.goals)
    if other:
        protected.discard(other)
    moved = {g.subject.role for g in (*obligation.goals, *plan.goals)}
    for family, specific in (("mug", {"white_mug","red_mug","yellow_white_mug"}),
                             ("plate", {"left_plate", "right_plate"})):
        if moved & specific:
            moved.add(family)
        elif family in moved:
            moved.update(specific)
    if (any(d.kind == "protect" and d.condition is not None for d in plan.directives)
            or protected & moved or not protected <= CANONICAL_ROLES):
        return ProgramVerification(
            permission_ok=True, coverage_ok=False, skill_status="rejected",
            obligation=obligation, error_category="contradiction",
            coverage_errors=("unbound, conditional or conflicting protection",),
            resolution="disagreement_rejected",
        )
    for g in plan.goals:
        if g.subject.instance_slot is not None and g.subject.spatial_ref is not None:
            ungrounded.append(g.subject.label)
        if g.subject.role not in CANONICAL_ROLES and g.subject.role not in ungrounded:
            ungrounded.append(g.subject.role)
        for q in g.subject.qualifiers:
            if g.subject.role == "moka_pot" and (
                    (other and other_pot_label((g,)) == other)
                    or (ordered_pots(obligation.goals, obligation.ordered)
                        and ordered_pots(plan.goals, plan.ordered))):
                continue
            if q not in _GROUNDED_QUALIFIERS or g.subject.role not in ("bowl", "plate"):
                label = g.subject.label
                if label not in ungrounded:
                    ungrounded.append(label)
        if g.target is not None:
            if g.target.role not in CANONICAL_ROLES and g.target.role not in ungrounded:
                ungrounded.append(g.target.role)
            for q in g.target.qualifiers:
                if q not in _GROUNDED_QUALIFIERS or g.target.role not in ("bowl", "plate"):
                    label = g.target.label
                    if label not in ungrounded:
                        ungrounded.append(label)

    if skill_checker is None:
        from .skills import default_skill_registry

        skill_checker = default_skill_registry()
    cap = capability or libero_panda_capability()
    missing = list(skill_checker.check_plan_support(plan, cap))
    if ungrounded:
        for role in ungrounded:
            msg = f"ungrounded role or qualifier {role!r}: no physical affordance or object binding"
            if not any(role in m for m in missing):
                missing.append(msg)
        return ProgramVerification(
            permission_ok=True,
            coverage_ok=True,
            skill_status="missing_skill",
            plan=plan,
            obligation=obligation,
            missing_skills=tuple(missing),
            ungrounded_roles=tuple(ungrounded),
            error_category="unresolvable_binding",
            resolution=resolution,
            conflict_report=conflict_report,
            goal_evidence=goal_evidence,
        )
    if missing:
        return ProgramVerification(
            permission_ok=True,
            coverage_ok=True,
            skill_status="missing_skill",
            plan=plan,
            obligation=obligation,
            missing_skills=tuple(missing),
            error_category="missing_capability",
            resolution=resolution,
            conflict_report=conflict_report,
            goal_evidence=goal_evidence,
        )
    return ProgramVerification(
        permission_ok=True,
        coverage_ok=True,
        skill_status="supported",
        plan=plan,
        obligation=obligation,
        error_category="none",
        resolution=resolution,
        conflict_report=conflict_report,
        goal_evidence=goal_evidence,
    )


def compile_program(
    source: str,
    instruction: str,
    *,
    skill_checker: Any | None = None,
    capability: EmbodimentCapability | None = None,
    completed: dict[str, Any] | set[str] | None = None,
    is_recovery: bool = False,
) -> ProgramPlan:
    """Compile a Stage 5 program, raising InvalidProgram on permission/coverage/skill failures."""
    result = verify_program(
        source,
        instruction,
        skill_checker=skill_checker,
        capability=capability,
        completed=completed,
        is_recovery=is_recovery,
    )
    if not result.ok_to_execute or result.plan is None:
        raise InvalidProgram(result.summary_error())
    return result.plan


def _format_entity_expr(
    entity: EntityRef,
    lines: list[str],
    bound_vars: dict[str, str],
    var_counter: list[int],
) -> str:
    if entity.spatial_ref is not None and not entity.qualifiers and entity.instance_slot is None:
        ref = entity.spatial_ref
        key = entity.label
        if key not in bound_vars:
            var_counter[0] += 1
            var_name = f"obj_{var_counter[0]}"
            anchors = ", ".join(f'"{a}"' for a in ref.anchors)
            lines.append(f'{var_name} = select("{entity.role}", "{ref.predicate}", {anchors})')
            bound_vars[key] = var_name
        return bound_vars[key]
    if entity.qualifiers and len(entity.qualifiers) == 1 and entity.spatial_ref is None and entity.instance_slot is None:
        key = entity.label
        if key not in bound_vars:
            var_counter[0] += 1
            var_name = f"obj_{var_counter[0]}"
            lines.append(f'{var_name} = select("{entity.role}", "{entity.qualifiers[0]}")')
            bound_vars[key] = var_name
        return bound_vars[key]
    return f'"{entity.label}"'


def rule_baseline_v5(instruction: str) -> str:
    """Switchable Stage 5 deterministic rule baseline (separate from legacy reference())."""
    obligation = extract_obligations(instruction)
    if obligation.status == "ambiguous":
        return f'ambiguous("{obligation.reason}")'
    if obligation.status != "ok":
        return f'unsupported("{obligation.reason}")'

    lines: list[str] = []
    for item in obligation.protect:
        if item.startswith("preserve:"):
            lines.append(f'protect("{item.removeprefix("preserve:")}")')
    bound_vars: dict[str, str] = {}
    var_counter = [0]
    for goal in obligation.goals:
        subj_expr = _format_entity_expr(goal.subject, lines, bound_vars, var_counter)
        tgt_expr = (
            _format_entity_expr(goal.target, lines, bound_vars, var_counter)
            if goal.target is not None
            else '""'
        )

        if goal.verb == "place":
            assert goal.target is not None
            default_rel = _default_place_relation(goal.target.role)
            if goal.relation == default_rel:
                stmt = f"place({subj_expr}, {tgt_expr})"
            else:
                stmt = f'place({subj_expr}, {tgt_expr}, relation="{goal.relation}")'
        elif goal.verb == "open":
            if goal.subject.role in DRAWER_ROLES and not goal.subject.qualifiers:
                stmt = f'open_drawer("{goal.subject.role}")'
            else:
                stmt = f"open({subj_expr})"
        elif goal.verb == "close":
            if goal.subject.role == "microwave" and not goal.subject.qualifiers:
                stmt = f'close_door("{goal.subject.role}")'
            elif goal.subject.role in DRAWER_ROLES and not goal.subject.qualifiers:
                stmt = f'close_drawer("{goal.subject.role}")'
            else:
                stmt = f"close({subj_expr})"
        elif goal.verb == "turn_on":
            stmt = f"turn_on({subj_expr})"
        elif goal.verb == "turn_off":
            stmt = f"turn_off({subj_expr})"
        elif goal.verb == "push":
            assert goal.target is not None
            stmt = f"push({subj_expr}, {tgt_expr})"
        elif goal.verb == "pick":
            stmt = f"pick({subj_expr})"
        elif goal.verb == "handover":
            assert goal.target is not None
            stmt = f"handover({subj_expr}, {tgt_expr})"
        else:
            continue

        if goal.condition is not None:
            c = goal.condition
            c_args = ", ".join(f'"{a}"' for a in c.args)
            c_expr = f"not {c.predicate}({c_args})" if c.negated else f"{c.predicate}({c_args})"
            lines.append(f"if {c_expr}:")
            lines.append(f"    {stmt}")
        else:
            lines.append(stmt)
    return "\n".join(lines)
