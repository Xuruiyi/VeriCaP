"""Part- and constraint-driven skill catalog and candidate selector for Stage 5."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .capabilities import EmbodimentCapability
from .semantics import GoalSpec, ProgramPlan

# ---------------------------------------------------------------------------
# Physical affordance tables (purely object / receiver geometry classes)
# ---------------------------------------------------------------------------

OBJECT_PART_AFFORDANCES: dict[str, tuple[str, ...]] = {
    "bowl": ("rim",),
    "alphabet_soup": ("package_can", "package_tilted_end"),
    "tomato_sauce": ("package_can", "package_tilted_end"),
    "cream_cheese": ("package_box", "package_tilted_end"),
    "butter": ("package_box", "package_tilted_end"),
    "chocolate_pudding": ("package_box", "package_tilted_end"),
    "orange_juice": ("package_carton", "package_tilted_end"),
    "milk": ("package_carton", "package_tilted_end"),
    "ketchup": ("package_bottle", "package_tilted_end"),
    "bbq_sauce": ("package_bottle", "package_tilted_end"),
    "salad_dressing": ("package_bottle", "package_tilted_end"),
    "white_mug": ("mug_rim", "mug_handle"),
    "yellow_white_mug": ("mug_rim", "mug_handle"),
    "red_mug": ("mug_rim", "mug_handle"),
    "mug": ("mug_rim", "mug_handle"),
    "moka_pot": ("pot_handle",),
    "book": ("edge",),
    "wine_bottle": ("bottle_neck",),
    "plate": ("pushable_disc",),
    "red_block": ("block_sides",),
    "red_bar": ("bar_ends",),
}

RECEIVER_PART_AFFORDANCES: dict[str, tuple[str, ...]] = {
    "basket": ("open_bin",),
    "wooden_tray": ("open_bin", "flat_surface"),
    "plate": ("flat_surface", "adjacent_surface"),
    "left_plate": ("flat_surface", "adjacent_surface"),
    "right_plate": ("flat_surface", "adjacent_surface"),
    "cabinet_top": ("flat_surface", "adjacent_surface"),
    "stove": ("flat_surface", "adjacent_surface", "dial"),
    "bowl": ("bowl_cavity", "flat_surface"),
    "top_drawer": ("drawer_cavity", "rail"),
    "middle_drawer": ("drawer_cavity", "rail"),
    "bottom_drawer": ("drawer_cavity", "rail"),
    "back_compartment": ("slot_bay",),
    "caddy": ("table_beside_caddy",),
    "microwave": ("hinged_cavity", "door_hinge"),
    "wine_rack": ("sloped_rack",),
    "stove_front": ("corridor_region",),
    "target_zone": ("flat_surface",),
    "square_socket": ("guided_aperture",),
    "secondary_arm": ("receiving_gripper",),
}

# Relative height class used by backward clearance ranking (metres, approximate public prior)
_OBJECT_HEIGHT_PRIOR_M: dict[str, float] = {
    "chocolate_pudding": 0.04,
    "cream_cheese": 0.04,
    "butter": 0.04,
    "bowl": 0.055,
    "alphabet_soup": 0.09,
    "tomato_sauce": 0.09,
    "white_mug": 0.11,
    "yellow_white_mug": 0.11,
    "red_mug": 0.11,
    "mug": 0.11,
    "book": 0.14,
    "moka_pot": 0.15,
    "bbq_sauce": 0.13,
    "ketchup": 0.15,
    "salad_dressing": 0.15,
    "milk": 0.16,
    "orange_juice": 0.16,
    "wine_bottle": 0.18,
}


@dataclass(frozen=True)
class SkillSpec:
    """Declarative skill contract: parts, capabilities, contacts, effects, and checks."""

    name: str
    verbs: tuple[str, ...]
    relations: tuple[str, ...]
    subject_parts: tuple[str, ...]
    target_parts: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    preconditions: str
    propose: str
    effects: str
    postcondition_check: str
    allowed_contacts: tuple[str, ...] = ()
    supports_grouping: bool = False
    max_same_target_instances: int | None = None
    priority: int = 10

    def matches(
        self,
        goal: GoalSpec,
        capability: EmbodimentCapability,
    ) -> tuple[bool, str | None, str | None]:
        """Return (matched, failure_category, failure_reason)."""
        if goal.verb not in self.verbs:
            return False, None, None
        if self.relations and goal.relation and goal.relation not in self.relations:
            return False, None, None

        # Check physical parts
        if goal.verb in ("open", "close", "turn_on", "turn_off"):
            subj_parts = RECEIVER_PART_AFFORDANCES.get(goal.subject.role, ())
        else:
            subj_parts = OBJECT_PART_AFFORDANCES.get(goal.subject.role, ())
        if not set(subj_parts).intersection(self.subject_parts):
            return False, None, None

        if self.target_parts:
            if goal.target is None:
                return False, None, None
            tgt_parts = RECEIVER_PART_AFFORDANCES.get(goal.target.role, ())
            if not set(tgt_parts).intersection(self.target_parts):
                return False, None, None
            # A side region and a support surface have distinct executors.
            if self.name == "mug_rim_transfer":
                adjacent = "table_beside_caddy" in tgt_parts
                if (goal.relation == "right_of") != adjacent:
                    return False, None, None
                if adjacent and (goal.subject.spatial_ref or goal.subject.instance_slot is not None):
                    return False, None, None
        elif goal.target is not None:
            return False, None, None

        # Check robot capabilities
        requirements = self.required_capabilities
        if self.name == "generic_block_transfer" and capability.supports("mobile_base"):
            requirements = ("gripper","cartesian_servo")
        missing_caps = [req for req in requirements if not capability.supports(req)]
        if missing_caps:
            return (
                False,
                "capability_missing",
                f"skill {self.name} requires missing capability: {', '.join(missing_caps)}",
            )
        return True, None, None


@dataclass(frozen=True)
class SkillCandidate:
    """One ranked candidate binding a goal (or coordinated group) to a skill and constraints."""

    skill: SkillSpec
    goals: tuple[GoalSpec, ...]
    score: float
    rationale: str
    successor_constraints: dict[str, Any] = field(default_factory=dict)

    @property
    def primary_goal(self) -> GoalSpec:
        return self.goals[0]

    def execution_contract(
        self,
        capability: EmbodimentCapability,
        *,
        estimated_ticks: int | None = None,
    ) -> dict[str, Any]:
        """Bind a skill to the actual payload, budget estimate, and admissible effects."""
        if not self.goals or any(not self.skill.matches(g, capability)[0] for g in self.goals):
            raise ValueError("skill no longer matches the goal or platform")
        if len(self.goals) > 1 and (
            not self.skill.supports_grouping or any(g.target != self.primary_goal.target for g in self.goals)
        ):
            raise ValueError("incompatible skill group")
        if estimated_ticks is not None and estimated_ticks > 0:
            min_ticks = max(50, int(estimated_ticks))
            budget_source = "planner_estimate"
        else:
            min_ticks = 50
            budget_source = "floor_default"
        return dict(
            payloads=[g.subject.label for g in self.goals if g.verb in ("place", "handover")],
            receivers=[g.target.label for g in self.goals if g.target],
            effects=[g.key for g in self.goals],
            min_remaining_ticks=min_ticks,
            budget_source=budget_source,
            allowed_contacts=list(self.skill.allowed_contacts),
            period_s=capability.period_s,
            frame=capability.frame,
        )

    def fresh_effects(self, facts, completed, *, start: int, stop: int) -> dict[str, int]:
        """One dispatch may move a single member of a coordinated group."""
        witnessed = {}
        for goal in self.goals:
            fact = facts.get(goal.key)
            if (goal.key in completed and fact is not None and fact.value is True
                    and start <= fact.step <= completed[goal.key] <= stop
                    and (stop == start or fact.step > start)):
                witnessed[goal.key] = fact.step
        return witnessed

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill.name,
            "goals": [g.key for g in self.goals],
            "score": round(self.score, 4),
            "rationale": self.rationale,
            "successor_constraints": dict(self.successor_constraints),
        }


@dataclass(frozen=True)
class CandidateDecision:
    """Selected candidate plus full trace of ranked and rejected alternatives."""

    chosen: SkillCandidate
    ranked: tuple[SkillCandidate, ...]
    rejected: tuple[dict[str, Any], ...]

    def to_event(self) -> dict[str, Any]:
        return {
            "chosen": self.chosen.to_dict(),
            "alternatives": [c.to_dict() for c in self.ranked[1:]],
            "rejected": list(self.rejected),
        }


class SkillRegistry:
    """Registry that resolves goals via physical part affordances and robot capabilities."""

    def __init__(self, specs: tuple[SkillSpec, ...]):
        self.specs = specs
        self._by_name = {s.name: s for s in specs}

    def get(self, name: str) -> SkillSpec:
        return self._by_name[name]

    def matching_skills(
        self, goal: GoalSpec, capability: EmbodimentCapability
    ) -> tuple[list[SkillSpec], list[str]]:
        matched: list[SkillSpec] = []
        cap_errors: list[str] = []
        for spec in self.specs:
            ok, cat, reason = spec.matches(goal, capability)
            if ok:
                matched.append(spec)
            elif cat == "capability_missing" and reason:
                cap_errors.append(reason)
        matched.sort(key=lambda s: s.priority)
        return matched, cap_errors

    def check_plan_support(
        self, plan: ProgramPlan, capability: EmbodimentCapability
    ) -> list[str]:
        """Return explicit missing-skill/capability descriptions without truncating the plan."""
        missing: list[str] = []
        target_role_counts: dict[tuple[str, str, str], int] = {}
        for goal in plan.goals:
            if goal.verb == "place" and goal.target is not None:
                k = (goal.subject.role, goal.target.role, goal.relation)
                target_role_counts[k] = target_role_counts.get(k, 0) + 1

        checked_multi: set[tuple[str, str, str]] = set()
        for goal in plan.goals:
            matched, cap_errors = self.matching_skills(goal, capability)
            if not matched:
                if cap_errors:
                    missing.append(f"{goal.key}: {cap_errors[0]}")
                else:
                    subj_parts = (
                        RECEIVER_PART_AFFORDANCES.get(goal.subject.role, ())
                        if goal.verb in ("open", "close", "turn_on", "turn_off")
                        else OBJECT_PART_AFFORDANCES.get(goal.subject.role, ())
                    )
                    tgt_parts = (
                        RECEIVER_PART_AFFORDANCES.get(goal.target.role, ())
                        if goal.target
                        else ()
                    )
                    missing.append(
                        f"no registered skill for {goal.key} "
                        f"(subject_parts={subj_parts}, target_parts={tgt_parts})"
                    )
            elif goal.verb == "place" and goal.target is not None:
                k = (goal.subject.role, goal.target.role, goal.relation)
                count = target_role_counts[k]
                if count > 1 and k not in checked_multi:
                    checked_multi.add(k)
                    limits = [s.max_same_target_instances for s in matched if s.max_same_target_instances is not None]
                    if limits and count > max(limits):
                        missing.append(
                            f"skill {matched[0].name} supports at most {max(limits)} "
                            f"{goal.subject.role} instance(s) on {goal.target.role}, requested {count}"
                        )
        return missing

    def select_candidates(
        self,
        pending: list[GoalSpec],
        completed_keys: set[str],
        plan: ProgramPlan,
        capability: EmbodimentCapability,
        *,
        scene_hints: dict[str, Any] | None = None,
        successor_lookahead: bool = True,
        rank_whole_layout: bool = False,
    ) -> CandidateDecision | None:
        """Rank executable candidates from pending goals using backward successor constraints."""
        if not pending:
            return None

        rejected: list[dict[str, Any]] = []
        ready_goals: list[GoalSpec] = []

        # 1. Enforce causal prerequisites and explicit order
        for idx, goal in enumerate(pending):
            unmet_prereqs = [
                before
                for before, after in plan.causal_edges
                if after == goal.key and before not in completed_keys
            ]
            if unmet_prereqs:
                rejected.append(
                    {
                        "goal": goal.key,
                        "category": "prerequisite_unmet",
                        "reason": f"waiting on prerequisite(s): {', '.join(unmet_prereqs)}",
                    }
                )
                continue
            if plan.ordered and idx > 0:
                rejected.append(
                    {
                        "goal": goal.key,
                        "category": "explicit_order",
                        "reason": f"deferred after earlier ordered goal {pending[0].key}",
                    }
                )
                continue
            ready_goals.append(goal)

        if not ready_goals:
            return None

        # 2. Group coordinated open-bin package placements (same skill + open_bin target)
        candidates: list[SkillCandidate] = []
        grouped_targets: set[tuple[str, str]] = set()

        for goal in ready_goals:
            skills, cap_errors = self.matching_skills(goal, capability)
            if not skills:
                rejected.append(
                    {
                        "goal": goal.key,
                        "category": "capability_missing" if cap_errors else "missing_skill",
                        "reason": cap_errors[0] if cap_errors else "no matching skill",
                    }
                )
                continue

            for skill in skills:
                goals_bundle: tuple[GoalSpec, ...] = (goal,)
                if (
                    skill.supports_grouping
                    and goal.condition is None
                    and goal.target is not None
                    and "open_bin" in RECEIVER_PART_AFFORDANCES.get(goal.target.role, ())
                ):
                    gkey = (skill.name, goal.target.role)
                    if gkey in grouped_targets:
                        continue
                    peers = [
                        g
                        for g in ready_goals
                        if g.verb == "place"
                        and g.condition is None
                        and g.target is not None
                        and g.target.role == goal.target.role
                        and skill in self.matching_skills(g, capability)[0]
                    ]
                    if len(peers) > 1:
                        grouped_targets.add(gkey)
                        goals_bundle = tuple(peers)

                constraints, score, rationale = _score_with_successors(
                    skill,
                    goals_bundle,
                    pending,
                    plan,
                    scene_hints=scene_hints,
                    successor_lookahead=successor_lookahead,
                    rank_whole_layout=rank_whole_layout,
                    ready=ready_goals,
                )
                candidates.append(
                    SkillCandidate(
                        skill=skill,
                        goals=goals_bundle,
                        score=score,
                        rationale=rationale,
                        successor_constraints=constraints,
                    )
                )

        if not candidates:
            return None

        candidates.sort(key=lambda c: -c.score)
        chosen = candidates[0]
        for alt in candidates[1:]:
            rejected.append(
                {
                    "goal": [g.key for g in alt.goals],
                    "skill": alt.skill.name,
                    "score": round(alt.score, 4),
                    "category": "lower_rank",
                    "reason": f"outranked by {chosen.skill.name}({chosen.primary_goal.key}): {chosen.rationale}",
                }
            )
        return CandidateDecision(
            chosen=chosen,
            ranked=tuple(candidates),
            rejected=tuple(rejected),
        )


def independent_mug_pair(plan, ready):
    """Only the two unconstrained final cup placements on separate plates."""
    return (
        len(ready) == len(plan.goals) == 2
        and not (plan.ordered or plan.preferred_order or plan.causal_edges or plan.is_recovery
                 or plan.directives or plan.grasp_sides or plan.approaches or plan.avoid_sides)
        and all(g.verb == "place" and g.relation == "on" and g.lifetime == "final"
                and g.condition is None and g.target is not None
                and g.subject.role in ("white_mug", "yellow_white_mug", "red_mug") for g in ready)
        and len({g.subject.role for g in ready}) == 2
        and {g.target.role for g in ready} == {"left_plate", "right_plate"}
    )


def _score_with_successors(
    skill: SkillSpec,
    goals_bundle: tuple[GoalSpec, ...],
    pending: list[GoalSpec],
    plan: ProgramPlan,
    *,
    scene_hints: dict[str, Any] | None = None,
    successor_lookahead: bool = True,
    rank_whole_layout: bool = False,
    ready: list[GoalSpec] | None = None,
) -> tuple[dict[str, Any], float, str]:
    """Back-propagate constraints from pending successors and visible clearance into candidate rank."""
    primary = goals_bundle[0]
    other_pending = [g for g in pending if g not in goals_bundle]
    hints = scene_hints or {}
    constraints: dict[str, Any] = {
        "reserve_closure": False,
        "closure_reserve_ticks": 0,
        "access_lifetime": "final",
        "clear_corridor_for_dial": False,
        "protect_low_adjacent_clearance": False,
        "successor_lookahead": bool(successor_lookahead),
        "avoid_sides": list(plan.avoid_sides.get(primary.subject.role, ())),
        "grasp_side": plan.grasp_sides.get(primary.subject.role),
        "approach": plan.approaches.get(primary.subject.role),
        "force_park": primary.subject.role in plan.park_roles,
        "clearance_m": plan.clearance_m,
    }
    score = 100.0 - skill.priority
    reasons: list[str] = [f"skill={skill.name}"]

    # Same-goal grasp method selection driven by visible clearance, directives, or successor requirements
    role_hints = hints.get(primary.subject.role, {}) if isinstance(hints, dict) else {}
    rim_obstructed = bool(role_hints.get("rim_obstructed", False))
    handle_visible = role_hints.get("handle_visible", True)
    grasp_side = constraints["grasp_side"]
    approach = constraints["approach"]
    if skill.name == "mug_handle_transfer":
        if rim_obstructed:
            # Preserve the handle alternative for this mug, but do not let a
            # difficult grasp outrank a clear, independent rim transfer.
            clear_peer = (
                (successor_lookahead or (rank_whole_layout and independent_mug_pair(plan, ready or ())))
                and not plan.ordered and not plan.preferred_order
                and not grasp_side and not approach and primary.condition is None
                and any(
                    other != primary and other.verb == "place" and other.condition is None
                    and other.relation == primary.relation and other.target is not None
                    and other.target != primary.target
                    and hints.get(other.subject.role, {}).get("rim_obstructed") is False
                    and other.subject.role not in plan.approaches
                    and other.subject.role not in plan.grasp_sides
                    for other in (ready or ())
                )
            )
            if clear_peer:
                constraints["selection_cause"] = "clear_independent_rim_first"
                reasons.append("defer obstructed grasp until clear placement")
            else:
                score += 18.0
                constraints["selection_cause"] = "rim_corridor_obstructed"
                reasons.append("rim_obstructed->prefer_handle_grasp")
        elif grasp_side == "handle" or approach == "side":
            score += 16.0
            constraints["selection_cause"] = "directive_handle"
            reasons.append("directive->prefer_handle_grasp")
        elif not handle_visible:
            score -= 25.0
            reasons.append("handle_not_visible")
    elif skill.name == "mug_rim_transfer":
        if rim_obstructed:
            score -= 18.0
            constraints["selection_cause"] = "rim_corridor_obstructed"
            reasons.append("penalized_rim_obstruction")
        elif grasp_side == "rim" or approach == "top":
            score += 16.0
            constraints["selection_cause"] = "directive_rim"
            reasons.append("directive->prefer_rim_grasp")
        elif grasp_side == "handle" or approach == "side":
            score -= 12.0
            reasons.append("deferred_to_handle_directive")
    elif skill.name == "package_tilted_transfer":
        top_obstructed = any(
            bool(hints.get(g.subject.role, {}).get("top_obstructed", False))
            for g in goals_bundle
            if isinstance(hints, dict)
        )
        tilted_better = any(
            bool(hints.get(g.subject.role, {}).get("tilted_better", False))
            for g in goals_bundle
            if isinstance(hints, dict)
        )
        if top_obstructed and tilted_better:
            score += 18.0
            constraints["selection_cause"] = "top_corridor_obstructed"
            reasons.append("top_obstructed->prefer_tilted_grasp")
        elif role_hints.get("prefer_side_entry") and approach != "top":
            score += 18.0
            constraints["selection_cause"] = "protected_sightline"
            reasons.append("prefer_tilted_side_entry")
        elif approach == "tilted":
            score += 16.0
            constraints["selection_cause"] = "directive_tilted"
            reasons.append("directive->prefer_tilted_grasp")
        elif approach == "top":
            score -= 12.0
            reasons.append("deferred_to_top_directive")
    elif skill.name == "package_transfer":
        top_obstructed = any(
            bool(hints.get(g.subject.role, {}).get("top_obstructed", False))
            for g in goals_bundle
            if isinstance(hints, dict)
        )
        tilted_better = any(
            bool(hints.get(g.subject.role, {}).get("tilted_better", False))
            for g in goals_bundle
            if isinstance(hints, dict)
        )
        if top_obstructed and tilted_better:
            score -= 18.0
            constraints["selection_cause"] = "top_corridor_obstructed"
            reasons.append("penalized_top_obstruction")
        elif approach == "top":
            score += 16.0
            constraints["selection_cause"] = "directive_top"
            reasons.append("directive->prefer_top_grasp")
        elif approach == "tilted":
            score -= 12.0
            reasons.append("deferred_to_tilted_directive")

    # The ranking ablation must never remove a required closure or its budget.
    if primary.target is not None:
        closing_successor = any(
            g.verb == "close" and g.subject.role == primary.target.role for g in other_pending
        )
        if closing_successor:
            constraints["reserve_closure"] = True
            constraints["closure_reserve_ticks"] = (
                600 if primary.target.role == "microwave" else 240
            )
            constraints["access_lifetime"] = "temporary"
            reasons.append(f"reserve_closure({primary.target.role})")

    if primary.verb == "open":
        constraints["access_lifetime"] = primary.lifetime
        score += 15.0
        reasons.append(f"open_prerequisite({primary.lifetime})")

    # Stove dial activation vs placing moka pot on stove: activate dial BEFORE placing tall pot
    if successor_lookahead:
        if primary.verb == "turn_on":
            pot_on_same = any(
                g.verb == "place" and g.target is not None and g.target.role == primary.subject.role
                for g in other_pending
            )
            if pot_on_same:
                score += 20.0
                constraints["clear_corridor_for_dial"] = True
                reasons.append("activate_before_burner_occupancy")
        elif (
            primary.verb == "place"
            and primary.target is not None
            and any(g.verb == "turn_on" and g.subject.role == primary.target.role for g in other_pending)
        ):
            score -= 20.0
            reasons.append("deferred_for_unlit_stove_dial_clearance")

    # A tall item on a shared support can occupy the palm corridor needed
    # to lower its neighbour. Keep explicit orders and causality authoritative.
    shared_layout = rank_whole_layout and not plan.ordered and not plan.preferred_order
    if (shared_layout and primary.verb == "place" and primary.subject.role == "bowl"
            and primary.subject.spatial_ref is not None
            and primary.subject.spatial_ref.predicate in ("from", "on")
            and primary.subject.spatial_ref.anchors == ("stove",)
            and primary.target is not None and primary.target.role != "stove"
            and any(g.verb == "turn_on" and g.subject.role == "stove" for g in (ready or ()))):
        # Clear the heating disk while the bowl is still identifiable. An
        # occupied burner behind an open drawer may lose both visible edges.
        score += 25.
        reasons.append("clear_occupied_burner")
    if successor_lookahead or shared_layout:
        if primary.verb == "place" and primary.target is not None:
            my_height = _OBJECT_HEIGHT_PRIOR_M.get(primary.subject.role, 0.08)
            for other in other_pending:
                if other.verb != "place" or other.target is None:
                    continue
                if not successor_lookahead and (
                    other not in (ready or ())
                    or primary.target != other.target
                    or "on" not in (primary.relation, other.relation)
                    or any(g.condition is not None or g.lifetime != "final"
                           or g.subject.role not in _OBJECT_HEIGHT_PRIOR_M for g in (primary, other))
                ):
                    continue
                if other.target.role == primary.target.role and other.relation != primary.relation:
                    other_height = _OBJECT_HEIGHT_PRIOR_M.get(other.subject.role, 0.08)
                    if primary.relation in ("right_of", "left_of") and my_height < other_height:
                        score += 12.0
                        constraints["protect_low_adjacent_clearance"] = True
                        reasons.append("low_adjacent_before_tall_landmark_occupancy")
                    elif other.relation in ("right_of", "left_of") and my_height > other_height:
                        score -= 12.0
                        reasons.append("deferred_tall_object_to_preserve_adjacent_palm_clearance")
    if not successor_lookahead:
        reasons.append("current_action_only_no_successor_lookahead")

    # Explicit user/model prefer_order directive
    if plan.preferred_order:
        for idx, role in enumerate(plan.preferred_order):
            if any(g.subject.role == role for g in goals_bundle):
                bonus = 30.0 - 5.0 * idx
                score += bonus
                reasons.append(f"prefer_order[{idx}]={role}")
                break

    # Multi-item coordinated bin packing gets priority to compute joint footprint
    if len(goals_bundle) > 1:
        constraints["coordinated_group"] = [g.subject.role for g in goals_bundle]
        reasons.append(f"coordinated_pack({len(goals_bundle)})")

    return constraints, score, "; ".join(reasons)


def default_skill_registry() -> SkillRegistry:
    """Default Stage 5 part-affordance skill catalog."""
    return SkillRegistry(
        (
            SkillSpec(
                name="package_transfer",
                verbs=("place",),
                relations=("in", "on", "right_of", "left_of"),
                subject_parts=("package_can", "package_box", "package_carton", "package_bottle"),
                target_parts=("open_bin", "bowl_cavity", "flat_surface", "adjacent_surface"),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible package contour, clear vertical top-down corridor, and bound receiver",
                propose="vertical top-down pinch, collision-checked transfer, landing, and withdrawal",
                effects="package seated on/in receiver with vacated source",
                postcondition_check="re-observed package/lid at target and source vacated",
                allowed_contacts=("finger_pads_on_package", "package_on_receiver_support"),
                supports_grouping=True,
                priority=10,
            ),
            SkillSpec(
                name="package_tilted_transfer",
                verbs=("place",),
                relations=("in", "on"),
                subject_parts=("package_tilted_end",),
                target_parts=("open_bin", "bowl_cavity", "flat_surface"),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible package end contour and reachable tilted-palm obstacle-clearing corridor",
                propose="tilted/skewed end-grasp projecting palm away from adjacent vertical obstacles, re-oriented transit/landing, and withdrawal",
                effects="package seated on/in receiver via tilted end-grasp with vacated source",
                postcondition_check="re-observed package/lid at target and source vacated",
                allowed_contacts=("finger_pads_on_package_end", "package_on_receiver_support"),
                supports_grouping=True,
                priority=11,
            ),
            SkillSpec(
                name="rim_transfer",
                verbs=("place",),
                relations=("on", "in"),
                subject_parts=("rim",),
                target_parts=("flat_surface", "drawer_cavity"),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="uniquely bound rim (with spatial referent if specified) and exposed support/cavity",
                propose="collision-scored rim grasp, swept entry, optional closure suffix, and release",
                effects="rim object seated on target support or inside drawer cavity",
                postcondition_check="re-measured rim on support or inside open drawer",
                allowed_contacts=("finger_pads_on_rim", "vessel_on_receiver_support"),
                max_same_target_instances=1,
                priority=10,
            ),
            SkillSpec(
                name="mug_rim_transfer",
                verbs=("place",),
                relations=("on", "right_of"),
                subject_parts=("mug_rim",),
                target_parts=("flat_surface", "table_beside_caddy"),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible mug rim (color-disambiguated), clear rim wall corridor, and bound flat surface",
                propose="opposite-handle top-down rim grasp and upright transfer to bound flat surface",
                effects="mug seated upright on bound target surface",
                postcondition_check="re-observed color-matched mug centered on bound target surface",
                allowed_contacts=("finger_pads_on_mug_rim", "mug_base_on_support"),
                max_same_target_instances=1,
                priority=10,
            ),
            SkillSpec(
                name="mug_handle_transfer",
                verbs=("place",),
                relations=("on",),
                subject_parts=("mug_handle",),
                target_parts=("flat_surface",),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible mug handle loop (color-disambiguated) and bound flat surface",
                propose="angled side handle pinch, upright handle carry, release onto bound surface, and lateral withdrawal",
                effects="mug seated upright on bound target surface via handle grasp",
                postcondition_check="re-observed color-matched mug centered on bound target surface",
                allowed_contacts=("finger_pads_on_mug_handle", "mug_base_on_support"),
                max_same_target_instances=1,
                priority=11,
            ),
            SkillSpec(
                name="handle_cavity_insertion",
                verbs=("place",),
                relations=("in",),
                subject_parts=("mug_handle",),
                target_parts=("hinged_cavity",),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="open hinged cavity and bound mug handle",
                propose="angled handle pinch, horizontal cavity insertion, release, and optional handle raise",
                effects="mug seated inside microwave cavity clear of door sweep",
                postcondition_check="exposed handle verification inside shelf footprint",
                allowed_contacts=("finger_pads_on_handle", "mug_on_shelf"),
                priority=12,
            ),
            SkillSpec(
                name="edge_slot_insertion",
                verbs=("place",),
                relations=("in",),
                subject_parts=("edge",),
                target_parts=("slot_bay",),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible upright book edge and rear caddy bay walls",
                propose="short-axis edge pinch, aligned yaw entry into slot bay, and vertical withdrawal",
                effects="book seated inside back compartment",
                postcondition_check="vacated source and new depth inside bay above divider",
                allowed_contacts=("finger_pads_on_edge", "book_on_divider"),
                priority=10,
            ),
            SkillSpec(
                name="pot_handle_transfer",
                verbs=("place",),
                relations=("on",),
                subject_parts=("pot_handle",),
                target_parts=("flat_surface",),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible pot knob/handle and bound flat surface",
                propose="tilted handle grasp, level-corrected transit, and bound surface landing",
                effects="moka pot seated on bound target surface",
                postcondition_check="re-observed elevated pot body over bound surface and vacated source",
                allowed_contacts=("finger_pads_on_handle", "pot_base_on_support"),
                max_same_target_instances=2,
                priority=10,
            ),
            SkillSpec(
                name="bottle_neck_transfer",
                verbs=("place",),
                relations=("on",),
                subject_parts=("bottle_neck",),
                target_parts=("flat_surface", "sloped_rack"),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible wine bottle cap/neck and cabinet top or sloped rack",
                propose="side-entry neck pinch, elevated transit, and slope-aligned or upright placement",
                effects="wine bottle seated on cabinet top or wine rack",
                postcondition_check="re-observed bottle at target support and vacated source",
                allowed_contacts=("finger_pads_on_neck", "bottle_on_support"),
                priority=10,
            ),
            SkillSpec(
                name="prismatic_drawer_open",
                verbs=("open",),
                relations=("open",),
                subject_parts=("rail",),
                target_parts=(),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible cabinet roof and drawer rail; swept corridor clear or cleared by park",
                propose="rail pinch and linear pull (with temporary parking if swept corridor obstructed)",
                effects="drawer rail displaced past required opening clearance",
                postcondition_check="re-measured rail displacement relative to closed reference",
                allowed_contacts=("finger_pads_on_rail",),
                priority=10,
            ),
            SkillSpec(
                name="prismatic_drawer_close",
                verbs=("close",),
                relations=("shut",),
                subject_parts=("rail",),
                target_parts=(),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="placed item verified inside drawer and arm withdrawn to approach",
                propose="closed-jaw angled push along rail with residual travel check",
                effects="drawer closed flush with reference rail",
                postcondition_check="re-measured rail residual within 8 mm of closed reference",
                allowed_contacts=("closed_jaw_on_drawer_rail",),
                priority=10,
            ),
            SkillSpec(
                name="hinged_door_close",
                verbs=("close",),
                relations=("shut",),
                subject_parts=("door_hinge",),
                target_parts=(),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible open door frame edge and clear interior sweep",
                propose="circular hinge arc sweep and withdrawal",
                effects="microwave door closed flush",
                postcondition_check="closed door edge points detected along closed plane",
                allowed_contacts=("closed_jaw_on_door_frame",),
                priority=10,
            ),
            SkillSpec(
                name="rotary_dial_activate",
                verbs=("turn_on",),
                relations=("active",),
                subject_parts=("dial",),
                target_parts=(),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible stove dial bar and burner coil",
                propose="aligned dial pinch, 66-degree rotation, release, and singularity-safe withdrawal",
                effects="stove dial rotated and burner lit",
                postcondition_check="measured dial yaw change > 0.3 rad and red burner illumination",
                allowed_contacts=("finger_pads_on_dial",),
                priority=10,
            ),
            SkillSpec(
                name="corridor_push",
                verbs=("push",),
                relations=("front_of",),
                subject_parts=("pushable_disc",),
                target_parts=("corridor_region",),
                required_capabilities=("cartesian_ik",),
                preconditions="visible plate, obstacle carton edge, and stove front target",
                propose="obstacle-cleared corridor push with corner re-centering and residual correction",
                effects="plate displaced into stove front region",
                postcondition_check="re-measured plate center within 60 mm of corridor goal",
                allowed_contacts=("jaw_inside_plate_rim",),
                priority=10,
            ),
            SkillSpec(
                name="guided_block_insertion",
                verbs=("place",),
                relations=("in",),
                subject_parts=("block_sides",),
                target_parts=("guided_aperture",),
                required_capabilities=("gripper","cartesian_ik","axial_guide"),
                preconditions="visible block and calibrated approach axis with positive tracking margin",
                propose="check swept section, lift, carry, verify lateral error and descend on axis",
                effects="block seated inside socket after withdrawal",
                postcondition_check="visible seated top and open gripper clear of socket",
                allowed_contacts=("finger_pads_on_block","block_on_support"),
                priority=10,
            ),
            SkillSpec(
                name="generic_block_transfer",
                verbs=("place",),
                relations=("on",),
                subject_parts=("block_sides",),
                target_parts=("flat_surface",),
                required_capabilities=("gripper", "cartesian_ik"),
                preconditions="visible block surface from public RGB-D and bound target zone",
                propose="top-down block pinch, elevated carry, release onto target zone, and retreat",
                effects="block seated on target zone with gripper released",
                postcondition_check="re-observed block center within target radius and open gripper",
                allowed_contacts=("finger_pads_on_block", "block_on_support"),
                max_same_target_instances=1,
                priority=10,
            ),
            SkillSpec(
                name="dual_arm_handover",
                verbs=("handover",),
                relations=("held_by",),
                subject_parts=("bar_ends",),
                target_parts=("receiving_gripper",),
                required_capabilities=("gripper", "cartesian_ik", "dual_arm"),
                preconditions="visible elongated bar from public RGB-D and reachable dual-arm handover zone",
                propose="primary grasps free end, lifts and updates public attachment/RGB-D, secondary grasps opposite end, verifies support overlap before primary release",
                effects="bar stably held by secondary arm with primary arm clear",
                postcondition_check="public aperture and RGB-D confirm secondary support and primary clearance",
                allowed_contacts=("primary_pads_on_bar", "secondary_pads_on_bar"),
                max_same_target_instances=1,
                priority=10,
            ),
        )
    )
