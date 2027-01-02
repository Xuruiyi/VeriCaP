"""Stage 5 generalized capability-driven relation solver with bounded feedback recovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from typing import Any

import numpy as np

from ..libero40 import bowls, groceries, kitchen
from ..libero40 import bowls_reacquire as reacquire
from ..libero40 import bowls_vision as vision
from ..libero40 import kitchen_oven as door
from ..libero40.kitchen_common import OPEN_X, OPEN_Y, above, goto, let_go, pinch, turn
from ..libero40.kitchen_common import transfer as kitchen_transfer
from ..libero40.kitchen_slide import plate_center, push_along_corridor
from ..libero40.kitchen_vision import (
    BottleProfile,
    Circle,
    CupProfile,
    Scene,
    Unresolved,
    circle,
    components,
    plane,
)
from ..libero40.motion import ReleaseUnconfirmed, down, link_transforms
from . import public_binding
from .capabilities import EmbodimentCapability, resolve_bot_capability
from .carried_planner import CandidateSpec, evaluate_candidate, select_candidate
from .contact_state import ContactPhase, ContactStateMachine
from .execution import Blocked, Execution
from .geometry import (
    BoxPinch,
    Route,
    bin_presence_offset,
    constrained_package_grasp,
    cup_approach,
    drawer_plate_clearance,
    drawer_sweep,
    fit_cylinder_bin,
    lateral_box_pickup,
    level_bin_entry,
    low_box_entry_clear,
    measured_arm_background,
    pack_general,
    package_footprint_half_extents,
    pad_coverage,
    plate_release_rise,
    revised_bin_entries,
    separated_tall_tops,
    side_landing,
    sightline_side,
    transfer_route,
)
from .insertion import (
    cavity_sweep,
    closure_envelope,
    edge_insertion,
    fit_cavity,
    handle_insertion,
    swing_margin,
)
from .lesson import RimRule
from .recovery_policy import RecoveryLayer, select_recovery_decision
from .relations import Fact, Reading, Relation, SceneState, public_request
from .semantics import (
    DRAWER_ROLES,
    PROMPT_V5,
    RECOVERY_PROMPT_V5,
    ConditionExpr,
    EntityRef,
    GoalSpec,
    ProgramPlan,
    SpatialRef,
    verify_program,
)
from .skills import (
    RECEIVER_PART_AFFORDANCES,
    SkillCandidate,
    SkillRegistry,
    default_skill_registry,
    independent_mug_pair,
)
from .transfer_evidence import (
    LoadFit,
    box_in_bin,
    box_signature,
    confirm_box_end,
    confirm_opposite_lid,
    fit_box,
    fit_jaw_end,
    fit_tall_body,
    jaw_basis,
    rim_at_capture,
    separate_observations,
    transfer_sweep,
)

_MIN_SKILL_TICKS = 50

_SIDE_VECTORS: dict[str, np.ndarray] = {
    "+x": np.array([1.0, 0.0]),
    "-x": np.array([-1.0, 0.0]),
    "+y": np.array([0.0, 1.0]),
    "-y": np.array([0.0, -1.0]),
    "front": np.array([-1.0, 0.0]),
    "back": np.array([1.0, 0.0]),
    "left": np.array([0.0, 1.0]),
    "right": np.array([0.0, -1.0]),
}


def _missing_depth(frame):
    """An empty depth buffer projects spurious points at the camera origin."""
    if frame is None:
        return True
    if hasattr(frame, "depth"):
        depth = frame.depth
        return depth is None or not np.any(np.isfinite(depth) & (depth > 0))
    return False


def _upright_box_end(before, after, part, center, floor_z, thickness):
    """An end-on box presents the short dimension and thickness, not the lid."""

    def patch(frame, xy, z):
        delta = frame.xyz[:, :, :2] - xy
        take = (np.linalg.norm(delta, axis=2) < 0.05) & (abs(frame.xyz[:, :, 2] - z) < 0.003)
        if take.sum() < 60:
            return None
        points = delta[take]
        axes = np.linalg.eigh(np.cov(points.T))[1]
        spans = np.ptp(points @ axes, axis=0)
        colors = frame.rgb[take].astype(float)
        return (
            np.linalg.norm(np.median(points, axis=0)),
            spans,
            np.median(colors / np.maximum(1.0, colors.sum(axis=1, keepdims=True)), axis=0),
        )

    local = after.xyz[np.linalg.norm(after.xyz[:, :, :2] - center[:2], axis=2) < 0.036, 2]
    if len(local) < 60:
        return False
    top = np.quantile(local, 0.98)
    if abs(top - floor_z - part.span[0]) > 0.008:
        return False
    start = patch(before, part.top[:2], part.top[2])
    end = patch(after, center[:2], top)
    if start is None or end is None:
        return False
    return bool(
        end[0] < 0.012
        and np.allclose(end[1], [thickness, part.span[1]], rtol=0.0, atol=0.006)
        and np.mean(abs(start[2] - end[2])) < 0.04
    )


def _skewed_jaw_basis(rotation):
    """Use the same angular threshold for jaw-end fitting and placement."""
    basis = jaw_basis(rotation)
    return basis if basis is not None and abs(basis[1, 0]) > .08 else None


def _matching_box_top(before, after, part, destination, *, thickness=None):
    """Check for the same broad, level lid when a receiver merges the contours."""
    if part.kind != "box" or not hasattr(before, "rgb") or not hasattr(after, "rgb"):
        return False

    def lid(frame, center, top=None):
        radius = 0.5 * np.linalg.norm(part.span) + 0.006
        delta = frame.xyz - center
        region = (np.linalg.norm(delta[:, :, :2], axis=2) < radius) & (
            (delta[:, :, 2] > -0.008) & (delta[:, :, 2] < 0.09)
        )
        if region.sum() < 60:
            return None
        if top is None:
            top = np.quantile(frame.xyz[region, 2], 0.98)
        take = region & (abs(frame.xyz[:, :, 2] - top) < 0.003)
        if hasattr(frame, "depth"):
            if np.shape(frame.depth) != take.shape:
                return None
            take &= np.isfinite(frame.depth) & (frame.depth > 0)
        # Matching four isolated corners or a thin frame cannot establish
        # a solid top. Match the extent and colour of one connected patch.
        patch = max(components(take, 60), key=lambda ij: len(ij[0]), default=None)
        if patch is None or len(patch[0]) < .9 * take.sum():
            return None
        xy = delta[patch][:, :2]
        if np.linalg.norm(np.median(xy, axis=0)) > 0.018:
            return None
        rgb = frame.rgb[patch].astype(float)
        chroma = rgb / np.maximum(rgb.sum(axis=1, keepdims=True), 1.0)
        axes = np.linalg.eigh(np.cov(xy.T))[1]
        projected = xy @ axes
        bounds = np.quantile(projected, [.01, .99], axis=0)
        extent = np.sort(np.ptp(bounds, axis=0))
        cells, _, _ = np.histogram2d(*projected.T, bins=(5, 8), range=bounds.T)
        if np.mean(cells > 0) < .8 or not np.all(cells[1:4, 2:6]):
            return None
        return np.quantile(chroma, [0.15, 0.5, 0.85], axis=0), len(xy), extent, top

    old = lid(before, part.top, part.top[2])
    new = lid(after, destination)
    if old is None or new is None:
        return False
    if thickness is None:
        try:
            z = before.xyz[:, :, 2]
            thickness = part.top[2] - plane(z[abs(z) < .05])
        except Unresolved:
            return False
    return bool(
        0.45 <= new[1] / old[1] <= 2.2
        and np.mean(abs(old[0] - new[0])) < .04
        and np.all(abs(old[2] - new[2]) <= .008)
        and abs(new[3] - destination[2] - thickness) <= .008
    )


class SolverBlocked(RuntimeError):
    """Structured failure with explicit failure category, alternatives, and evidence digest."""

    def __init__(
        self,
        reason: str,
        *,
        category: str = "geometric_conflict",
        alternatives: tuple[str, ...] = (),
        evidence: dict[str, Any] | None = None,
    ):
        super().__init__(reason)
        self.category = category
        self.alternatives = tuple(alternatives)
        self.evidence = dict(evidence or {})

    @property
    def digest(self) -> str:
        payload = json.dumps(
            {
                "reason": str(self),
                "category": self.category,
                "evidence": self.evidence,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _check_door_clearance(bot, scene, oven, cup, angle, *, end_angle=0.):
    """Retain the cup disk and also check visible protrusions in the swept sector."""
    reach = np.linalg.norm(oven.door - oven.hinge)
    margin = swing_margin(cup.xy - oven.hinge, cup.radius, reach, angle, end_angle=end_angle)
    bot.event("swing_margin", margin=margin, hinge=oven.hinge, obstacle=cup.xy)
    if not np.isfinite(margin) or margin <= 0:
        raise SolverBlocked("protected object in closing sector",
                            evidence={"margin_m": margin, "recoverable": False})
    # Keep the loop search band used by the mug detector. A colour filter
    # here would discard the shadowed inner face of a handle.
    radius = np.hypot(scene.x - cup.xy[0], scene.y - cup.xy[1])
    near = (scene.room & (radius > cup.radius) & (radius < cup.radius + .048)
            & (scene.z > scene.table + .012) & (scene.z < cup.z + .003))
    points = scene.xyz[near, :2] - oven.hinge
    if len(points):
        clearance = min(swing_margin(xy, 0., reach, angle, end_angle=end_angle) for xy in points)
        bot.event("swing_cloud", margin=clearance, samples=len(points))
        if clearance <= 0:
            raise SolverBlocked("visible protrusion in door sweep",
                                evidence={"margin_m": clearance, "recoverable": False})


@dataclass
class SolverV5(Execution):
    """Part- and constraint-driven solver using EmbodimentCapability and SkillRegistry."""

    goal: ProgramPlan
    fixtures: dict[str, Any] = field(default_factory=dict)
    scene: SceneState = field(default_factory=SceneState)
    registry: SkillRegistry = field(default_factory=default_skill_registry)
    capability: EmbodimentCapability | None = None
    require_explicit_park: bool = False
    defer_rim_clearance_to_backtrack: bool = False
    defer_package_clearance_to_backtrack: bool = False
    landing_mode: str = "cond"
    successor_lookahead: bool = True
    ranking_mode: str = "successor_aware"
    rank_whole_layout: bool = False
    local_only: bool = False
    author_channel_available: bool = True
    contact_state: ContactStateMachine = field(default_factory=ContactStateMachine)
    instance_bindings: dict[str, dict[str, Any]] = field(default_factory=dict)
    sibling_snapshots: dict[str, list[np.ndarray]] = field(default_factory=dict)
    protected_baselines: dict[str, np.ndarray | None] = field(default_factory=dict)
    pot_slots_used: int = 0
    placed_pot_xy: list[np.ndarray] = field(default_factory=list)
    goal_deps: dict[str, tuple[str, ...]] = field(default_factory=dict)
    aux_frames: dict[str, Any] = field(default_factory=dict)
    _drawer_at_approach: set[str] = field(default_factory=set)
    _before_drawer_pull: Any = None
    _plan_directives_applied: bool = False
    _protections_initialized: bool = False
    skipped: dict[str, int] = field(default_factory=dict)
    protection_losses: dict[str, int] = field(default_factory=dict)
    release_unknown: str | None = None
    observation_retries: set[str] = field(default_factory=set)
    carried_fit: LoadFit | None = None
    box_signatures: dict[str, np.ndarray | None] = field(default_factory=dict)
    occupied_anchors: dict[str, np.ndarray] = field(default_factory=dict)
    bystander_tops: dict[str, np.ndarray] = field(default_factory=dict)
    bin_guard_initialized: bool = False
    retained_mugs: dict[str, np.ndarray] = field(default_factory=dict)
    stationary_mugs: tuple[str, ...] = ()
    cup_profiles: dict[str, CupProfile] = field(default_factory=dict)
    masked_neighbors: set[str] = field(default_factory=set)
    protection_gap: tuple[str, int] | None = None
    bottle_profile: BottleProfile | None = None
    _non_payload_open_step: int = -1
    _pinch_envelope: tuple[np.ndarray, float] | None = None

    def remaining(self):
        return self.goal.pending(set(self.completed) | set(self.skipped))

    def recovery_barrier(self):
        if self.protection_losses or self.scene.has_loss():
            return "protection_lost"
        if self.protection_gap or self.masked_neighbors:
            return "protection_unverified"
        if getattr(self.bot, "release_unconfirmed", False) or getattr(self.bot, "release_pending", False):
            return "release_unconfirmed"
        if self.release_unknown:
            return "release_unconfirmed"
        if self.contact_state.phase in (
            ContactPhase.CONTACT_ADVANCING,
            ContactPhase.STALLED_OR_BLOCKED,
            ContactPhase.PENDING_UNLOAD,
        ):
            return f"contact:{self.contact_state.phase.value}"
        if getattr(self.bot, "grip", 1.) < 0.5:
            return "payload_unresolved"
        if self.contact_state.blocks_blind_recovery():
            return f"contact:{self.contact_state.phase.value}"
        return None

    def _check_siblings(self, label, stage):
        if not self.sibling_snapshots.get(label):
            return
        self.refresh(stage)
        if self._verify_siblings_preserved(label):
            return
        self.bot.hold(3)
        self.refresh("reobserve neighbouring rims")
        if not self._verify_siblings_preserved(label):
            raise SolverBlocked("neighbour not confirmed", category="insufficient_evidence",
                                evidence={"stage": stage, "recoverable": False})

    def _check_package_load(self, part, grasp, aim, above, rotation, *, require_end_plane=False,
                            corroborate_end=False):
        self.carried_fit = None
        if self._explicit_protected_roles():
            self.refresh("check protected objects after lift")
            self._check_explicit_protections(stage="package_lift")
        if part.kind == "can":
            for attempt in range(2):
                result = self.carry_can(part, grasp, aim, above, rotation, require_fit=True)
                if result is not None:
                    self.carried_fit = LoadFit(-result, .003, "can_wall", 0)
                    return result
                if not attempt:
                    self.bot.hold(3)
            return None
        # A broad face or edge must be visible at the measured lift height,
        # outside the central strip occupied by the tool.
        expected = self.bot.p + part.top - grasp
        if corroborate_end:
            observations = [(name,self.bot.observe(name)) for name in ("agentview","robot0_eye_in_hand")]
            fit = confirm_box_end(observations,part,expected,self.bot.p,self.bot.R,
                                  self.bot.width*self.capability.gripper_span_m)
            self.bot.event("box_end_corroboration",item=part.name,confirmed=fit is not None,
                           samples=fit.samples if fit else 0)
            self.carried_fit = fit
            return fit.correction() if fit is not None else None
        end_views = []
        for camera in ("agentview", "robot0_eye_in_hand"):
            frame = self.bot.observe(camera)
            cloud = frame.xyz.reshape(-1, 3) - expected
            mask = np.all(abs(cloud[:, :2]) < part.span / 2 + .006, axis=1)
            mask &= (cloud[:, 2] > -.036) & (cloud[:, 2] < .004)
            mask &= abs(cloud[:, 0] + part.top[0] - grasp[0]) > .014
            n = int(mask.sum())
            self.bot.event("payload_view", item=part.name, camera=camera, points=n,
                           expected=expected, width=self.bot.width)
            if part.kind == "box":
                axes = _skewed_jaw_basis(self.bot.R)
                if axes is not None or require_end_plane:
                    fit = fit_jaw_end(
                        frame, part, expected, self.bot.p, camera, self.bot.R,
                        self.bot.width * self.capability.gripper_span_m,
                    )
                    self.bot.event("jaw_end_fit", item=part.name, camera=camera, axes=axes,
                                   points=fit.samples if fit else 0,
                                   offset=fit.offset if fit else None)
                else:
                    fit = fit_box(frame, part, expected, self.bot.p, camera)
                    # An off-centre grasp can leave only the short end
                    # between the pads visible. Check both views at the lift.
                    if (fit is None or end_views) and abs(grasp[0] - part.top[0]) > .008:
                        aperture = self.bot.width * self.capability.gripper_span_m
                        end = fit_jaw_end(frame, part, expected, self.bot.p, camera, self.bot.R, aperture)
                        origin = getattr(frame, "camera_origin", None)
                        self.bot.event("jaw_end_fit", item=part.name, camera=camera,
                                       points=end.samples if end else 0,
                                       offset=end.offset if end else None, aperture_m=aperture,
                                       reason="central_strip_unresolved")
                        if (end is not None and np.shape(origin) == (3,) and np.isfinite(origin).all()
                                and not _missing_depth(frame)):
                            end_views.append((end, np.asarray(origin)))
                        elif (camera == "robot0_eye_in_hand" and end is None and len(end_views) == 1
                              and (fit is None or fit.offset is None) and not _missing_depth(frame)):
                            # The full-width fit can miss an off-centre lid.
                            # Its opposite edge must corroborate the measured
                            # end using the separate, calibrated wrist view.
                            paired = confirm_opposite_lid(frame, part, expected, self.bot.p, self.bot.R,
                                                          *end_views[0])
                            if paired is not None:
                                self.carried_fit = paired
                                return paired.correction()
                        if end_views:
                            continue
                if fit is not None:
                    self.carried_fit = fit
                    return fit.correction()
                continue
            if part.kind in ("bottle", "carton"):
                fit = fit_tall_body(frame, part, expected, camera,
                                    aperture=self.bot.width*self.capability.gripper_span_m)
                if fit is not None:
                    self.carried_fit = fit
                    return fit.correction()
        if len(end_views) == 2:
            (first, main_origin), (second, wrist_origin) = end_views
            spread = np.linalg.norm(first.offset - second.offset)
            if np.linalg.norm(main_origin - wrist_origin) > .05 and spread <= .003:
                self.carried_fit = LoadFit((first.offset + second.offset) / 2, .003,
                                           "paired_jaw_end", first.samples + second.samples)
                return self.carried_fit.correction()
        return None

    def _guard_bin_neighbors(self, objects, stage):
        """Keep the first public observations of uninvolved packages across recovery."""
        if "uninvolved objects" not in self.goal.protect:
            return
        if not self.bin_guard_initialized:
            involved = {g.subject.role for g in self.goal.goals}
            involved.update(g.target.role for g in self.goal.goals if g.target)
            for role, obj in objects.items():
                if role not in involved and obj.kind != "bin":
                    self.bystander_tops[role] = np.asarray(obj.top, float).copy()
                    self.bot.event("protection_baseline", role=role, observed=True,
                                   xyz=obj.top, observed_at=self.frame_step, source="package_top")
            self.bin_guard_initialized = True
        for role, base in self.bystander_tops.items():
            item = objects.get(role)
            if item is None and stage == "after_bin_transfer":
                item = groceries.stationary_bottle(self.frame, role, base, objects.get("basket"))
            if item is None or not np.isfinite(item.top).all() or not np.isfinite(base).all():
                self.bot.event("protection_check", role=role, stage=stage, status="unknown",
                               observed_at=self.frame_step, source="package_top")
                raise SolverBlocked(f"unobserved bystander {role}", category="insufficient_evidence",
                                    evidence={"protected_role": role, "stage": stage})
            delta = item.top - base
            drift = float(np.linalg.norm(delta))
            lost = bool(np.linalg.norm(delta[:2]) > .018 or drift > .020)
            self.bot.event("protection_check", role=role, stage=stage,
                           status="violated" if lost else "ok", displacement_3d_m=drift,
                           observed_at=self.frame_step, source="package_top")
            if lost:
                self.protection_losses.setdefault(role, self.frame_step)
                self.scene.record_loss(
                    role,
                    self.frame_step,
                    reason="bystander_displaced",
                    displacement_m=drift,
                    baseline=base.tolist(),
                    observed=np.asarray(item.top, float).tolist(),
                )
                self.invalidate_role(role, reason="bystander_displaced")
                raise SolverBlocked(f"bystander moved: {role}", category="protection_violated",
                                    evidence={"protected_role": role, "recoverable": False})

    def __post_init__(self):
        super().__post_init__()
        self.capability = self.capability or resolve_bot_capability(self.bot)
        if not self.successor_lookahead and self.ranking_mode == "successor_aware":
            self.ranking_mode = "current_only"
        self.frame_step = self.bot.steps
        self.occupied_shapes: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
        self._init_explicit_protections()

    def _explicit_protected_roles(self) -> list[str]:
        roles: list[str] = list(self.stationary_mugs)
        if (pair := self.fixtures.get("ordered_pots")) is not None:
            roles.append(pair.guarded)
        for item in self.goal.protect:
            if isinstance(item, str) and item.startswith("preserve:"):
                role = item.removeprefix("preserve:").strip()
                if role and role not in roles:
                    roles.append(role)
        for goal in self.goal.goals:
            ref = goal.subject.spatial_ref
            if not ref or ref.predicate not in ("in", "from") or len(ref.anchors) != 1:
                continue
            source = ref.anchors[0]
            if source not in DRAWER_ROLES or source in roles:
                continue
            # Extracting an object alone does not authorize moving the source.
            if not any((g.verb in ("open", "close") and g.subject.role == source)
                       or (g.target and g.target.role == source) for g in self.goal.goals):
                roles.append(source)
        return roles

    def _observe_protected_role_xyz(self, frame: Any, role: str) -> np.ndarray | None:
        """Public RGB-D observation of any explicitly protected object role (never uses simulator truth)."""
        if frame is None or not hasattr(frame, "xyz"):
            return None
        if role in ("moka_pot[left]", "moka_pot[right]", "caddy", "book"):
            return public_binding.observe_landmark(self, frame, role)
        # The detector below binds plain roles only. Never discard a selector.
        if any(marker in role for marker in ("[", "@", "#")):
            return None
        base_role = role
        try:
            if base_role in DRAWER_ROLES:
                return vision.source_rail(frame, base_role.split("_")[0],
                                          baseline=self.protected_baselines.get(role))
            if base_role == "wine_bottle":
                try:
                    return np.asarray(Scene(frame).bottle(), dtype=float)
                except Unresolved:
                    if self.bottle_profile is None:
                        return None
                    delta = self.bottle_profile.displacement(frame)
                    if delta is None:
                        return None
                    self.bot.event("protection_view", role=role, source="body_and_shoulder",
                                   displacement=delta, observed_at=self.frame_step)
                    return self.protected_baselines[role] + delta
            if base_role in ("white_mug", "yellow_white_mug", "red_mug", "mug"):
                if role in self.cup_profiles:
                    delta = self.cup_profiles[role].displacement(frame)
                    if delta is not None:
                        self.bot.event("protection_view", role=role, source="cup_wall",
                                       displacement=delta, observed_at=self.frame_step)
                        return self.protected_baselines[role] + delta
                sc = Scene(frame)
                mugs = self._detect_mugs_all_colors(sc)
                ck = {"white_mug": "white", "yellow_white_mug": "yellow", "red_mug": "red"}.get(base_role)
                if ck and ck in mugs:
                    c = mugs[ck]
                    if role in self.cup_profiles:
                        profile = self.cup_profiles[role]
                        base = self.protected_baselines[role]
                        # A candidate overlapping the hand or its load cannot
                        # establish the identity of a distant occluded cup.
                        # Return unknown and require a same-state wall reading.
                        if (np.linalg.norm(c.xy - base[:2]) > 2 * profile.radius
                                and np.linalg.norm(c.xy - self.bot.p[:2]) < .045 + profile.radius
                                and abs(c.z - self.bot.p[2]) < .055
                                and self.bot.grip < .5 and profile.foreground(frame)):
                            self.bot.event("unbound_foreground", role=role, observed_at=self.frame_step,
                                           candidate=np.r_[c.xy, c.z])
                            return None
                    return np.r_[c.xy, c.z]
                if base_role == "mug" and len(mugs) == 1:
                    c = next(iter(mugs.values()))
                    return np.r_[c.xy, c.z]
                return None
            if base_role == "bowl":
                rims = vision.rims(frame)
                if len(rims) == 1:
                    return np.asarray(rims[0].center, dtype=float)
                return None
            if base_role in ("plate", "left_plate", "right_plate"):
                # A placed object masks the centre. Compare the same physical
                # plate rim at baseline and on every subsequent observation.
                obs = Scene(frame)
                plates = sorted(obs.plate_rims() if hasattr(obs, "plate_rims")
                                else obs.plates(), key=lambda obj: float(obj.xy[1]))
                if not all(np.isfinite(np.r_[obj.xy, obj.z]).all() for obj in plates):
                    return None
                if base_role == "plate":
                    return np.r_[plates[0].xy, plates[0].z] if len(plates) == 1 else None
                # Protection needs a fresh side assignment even after occlusion.
                # Never infer a side from a single plate or reuse a hidden receiver.
                if len(plates) < 2:
                    return None
                chosen, other = (0, 1) if base_role == "left_plate" else (-1, -2)
                if abs(plates[chosen].xy[1] - plates[other].xy[1]) < 0.035:
                    return None
                return np.r_[plates[chosen].xy, plates[chosen].z]
            objs = groceries.detect(frame)
            if base_role in objs:
                return np.asarray(objs[base_role].top, dtype=float)
        except Exception:
            return None
        return None

    def _init_explicit_protections(self) -> None:
        if self._protections_initialized or self.frame is None:
            return
        roles = self._explicit_protected_roles()
        if not roles:
            self._protections_initialized = True
            return
        self._protections_initialized = True
        for role in roles:
            xyz = self._observe_protected_role_xyz(self.frame, role)
            if xyz is not None and (np.shape(xyz) != (3,) or not np.isfinite(xyz).all()):
                xyz = None
            self.protected_baselines[role] = None if xyz is None else xyz.copy()
            if xyz is not None:
                self.scene.set_baseline(
                    role,
                    Reading(
                        "protection_baseline",
                        tuple(float(v) for v in xyz),
                        self.frame_step,
                        0.006 if role in DRAWER_ROLES else 0.018,
                        frame=self.capability.frame,
                        camera="agentview",
                        source="rgb_d_opening",
                    ),
                    protected=True,
                )
            self.bot.event(
                "protection_baseline",
                role=role,
                observed=xyz is not None,
                xyz=None if xyz is None else xyz.tolist(),
                observed_at=self.frame_step,
            )

    def _bind_stationary_mugs(self):
        """Bind non-target cups before any transfer or hinged-door motion."""
        colors = {"white": "white_mug", "yellow": "yellow_white_mug", "red": "red_mug"}
        movable = {g.subject.role for g in self.goal.goals if g.verb == "place"}
        transfer = any(g.subject.role in colors.values() and g.verb == "place"
                       and g.target and g.target.role in ("plate", "left_plate", "right_plate", "microwave")
                       for g in self.goal.goals)
        close = any(g.verb == "close" and g.subject.role == "microwave" for g in self.goal.goals)
        if "mug" in movable or not (transfer or close):
            return
        if self.bot.steps:
            raise SolverBlocked("late cup baseline", category="invalid_recovery")
        try:
            mugs = self._detect_mugs_all_colors(Scene(self.frame))
        except Unresolved as exc:
            raise SolverBlocked("ambiguous cup inventory", category="insufficient_evidence") from exc
        if not movable.intersection(colors.values()).issubset({colors[k] for k in mugs}):
            raise SolverBlocked("incomplete cup inventory", category="insufficient_evidence")
        self.stationary_mugs = tuple(colors[k] for k in mugs if colors[k] not in movable)
        for k, mug in mugs.items():
            role = colors[k]
            if role not in self.stationary_mugs:
                continue
            xyz = np.r_[mug.xy, mug.z]
            if not np.isfinite(xyz).all():
                raise SolverBlocked("invalid bystander location", category="insufficient_evidence")
            # Explicit protection has already registered its location. It still
            # needs the same opening wall patches as an implicit bystander.
            baseline = self.protected_baselines.get(role, xyz)
            if baseline is not None and np.allclose(baseline, xyz, rtol=0, atol=1e-5):
                profile = CupProfile.bind(self.frame, mug)
                if profile is not None:
                    self.cup_profiles[role] = profile
            if role in self.protected_baselines:
                continue
            self.protected_baselines[role] = xyz
            self.scene.set_baseline(
                role,
                Reading(
                    "non_target_cup",
                    tuple(float(v) for v in xyz),
                    self.frame_step,
                    0.018,
                    frame=self.capability.frame,
                    camera="agentview",
                    source="non_target_cup",
                ),
                protected=True,
            )
            self.bot.event("protection_baseline", role=role, observed=True, source="non_target_cup",
                           xyz=xyz, observed_at=self.frame_step)

    def check_opening_protection(self):
        """Only a stationary second read may fill a missing initial observation."""
        self._bind_stationary_mugs()
        missing = [k for k, v in self.protected_baselines.items() if v is None]
        if missing:
            self.refresh("opening protection reread")
            for role in missing:
                xyz = self._observe_protected_role_xyz(self.frame, role)
                if xyz is not None and np.shape(xyz) == (3,) and np.isfinite(xyz).all():
                    self.protected_baselines[role] = xyz.copy()
                    self.scene.set_baseline(
                        role,
                        Reading(
                            "protection_baseline",
                            tuple(float(v) for v in xyz),
                            self.frame_step,
                            0.006 if role in DRAWER_ROLES else 0.018,
                            frame=self.capability.frame,
                            camera="agentview",
                            source="opening_reread",
                        ),
                        protected=True,
                    )
                    self.bot.event("protection_baseline", role=role, observed=True,
                                   xyz=xyz.tolist(), observed_at=self.frame_step)
        self._check_explicit_protections(stage="before_first_control")
        try:
            public_binding.preflight(self)
        except (Unresolved, SolverBlocked) as exc:
            raise SolverBlocked(str(exc), category="insufficient_evidence",
                                evidence={"recoverable": False}) from exc
        if "wine_bottle" in self.protected_baselines and self.bottle_profile is None:
            self.bottle_profile = BottleProfile.bind(self.frame, self.protected_baselines["wine_bottle"])

    def _separated_hidden_cup(self, role, base, frame):
        """Bound a temporary camera obstruction during a geometrically separated carry.

        This cannot certify a retained relation or override an explicit obligation.
        """
        profile = self.cup_profiles.get(role)
        if (profile is None or "preserve:" + role in self.goal.protect or not profile.foreground(frame)
                or self.capability.forearm_overlap is None):
            return False
        bot = self.bot
        if (not np.isfinite(bot.q).all() or not np.isfinite(bot.R).all()
                or not np.isfinite(bot.p).all() or not np.isfinite(bot.grip)):
            return False
        bound = self._pinch_envelope
        measured = (bound is not None and self.capability.envelope_source == "panda_calibrated"
                    and np.linalg.norm(bot.R - bound[0]) < .03 and np.isfinite(bound[1]) and bound[1] > 0)
        if bot.R[2, 2] > -.98 and not measured:
            return False
        # Test the complete vertical neighbourhood, not just the rim. Include
        # the radial handle, tracking margin and the centreline sampling error.
        radius = profile.radius + .042
        axis = np.tile(base, (25, 1))
        axis[:, 2] = np.linspace(base[2] - .175, base[2] + .01, 25)
        local = (axis - bot.p) @ bot.R
        hx, hy, hz = self.capability.tool_envelope_m
        lo, hi = np.array([-hx, -hy, -hz-.05]), np.array([hx, hy, .025])
        margin = np.min(np.linalg.norm(local - np.clip(local, lo, hi), axis=1)) - radius
        if margin <= 0:
            return False
        if measured:
            # Include the wrist behind the hand, particularly on angled
            # handle approaches. The evidence remains pending until visible.
            wrist = link_transforms(bot.q)[0][-1]
            if np.min(np.linalg.norm(axis - wrist, axis=1)) <= radius + .080:
                return False
        if bot.grip < .5 or getattr(bot, "release_pending", False):
            payload = bound[1] if measured else getattr(self, "_payload_radius", None)
            if payload is None or np.linalg.norm(bot.p[:2] - base[:2]) <= radius + payload:
                return False
        a = np.linspace(0., 2*np.pi, 24, endpoint=False)
        ring = np.c_[np.cos(a), np.sin(a), np.zeros(len(a))]
        shell = (axis[:, None, :] + radius * ring).reshape(-1, 3)
        if self.capability.forearm_overlap(np.vstack([shell, axis]), bot.q):
            return False
        self.bot.event("occlusion_clearance", role=role, body_margin_m=float(margin),
                       observed_at=bot.steps, status="pending")
        return True

    def _clear_obstructed_view(self):
        """Finish an empty-hand retreat before another skill can use the scene."""
        if not self.masked_neighbors:
            return
        bot = self.bot
        if (self.protection_losses or self.protection_gap or self.release_unknown
                or bot.grip != 1. or not np.isfinite(bot.width) or bot.width < .90
                or getattr(bot, "release_verified_at", -1) < 0 or getattr(bot, "release_unconfirmed", False)
                or getattr(bot, "release_pending", False)
                or not np.isfinite(bot.p).all() or bot.R[2, 2] > -.98):
            raise SolverBlocked("cannot retreat with unresolved payload", category="insufficient_evidence")
        target = bot.p.copy()
        target[2] = max(target[2] + .12, .36)
        path = Route.start(bot, capability=self.capability).extend([target], bot.R)
        if path is None or path.ticks + 12 > bot.limit - bot.steps:
            raise SolverBlocked("no reachable viewing position", category="geometric_conflict")
        bot.event("observe_retreat", target=target, hidden=sorted(self.masked_neighbors))
        if not bot.move(target, bot.R, speed=.006):
            raise SolverBlocked("viewing retreat interrupted", category="motion_stalled")
        self.refresh("reobserve after empty withdrawal")
        self._check_explicit_protections(stage="after_viewing_retreat")

    def monitor_control(self):
        """Check the actual post-control public frame before any subsequent command."""
        if self.protection_gap or self.protection_losses or self.scene.has_loss():
            raise SolverBlocked("unresolved protection history", category="protection_violated")
        # Keep planning observations separate. A later read must not silently
        # replace a decision input while a grasp is being executed.
        prior, when = self.frame, self.frame_step
        try:
            self.frame, self.frame_step = self.bot.observe(), self.bot.steps
            self._check_explicit_protections(stage="control")
        finally:
            self.frame, self.frame_step = prior, when

    def _check_explicit_protections(self, *, stage: str, tol_xy_m: float = 0.018, tol_3d_m: float = 0.020) -> None:
        """Check explicit protections at skill boundaries using public RGB-D."""
        roles = self._explicit_protected_roles()
        if not roles:
            return
        if self.frame is None:
            raise SolverBlocked("missing protection frame", category="insufficient_evidence")
        if not self._protections_initialized:
            self._init_explicit_protections()
        for role in roles:
            base = self.protected_baselines.get(role)
            if base is None:
                # Never mark missing baseline as verified safe!
                self.bot.event(
                    "protection_check",
                    role=role,
                    stage=stage,
                    status="unknown",
                    reason="missing_baseline_observation",
                    observed_at=self.frame_step,
                )
                raise SolverBlocked(
                    f"no initial observation of protected {role}",
                    category="insufficient_evidence",
                    evidence={"protected_role": role, "recoverable": False},
                )
            now = self._observe_protected_role_xyz(self.frame, role)
            if now is None and stage == "control":
                # The lost sample must be reacquired at the same physical state.
                reread = self.bot.observe()
                now = self._observe_protected_role_xyz(reread, role)
                if now is None and role in self.cup_profiles:
                    delta = self.cup_profiles[role].visible_upper_wall(reread)
                    if delta is not None:
                        now = base + delta
                        self.bot.event("protection_view", role=role, source="upper_cup_wall",
                                       displacement=delta, observed_at=self.frame_step)
                if now is None and role in self.cup_profiles:
                    try:
                        wrist = self.bot.observe("robot0_eye_in_hand")
                    except Exception:
                        wrist = None
                    if (
                        wrist is not None
                        and not _missing_depth(wrist)
                        and getattr(wrist, "camera_origin", None) is not None
                        and getattr(reread, "camera_origin", None) is not None
                        and np.linalg.norm(
                            np.asarray(wrist.camera_origin, float) - np.asarray(reread.camera_origin, float)
                        ) > 0.05
                    ):
                        # Require independent color + circular rim 3D match (radius consistent with profile)
                        try:
                            ck = {"white_mug": "white", "yellow_white_mug": "yellow", "red_mug": "red"}.get(role)
                            wmugs = self._detect_mugs_all_colors(Scene(wrist))
                            wc = wmugs.get(ck) if ck else None
                            if (
                                wc is not None
                                and abs(float(wc.radius) - float(self.cup_profiles[role].radius)) <= 0.010
                            ):
                                w_now = np.r_[wc.xy, wc.z]
                                if np.isfinite(w_now).all():
                                    now = w_now
                                    self.bot.event("protection_view", role=role, source="second_view_wrist",
                                                   observed=w_now.tolist(), radius_m=round(float(wc.radius), 4),
                                                   observed_at=self.frame_step)
                        except Exception:
                            pass
                if now is None and self._separated_hidden_cup(role, base, reread):
                    self.masked_neighbors.add(role)
                    self.scene.mark_visibility(role, "occluded", step=self.frame_step, reason="foreground_carry")
                    self.bot.event("protection_check", role=role, stage=stage, status="occluded",
                                   observed_at=self.frame_step)
                    continue
            if now is None or np.shape(now) != (3,) or not np.isfinite(now).all():
                if stage == "control":
                    self.protection_gap = (role, self.frame_step)
                self.scene.mark_visibility(role, "unknown", step=self.frame_step, reason=f"unobserved:{stage}")
                self.bot.event(
                    "protection_check",
                    role=role,
                    stage=stage,
                    status="unknown",
                    reason="protected_object_unobserved",
                    baseline=base.tolist(),
                    observed_at=self.frame_step,
                )
                raise SolverBlocked(
                    f"protected object {role} unobserved after {stage}",
                    category="insufficient_evidence",
                    alternatives=() if stage == "before_first_control" else ("rescan", "observe"),
                    evidence={"protected_role": role, "stage": stage},
                )
            if role in self.masked_neighbors:
                self.masked_neighbors.remove(role)
                self.scene.mark_visibility(role, "visible", step=self.frame_step, reason="neighbor_reobserved")
                self.bot.event("neighbor_reobserved", role=role, observed_at=self.frame_step)
            d_xy = float(np.linalg.norm(now[:2] - base[:2]))
            d_3d = float(np.linalg.norm(now - base))
            # Reserve 2 mm of the 8 mm fixture tolerance for observation error.
            violated = bool(d_xy > tol_xy_m or d_3d > tol_3d_m
                            or (role in DRAWER_ROLES and d_3d > .006))
            self.bot.event(
                "protection_check",
                role=role,
                stage=stage,
                status="violated" if violated else "ok",
                displacement_xy_m=round(d_xy, 5),
                displacement_3d_m=round(d_3d, 5),
                baseline=base.tolist(),
                observed=now.tolist(),
                observed_at=self.frame_step,
            )
            if violated:
                self.protection_losses.setdefault(role, self.frame_step)
                self.scene.record_loss(
                    role,
                    self.frame_step,
                    reason=f"protection_violated:{stage}",
                    displacement_m=d_3d,
                    baseline=base.tolist(),
                    observed=now.tolist(),
                )
                self.invalidate_role(role, reason=f"protection_violated:{stage}")
                raise SolverBlocked(
                    f"explicit protection violated for {role} (d_xy={d_xy:.4f}m, d_3d={d_3d:.4f}m)",
                    category="protection_violated",
                    alternatives=(),
                    evidence={
                        "protected_role": role,
                        "stage": stage,
                        "displacement_xy_m": round(d_xy, 5),
                        "displacement_3d_m": round(d_3d, 5),
                        "recoverable": False,
                    },
                )

    def refresh(self, reason, *, clear=False):
        super().refresh(reason, clear=clear)
        self.frame_step = self.bot.steps
        if not _missing_depth(self.frame):
            return
        # Invalid depth projects every pixel to the camera centre. Reject that
        # frame before any object detector can interpret the cloud as absence.
        self.bot.event("depth_missing", reason=reason, retained=dict(self.completed))
        if self.local_only:
            raise SolverBlocked("local arm missing depth", category="sensor_unavailable",
                                evidence={"recoverable": False})
        self.frame = self.bot.observe()
        if _missing_depth(self.frame):
            raise SolverBlocked("camera depth unavailable", category="sensor_unavailable",
                                alternatives=("observe",), evidence={"camera": "agentview"})
        self.bot.event("depth_reacquired", reason=reason, observed_at=self.frame_step)

    def measure(self, role, part, xyz, tolerance, camera="agentview", *, observed_at=None):
        tick = self.frame_step if observed_at is None else observed_at
        reading = Reading(
            part, tuple(float(v) for v in xyz), tick, tolerance, frame=self.capability.frame, camera=camera
        )
        reading = self.scene.measure(role, reading)
        self.bot.event(
            "binding",
            role=role,
            observed_at=tick,
            **{k: v for k, v in asdict(reading).items() if k != "step"},
        )

    def invalidate_dependents(
        self,
        role: str,
        *,
        reason: str = "dependency_invalidated",
        preserve_containment: bool = False,
    ) -> list[str]:
        """Revoke any completed goal whose tracked dependencies include `role`.

        When `preserve_containment=True` (e.g. closing a drawer or microwave door around an
        already-contained object), keep completed `place:in(*, role)` goals intact.
        """
        preserve_keys = (
            {
                k
                for k in self.completed
                if preserve_containment and k.startswith("place:in(") and f",{role})" in k
            }
            if preserve_containment
            else set()
        )
        pair = self.fixtures.get("ordered_pots")
        if (pair is not None and role == pair.order[1] and pair.order[0] in pair.placed
                and pair.guarded in self.protected_baselines and reason == "ordered_pot_transfer"
                and not self.protection_gap and not self.protection_losses):
            # The independent opening bindings are still observed. Moving the
            # second member invalidates its own state, not the first placement.
            preserve_keys.update(key for key in self.completed
                                 if self.goal_deps.get(key) == (pair.guarded, "stove"))
        revoked = self.scene.invalidate(role, reason=reason, preserve_keys=preserve_keys)
        for gkey in list(self.completed):
            if gkey in preserve_keys:
                continue
            deps = self.goal_deps.get(gkey, ())
            if gkey in revoked or role in deps or any(d.split("[", 1)[0].split("@", 1)[0] == role for d in deps):
                self.completed.pop(gkey, None)
                self.scene.facts[gkey] = Fact(None, deps, self.bot.steps, status="unknown", invalidation_reason=reason)
                if gkey not in revoked:
                    revoked.append(gkey)
        if revoked:
            self.bot.event(
                "invalidate_completed",
                role=role,
                revoked_goals=revoked,
                reason=reason,
                step=self.bot.steps,
            )
        return revoked

    def invalidate_role(
        self,
        *roles: str,
        reason: str = "state_changed",
        clear_binding: bool = True,
        preserve_containment: bool = False,
    ) -> list[str]:
        """Unified state invalidation: scene readings, instance bindings, fixture caches, and dependent completions."""
        revoked: list[str] = []
        for role in roles:
            revoked.extend(
                self.invalidate_dependents(
                    role, reason=reason, preserve_containment=preserve_containment
                )
            )
            if clear_binding:
                base = role.split("[", 1)[0].split("@", 1)[0]
                is_dir_plate = role in ("left_plate", "right_plate")
                for bkey, bval in self.instance_bindings.items():
                    if is_dir_plate:
                        match = bkey == role
                    else:
                        match = bkey == role or bkey.split("[", 1)[0].split("@", 1)[0] == base
                    if match:
                        bval["stale"] = True
                        bval["invalidated_at"] = self.bot.steps
                for fkey in list(self.fixtures):
                    fbase = fkey.split("[", 1)[0].split("@", 1)[0]
                    if is_dir_plate:
                        fmatch = fkey == role
                    else:
                        fmatch = (
                            fkey == role
                            or fbase == base
                            or (base == "plate" and fbase in ("left_plate", "right_plate", "plate"))
                        )
                    if fmatch:
                        self.fixtures.pop(fkey, None)
                if not preserve_containment:
                    self.occupied_shapes.pop(base, None)
                    self.occupied.pop(base, None)
                    self.occupied_anchors.pop(base, None)
                    self.box_signatures.pop(base, None)
                    if self.carried_fit is not None and getattr(self.carried_fit, "role", None) in (role, base):
                        self.carried_fit = None
                    for skey in list(self.skipped):
                        sfact = self.scene.skipped.get(skey)
                        if sfact is not None and any(
                            d == role or d.split("[", 1)[0].split("@", 1)[0] == base
                            for d in sfact.dependencies
                        ):
                            self.skipped.pop(skey, None)
                            self.scene.skipped.pop(skey, None)
        return revoked

    def verify_goal(
        self,
        goal: GoalSpec,
        verdict: bool | None,
        *,
        diagnosis: str | None = None,
        evidence_source: str | None = None,
        observed_at: int | None = None,
        **evidence,
    ):
        deps = (goal.subject.label, goal.target.label) if goal.target else (goal.subject.label,)
        tick = self.frame_step if observed_at is None else observed_at
        diag = diagnosis or ("confirmed" if verdict is True else ("unknown" if verdict is None else "failed"))
        src = evidence_source or evidence.get("camera", "agentview")
        fact = self.scene.record_fact(
            goal.key,
            verdict,
            deps,
            tick,
            source=src,
            invalidation_reason=None if verdict is True else diag,
        )
        self.bot.event(
            "relation",
            key=goal.key,
            legacy_key=goal.legacy_key,
            fact=asdict(fact),
            diagnosis=diag,
            evidence_source=src,
            observed_at=tick,
        )
        self.bot.event(
            "witness",
            relation=goal.key,
            verdict=verdict,
            diagnosis=diag,
            evidence_source=src,
            observed_at=tick,
            **evidence,
        )
        if verdict is not True:
            if goal.verb == "place":
                self.release_unknown = goal.key
            self.invalidate_dependents(goal.subject.label, reason=f"unconfirmed:{goal.key}:{diag}")
            cat = "insufficient_evidence" if verdict is None else "verification_failed"
            alts = ("rescan", "observe") if verdict is None else ("rescan",)
            raise SolverBlocked(
                f"unconfirmed {goal.key} ({diag})",
                category=cat,
                alternatives=alts,
                evidence={
                    "goal": goal.key,
                    "verdict": verdict,
                    "diagnosis": diag,
                    "evidence_source": src,
                    "observed_at": tick,
                },
            )
        self.goal_deps[goal.key] = deps
        self.completed[goal.key] = self.bot.steps
        # A positional witness by itself never certifies the jaw transition.
        if (goal.verb == "place" and getattr(self.bot, "release_verified_at", -1) > 0
                and self.bot.release_verified_at >= getattr(self.bot, "last_open_step", 0)
                and self.bot.release_verified_at <= tick
                and not getattr(self.bot, "release_unconfirmed", False)
                and not getattr(self.bot, "release_pending", False)
                and .90 <= getattr(self.bot, "width", 0.) <= 1.):
            self.contact_state.transition(
                ContactPhase.CONFIRMED_RELEASED,
                step=int(self.bot.steps),
                reason=diag,
                evidence={"open_verified": True, "object_evidence": True, "opening_step": self.bot.release_verified_at},
            )
        if (goal.verb == "place" and goal.subject.role in ("white_mug", "yellow_white_mug", "red_mug")
                and self.remaining() and evidence.get("observed") is not None):
            self.retained_mugs.setdefault(goal.subject.role, np.array(evidence["observed"], float).copy())

    def _check_retained_mugs(self, stage):
        """Invalidate a displaced placement. Never infer loss just from occlusion."""
        if not self.retained_mugs:
            return
        self.refresh("check retained placements")
        for role, base in self.retained_mugs.items():
            now = self._observe_protected_role_xyz(self.frame, role)
            if now is None:
                camera = "robot0_eye_in_hand"
                self.aux_frames[camera] = self.bot.observe(camera)
                self.bot.event("alternate_view", reason="retained placement occluded", camera=camera)
                self.refresh("recheck retained placement")
                now = self._observe_protected_role_xyz(self.frame, role)
            # A blank image with a few valid depth rows is still an outage.
            # Reacquire before deciding whether to request help so that the
            # deterministic and model arms see the same stationary evidence.
            if (now is None and not self.local_only and hasattr(self.frame, "rgb")
                    and not np.any(self.frame.rgb)):
                self.refresh("reacquire blank retained view")
                now = self._observe_protected_role_xyz(self.frame, role)
            if now is None or not np.isfinite(now).all():
                self.bot.event("retained_check", role=role, stage=stage, status="unknown")
                usable = not hasattr(self.frame, "rgb") or bool(np.any(self.frame.rgb))
                raise SolverBlocked("retained placement not visible", category="insufficient_evidence",
                                    alternatives=("observe", "rescan"),
                                    evidence={"protected_role": role, "recoverable": usable})
            drift = float(np.linalg.norm(now[:2] - base))
            self.bot.event("retained_check", role=role, stage=stage, displacement_xy_m=drift,
                           status="violated" if drift > .018 else "ok")
            if drift > .018:
                self.protection_losses.setdefault(role, self.bot.steps)
                self.scene.record_loss(
                    role,
                    self.bot.steps,
                    reason="lost_placement",
                    displacement_m=drift,
                    baseline=base.tolist(),
                    observed=now.tolist(),
                )
                self.invalidate_role(role, reason="lost placement")
                raise SolverBlocked("retained mug displaced", category="protection_violated")

    def _eval_condition(self, cond: ConditionExpr, context: dict[str, Any]) -> bool:
        val = False
        if cond.predicate == "clear":
            val = bool(context.get("corridor_clear", True))
        elif cond.predicate == "occluded":
            val = bool(context.get("occluded", False))
        elif cond.predicate == "blocked":
            val = bool(context.get("blocked", False))
        elif cond.predicate == "holds":
            key = cond.args[0]
            val = key in self.completed
        return (not val) if cond.negated else val

    def _eval_goal_condition(self, cond: ConditionExpr) -> bool:
        """Evaluate a grounded goal condition strictly from public RGB-D (rescan or block if unknown)."""
        if cond.predicate in ("is_open", "is_closed"):
            role = cond.args[0]
            try:
                _roof, bar, closed, facing = self._rails(role)
            except SolverBlocked:
                if hasattr(self.bot, "hold"):
                    self.bot.hold(4)
                    self.refresh(f"rescan condition {role}")
                _roof, bar, closed, facing = self._rails(role)
            opening = float(facing * (bar[1] - closed[1]))
            if not np.isfinite(opening) or 0.012 < opening < 0.06:
                raise SolverBlocked(
                    f"ambiguous opening for {role}", category="insufficient_evidence",
                    alternatives=("rescan",),
                )
            val = opening >= 0.06 if cond.predicate == "is_open" else opening <= 0.012
            result = (not val) if cond.negated else val
            self.bot.event(
                "condition_eval",
                condition=cond.to_dict(),
                role=role,
                opening_m=round(opening, 4),
                value=result,
            )
            return result
        raise SolverBlocked(
            f"unsupported runtime goal condition: {cond.predicate}",
            category="capability_missing",
            evidence={"label": cond.predicate},
        )

    def _should_park_role(self, role: str, *, corridor_clear: bool) -> bool:
        if role in self.goal.park_roles:
            return True
        ctx = {"corridor_clear": corridor_clear}
        for d in self.goal.directives:
            if d.kind == "park" and d.args and d.args[0] == role:
                if d.condition is None or self._eval_condition(d.condition, ctx):
                    return True
        return False

    # ------------------------------------------------------------------
    # Spatial Referent Instance Binding (public RGB-D only, no task IDs)
    # ------------------------------------------------------------------

    def _detect_bowls_with_plate(self, spatial_ref: SpatialRef | None):
        guard = None
        if spatial_ref is not None:
            if "plate" in spatial_ref.anchors or "ramekin" in spatial_ref.anchors:
                guard = "by_ramekin"
            elif spatial_ref.anchors == ("table_center",):
                guard = "by_plate"
        plate, candidates = reacquire.detections(self.frame, guard)
        if not candidates:
            candidates = vision.rims(self.frame)
        if plate is None:
            plate = vision.find_plate(self.frame)
        return plate, candidates

    def _select_bowl_by_spatial_ref(
        self, frame, candidates: list[vision.Rim], plate: np.ndarray | None, ref: SpatialRef
    ) -> vision.Rim | None:
        pred, anchors = ref.predicate, ref.anchors
        if pred in ("between", "not_between") and set(anchors) == {"plate", "ramekin"}:
            if plate is None:
                return None
            dish = reacquire._small_dish(frame)
            if dish is None:
                return None
            found = reacquire.between(candidates, plate, dish)
            if pred == "not_between":
                # Missing evidence for the positive relation cannot identify its complement.
                if found is None or len(candidates) != 2:
                    return None
                return next(b for b in candidates if b is not found)
            if found is not None:
                return found
            return vision.choose_bowl(frame, candidates, "between", plate)

        anchor = anchors[0]
        if pred in ("in", "from") and anchor == "top_drawer":
            return vision.choose_bowl(frame, candidates, "drawer", plate)
        if pred in ("on", "from") and anchor == "cabinet_top":
            return vision.choose_bowl(frame, candidates, "cabinet", plate)
        if pred in ("on", "from") and anchor == "stove":
            return vision.choose_bowl(frame, candidates, "stove", plate)
        if pred == "from" and anchor == "cookies_box" and plate is not None:
            supported = [b for b in candidates if reacquire._matches_anchor(frame, b, "on_cookies", plate)]
            return supported[0] if len(supported) == 1 else None
        if pred in ("next_to", "on") and anchor == "cookies_box":
            if plate is None:
                plate = vision.find_plate(frame)
            if plate is not None:
                if pred == "on":
                    # Elevated bowl perched on top of cookies box
                    ck = vision._cookies(frame, plate)
                    if ck is not None:
                        high = [
                            b
                            for b in candidates
                            if 0.045 < b.center[2] < 0.088
                            and np.linalg.norm(b.center[:2] - ck) < 0.11
                        ]
                        if len(high) == 1:
                            return high[0]
                return vision.choose_bowl(frame, candidates, "cookies", plate)
        if pred in ("next_to", "on") and anchor == "ramekin":
            dish = reacquire._small_dish(frame)
            if pred == "on":
                if dish is not None:
                    high = [
                        b
                        for b in candidates
                        if b.center[2] > 0.048 and np.linalg.norm(b.center[:2] - dish[:2]) < 0.10
                    ]
                    if len(high) == 1:
                        return high[0]
            chosen = vision.choose_bowl(frame, candidates, "ramekin", plate)
            if chosen is not None:
                return chosen
            if dish is not None and candidates:
                dists = np.array([np.linalg.norm(b.center[:2] - dish[:2]) for b in candidates])
                if len(dists) == 1 or np.diff(np.sort(dists)[:2])[0] >= 0.035:
                    if float(dists.min()) < 0.21:
                        return candidates[int(dists.argmin())]
            return None
        if pred == "next_to" and anchor == "plate":
            if plate is None:
                return None
            chosen = vision.choose_bowl(frame, candidates, "plate", plate)
            if chosen is not None:
                return chosen
            # Fallback using relative plate vs ramekin landmarks when two upright bowls exist
            if len(candidates) == 2:
                dish = reacquire._small_dish(frame)
                for i in (0, 1):
                    if reacquire._separate_landmarks(candidates[i], candidates[1 - i], plate, dish):
                        return candidates[i]
            return None
        if pred == "from" and anchor == "table_center":
            return vision.choose_bowl(frame, candidates, "center", plate)
        return None

    def bind_bowl_for_goal(self, goal: GoalSpec, *, near: np.ndarray | None = None) -> tuple[vision.Rim, np.ndarray | None]:
        ref = goal.subject.spatial_ref
        label = goal.subject.label

        if near is not None:
            plate, candidates = self._detect_bowls_with_plate(ref)
            close = [r for r in candidates if np.linalg.norm(r.center[:2] - near[:2]) < 0.075]
            if len(close) != 1:
                raise SolverBlocked(
                    "cannot re-bind bowl near expected location",
                    category="insufficient_evidence",
                    alternatives=("rescan",),
                    evidence={"near": [round(float(v), 3) for v in near[:2]], "count": len(close)},
                )
            return close[0], plate

        # A stale measurement invalidates the pose, never the initial identity.
        if label in self.instance_bindings:
            bound_xy = np.asarray(self.instance_bindings[label]["latest_xyz"], dtype=float)
            plate, candidates = self._detect_bowls_with_plate(ref)
            close = [r for r in candidates if np.linalg.norm(r.center[:2] - bound_xy[:2]) < 0.065]
            if len(close) == 1 and not any(
                np.linalg.norm(close[0].center[:2] - s[:2]) < .025
                for s in self.sibling_snapshots.get(label, ())
            ):
                self.instance_bindings[label].update(latest_xyz=close[0].center.tolist(),
                                                     stale=False, observed_at=self.frame_step)
                return close[0], plate
            raise SolverBlocked("bound rim missing or ambiguous", category="insufficient_evidence",
                                alternatives=("observe", "rescan"), evidence={"role": label})

        # Fresh initial binding (honors spatial_ref and positional qualifiers leftmost/rightmost)
        qualifiers = getattr(goal.subject, "qualifiers", ())
        for attempt in range(2):
            if attempt > 0:
                self.bot.hold(16)
                self.refresh("settle before spatial binding")
            plate, candidates = self._detect_bowls_with_plate(ref)
            if ref is None:
                if "leftmost" in qualifiers or "rightmost" in qualifiers:
                    if len(candidates) < 2:
                        continue
                    ordered = sorted(candidates, key=lambda r: float(r.center[1]))
                    gap = (
                        float(ordered[1].center[1] - ordered[0].center[1])
                        if "leftmost" in qualifiers
                        else float(ordered[-1].center[1] - ordered[-2].center[1])
                    )
                    if gap < 0.035:
                        raise SolverBlocked(
                            f"ambiguous {'leftmost' if 'leftmost' in qualifiers else 'rightmost'} bowl (gap={gap:.3f}m)",
                            category="insufficient_evidence",
                            alternatives=("observe", "rescan"),
                            evidence={"visible_bowls": len(ordered), "y_gap_m": round(gap, 4)},
                        )
                    chosen = ordered[0] if "leftmost" in qualifiers else ordered[-1]
                    self._record_bowl_instance(label, chosen, candidates, ref)
                    return chosen, plate
                if len(candidates) == 1:
                    chosen = candidates[0]
                    self._record_bowl_instance(label, chosen, candidates, ref)
                    return chosen, plate
                if len(candidates) > 1:
                    raise SolverBlocked(
                        f"ambiguous bowl ({len(candidates)} visible) without spatial referent",
                        category="insufficient_evidence",
                        alternatives=("observe", "rescan"),
                        evidence={"visible_bowls": len(candidates)},
                    )
            else:
                chosen = self._select_bowl_by_spatial_ref(self.frame, candidates, plate, ref)
                if chosen is not None:
                    self._record_bowl_instance(label, chosen, candidates, ref)
                    return chosen, plate

        raise SolverBlocked(
            f"cannot resolve bowl for {label}",
            category="insufficient_evidence",
            alternatives=("rescan", "observe"),
            evidence={"spatial_ref": ref.spec if ref else None},
        )

    def _record_bowl_instance(
        self, label: str, chosen: vision.Rim, all_candidates: list[vision.Rim], ref: SpatialRef | None
    ) -> None:
        siblings = [
            r.center.copy()
            for r in all_candidates
            if np.linalg.norm(r.center - chosen.center) > 0.04
        ]
        self.instance_bindings[label] = {
            "instance_id": f"{label}@step{self.frame_step}",
            "initial_xyz": chosen.center.tolist(),
            "latest_xyz": chosen.center.tolist(),
            "spatial_ref": ref.spec if ref else None,
            "siblings_initial": [s.tolist() for s in siblings],
            "observed_at": self.frame_step, "tolerance_m": .01,
        }
        # Subsequent grasps must not reset the protection reference after contact.
        self.sibling_snapshots.setdefault(label, siblings)
        self.bot.event(
            "instance_bind",
            role=label,
            instance_id=self.instance_bindings[label]["instance_id"],
            initial_xyz=chosen.center,
            sibling_count=len(siblings),
            spatial_ref=ref.spec if ref else None,
        )

    def _verify_siblings_preserved(self, label: str) -> bool:
        siblings = self.sibling_snapshots.get(label, ())
        if not siblings:
            return True
        _, current = reacquire.detections(self.frame, "by_ramekin")
        matched = set()
        for orig in siblings:
            near = [i for i, r in enumerate(current) if np.linalg.norm(r.center[:2] - orig[:2]) < .025]
            self.bot.event("neighbour_check", baseline=orig, matches=len(near), observed_at=self.frame_step)
            if len(near) != 1 or near[0] in matched:
                return False
            matched.add(near[0])
        return True

    # ------------------------------------------------------------------
    # Skill Executors (selected by SkillSpec.name, never by task ID)
    # ------------------------------------------------------------------

    def _execute_package_transfer(self, candidate: SkillCandidate) -> None:
        self._execute_package_skill(candidate, grasp_method="top")

    def _execute_package_tilted_transfer(self, candidate: SkillCandidate) -> None:
        self._execute_package_skill(candidate, grasp_method="tilted")

    def _execute_package_skill(self, candidate: SkillCandidate, *, grasp_method: str) -> None:
        goals = candidate.goals
        primary = goals[0]
        assert primary.target is not None
        target_role = primary.target.role
        target_parts = RECEIVER_PART_AFFORDANCES.get(target_role, ())

        # Case A: adjacent surface (e.g. chocolate_pudding right_of plate, butter left_of right_plate)
        if primary.relation in ("right_of", "left_of"):
            self._execute_adjacent_package(primary)
            return

        # Case B: open bin (basket / wooden_tray) — supports 1 or 2 mixed packages
        if "open_bin" in target_parts and primary.relation == "in":
            # A causal successor cannot execute yet, but it still needs
            # floor area and a withdrawal path after this placement.
            remaining = self.remaining()
            if self.goal.ordered and len(goals) == 1 and len(remaining) >= 2 and primary == remaining[0]:
                successor = remaining[1]
                if (successor.condition is None and successor.relation == "in"
                        and successor.target == primary.target
                        and successor.subject.role != primary.subject.role
                        and candidate.skill.matches(successor, self.capability)[0]):
                    goals = (primary, successor)
                    self.bot.event("reserve_next_payload", first=primary.key, second=successor.key)
            self._execute_bin_packages(goals, grasp_method=grasp_method)
            return

        # Case C: bowl cavity or flat surface (cream_cheese on bowl, or novel package on plate/cabinet_top/stove)
        self._execute_surface_or_cavity_package(primary, target_parts, grasp_method=grasp_method)

    def _detect_packages_with_retry(self, required_names: list[str], *, need_receiver: str | None = None):
        objects = groceries.detect(self.frame)
        missing = [n for n in required_names if n not in objects]
        if need_receiver and need_receiver not in objects:
            missing.append(need_receiver)
        if missing:
            if self.local_only:
                raise SolverBlocked("local arm missing package", category="insufficient_evidence",
                                    evidence={"missing": missing, "recoverable": False})
            self.bot.event("local_recovery", reason="unresolved package", missing=missing)
            wrist = self.bot.observe("robot0_eye_in_hand")
            self.aux_frames["robot0_eye_in_hand"] = wrist
            corroboration = groceries.detect(wrist) if not _missing_depth(wrist) else {}
            self.bot.event("alternate_view", reason="occluded package", camera="robot0_eye_in_hand",
                           identified=sorted(set(missing).intersection(corroboration)))
            self.refresh("retry package detection")
            objects = groceries.detect(self.frame)
            for name in set(missing).intersection(objects, corroboration):
                if np.linalg.norm(objects[name].top - corroboration[name].top) > .018:
                    raise SolverBlocked("conflicting package views", category="insufficient_evidence",
                                        evidence={"recoverable": False, "item": name})
            missing = [n for n in required_names if n not in objects]
            if need_receiver and need_receiver not in objects:
                missing.append(need_receiver)
            if missing:
                raise SolverBlocked(
                    f"unresolved package after rescan: {', '.join(missing)}",
                    category="insufficient_evidence",
                    alternatives=("rescan", "observe"),
                    evidence={"missing": missing},
                )
        return objects

    def _execute_bin_packages(self, goals: tuple[GoalSpec, ...], *, grasp_method: str = "top") -> None:
        bot = self.bot
        receiver = goals[0].target.role
        if self.occupied_shapes:
            self.refresh("plan next package")
        needed = [g.subject.role for g in goals if g.key not in self.completed]
        objects = self._detect_packages_with_retry(needed, need_receiver=receiver)
        self._guard_bin_neighbors(objects, "before_bin_transfer")
        basket = objects[receiver]
        self.measure(receiver, "rim", basket.top, 0.006)
        parts = [objects[name] for name in needed]
        for part in parts:
            self.measure(part.name, part.kind, part.top, 0.006)
        cloud = groceries._obstacle_cloud(self.frame, bot.p, objects)

        # Preflight vertical top-down vs tilted end-grasp clearance BEFORE issuing motion
        eff_approaches = dict(self.goal.approaches)
        for part in parts:
            avoid = self.goal.avoid_sides.get(part.name, ())
            top_g = constrained_package_grasp(part, cloud, avoid_sides=avoid, approach="top_only")
            tilt_g = constrained_package_grasp(part, cloud, avoid_sides=avoid, approach="tilted")
            top_risk = int(top_g[2]) if top_g is not None else 999
            tilt_risk = int(tilt_g[2]) if tilt_g is not None else 999
            if grasp_method == "top":
                top_blocked = (
                    top_risk >= 15
                    and tilt_g is not None
                    and tilt_risk < top_risk
                    and eff_approaches.get(part.name) not in ("top", "tilted")
                )
                bot.event(
                    "package_preflight",
                    item=part.name,
                    method="package_transfer",
                    top_risk=top_risk,
                    tilted_risk=tilt_risk,
                    feasible=not top_blocked,
                )
                if top_blocked:
                    raise SolverBlocked(
                        f"vertical top-down corridor obstructed for {part.name} (top_risk={top_risk}, tilted_risk={tilt_risk})",
                        category="geometric_conflict",
                        alternatives=("approach", "avoid_side"),
                        evidence={"item": part.name, "top_risk": top_risk, "tilted_risk": tilt_risk},
                    )
                if eff_approaches.get(part.name) != "tilted":
                    eff_approaches[part.name] = "top_only"
            else:
                needs_tilted = (
                    len(parts) == 1
                    or eff_approaches.get(part.name) == "tilted"
                    or (top_risk >= 15 and tilt_g is not None and tilt_risk < top_risk)
                )
                bot.event(
                    "package_preflight",
                    item=part.name,
                    method="package_tilted_transfer",
                    top_risk=top_risk,
                    tilted_risk=tilt_risk,
                    needs_tilted=needs_tilted,
                    feasible=(tilt_g is not None) if needs_tilted else True,
                )
                if needs_tilted:
                    if tilt_g is None:
                        raise SolverBlocked(
                            f"no feasible tilted end-grasp for {part.name}",
                            category="geometric_conflict",
                            alternatives=("avoid_side",),
                            evidence={"item": part.name},
                        )
                    eff_approaches[part.name] = "tilted"
                else:
                    eff_approaches[part.name] = "top_only"

        occupied_arg = []
        for name, (saved_local, ext, kind) in self.occupied_shapes.items():
            # A wrist measurement is relative to the rim in that frame. Rebase
            # using that observation's own rim anchor (avoid cross-camera bias!).
            if not self.scene.is_fresh(name, current_step=bot.steps):
                raise SolverBlocked("stale bin occupant", category="insufficient_evidence")
            seen = self.scene.latest[name]
            if seen.part not in ("lid_xy", "top_xy") or seen.frame != self.capability.frame:
                raise SolverBlocked("incompatible bin occupant", category="insufficient_evidence")
            anchor_xy = self.occupied_anchors.get(name)
            if anchor_xy is not None:
                xy = np.asarray(seen.xyz_m) - anchor_xy
            else:
                xy = np.asarray(seen.xyz_m) - basket.top[:2]
            occupied_arg.append((xy, float(np.min(ext)) if kind == "can" else ext))
            bot.event("occupied_rebased", item=name, offset=xy, receiver=basket.top,
                      anchor_xy=None if anchor_xy is None else anchor_xy.tolist(),
                      observed_at=seen.step, camera=seen.camera, version=seen.version)
        # Honor prefer_order if set
        ordered = self.goal.ordered
        if not ordered and self.goal.preferred_order and len(parts) > 1:
            rank = {r: i for i, r in enumerate(self.goal.preferred_order)}
            parts = sorted(parts, key=lambda p: rank.get(p.name, 99))
            ordered = True

        refined = fit_cylinder_bin(self.frame, basket, parts, occupied_arg)
        if refined is not None:
            bot.event("bin_rim_refit", previous=basket.top, center=refined.top,
                      old_span=basket.span, span=refined.span, occupied=len(occupied_arg))
            shift = basket.top[:2] - refined.top[:2]
            occupied_arg = [(xy + shift, radius) for xy, radius in occupied_arg]
            basket = refined
            self.measure(receiver, "rim", basket.top, .006)
        box_pinches = {}
        for item in parts:
            if item.kind == "box":
                pinch_guard = BoxPinch.bind(item,self.frame,Scene(self.frame).table,self.capability)
                if pinch_guard is not None:
                    box_pinches[item.name] = pinch_guard
        from .thin_live import matches

        thin_profiles = {} if matches(bot, self.goal, goals, parts, receiver, grasp_method) else None
        # One pack commits free space for every item. A wide first placement
        # can leave no reachable second placement after the first release.
        joint_layout = self.rank_whole_layout and len(parts) > 1
        choice = pack_general(
            bot,
            basket,
            parts,
            occupied_arg,
            cloud,
            ordered=ordered,
            avoid_sides=self.goal.avoid_sides,
            approaches=eff_approaches,
            capability=self.capability,
            successor_lookahead=joint_layout or self.successor_lookahead,
            ranking_mode="successor_aware" if joint_layout else self.ranking_mode,
            observation_pose=self.clear,
            box_pinches=box_pinches,
            thin_profiles=thin_profiles,
        )
        if choice is None:
            raise SolverBlocked(
                "no compatible packing and withdrawal",
                category="geometric_conflict",
                alternatives=("avoid_side", "approach", "prefer_order"),
                evidence={"pending": needed, "occupied": len(self.occupied_shapes), "method": grasp_method},
            )
        part = choice.part
        # A second item changes the available space, not the bin identity.
        if ordered and part.name != needed[0]:
            raise SolverBlocked("packing violates explicit order", category="geometric_conflict")
        self.invalidate_role(part.name, reason="bin_package_transfer")
        # Capture fresh appearance signature AFTER invalidating stale pre-transfer state.
        if part.kind == "box":
            self.box_signatures[part.name] = box_signature(self.frame, part)
        destination = basket.top + np.r_[choice.offset, 0.0]
        placed_offset = choice.offset
        # A centered thin load in an unoccupied mouth can turn above the rim.
        # Offset grips and multi-item packs keep their original routing.
        central = (part.name in box_pinches and len(goals)==1 and not self.occupied_shapes
                   and np.linalg.norm(choice.grasp[0][:2]-part.top[:2])<=.002
                   and np.linalg.norm(choice.offset)<=.002 and abs(choice.grasp[1][2,2]+1.)<=.001)
        if central:
            opening_frame = self.frame
            opening_joints = bot.q.copy()

        pinch_background = None

        def observe_pinch():
            nonlocal pinch_background
            # At contact the forearm is well below its starting height. At
            # lift it can occlude nearly the same rays as in the opening.
            pinch_background = measured_arm_background(cloud, opening_frame, bot.observe(), opening_joints)

        def lift_cb(item, grasp, aim, above, rotation):
            nonlocal placed_offset
            correction = self._check_package_load(item, grasp, aim, above, rotation)
            if correction is None:
                return None
            if hasattr(bot,"entry_clear") and not bot.entry_clear():
                bot.event("entry_stopped",item=item.name,width=bot.width,remaining=bot.limit-bot.steps)
                if self.local_only or bot.width < .08:
                    return None
                correction = self._check_package_load(item,grasp,aim,above,rotation)
                if correction is None or not bot.entry_clear():
                    return None
                bot.event("entry_resumed",item=item.name,reconfirmed=True)
            fit = self.carried_fit
            if fit is None:
                return None
            if central:
                if fit.offset is None:
                    return None
                prior = cloud if pinch_background is None else pinch_background
                updated = measured_arm_background(prior, opening_frame, bot.observe(), opening_joints)
                proposal = level_bin_entry(
                    Route.start(bot,capability=self.capability),above,aim,rotation,basket,item,grasp,cloud,
                    width=bot.width*self.capability.gripper_span_m, measured=fit.offset,
                    uncertainty=fit.error_m, remaining=bot.limit-bot.steps,
                    table=box_pinches[item.name].level,arm_cloud=updated,
                )
                if proposal is None:
                    bot.event("loaded_bin_route",item=item.name,feasible=False,rejection="mouth clearance")
                    return None
                delta = proposal["aim"]-aim
                bot.event("loaded_bin_route",item=item.name,measured_offset=fit.offset,
                          applied_correction=delta,offset_error_m=fit.error_m,source=fit.camera,
                          visible_sweep=proposal["sweep"],points=proposal["points"],feasible=True,
                          turn_rad=proposal["yaw"],reserved_half_m=proposal["reserved_half_m"],
                          finger_sweep=proposal["finger_sweep"],cost=proposal["cost"],remaining=bot.limit-bot.steps,
                          height_m=item.top[2]-box_pinches[item.name].level)
                return groceries.CarryCorrection(np.zeros(3),delta,proposal["rotation"])
            # Track the entire item, not just the TCP. The observed source plane
            # bounds the carried height even when the base is hidden at lift.
            floor = cloud[(abs(cloud[:, 2]) < .05) & np.isfinite(cloud).all(axis=1), 2]
            if len(floor) < 100:
                return None
            support_z = (np.bincount(np.rint(floor * 1000 + 50).astype(int)).argmax() - 50) / 1000
            height = item.top[2] - support_z
            if not np.isfinite(height) or height <= 0:
                return None
            payload = np.r_[package_footprint_half_extents(item), height]
            offset = item.top - grasp
            if fit.offset is not None:
                offset = offset + fit.offset
            # A rim conflict can be resolved by opening slightly higher. Keep
            # the same footprint and check reach, the loaded leg and the exit.
            for rise in (0., .008, .016, .024, .032, .040):
                delta = correction + np.array([0., 0., rise])
                # Raising the release need not raise the whole horizontal leg.
                # Recheck the full sweep, IK and budget for either trajectory.
                for transit in ([delta, correction] if rise else [delta]):
                    points = [above + transit, aim + delta, above + transit]
                    sweep = transfer_sweep(cloud, bot.p, points[0], points[1], rotation,
                                           self.capability.tool_envelope_m, payload=payload,
                                           offset=offset, error_m=fit.error_m, round_load=item.kind == "can")
                    route, rejection = transfer_route(
                        Route.start(bot, capability=self.capability), points, rotation,
                        sweep=sweep, remaining=bot.limit-bot.steps, overhead=30,
                    )
                    clear = rejection not in ("sweep", "invalid")
                    cost = None if route is None else route.ticks + 30
                    feasible = rejection is None
                    bot.event("loaded_bin_route", item=item.name, measured_offset=fit.offset,
                              applied_correction=delta if feasible else None, offset_error_m=fit.error_m,
                              source=fit.camera, visible_sweep=sweep, height_m=height, rise_m=rise,
                              half_extent=package_footprint_half_extents(item), points=points,
                              tool=self.capability.tool_envelope_m, feasible=feasible, cost=cost,
                              remaining=bot.limit-bot.steps, transit_rise_m=float(transit[2]-correction[2]),
                              rejection=rejection)
                    if feasible:
                        return delta if transit is delta else groceries.CarryCorrection(transit, delta)
                    if not clear or (aim+delta)[2] >= (above+correction)[2]:
                        break
                if sweep is None or not any(leg.get("load") or leg["fingers"] for leg in sweep):
                    break
            if sweep and sweep[1].get("load") and not any(sweep[0].values()):
                pending = [p for p in parts if p.name != item.name]
                for shift in revised_bin_entries(basket, item, choice.offset, pending, occupied_arg, fit):
                    points = [above + shift, aim + shift, above + shift]
                    candidate = transfer_sweep(cloud, bot.p, points[0], points[1], rotation,
                                               self.capability.tool_envelope_m, payload=payload,
                                               offset=offset, error_m=fit.error_m)
                    route, rejection = transfer_route(
                        Route.start(bot, capability=self.capability), points, rotation,
                        sweep=candidate, remaining=bot.limit-bot.steps, overhead=30,
                    )
                    if rejection is None:
                        placed_offset = choice.offset + shift[:2]
                        if fit.offset is not None:
                            placed_offset = placed_offset + fit.offset[:2]
                        bot.event("loaded_bin_route", item=item.name, measured_offset=fit.offset,
                                  applied_correction=shift, offset_error_m=fit.error_m, source=fit.camera,
                                  visible_sweep=candidate, points=points, feasible=True, cost=route.ticks+30,
                                  remaining=bot.limit-bot.steps, revised_offset=placed_offset)
                        return shift
            return None
        if thin_profiles and part.name in thin_profiles:
            from .thin_live import transport

            moved = transport(self, choice, destination, cloud, thin_profiles[part.name], lift_cb)
        else:
            moved = groceries._transport(
                bot, part, destination, choice.landing, cloud, grasp_plan=choice.grasp,
                box_pinch=box_pinches.get(part.name), on_lift=lift_cb,
                on_pinch=observe_pinch if central else None,
            )
        if not moved:
            raise SolverBlocked(
                f"package transfer interrupted for {part.name}",
                category="motion_stalled",
                alternatives=("avoid_side", "approach", "rescan"),
                evidence={"item": part.name, "kind": part.kind},
            )
        overhead = bot.observe("robot0_eye_in_hand")
        overhead_step = bot.steps
        overhead_bin = rim_at_capture(overhead, basket)
        self.release_unknown = next(g.key for g in goals if g.subject.role == part.name)
        try:
            self.refresh("release and withdraw", clear=True)
        except SolverBlocked as exc:
            if self.local_only or exc.category!="sensor_unavailable":
                raise
            self.refresh("stationary release recheck")
            bot.event("release_reread",pending=self.release_unknown)
        objects = groceries.detect(self.frame)
        basket = objects.get(receiver)
        if basket is None:
            raise SolverBlocked("lost receiver rim", category="insufficient_evidence", alternatives=("rescan",))
        self._guard_bin_neighbors(objects, "after_bin_transfer")
        if overhead_bin is not None and np.linalg.norm(overhead_bin.top - basket.top) > .010:
            overhead_bin = None
        bot.event("bin_anchor", camera="robot0_eye_in_hand", observed_at=overhead_step,
                  rim=None if overhead_bin is None else overhead_bin.top,
                  current=basket.top, current_step=self.frame_step)
        self.measure(receiver, "rim", basket.top, 0.006)
        half_ext = package_footprint_half_extents(part)
        self.occupied_shapes[part.name] = (placed_offset, half_ext, part.kind)
        self.occupied[part.name] = (placed_offset, float(np.min(half_ext)))
        paired_tops = {}
        if (overhead_bin is not None and len(self.occupied_shapes) == 2
                and {s[2] for s in self.occupied_shapes.values()} == {"bottle", "carton"}):
            old = [(bin_presence_offset(overhead, overhead_bin, xy, ext, kind), ext)
                   for xy, ext, kind in self.occupied_shapes.values()]
            if all(xy is not None for xy, _ in old) and not separate_observations(*old[0], old[1:]):
                paired_tops = separated_tall_tops(((overhead, overhead_bin), (self.frame, basket)),
                                                   self.occupied_shapes)
                bot.event("bin_top_separation", confirmed=bool(paired_tops), current=paired_tops,
                          overhead_step=overhead_step, observed_at=self.frame_step)

        # Verify newly placed and previously placed items in bin from REAL RGB-D observations.
        # NEVER fabricate `measured = expected` when perception fails!
        witnesses = []
        for g in self.goal.goals:
            if g.verb != "place" or g.target is None or g.target.role != receiver:
                continue
            name = g.subject.role
            if name not in self.occupied_shapes:
                continue
            expected, ext, kind = self.occupied_shapes[name]
            camera = "robot0_eye_in_hand"
            obs_tick = overhead_step
            def locate(frame, anchor):
                if anchor is None:
                    return None
                if kind == "box":
                    return box_in_bin(frame, anchor, expected, ext, self.box_signatures.get(name))
                return bin_presence_offset(frame, anchor, expected, ext, kind)

            anchor = overhead_bin
            if name in paired_tops:
                camera, obs_tick, anchor = "agentview", self.frame_step, basket
                xy = paired_tops[name]
            else:
                xy = locate(overhead, anchor)
            if xy is None:
                camera = "agentview"
                obs_tick = self.frame_step
                anchor = basket
                xy = locate(self.frame, anchor)
            if xy is None and not self.local_only:
                # One bounded local re-observation before declaring unknown/failed
                bot.hold(4)
                self.refresh("bin postcheck rescan")
                objects = groceries.detect(self.frame)
                anchor = objects.get(receiver)
                camera = "agentview"
                obs_tick = self.frame_step
                xy = locate(self.frame, anchor)

            outside = (
                name in objects and np.linalg.norm(objects[name].top[:2] - basket.top[:2]) > 0.12
            )
            released = getattr(bot, "width", 1.0) > 0.55
            frame_pts = self.frame.xyz.reshape(-1, 3)
            frame_valid = int(np.count_nonzero(np.linalg.norm(frame_pts, axis=1) > 1e-4))
            if not released:
                verdict, diag = False, "not_released"
            elif outside:
                verdict, diag = False, "outside_bin"
            elif frame_valid < 200:
                verdict, diag = None, "occluded"
            elif anchor is None:
                verdict, diag = None, "receiver_unknown"
            elif xy is not None and not separate_observations(anchor.top[:2] + xy, ext, witnesses):
                verdict, diag = None, "ambiguous_occupancy"
            elif xy is None:
                # Distinguish empty bin vs occluded view from interior depth occupancy
                rel = frame_pts - basket.top
                in_bin = np.all(abs(rel[:, :2]) < basket.span / 2 - 0.015, axis=1)
                floor_seen = int(np.count_nonzero(in_bin & (rel[:, 2] > -0.15) & (rel[:, 2] < -0.075)))
                verdict = False if floor_seen >= 80 else None
                diag = "empty_bin" if verdict is False else "occluded"
            else:
                verdict, diag = True, "confirmed"

            if verdict is True and xy is not None:
                self.measure(
                    name,
                    "lid_xy" if kind == "can" else "top_xy",
                    anchor.top[:2] + xy,
                    0.025,
                    camera,
                    observed_at=obs_tick,
                )
            self.verify_goal(
                g,
                verdict,
                diagnosis=diag,
                evidence_source=camera,
                observed_at=obs_tick,
                expected=expected,
                measured=xy,
                camera=camera,
                kind=kind,
                released=released,
                outside=outside,
            )
            if xy is not None:
                witnesses.append((anchor.top[:2] + xy, ext))
                self.occupied_anchors[name] = anchor.top[:2].copy()
                self.occupied_shapes[name] = (xy.copy(), ext, kind)
                self.occupied[name] = (xy.copy(), float(np.min(ext)))

        self.release_unknown = None

    def _execute_surface_or_cavity_package(
        self, goal: GoalSpec, target_parts: tuple[str, ...], *, grasp_method: str = "top"
    ) -> None:
        bot = self.bot
        item_name = goal.subject.role
        target_role = goal.target.role
        objects = self._detect_packages_with_retry([item_name])
        part = objects[item_name]
        self.measure(item_name, part.kind, part.top, 0.006)

        if "bowl_cavity" in target_parts and target_role == "bowl":
            bowl_centers = vision.find_bowls(self.frame)
            if len(bowl_centers) != 1:
                raise SolverBlocked(
                    "ambiguous or missing bowl receiver",
                    category="insufficient_evidence",
                    alternatives=("rescan",),
                    evidence={"bowls": len(bowl_centers)},
                )
            target_xyz = bowl_centers[0]
            landing = 0.018
            part_label = "bowl_cavity"
        elif target_role in ("plate", "left_plate", "right_plate", "cabinet_top", "stove"):
            target_xyz, support_radius = self._resolve_flat_receiver(goal.target)
            inset = {"can": 0.024, "box": 0.011, "carton": 0.027, "bottle": 0.021}[part.kind]
            table_z = float(Scene(self.frame).table)
            item_height = max(0.020, float(part.top[2] - table_z))
            landing = item_height - inset + 0.010
            part_label = "flat_surface"
        else:
            raise SolverBlocked(
                f"unhandled receiver geometry for {target_role}",
                category="capability_missing",
            )

        self.measure(goal.target.label, part_label, target_xyz, 0.010)
        destination = target_xyz
        box_pinch = (BoxPinch.bind(part, self.frame, Scene(self.frame).table, self.capability)
                     if part.kind == "box" else None)
        side = None
        if (target_role in ("plate", "left_plate", "right_plate")
                and part.kind == "box" and grasp_method == "tilted"):
            side = sightline_side(self.bottle_profile, part.top, target_xyz)
            # The end pinch cannot establish pad-only contact and stable
            # support in this corridor. Changing the landing mode cannot fix it.
            if side is not None and box_pinch is not None:
                raise SolverBlocked(
                    "protected side placement lacks a qualified end grasp",
                    category="capability_missing",
                    evidence={"item": item_name, "target": target_role, "recoverable": False},
                )
            if self.landing_mode != "cond":
                side = None
            if side is not None:
                destination = side_landing(target_xyz, support_radius, part.span, side, self.bottle_profile.origin)
                bot.event("side_landing", center=target_xyz, destination=destination, radius=support_radius)
                # Leave 6 mm above the measured plate instead of a 10 mm drop.
                landing = item_height - inset + .006
        cloud = groceries._obstacle_cloud(self.frame, bot.p, objects)
        avoid = self.goal.avoid_sides.get(item_name, ())
        top_grasp = constrained_package_grasp(part, cloud, avoid_sides=avoid, approach="top_only")
        tilted_grasp = constrained_package_grasp(
            part, cloud, avoid_sides=avoid, approach="tilted", prefer_end=side is not None,
        )
        if side is not None and tilted_grasp is not None and box_pinch is None:
            # Raise the grasp on the box, not the box over its support.
            # The contactable side and calibrated pads limit this adjustment.
            grip, orientation, risk = tilted_grasp
            for depth in np.arange(.003, inset + 1e-9, .002):
                shallow = np.r_[grip[:2], part.top[2] - depth]
                fraction = pad_coverage(part, part.top[2] - table_z, shallow, orientation, self.capability)
                bot.event("side_grip_coverage", inset_m=depth, fraction=fraction, feasible=fraction >= .5)
                if fraction >= .5:
                    tilted_grasp = shallow, orientation, risk
                    inset = depth
                    landing = item_height - inset + .006
                    break
            else:
                tilted_grasp = None
        top_risk = int(top_grasp[2]) if top_grasp is not None else 999
        tilted_risk = int(tilted_grasp[2]) if tilted_grasp is not None else 999

        grasp_candidates: list[tuple[np.ndarray, np.ndarray, int]] = []
        flip_z = np.diag([-1.0, -1.0, 1.0])
        if grasp_method == "tilted":
            bot.event(
                "package_preflight",
                item=item_name,
                target=target_role,
                method="package_tilted_transfer",
                top_risk=top_risk,
                tilted_risk=tilted_risk,
                feasible=tilted_grasp is not None,
            )
            if tilted_grasp is None:
                raise SolverBlocked(
                    f"no feasible tilted end-grasp for {item_name}",
                    category="geometric_conflict",
                    alternatives=("avoid_side",),
                    evidence={"item": item_name, "target": target_role},
                )
            grasp_candidates.append(tilted_grasp)
            grasp_candidates.append((tilted_grasp[0], tilted_grasp[1] @ flip_z, tilted_grasp[2]))
        else:
            top_blocked = (
                top_risk >= 15
                and tilted_grasp is not None
                and tilted_risk < top_risk
                and self.goal.approaches.get(item_name) != "top"
            )
            if (top_blocked and box_pinch is not None and top_grasp is not None
                    and box_pinch.adjust(tilted_grasp, cloud) is None
                    and box_pinch.adjust(top_grasp, cloud) is not None):
                # The coarse count ranked an infeasible tilted pinch first.
                # The calibrated vertical sweep and the pad checks still apply.
                top_blocked = False
            bot.event(
                "package_preflight",
                item=item_name,
                target=target_role,
                method="package_transfer",
                top_risk=top_risk,
                tilted_risk=tilted_risk,
                feasible=not top_blocked,
            )
            if top_blocked:
                raise SolverBlocked(
                    f"vertical top-down corridor obstructed for {item_name} (top_risk={top_risk}, tilted_risk={tilted_risk})",
                    category="geometric_conflict",
                    alternatives=("approach", "avoid_side"),
                    evidence={"item": item_name, "top_risk": top_risk, "tilted_risk": tilted_risk},
                )
            if top_grasp is not None:
                grasp_candidates.append(top_grasp)
                grasp_candidates.append((top_grasp[0], top_grasp[1] @ flip_z, top_grasp[2]))
            inset = {"can": 0.024, "box": 0.011, "carton": 0.027, "bottle": 0.021}[part.kind]
            upright_grip = part.top - np.array([0.0, 0.0, inset])
            if part.kind == "box":
                narrow_yaws = (
                    (np.pi / 2, -np.pi / 2)
                    if float(part.span[0]) >= float(part.span[1])
                    else (0.0, np.pi)
                )
            else:
                narrow_yaws = (np.pi / 2, -np.pi / 2, 0.0, np.pi)
            for yaw_cand in narrow_yaws:
                grasp_candidates.append((upright_grip, down(yaw_cand), 0))

        if box_pinch is not None:
            grasp_candidates = [adjusted for g in grasp_candidates
                                if (adjusted := box_pinch.adjust(g, cloud)) is not None]
            if not grasp_candidates:
                raise SolverBlocked("no safe box contact depth",category="geometric_conflict")
            inset = part.top[2]-grasp_candidates[0][0][2]
            landing += .011-inset
            bot.event("box_support",inset_m=inset,support_z=box_pinch.ceiling)

        def _target_hand_risk(aim_xyz: np.ndarray, place_R: np.ndarray) -> int:
            """Count obstacle RGB-D points swept by the 21 cm parallel-jaw housing descending to aim."""
            rel = cloud - aim_xyz
            # Local frame: hand Y axis is jaw opening direction (wide housing: ±11.2 cm),
            # hand X axis is narrow palm thickness (±4.2 cm), hand Z points down (-Z is above TCP).
            local = rel @ place_R
            above_pad = (local[:, 2] < -0.024) & (local[:, 2] > -0.220)
            outside_target = np.linalg.norm(rel[:, :2], axis=1) > 0.045
            housing = (abs(local[:, 1]) < 0.115) & (abs(local[:, 0]) < 0.046)
            return int(np.count_nonzero(above_pad & outside_target & housing))

        lift_clearance = {"box": 0.069, "can": 0.112, "bottle": 0.185, "carton": 0.185}[part.kind]
        z = max(target_xyz[2] + lift_clearance, 0.218, part.top[2] + 0.078)

        is_locked = self.landing_mode.startswith("lock_")
        base_land_mode = self.landing_mode[5:] if is_locked else self.landing_mode
        if is_locked:
            # Pure landing attribution: lock the first pick+lift reachable grasp BEFORE
            # inspecting any landing orientation, keeping pre-grasp/grasp/lift byte-identical.
            locked_candidates: list[tuple[np.ndarray, np.ndarray, int]] = []
            for cand_grasp in grasp_candidates:
                grip, R, _ = cand_grasp
                pick_route = Route.start(bot, capability=self.capability).extend(
                    [np.r_[grip[:2], z], grip, np.r_[grip[:2], z]], R
                )
                if pick_route is not None and pick_route.ticks + 80 <= bot.limit - bot.steps:
                    locked_candidates.append(cand_grasp)
                    break
            search_grasps = locked_candidates
        else:
            search_grasps = grasp_candidates

        # A broad face that nearly spans the rim can lock on the taper.
        # Turn an end pinch upright and seat the narrow end on the visible floor.
        upright = False
        if target_role == "bowl" and part.kind == "box" and self.landing_mode == "cond":
            radius = vision.rims(self.frame)[0].radius
            # A tapered bowl's mouth bounds entry, but the visible flat base
            # determines whether the entire lower face can rest without wedging.
            dist = np.linalg.norm(self.frame.xyz[:, :, :2] - target_xyz[:2], axis=2)
            floor = self.frame.xyz[dist < .022, 2]
            if len(floor) < 40 or np.ptp(np.quantile(floor, [.1, .9])) > .006:
                raise SolverBlocked("bowl floor not resolved", category="insufficient_evidence")
            floor_z = float(np.median(floor))
            level = (dist < radius) & (abs(self.frame.xyz[:, :, 2] - floor_z) < .003)
            base_radius = float(np.quantile(dist[level], .95))
            half_diagonal = float(np.linalg.norm(part.span) / 2)
            margin = radius - half_diagonal
            upright = margin < .008 or base_radius - half_diagonal < .003
            bot.event(
                "bowl_fit", span=part.span, radius=radius, flat_margin=margin,
                floor_radius=base_radius, floor_margin=base_radius-half_diagonal, upright=upright
            )
        chosen_grasp = None
        chosen_place_R = None
        chosen_route = None
        chosen_via: list[np.ndarray] = []
        chosen_total_risk = 10**9
        chosen_sight_penalty = 10**9
        chosen_base_risk = 0
        chosen_t_risk = 0

        cam_origin = getattr(self.frame, "camera_origin", None)
        prot_targets = [
            np.asarray(self.protected_baselines[r], float)
            for r in self._explicit_protected_roles()
            if self.protected_baselines.get(r) is not None
            and np.shape(self.protected_baselines[r]) == (3,)
            and np.isfinite(self.protected_baselines[r]).all()
        ]
        if cam_origin is not None and (
            np.shape(cam_origin) != (3,) or not np.isfinite(cam_origin).all()
        ):
            cam_origin = None

        def _ray_seg_clearance(p0: np.ndarray, p1: np.ndarray, cam: np.ndarray, tgt: np.ndarray) -> float:
            d_ray = tgt - cam
            ray_len = float(np.linalg.norm(d_ray))
            if ray_len < 1e-6:
                return 9.9
            u_ray = d_ray / ray_len
            ts = np.linspace(0.0, 1.0, 11)
            pts_seg = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
            proj = np.clip((pts_seg - cam[None, :]) @ u_ray, 0.0, ray_len)
            closest = cam[None, :] + proj[:, None] * u_ray[None, :]
            return float(np.min(np.linalg.norm(pts_seg - closest, axis=1)))

        def _pose_sightline_cost(aim_pt: np.ndarray, rot_mat: np.ndarray, via_list: list[np.ndarray], start_hi: np.ndarray, end_hi: np.ndarray) -> float:
            if cam_origin is None or not prot_targets:
                return 0.0
            # Keep the loaded transit, the hand body, and the yawed forearm clear of camera rays.
            chain = [start_hi, *via_list, end_hi]
            min_clear = 9.9
            for p_tgt in prot_targets:
                for a_pt, b_pt in zip(chain, chain[1:], strict=False):
                    min_clear = min(min_clear, _ray_seg_clearance(a_pt, b_pt, cam_origin, p_tgt))
                # Penalize horizontal wrist/forearm offset pointing toward the protected ray.
                elbow_approx = aim_pt + np.array([0.0, 0.0, 0.14]) + 0.09 * rot_mat[:, 1]
                min_clear = min(min_clear, _ray_seg_clearance(aim_pt + np.array([0.0, 0.0, 0.12]), elbow_approx, cam_origin, p_tgt))
                # Penalize placing the gripper too close in XY to a protected ray between camera and target.
                min_clear = min(min_clear, _ray_seg_clearance(aim_pt, end_hi, cam_origin, p_tgt))
            return max(0.0, 0.16 - min_clear)

        def _rot_z(angle: float) -> np.ndarray:
            c, s = float(np.cos(angle)), float(np.sin(angle))
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)

        for cand_grasp in search_grasps:
            grip, R, src_risk = cand_grasp
            is_tilted_grasp = abs(float(R[2, 2])) < 0.98 or (
                box_pinch is not None and abs(float(R[2,0]))>.08)
            base_aim = np.r_[destination[:2] + grip[:2] - part.top[:2], destination[2] + landing]
            base_risk = _target_hand_risk(base_aim, R)
            if upright:
                dx = grip[0] - part.top[0]
                basis = jaw_basis(R)
                if abs(dx) < 0.014 or basis is None:
                    continue
                landing = floor_z - target_xyz[2] + part.span[0] / 2 + abs(dx) + 0.005
                rotations = [
                    _rot_z(yaw) @ turn("y", -np.copysign(90.0, dx)) @ basis.T @ R
                    for yaw in (0.0, np.pi, np.pi / 2, -np.pi / 2)
                ]
                place_options = [
                    (
                        rot,
                        rot,
                        _target_hand_risk(np.r_[target_xyz[:2], target_xyz[2] + landing], rot),
                    )
                    for rot in rotations
                ]
            elif base_land_mode == "source":
                place_options: list[tuple[np.ndarray | None, np.ndarray, int]] = [
                    (None, R, base_risk)
                ]
            elif base_land_mode == "fixed90":
                r_fix = (_rot_z(np.pi / 2) @ R) if is_tilted_grasp else down(0.0)
                rel_rot = r_fix @ R.T
                off = rel_rot @ np.r_[grip[:2] - part.top[:2], 0.0]
                fix_aim = np.r_[target_xyz[:2] + off[:2], target_xyz[2] + landing]
                place_options = [(r_fix, r_fix, _target_hand_risk(fix_aim, r_fix))]
            else:
                place_options = [(None, R, base_risk)]
                if is_tilted_grasp:
                    # Pure world-Z yaw rotations preserve level box alignment on the target surface
                    # A skewed pinch aligns a box with the jaws. Undo that
                    # yaw before seating, retaining the measured wrist tilt.
                    basis = _skewed_jaw_basis(R) if side is not None else None
                    level = basis.T @ R if basis is not None else R
                    alt_rots = [_rot_z(dyaw) @ level for dyaw in (np.pi, np.pi / 2, -np.pi / 2)]
                else:
                    alt_rots = [down(yaw_opt) for yaw_opt in (0.0, np.pi, np.pi / 2, -np.pi / 2)]
                for r_alt in alt_rots:
                    rel_rot = r_alt @ R.T
                    off = rel_rot @ np.r_[grip[:2] - part.top[:2], 0.0]
                    alt_aim = np.r_[destination[:2] + off[:2], destination[2] + landing]
                    place_options.append((r_alt, r_alt, _target_hand_risk(alt_aim, r_alt)))
                place_options.sort(key=lambda item: (item[2], 0 if item[0] is None else 1))
            for place_R_opt, eff_R, t_risk in place_options:
                if place_R_opt is None:
                    aim = base_aim
                else:
                    rel_rot = eff_R @ R.T
                    pick_offset = np.r_[grip[:2] - part.top[:2], 0.0]
                    off = rel_rot @ (basis @ pick_offset if upright else pick_offset)
                    aim = np.r_[destination[:2] + off[:2], destination[2] + landing]
                route = Route.start(bot, capability=self.capability).extend(
                    [np.r_[grip[:2], z], grip, np.r_[grip[:2], z]],
                    R,
                )
                cand_via: list[np.ndarray] = []
                if route is not None:
                    approach = np.r_[aim[:2], z]
                    start_high = np.r_[grip[:2], z]
                    cand_via_options: list[list[np.ndarray]] = [[]]
                    if side is not None:
                        # Keep the wrist tilted away from the protected rays.
                        # Lower beside the plate before crossing to the release pose.
                        if -eff_R[:2, 2] @ side < .25:
                            continue
                        beside = np.r_[.13 * side, 0.]
                        span = abs((eff_R @ R.T)[:2, :2]) @ part.span
                        load_offset = np.r_[destination[:2] - aim[:2], inset]
                        for rise in (.035, .045, .055):
                            approach = aim + [0., 0., rise]
                            entry = [np.r_[aim[:2], z] + beside, approach + beside]
                            dz = plate_release_rise(
                                cloud, approach, aim, eff_R, part.span[1],
                                target_xyz, support_radius, self.capability,
                                span, item_height, load_offset, .006,
                            )
                            if dz is not None and low_box_entry_clear(
                                cloud, [start_high, *entry, approach], eff_R, self.capability.tool_envelope_m,
                                span, item_height, load_offset, .006,
                            ):
                                aim = aim + [0., 0., dz]
                                bot.event("plate_release_clearance", phase="prediction", rise_m=dz, aim=aim)
                                break
                        else:
                            continue
                        cand_via_options = [entry]
                    elif cam_origin is not None and prot_targets:
                        direct_cost = _pose_sightline_cost(aim, eff_R, [], start_high, approach)
                        if direct_cost > 0.0:
                            seg_xy = approach[:2] - start_high[:2]
                            seg_len = float(np.linalg.norm(seg_xy))
                            if seg_len > 0.06:
                                perp = np.array([-seg_xy[1], seg_xy[0]], dtype=float) / seg_len
                                mid_xy = 0.5 * (start_high[:2] + approach[:2])
                                payload_half = (0.042, 0.032, 0.028)
                                for s_off in (0.12, -0.12, 0.18, -0.18, 0.24, -0.24):
                                    v_xy = mid_xy + s_off * perp
                                    if not (0.20 < float(v_xy[0]) < 0.85 and abs(float(v_xy[1])) < 0.45):
                                        continue
                                    v_pt = np.r_[v_xy, z]
                                    if self._via_segment_clear(
                                        start_high, v_pt, approach, payload_half,
                                        exclude_xy=(start_high[:2], approach[:2]),
                                    ):
                                        cand_via_options.append([v_pt])
                    best_leg = None
                    for via_opt in cand_via_options:
                        leg_route = route.extend([*via_opt, approach], eff_R)
                        if leg_route is None:
                            continue
                        if upright:
                            leg_route, hits = leg_route.descend(aim, cloud)
                            bot.event("forearm_clearance", hits=hits, aim=aim, rotation=eff_R,
                                      feasible=leg_route is not None, phase="prediction")
                            if leg_route is None:
                                continue
                            leg_route = leg_route.extend([approach], eff_R)
                        else:
                            retreat = via_opt[-1:] if side is not None else []
                            leg_route = leg_route.extend([aim, approach, *retreat], eff_R)
                        if leg_route is None or leg_route.ticks + 50 > bot.limit - bot.steps:
                            continue
                        scost = _pose_sightline_cost(aim, eff_R, via_opt, start_high, approach)
                        if best_leg is None or scost < best_leg[0] - 1e-4:
                            best_leg = (scost, leg_route, via_opt)
                        if scost == 0.0:
                            break
                    if best_leg is not None:
                        sight_cost, route, cand_via = best_leg
                    else:
                        sight_cost, route = 10**9, None
                else:
                    sight_cost = 10**9
                if route is not None and route.ticks + 50 <= bot.limit - bot.steps:
                    total_risk = int(src_risk) + int(t_risk)
                    if total_risk < chosen_total_risk or (
                        total_risk == chosen_total_risk and sight_cost < chosen_sight_penalty - 1e-4
                    ):
                        chosen_grasp = cand_grasp
                        chosen_landing = landing
                        chosen_place_R = place_R_opt
                        chosen_route = route
                        chosen_via = cand_via
                        chosen_total_risk = total_risk
                        chosen_sight_penalty = sight_cost
                        chosen_base_risk = base_risk
                        chosen_t_risk = t_risk
                    if (total_risk == 0 and sight_cost == 0.0) or is_locked:
                        break
            if chosen_grasp is not None and ((chosen_total_risk == 0 and chosen_sight_penalty == 0.0) or is_locked):
                break
        if chosen_grasp is None or chosen_route is None:
            raise SolverBlocked(
                f"surface placement unreachable for {item_name}->{target_role}",
                category="geometric_conflict",
                alternatives=("avoid_side", "approach"),
            )
        bot.event(
            "landing_decision",
            mode=self.landing_mode,
            grasp_locked=is_locked,
            method="package_tilted_transfer" if grasp_method == "tilted" else "package_transfer",
            item=item_name,
            target=target_role,
            grasp_xy=[round(float(v), 4) for v in chosen_grasp[0][:2]],
            base_risk=chosen_base_risk,
            chosen_risk=chosen_t_risk,
            triggered=bool(chosen_place_R is not None),
        )
        grasp_plan = chosen_grasp
        landing = chosen_landing

        before_frame = self.frame
        source_xy = part.top[:2].copy()
        before_pts = self.frame.xyz.reshape(-1, 3)
        if target_role == "bowl":
            before_target_pts = int(
                np.count_nonzero(
                    (np.linalg.norm(before_pts[:, :2] - target_xyz[:2], axis=1) < 0.048)
                    & (before_pts[:, 2] > target_xyz[2] - 0.025)
                    & (before_pts[:, 2] < target_xyz[2] + 0.14)
                )
            )
        else:
            before_target_pts = int(
                np.count_nonzero(
                    (np.linalg.norm(before_pts[:, :2] - target_xyz[:2], axis=1) < 0.065)
                    & (before_pts[:, 2] > target_xyz[2] + 0.014)
                    & (before_pts[:, 2] < target_xyz[2] + 0.18)
                )
            )
        self.invalidate_role(item_name, reason="surface_package_transfer")

        def check_lift(item, grasp, aim, above, rotation):
            correction = self._check_package_load(
                item, grasp, aim, above, rotation, require_end_plane=side is not None,
                corroborate_end=box_pinch is not None and side is not None,
            )
            if correction is None:
                return None
            # Transport the measured offset with the gripper. After turning
            # a box upright the former horizontal error can change its height.
            correction = rotation @ grasp_plan[1].T @ correction
            high, low = above + correction, aim + correction
            if side is not None:
                high = np.r_[low[:2], chosen_via[-1][2] + correction[2]]
                rel = rotation @ grasp_plan[1].T
                clear = low_box_entry_clear(
                    cloud, [bot.p, *chosen_via, high], rotation, self.capability.tool_envelope_m,
                    abs(rel[:2, :2]) @ part.span, item_height,
                    np.r_[destination[:2] - high[:2], inset], self.carried_fit.error_m,
                )
                dz = plate_release_rise(
                    cloud, high, low, rotation, bot.width * self.capability.gripper_span_m,
                    target_xyz, support_radius, self.capability,
                    abs(rel[:2, :2]) @ part.span, item_height,
                    np.r_[destination[:2] - low[:2], inset], self.carried_fit.error_m,
                )
                clear = clear and dz is not None
                bot.event("side_entry", side=side, via=chosen_via, high=high, clear=clear, rise_m=dz)
                if not clear:
                    return None
                low = low + [0., 0., dz]
                correction = correction + [0., 0., dz]
            route = Route.start(bot, capability=self.capability).extend([*chosen_via, high], rotation)
            if route is not None and upright:
                route, hits = route.descend(low, cloud)
                bot.event("forearm_clearance", hits=hits, aim=low, rotation=rotation,
                          feasible=route is not None, phase="measured_lift")
            elif route is not None:
                route = route.extend([low], rotation)
            retreat = chosen_via[-1:] if side is not None else []
            if route is not None:
                route = route.extend([high, *retreat], rotation)
            cost = route.ticks + 30 if route is not None else None
            feasible = cost is not None and cost <= bot.limit - bot.steps
            bot.event("loaded_surface_route", item=item.name, target=target_role,
                      measured_offset=self.carried_fit.offset, offset_error_m=self.carried_fit.error_m,
                      source=self.carried_fit.camera, applied_correction=correction if feasible else None,
                      points=[*chosen_via, high, low, high, *retreat], feasible=feasible, cost=cost,
                      remaining=bot.limit - bot.steps)
            if feasible and side is not None:
                return groceries.CarryCorrection(high - above, correction)
            return correction if feasible else None

        if not groceries._transport(
            bot,
            part,
            destination,
            landing,
            cloud,
            grasp_plan=grasp_plan,
            box_pinch=box_pinch,
            place_orientation=chosen_place_R,
            on_lift=check_lift,
            via_points=chosen_via,
        ):
            raise SolverBlocked(
                f"transfer interrupted for {item_name}->{target_role}",
                category="motion_stalled",
                alternatives=("avoid_side", "rescan"),
            )
        if side is not None:
            # The low hover still masks the lid. Withdraw sideways before
            # identifying the released package, keeping the bottle in view.
            if not bot.move(chosen_via[-1], bot.R, speed=.005):
                raise SolverBlocked("side withdrawal interrupted", category="motion_stalled")
        # The released object and source can often be inspected from the
        # withdrawal pose. Returning across a protected object's sightline
        # first can destroy usable evidence and add an unnecessary sweep.
        self.refresh("surface package release", clear=not self.protected_baselines)
        # Honest postcondition verification: valid frame, open gripper, vacated source,
        # specified object at target (rejecting unrelated pre-existing/foreign occupancy)!
        pts = self.frame.xyz.reshape(-1, 3)
        min_valid = min(200, max(1, len(pts) // 2))
        valid_frame = int(np.count_nonzero(np.linalg.norm(pts, axis=1) > 1e-4))
        if valid_frame < min_valid and hasattr(bot, "hold"):
            bot.hold(4)
            self.refresh("surface package rescan")
            pts = self.frame.xyz.reshape(-1, 3)
            valid_frame = int(np.count_nonzero(np.linalg.norm(pts, axis=1) > 1e-4))
        if valid_frame < min_valid:
            self.verify_goal(goal, None, diagnosis="occluded", target_xy=target_xyz[:2].tolist())
            return
        released = getattr(bot, "width", 1.0) > 0.55
        after = groceries.detect(self.frame)
        still_at_source = (
            item_name in after and np.linalg.norm(after[item_name].top[:2] - source_xy) < 0.055
        )
        item_at_target = (
            item_name in after and np.linalg.norm(after[item_name].top[:2] - target_xyz[:2]) < 0.085
        )
        item_elsewhere = (
            item_name in after and not item_at_target and not still_at_source
        )
        foreign_at_target = any(
            other != item_name and np.linalg.norm(det.top[:2] - target_xyz[:2]) < 0.065
            for other, det in after.items()
        )
        near_target = (
            (np.linalg.norm(pts[:, :2] - target_xyz[:2], axis=1) < 0.065)
            & (pts[:, 2] > target_xyz[2] - 0.025)
            & (pts[:, 2] < target_xyz[2] + 0.18)
        )
        if target_role == "bowl":
            elev_target = (
                (np.linalg.norm(pts[:, :2] - target_xyz[:2], axis=1) < 0.048)
                & (pts[:, 2] > target_xyz[2] - 0.025)
                & (pts[:, 2] < target_xyz[2] + 0.14)
            )
        else:
            elev_target = (
                (np.linalg.norm(pts[:, :2] - target_xyz[:2], axis=1) < 0.065)
                & (pts[:, 2] > target_xyz[2] + 0.014)
                & (pts[:, 2] < target_xyz[2] + 0.18)
            )
        near_count = int(near_target.sum())
        new_elev_count = int(elev_target.sum()) - before_target_pts

        if not released:
            verdict, diag = False, "not_released"
        elif still_at_source:
            verdict, diag = False, "still_at_source"
        elif foreign_at_target and not item_at_target:
            verdict, diag = False, "unrelated_object_at_target"
        elif item_elsewhere:
            verdict, diag = False, "wrong_support"
        elif upright:
            thickness=part.top[2]-Scene(before_frame).table
            matched=_upright_box_end(before_frame,self.frame,part,target_xyz,floor_z,thickness)
            verdict,diag=(True,"matched_upright_box_end") if matched else (None,"unresolved_box_end")
        elif item_at_target:
            verdict, diag = True, "confirmed_object"
        elif near_count >= 30 and new_elev_count >= 25:
            if _matching_box_top(before_frame, self.frame, part, target_xyz,
                                 thickness=item_height if part_label == "flat_surface" else None):
                verdict, diag = True, "matched_box_top"
            else:
                verdict, diag = None, "unidentified_new_occupancy"
        else:
            verdict, diag = False, "unrelated_cloud_or_missing_target"

        self.verify_goal(
            goal,
            verdict,
            diagnosis=diag,
            still_at_source=still_at_source,
            item_at_target=item_at_target,
            foreign_at_target=foreign_at_target,
            target_points=near_count,
            new_elevated_points=new_elev_count,
            released=released,
        )

    def _execute_adjacent_package(self, goal: GoalSpec) -> None:
        bot = self.bot
        scene = Scene(self.frame)
        assert goal.target is not None
        ref_role = goal.target.role
        ref_label = goal.target.label
        ref_xyz, ref_radius = self._resolve_flat_receiver(goal.target, scene=scene)
        self.measure(ref_label, "adjacent_surface", ref_xyz, 0.01)
        box_pinch = None
        if goal.subject.role == "chocolate_pudding":
            lid = scene.pudding()
            start = lid - [0.0, 0.0, 0.013]
            objs = groceries.detect(self.frame)
            part = objs.get(goal.subject.role)
        else:
            objs = self._detect_packages_with_retry([goal.subject.role])
            part = objs[goal.subject.role]
            inset = {"can": 0.024, "box": 0.011, "carton": 0.027, "bottle": 0.021}[part.kind]
            lid = part.top
            start = lid - [0.0, 0.0, inset]
        if part is not None and part.kind == "box":
            box_pinch = BoxPinch.bind(part,self.frame,scene.table,self.capability,
                                      inset=float(lid[2]-start[2]))
            if box_pinch is not None:
                source_cloud = groceries._obstacle_cloud(self.frame,bot.p,objs)
                choice = box_pinch.adjust((start,down(OPEN_Y),0),source_cloud)
                if choice is None:
                    raise SolverBlocked("no safe adjacent pinch",category="geometric_conflict")
                start = choice[0]
        source_xy = lid[:2].copy()
        self.measure(goal.subject.role, "lid", lid, 0.008)
        sign = 1.0 if goal.relation == "right_of" else -1.0
        lateral_offset = (
            0.137 if ref_role in ("plate", "left_plate", "right_plate") else max(0.137, ref_radius + 0.068)
        )
        end = start.copy()
        end[:2] = ref_xyz[:2] + [-0.009, sign * lateral_offset]
        # Preserve exact classic centered-plate clearance while never inverting relation sign on shifted refs
        if ref_role == "plate" and not goal.target.qualifiers and abs(float(ref_xyz[1])) < 0.05:
            if sign > 0:
                end[1] = min(end[1], 0.134)
            else:
                end[1] = max(end[1], -0.134)
        elif abs(float(end[1])) > 0.36 or sign * (float(end[1]) - float(ref_xyz[1])) < 0.08:
            raise SolverBlocked(
                f"adjacent target out of tabletop bounds for {goal.subject.role} {goal.relation} {ref_label}",
                category="geometric_conflict",
                alternatives=("approach", "prefer_order"),
                evidence={"ref_xy": ref_xyz[:2].tolist(), "end_xy": end[:2].tolist()},
            )
        end[2] += 0.004

        R = down(OPEN_Y)
        base_high = max(0.202, float(end[2] + 0.090))
        high = base_high
        origin = getattr(self.frame, "camera_origin", None)
        profiles = [self.cup_profiles[k] for k in self.stationary_mugs if k in self.cup_profiles]
        payload_half = (0.042, 0.032, 0.028) if goal.subject.role == "chocolate_pudding" else (0.040, 0.040, 0.055)
        route = None
        chosen_via = None
        entry, approach, departure = (), .174, ()
        if len(profiles) == 1 and len(self.stationary_mugs) == 1:
            objects = groceries.detect(self.frame)
            pickup = lateral_box_pickup(
                objects.get(goal.subject.role), start, self.protected_baselines[self.stationary_mugs[0]],
                profiles[0], groceries._obstacle_cloud(self.frame, bot.p, objects), scene.table, self.capability,
            )
            if pickup is not None:
                start, entry, approach, departure = pickup
                if box_pinch is not None and (
                    not box_pinch.check(start,R,start,R)["allowed"]
                    or not box_pinch.source_clear(source_cloud,start,R)
                ):
                    raise SolverBlocked("unsafe lateral pinch",category="geometric_conflict")
                end[:2] += start[:2] - source_xy
                # Bound the actual off-centre footprint, with 6 mm load
                # error and another 3 mm for tracking and discretization.
                extent = np.linalg.norm(part.span / 2 + abs(start[:2] - part.top[:2]))
                self._pinch_envelope = R, float(extent + .009)
                bot.event("lateral_box_pickup", entry=entry, approach=approach, pinch=start, departure=departure)
        loaded = departure[-1] if departure else start
        if profiles and origin is not None and np.isfinite(origin).all():
            seg_xy = end[:2] - loaded[:2]
            seg_len = float(np.linalg.norm(seg_xy))
            perp = np.array([-seg_xy[1], seg_xy[0]], dtype=float) / seg_len if seg_len > 0.08 else None
            side_offsets = (0.0, 0.10, -0.10, 0.16, -0.16) if perp is not None else (0.0,)
            candidates_h = []
            for h_cand in (base_high, base_high + 0.08, base_high + 0.14):
                for s_off in side_offsets:
                    via = None
                    if s_off != 0.0 and perp is not None:
                        mid_xy = 0.5 * (loaded[:2] + end[:2]) + s_off * perp
                        if not (0.20 < float(mid_xy[0]) < 0.85 and abs(float(mid_xy[1])) < 0.45):
                            continue
                        via = np.r_[mid_xy, h_cand]
                        if not self._via_segment_clear(
                            np.r_[loaded[:2], h_cand],
                            via,
                            np.r_[end[:2], h_cand],
                            payload_half,
                            exclude_xy=(start[:2], end[:2]),
                        ):
                            continue
                    mid_pts = [via] if via is not None else []
                    pts_c = [
                        *entry, np.r_[start[:2], start[2] + approach],
                        start,
                        *departure, np.r_[loaded[:2], h_cand],
                        *mid_pts,
                        np.r_[end[:2], h_cand],
                        end + [0, 0, 0.036],
                        end,
                        np.r_[end[:2], h_cand],
                    ]
                    rt = Route.start(bot, capability=self.capability).extend(pts_c, R)
                    if rt is None or rt.ticks + 60 > bot.limit - bot.steps:
                        continue
                    risk = max(
                        sum(pr.carry_occlusion_metrics(origin, pts_c[1:], R, self.capability.tool_envelope_m, payload_half))
                        for pr in profiles
                    )
                    candidates_h.append((risk, h_cand, abs(s_off), via, rt))
            if candidates_h:
                best_risk, high, _, chosen_via, route = min(
                    candidates_h, key=lambda x: (round(x[0], 3), x[1], x[2])
                )
                bot.event(
                    "adjacent_visibility_plan",
                    role=goal.subject.role,
                    chosen_high=high,
                    chosen_via=None if chosen_via is None else chosen_via.tolist(),
                    carry_occlusion=round(best_risk, 4),
                    options=[{"high": c[1], "via_offset": c[2], "carry_occlusion": round(c[0], 4)} for c in candidates_h[:12]],
                )
        if route is None and not entry:
            route = Route.start(bot, capability=self.capability).extend(
                [
                    np.r_[start[:2], start[2] + 0.174],
                    start,
                    np.r_[start[:2], high],
                    np.r_[end[:2], high],
                    end + [0, 0, 0.036],
                    end,
                    np.r_[end[:2], high],
                ],
                R,
            )
        if route is None:
            raise SolverBlocked(
                "adjacent transfer unreachable",
                category="geometric_conflict",
                alternatives=("approach", "prefer_order"),
            )
        before_pts = scene.xyz.reshape(-1, 3)
        before_near_end = int(
            np.count_nonzero(
                (np.linalg.norm(before_pts[:, :2] - end[:2], axis=1) < 0.060)
                & (before_pts[:, 2] > scene.table + 0.015)
                & (before_pts[:, 2] < scene.table + 0.090)
            )
        )
        self.invalidate_role(goal.subject.role, reason="adjacent_package_transfer")
        if chosen_via is None and not entry and box_pinch is None:
            kitchen_transfer(bot, start, end, R, high, approach=0.174)
        else:
            for point in entry:
                goto(bot, point, R, .005)
            if box_pinch is not None:
                goto(bot,above(start,start[2]+approach),R)
                box_pinch.close(bot,start,R)
            else:
                pinch(bot, start, R, approach=approach)
            for point in (*departure, above(loaded, high)):
                goto(bot, point, R, 0.005)
                if bot.width < 0.035:
                    raise Unresolved("lost lift")
            if chosen_via is not None:
                goto(bot, chosen_via, R, 0.006)
                if bot.width < 0.035:
                    raise Unresolved("lost carry")
            goto(bot, above(end, high), R, 0.006)
            if bot.width < 0.035:
                raise Unresolved("lost carry")
            goto(bot, end + [0, 0, 0.036], R, 0.006)
            goto(bot, end, R, 0.0028, contact=0.013)
            let_go(bot, above(end, high), R)
        self.refresh("adjacent placement release")
        pts_raw = self.frame.xyz.reshape(-1, 3)
        min_valid = min(200, max(1, len(pts_raw) // 2))
        valid_frame = int(np.count_nonzero(np.linalg.norm(pts_raw, axis=1) > 1e-4))
        if valid_frame < min_valid and hasattr(bot, "hold"):
            bot.hold(4)
            self.refresh("adjacent postcheck rescan")
            pts_raw = self.frame.xyz.reshape(-1, 3)
            valid_frame = int(np.count_nonzero(np.linalg.norm(pts_raw, axis=1) > 1e-4))
        if valid_frame < min_valid:
            self.verify_goal(goal, None, diagnosis="occluded", ref_role=ref_label, target=end)
            return

        after_scene = Scene(self.frame)
        released = getattr(bot, "width", 1.0) > 0.55
        # Re-verify reference landmark and relation direction after placement
        try:
            ref_after_xyz, _ = self._resolve_flat_receiver(goal.target, scene=after_scene)
        except SolverBlocked:
            ref_after_xyz = None
        if ref_after_xyz is None:
            self.verify_goal(
                goal,
                None,
                diagnosis="reference_unobserved",
                ref_role=ref_label,
                target=end,
            )
            return

        # Re-verify specified subject vacated source AND occupies the requested side of ref!
        item_name = goal.subject.role
        still_at_source = False
        item_at_target = False
        foreign_at_target = False
        measured_item_xy: np.ndarray | None = None
        if item_name == "chocolate_pudding":
            try:
                after_pud = after_scene.pudding()
                if np.linalg.norm(after_pud[:2] - source_xy) < 0.055:
                    still_at_source = True
                if np.linalg.norm(after_pud[:2] - end[:2]) < 0.075:
                    item_at_target = True
                    measured_item_xy = after_pud[:2]
            except Exception:
                pass
        else:
            try:
                after_pkgs = groceries.detect(self.frame)
            except Exception:
                after_pkgs = {}
            if item_name in after_pkgs:
                det_xy = after_pkgs[item_name].top[:2]
                if np.linalg.norm(det_xy - source_xy) < 0.055:
                    still_at_source = True
                if np.linalg.norm(det_xy - end[:2]) < 0.080:
                    item_at_target = True
                    measured_item_xy = det_xy
            foreign_at_target = any(
                other != item_name and np.linalg.norm(det.top[:2] - end[:2]) < 0.065
                for other, det in after_pkgs.items()
            )

        pts = after_scene.xyz.reshape(-1, 3)
        near_end = (
            (np.linalg.norm(pts[:, :2] - end[:2], axis=1) < 0.060)
            & (pts[:, 2] > after_scene.table + 0.015)
            & (pts[:, 2] < after_scene.table + 0.090)
        )
        near_count = int(near_end.sum())
        new_count = near_count - before_near_end
        check_y = float(measured_item_xy[1]) if measured_item_xy is not None else float(end[1])
        side_ok = bool(sign * (check_y - float(ref_after_xyz[1])) >= 0.06)

        if not released:
            verdict, diag = False, "not_released"
        elif still_at_source:
            verdict, diag = False, "still_at_source"
        elif foreign_at_target and not item_at_target:
            verdict, diag = False, "unrelated_object_at_target"
        elif not side_ok:
            verdict, diag = False, "wrong_relative_side"
        elif item_at_target:
            verdict, diag = True, "confirmed_object"
        elif near_count >= 30 and new_count >= 25:
            verdict, diag = None, "unidentified_new_occupancy"
        else:
            verdict, diag = False, "unrelated_cloud_or_missing_target"

        self.verify_goal(
            goal,
            verdict,
            diagnosis=diag,
            ref_role=ref_label,
            ref_xy=ref_after_xyz[:2],
            target=end,
            still_at_source=still_at_source,
            item_at_target=item_at_target,
            foreign_at_target=foreign_at_target,
            points=near_count,
            new_points=new_count,
            released=released,
        )

    def _rim_accept_with_constraints(self, rim, suffix, reserve, avoid_sides, grasp_side, sweep_for):
        bot = self.bot
        cap = self.capability

        def accept(plan):
            radial = plan.grip[:2] - rim.center[:2]
            norm = float(np.linalg.norm(radial))
            if norm > 1e-6:
                unit = radial / norm
                # Keep the approach on the far side of the rim when a nearby
                # protected bottle would sit behind the descending palm.
                bottle = self.protected_baselines.get("wine_bottle")
                if bottle is not None:
                    away = rim.center[:2] - bottle[:2]
                    if np.linalg.norm(away) < .24 and unit @ away < .010:
                        bot.event("rejected_grasp", reason="protected_bottle_corridor", grip=plan.grip)
                        return False
                for blocked_side in avoid_sides:
                    vec = _SIDE_VECTORS.get(blocked_side)
                    if vec is not None and float(unit @ vec) > 0.55:
                        bot.event("rejected_grasp", reason=f"avoid_side:{blocked_side}", grip=plan.grip)
                        return False
                if grasp_side in _SIDE_VECTORS:
                    vec = _SIDE_VECTORS[grasp_side]
                    if float(unit @ vec) < 0.55:
                        return False

            sweep = sweep_for(rim, plan, plan.approach, np.zeros(3))
            rim_spec = CandidateSpec(
                candidate_id=f"rim_{plan.grip[0]:+.3f}_{plan.grip[1]:+.3f}",
                caller="rim_transfer",
                goal_keys=("rim_transfer",),
                order=("bowl",),
                method="rim_pinch",
                legs=(([plan.approach, plan.grip, plan.approach, plan.transit, *plan.descent, plan.transit], plan.R),),
                nominal_margin_m=0.012,
                grasp_risk=int(getattr(plan, "risk", 0)),
                overhead_ticks=40,
                closure_reserve_ticks=int(reserve),
                successor_constraints={"closure": bool(suffix), "entry_offset_m": float(plan.entry_offset)},
                required_observations=("source:rim", "post_lift:rim", "post_release:rim"),
                require_cloud=False,
            )
            ev = evaluate_candidate(
                rim_spec,
                Route.start(bot, capability=cap),
                None,
                remaining_ticks=int(bot.limit - bot.steps),
                sweep_fn=lambda _s: sweep,
                suffix=suffix,
            )
            bot.event("carried_plan_selection", caller="rim_transfer", ranking_mode=self.ranking_mode,
                      chosen_id=rim_spec.candidate_id if ev.feasible else None,
                      total_candidates=1, feasible_count=int(ev.feasible),
                      rejected_by_stage={} if ev.feasible else {ev.rejection_stage: 1},
                      candidates=[ev.to_dict()])
            feasible = ev.feasible
            rejection = None if feasible else (
                "sweep" if ev.rejection_stage in ("entry_sweep", "exit_sweep", "occlusion")
                else ("budget" if ev.failure_category == "budget_exhausted" else "ik")
            )
            bot.event(
                "rim_preflight",
                sweep=sweep, rejection=rejection,
                grip=plan.grip,
                exit=plan.transit,
                reserve=reserve,
                closure=bool(suffix),
                feasible=feasible,
                ticks=None if ev.estimated_ticks is None else ev.estimated_ticks - 40 - int(reserve),
            )
            return feasible

        return accept

    def _rim_transfer_v5(
        self, rim, target, *, facing=0, offset=0.0, suffix=(), reserve=0, avoid_sides=(), grasp_side=None, plate=None,
        drawer_bounds=None, stove=False,
    ):
        from ..libero40.experience import RIM_SLIP_M

        bot = self.bot
        cloud = groceries._obstacle_cloud(self.frame, bot.p, {})

        def sweep_for(item, plan, start, shift):
            path = [start, plan.transit]
            if plan.side_entry is not None:
                path.extend(plan.descent)
            checks = []
            for a, b in zip(path, path[1:]):
                sweep = transfer_sweep(
                    cloud, a, b, plan.release, plan.R, self.capability.tool_envelope_m,
                    payload=np.array([item.radius, item.radius, .051]),
                    offset=item.center - plan.grip + shift, error_m=.003, transit_only=True,
                )
                if not sweep:
                    return None
                checks.extend(sweep)
            return checks

        accept = self._rim_accept_with_constraints(rim, suffix, reserve, avoid_sides, grasp_side, sweep_for)

        sources = [k for k in self.protected_baselines if k in DRAWER_ROLES]
        transit_floor = 0.0
        for source in sources:
            handle = self.protected_baselines[source]
            if handle is None:
                raise SolverBlocked("missing source drawer reference", category="insufficient_evidence")
            # Bound a tilted bowl by the diagonal from the rim to its opposite
            # bottom. Include the pull-to-lip offset and tracking margin.
            height = float(handle[2] + .036 + np.hypot(2 * rim.radius, .051) + .008)
            transit_floor = max(transit_floor, height)
            bot.event("source_clearance", source=source, min_tcp_z=height)

        drawer_exit = None
        side_entry = None
        if stove and rim.normal[2] > .98:
            route = vision.stove_entry(cloud, target, rim.radius)
            if route is not None:
                target, side_entry, transit_floor = route
                bot.event("stove_side_entry", target=target, offset=side_entry, min_tcp_z=transit_floor)
        travel = target[:2] - rim.center[:2]
        distance = np.linalg.norm(travel)
        if plate is not None and sources and distance > .001:
            # A tall drawer face can obstruct the palm at the plate. Keep
            # any existing neighbour offset and never compound two offsets.
            drawer_exit = np.zeros(3)
            if np.linalg.norm(target[:2] - plate[:2]) < 1e-6:
                drawer_exit[:2] = travel * (.016 / distance)
        elif plate is not None and rim.normal[2] > .98 and distance > .001:
            # Reserve the full bowl height, vertical slip and tracking error
            # above visible obstacles before committing to a pinch. Enclose
            # the square sweep plus the lateral correction band in a disk.
            local = cloud[:, :2] - rim.center[:2]
            t = np.clip((local @ travel) / (distance * distance), 0., 1.)
            radial = np.linalg.norm(local - t[:, None] * travel, axis=1)
            corridor = (radial <= np.sqrt(2.) * (rim.radius + .003) + .009) & np.isfinite(cloud[:, 2])
            if np.any(corridor):
                height = float(cloud[corridor, 2].max() + .051 + RIM_SLIP_M + .003 + .004)
                if height > .225:
                    transit_floor = height
                    bot.event("rim_corridor_clearance", min_tcp_z=height)

        def crossed():
            self.refresh("inspect source drawer after transit")
            self._check_explicit_protections(stage="source_exit")

        def lifted(item, plan):
            if sources and bot.p[2] < transit_floor - .004:
                raise SolverBlocked("insufficient measured lift for source", category="geometric_conflict")
            measured = None
            expected = bot.p + item.center - plan.grip
            for camera in ("agentview", "robot0_eye_in_hand"):
                frame = bot.observe(camera)
                if camera == "agentview" and self._explicit_protected_roles():
                    self.frame, self.frame_step = frame, bot.steps
                    self._check_explicit_protections(stage="rim_lift")
                fits = [b for b in vision.rims(frame) if np.linalg.norm(b.center - expected) < 0.036]
                if len(fits) == 1:
                    shift = fits[0].center - expected
                    measured = float(-shift[2])
                    delta = np.zeros(3)
                    deadband = 0.006 if plan.entry_offset else 0.002
                    if deadband < np.linalg.norm(shift[:2]) < 0.009:
                        delta[:2] = -shift[:2]
                        if drawer_bounds is not None:
                            lip, closed = drawer_bounds
                            delta = lip.bounded_shift(target, closed, delta)
                    plan = replace(plan, release=plan.release + delta)
                    bot.event("load", item="bowl", camera=camera, shift=shift, correction=delta)
                    break
            else:
                local = frame.xyz.reshape(-1, 3) - expected
                wall = abs(np.linalg.norm(local[:, :2], axis=1) - item.radius) < 0.018
                count = int(np.sum(wall & (local[:, 2] < -0.021) & (local[:, 2] > -0.060)))
                bot.event("load", item="bowl", camera=camera, wall_points=count)
                if count < 30:
                    return None
            if self.lesson:
                height, reason = self.lesson.select(
                    measured, constrained=bool(plan.entry_offset), closing=bool(suffix)
                )
                release = plan.release + [0.0, 0.0, height - RIM_SLIP_M]
                bot.event(
                    "release_decision",
                    version=self.lesson.version,
                    measured_m=measured,
                    reason=reason,
                    chosen_m=height,
                    target=release,
                )
                plan = replace(plan, release=release)
            if plan.entry_offset and facing < 0:
                # Measured displacement affects both the payload envelope and TCP.
                if measured is None:
                    bot.event("loaded_rejected", reason="unmeasured rim displacement")
                    return None
                corrected = plan.release - np.r_[shift[:2] + delta[:2], 0.]
                plan = replace(plan, release=corrected)
                # Enter between the lip and the rail. The bar extends 8 mm
                # forward of its measured centre. Keep another 1.5 mm
                # for tracking until the rim is below it.
                if plan.entry_offset > .0125:
                    plan = replace(plan, staging_height=.024 + max(0., measured),
                                   rail_setback=.0095)
                bot.event("loaded_entry", offset=plan.entry_offset, radius=item.radius,
                          shift=shift, staging_m=plan.staging_height,
                          envelope=self.capability.tool_envelope_m,
                          points=[plan.transit, *plan.descent], reserve=reserve)
            # Wall-only fits do not locate the centre. Bound the entire
            # tilted bowl from the pinch instead of inventing a measured shift.
            if measured is None and plan.side_entry is not None:
                bot.event("loaded_rejected", reason="unmeasured side entry")
                return None
            if measured is None:
                radius = float(np.hypot(2 * item.radius, .051))
                sweep = transfer_sweep(
                    cloud, bot.p, plan.transit, plan.release, plan.R, self.capability.tool_envelope_m,
                    payload=np.array([radius, radius, 2 * radius]), offset=np.array([0., 0., radius]),
                    error_m=.003, transit_only=True, pinch_radius_m=radius,
                )
            else:
                sweep = sweep_for(item, plan, bot.p, shift)
            route, rejection = transfer_route(
                Route.start(bot, capability=self.capability), [plan.transit, *plan.descent, plan.transit],
                plan.R, sweep=sweep, remaining=bot.limit-bot.steps, overhead=reserve+24, suffix=suffix,
            )
            bot.event("loaded_rim_route", sweep=sweep, measured=measured is not None,
                      rejection=rejection, ticks=None if route is None else route.ticks)
            if rejection:
                bot.event("loaded_rejected", reason=rejection,
                          remaining=bot.limit-bot.steps, reserve=reserve)
                return None
            return plan

        if not bowls.transfer(
            bot,
            self.frame,
            rim,
            target,
            facing=facing,
            entry_offset=offset,
            plate=plate,
            accept=accept,
            on_lift=lifted,
            transit_floor=transit_floor,
            on_transit=crossed if sources else None,
            drawer_exit=drawer_exit, side_entry=side_entry,
        ):
            raise SolverBlocked(
                "rim transfer interrupted or no feasible grasp",
                category="geometric_conflict",
                alternatives=("avoid_side", "grasp_side", "approach", "rescan"),
                evidence={"rim": [round(float(v), 3) for v in rim.center], "target": [round(float(v), 3) for v in target]},
            )

    def _rails(self, target_role: str):
        roof = vision.cabinet(self.frame)
        level = target_role.split("_", maxsplit=1)[0]
        bar = vision.rail(self.frame, roof, level) if roof is not None else None
        closed = vision.rail(self.frame, roof, "middle") if roof is not None else None
        if level == "middle":
            # For opening middle drawer, use top or bottom rail as closed reference
            ref_rail = (
                vision.rail(self.frame, roof, "top")
                if roof is not None
                else None
            )
            if ref_rail is None and roof is not None:
                ref_rail = vision.rail(self.frame, roof, "bottom")
            closed = ref_rail
        if bar is None or closed is None:
            raise SolverBlocked(
                f"ambiguous drawer rails for {target_role}",
                category="insufficient_evidence",
                alternatives=("rescan",),
            )
        self.measure(target_role, "rail", bar, 0.008)
        return roof, bar, closed, 1 if roof[1] < 0 else -1

    def _open_oblique_drawer(self, goal, level, rails):
        bot = self.bot
        target_role = goal.subject.role
        bar, closed, axis = rails
        opening = 0. if level == "top" else float((bar - closed) @ axis)
        self.measure(target_role, "rail", bar, .008)
        if opening < .135:
            tangent = np.array([axis[1], -axis[0], 0.])
            for bowl in vision.rims(self.frame):
                rel = bowl.center - bar
                if (abs(rel @ tangent) < .125 + bowl.radius and -.035 < rel @ axis < .19 + bowl.radius
                        and (-.18 if level == "top" else -.10) < rel[2] < .11):
                    raise SolverBlocked("bowl in oblique drawer path", category="geometric_conflict",
                                        alternatives=("prefer_order",))
            path = bowls.oblique_pull_path(bot, self.frame, bar, axis)
            if path is None or abs(opening) > .012:
                raise SolverBlocked("no reachable closed drawer pull", category="geometric_conflict")
            if not bowls.pull_oblique(bot, path, axis, level):
                raise SolverBlocked("incomplete drawer approach or exit", category="motion_stalled")
            self.refresh("measure oblique drawer travel")
            observed = vision.oblique_rails(self.frame, level, after_pull=True)
            if (observed is None or np.linalg.norm(observed[1] - closed) > .008
                    or np.linalg.norm(observed[2] - axis) > .05 or abs((observed[0]-bar) @ tangent) > .008):
                raise SolverBlocked("missing oblique rail reference", category="insufficient_evidence")
            opening = float((observed[0] - (bar if level == "top" else closed)) @ axis)
        self.verify_goal(goal, opening >= .135, opening=opening, axis=axis)

    def _execute_prismatic_drawer_open(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        bot = self.bot
        target_role = goal.subject.role
        level = target_role.split("_")[0]
        if self._before_drawer_pull is None and any(g.verb == "turn_on" for g in self.goal.goals):
            self._before_drawer_pull = self.frame
        try:
            roof, bar, closed, facing = self._rails(target_role)
        except SolverBlocked:
            # Insertion and closure use an axis-aligned fixture model. Only a
            # standalone open goal can use the oblique pull without that model.
            if target_role not in ("top_drawer", "middle_drawer") or any(
                (g.target and g.target.role == target_role)
                or (g.verb == "close" and g.subject.role == target_role) for g in self.goal.goals
            ):
                raise
            rails = vision.oblique_rails(self.frame, level)
            if rails is None:
                raise
            self._open_oblique_drawer(goal, level, rails)
            return
        opening = facing * (bar[1] - closed[1])

        # Check if any bowl is inside the swept corridor when a bowl placement follows
        bowls_visible = vision.rims(self.frame)
        following_bowl = any(
            g.verb == "place" and g.subject.role == "bowl" for g in self.goal.goals
        )
        rim = bowls_visible[0] if (len(bowls_visible) == 1 and following_bowl) else None
        required = (2 * rim.radius + 0.026) if rim is not None else 0.135

        if opening < required:
            if facing != 1:
                raise SolverBlocked("unsupported pull direction", category="geometric_conflict")
            if level == "bottom":
                gap = drawer_plate_clearance(Scene(self.frame), roof, bar, facing, .171)
                if gap is not None and gap < .002 + self.goal.clearance_m:
                    raise SolverBlocked(
                        "plate in low drawer sweep", category="geometric_conflict",
                        evidence={"vertical_clearance_m": gap, "recoverable": False},
                    )
            anchor = rim.center if rim is not None else None
            if rim is not None:
                self.measure("bowl", "rim", rim.center, 0.01)
                gap = drawer_sweep(rim, roof, bar, facing) - self.goal.clearance_m
                corridor_clear = bool(gap >= 0)
                explicit_park = self._should_park_role("bowl", corridor_clear=corridor_clear)
                bot.event(
                    "access",
                    margin_m=gap,
                    park=bool((not corridor_clear) or explicit_park),
                    explicit_park=explicit_park,
                    opening=opening,
                )
                if not corridor_clear:
                    if self.require_explicit_park and not explicit_park:
                        raise SolverBlocked(
                            "swept drawer corridor obstructed by bowl; temporary park required",
                            category="geometric_conflict",
                            alternatives=("park", "clearance"),
                            evidence={
                                "margin_m": round(float(gap), 4),
                                "bowl_xy": [round(float(v), 3) for v in rim.center[:2]],
                                "handle_xy": [round(float(v), 3) for v in bar[:2]],
                            },
                        )
                    anchor = bowls._park(self.frame, rim, bar)
                    if anchor is None:
                        raise SolverBlocked(
                            "no reachable temporary parking site",
                            category="search_exhausted",
                            alternatives=("clearance",),
                        )
                    bot.event("recovery", parent=goal.key, reason="swept corridor", temporary=anchor)
                    self.invalidate_role("bowl", reason="drawer_corridor_park")
                    self._rim_transfer_v5(rim, anchor, reserve=820)
                    self.refresh("temporary placement")
                elif explicit_park:
                    anchor = bowls._park(self.frame, rim, bar)
                    if anchor is not None:
                        bot.event("directive_park", parent=goal.key, temporary=anchor)
                        self.invalidate_role("bowl", reason="directive_drawer_park")
                        self._rim_transfer_v5(rim, anchor, reserve=820)
                        self.refresh("directive temporary placement")

            check_lower = None
            if level == "middle":
                lower = vision.rail(self.frame, roof, "bottom")
                if lower is not None:
                    gap = drawer_plate_clearance(Scene(self.frame), roof, lower, facing, .171)
                    if gap is not None and gap < .002 + self.goal.clearance_m:
                        initial = bowls.lower_face(self.frame, roof, lower)
                        if initial is None:
                            raise SolverBlocked("lower drawer front unobserved", category="insufficient_evidence")

                        def check_lower(frame):
                            seen = bowls.lower_face(frame, roof, lower)
                            shift = None if seen is None else seen - initial
                            bot.event("lower_drawer_motion", shift_m=shift, vertical_clearance_m=gap)
                            return shift is not None and abs(shift) < .002

            bar = bowls._open_drawer(bot, roof, bar, level, check_lower=check_lower)
            if bar is None and check_lower is not None:
                raise SolverBlocked("unverified independent drawer travel", category="geometric_conflict",
                                    evidence={"recoverable": False})
            if bar is None or not bot.move(bot.p, down(np.pi / 2)):
                raise SolverBlocked(
                    "unconfirmed drawer pull",
                    category="motion_stalled",
                    alternatives=("rescan",),
                )
            self.refresh("drawer pulled")
            if anchor is not None:
                moved_rim, _ = self.bind_bowl_for_goal(
                    next(g for g in self.goal.goals if g.subject.role == "bowl"), near=anchor
                )
                self.measure("bowl", "rim", moved_rim.center, 0.01)
                self.instance_bindings[
                    next(g for g in self.goal.goals if g.subject.role == "bowl").subject.label
                ] = {
                    "instance_id": f"bowl@parked_step{self.frame_step}",
                    "initial_xyz": anchor.tolist(),
                    "latest_xyz": moved_rim.center.tolist(),
                    "spatial_ref": None,
                    "siblings_initial": [],
                }
            opening = facing * (bar[1] - closed[1])

        self.fixtures[target_role] = (roof, bar, closed, facing)
        self.verify_goal(goal, bool(opening >= required), opening=opening)

    def _separate_rim(self, label, rim):
        """Lift a steeply leaning bowl away from the rim supporting it."""
        for sibling in sorted(self.sibling_snapshots.get(label, ()),
                              key=lambda s: np.linalg.norm(rim.center[:2] - s[:2])):
            away = rim.center[:2] - sibling[:2]
            dist = np.linalg.norm(away)
            if (
                rim.normal[2] < 0.75
                and 0.01 < dist < 1.7 * rim.radius
                and abs(rim.center[2] - sibling[2]) < rim.radius
                and np.dot(away, rim.normal[:2]) < -0.5 * dist
            ):
                return away / dist * rim.radius
        return None

    def _execute_rim_transfer(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        assert goal.target is not None
        target_role = goal.target.role
        close = bool(candidate.successor_constraints.get("reserve_closure", False))
        avoid_sides = tuple(candidate.successor_constraints.get("avoid_sides", ()))
        grasp_side = candidate.successor_constraints.get("grasp_side")

        rim, plate = self.bind_bowl_for_goal(goal)
        self.measure(goal.subject.label, "rim", rim.center, 0.01)
        self.invalidate_role(goal.subject.label, reason="rim_transfer")

        if target_role in ("plate", "left_plate", "right_plate"):
            if target_role in ("left_plate", "right_plate") or goal.target.qualifiers:
                plate_xyz, _ = self._resolve_flat_receiver(goal.target)
                plate = plate_xyz
            else:
                if plate is None:
                    plate = reacquire.plate_surface(self.frame)
                    if plate is None:
                        plate = vision.find_plate(self.frame)
                if plate is None:
                    raise SolverBlocked(
                        "missing plate support", category="insufficient_evidence", alternatives=("rescan",)
                    )
            self.measure(goal.target.label, "support", plate, 0.01)
            clear_pose = (self.bot.p.copy(), self.bot.R.copy())
            overlap = np.linalg.norm(plate[:2] - rim.center[:2]) < rim.radius + 0.058
            target = plate + [0.0, 0.0, 0.006]
            if not overlap and rim.normal[2] >= 0.925:
                siblings = self.sibling_snapshots.get(goal.subject.label, ())
                if siblings:
                    min_sep = min(float(np.linalg.norm(target[:2] - np.asarray(s)[:2])) for s in siblings)
                    need_sep = 2.0 * float(rim.radius) + 0.015
                    if min_sep < need_sep:
                        nearest = min(siblings, key=lambda s: float(np.linalg.norm(target[:2] - np.asarray(s)[:2])))
                        away = target[:2] - np.asarray(nearest, float)[:2]
                        dist = float(np.linalg.norm(away))
                        if dist > 1e-4:
                            away = away / dist
                            other_prot = [
                                np.asarray(v, float)[:2]
                                for k, v in self.protected_baselines.items()
                                if k != goal.subject.label
                                and v is not None
                                and np.shape(v) == (3,)
                                and np.isfinite(v).all()
                            ]
                            cur_prot_min = (
                                min(float(np.linalg.norm(target[:2] - p)) for p in other_prot)
                                if other_prot
                                else 9.9
                            )
                            best_xy, best_sep = target[:2].copy(), min_sep
                            for shift_m in (0.012, 0.020):
                                for deg in (0.0, 35.0, -35.0):
                                    rad = float(np.radians(deg))
                                    cs, sn = float(np.cos(rad)), float(np.sin(rad))
                                    vec = np.array([cs * away[0] - sn * away[1], sn * away[0] + cs * away[1]])
                                    cand_xy = plate[:2] + shift_m * vec
                                    if float(np.linalg.norm(cand_xy - plate[:2])) > 0.0201:
                                        continue
                                    if other_prot:
                                        cand_prot_min = min(float(np.linalg.norm(cand_xy - p)) for p in other_prot)
                                        if cand_prot_min < min(0.065, cur_prot_min - 1e-4):
                                            continue
                                    sep = min(float(np.linalg.norm(cand_xy - np.asarray(s)[:2])) for s in siblings)
                                    if sep > best_sep + 1e-4:
                                        best_xy, best_sep = cand_xy, sep
                            if best_sep > min_sep + 1e-3:
                                target = np.r_[best_xy, target[2]]
                                self.bot.event(
                                    "plate_neighbour_offset",
                                    from_xy=plate[:2].tolist(),
                                    to_xy=best_xy.tolist(),
                                    min_sep_before=round(min_sep, 4),
                                    min_sep_after=round(best_sep, 4),
                                )
            if (overlap or rim.normal[2] < .925) and any(k in DRAWER_ROLES for k in self.protected_baselines):
                raise SolverBlocked("uncertain drawer extraction", category="geometric_conflict")
            if rim.normal[2] < 0.925:
                # Tilted bowl (e.g. perched on ramekin or cookies box): right and place
                outcome = reacquire.right_and_place(
                    self.bot, self.frame, rim, plate,
                    separation=self._separate_rim(goal.subject.label, rim),
                    on_lift=lambda: self._check_siblings(goal.subject.label, "side_lift"),
                )
                if outcome is False:
                    # Recover if the tilted bowl rolled upright after an empty pinch
                    if not bowls._after_empty_lift(self.bot, self.frame, rim, plate, None, clear_pose):
                        raise SolverBlocked(
                            "tilted rim righting failed",
                            category="motion_stalled",
                            alternatives=("avoid_side", "rescan"),
                        )
                elif outcome is None:
                    if rim.normal[2] < 0.75:
                        raise SolverBlocked(
                            "steep rim without feasible side route",
                            category="geometric_conflict",
                            alternatives=("approach", "avoid_side"),
                        )
                    target = target.copy()
                    target[:2] += 0.051 * rim.normal[:2]
                    self._rim_transfer_v5(
                        rim, target, avoid_sides=avoid_sides, grasp_side=grasp_side, plate=plate
                    )
            else:
                self._rim_transfer_v5(
                    rim, target, avoid_sides=avoid_sides, grasp_side=grasp_side, plate=plate
                )
            if overlap and self.bot.steps < 1500:
                # If a hooked plate moved with the bowl, re-check after moving clear
                before_frame = self.frame
                bowls._move(self.bot, *clear_pose, tol=0.004)
                self.refresh("check overlapping plate")
                _, before_bowls = reacquire.detections(before_frame, None)
                measured_p, current_bowls = reacquire.detections(self.frame, None)
                re_rim = reacquire.displaced_receiver(before_bowls, current_bowls, rim, plate, measured_p)
                if re_rim is not None and measured_p is not None:
                    plate = measured_p
                    self._rim_transfer_v5(re_rim, plate + [0.0, 0.0, 0.006], plate=plate)
            self.refresh("plate release", clear=True)
            placed, _ = self.bind_bowl_for_goal(goal, near=plate)
            siblings_ok = self._verify_siblings_preserved(goal.subject.label)
            self.measure(goal.subject.label, "rim", placed.center, 0.01)
            on_plate = bool(np.linalg.norm(placed.center[:2] - plate[:2]) < 0.055)
            diag = "confirmed" if (on_plate and siblings_ok) else ("sibling_disturbed" if not siblings_ok else "wrong_support")
            self.verify_goal(
                goal,
                bool(on_plate and siblings_ok),
                diagnosis=diag,
                observed=placed.center,
                siblings_preserved=siblings_ok,
            )
            return

        if target_role == "cabinet_top":
            roof = vision.cabinet(self.frame)
            if roof is None:
                raise SolverBlocked(
                    "missing cabinet top surface",
                    category="insufficient_evidence",
                    alternatives=("rescan",),
                )
            self.measure(target_role, "flat_surface", roof, 0.01)
            target = roof + [0.0, 0.0, 0.010]
            self._rim_transfer_v5(rim, target, avoid_sides=avoid_sides, grasp_side=grasp_side)
            self.refresh("cabinet top release", clear=True)
            placed, _ = self.bind_bowl_for_goal(goal, near=target)
            self.measure(goal.subject.label, "rim", placed.center, 0.01)
            self.verify_goal(
                goal,
                bool(
                    np.linalg.norm(placed.center[:2] - target[:2]) < 0.065
                    and placed.center[2] > roof[2] + 0.025
                ),
                observed=placed.center,
                roof=roof,
            )
            return

        if target_role == "stove":
            burner = vision.find_stove(self.frame)
            if burner is None:
                raise SolverBlocked(
                    "missing stove surface", category="insufficient_evidence", alternatives=("rescan",)
                )
            self.measure(target_role, "flat_surface", burner, 0.01)
            target = burner + [0.0, 0.0, 0.010]
            if rim.normal[2] < 0.75:
                if not reacquire.right_and_place(
                    self.bot, self.frame, rim, burner,
                    separation=self._separate_rim(goal.subject.label, rim),
                    on_lift=lambda: self._check_siblings(goal.subject.label, "side_lift"), track_plate=False,
                ):
                    raise SolverBlocked("tilted rim transfer failed", category="motion_stalled")
            else:
                self._rim_transfer_v5(rim, target, avoid_sides=avoid_sides, grasp_side=grasp_side, stove=True)
            self.refresh("stove release", clear=True)
            placed, _ = self.bind_bowl_for_goal(goal, near=target)
            self.measure(goal.subject.label, "rim", placed.center, 0.01)
            self.verify_goal(
                goal,
                bool(np.linalg.norm(placed.center[:2] - target[:2]) < 0.060),
                observed=placed.center,
            )
            return

        if target_role not in DRAWER_ROLES:
            raise SolverBlocked(
                f"rim_transfer has no supported receiver geometry for {target_role}",
                category="capability_missing",
                evidence={"subject": goal.subject.role, "target": target_role},
            )
        if target_role not in self.fixtures:
            self.fixtures[target_role] = self._rails(target_role)
        roof, bar, closed, facing = self.fixtures[target_role]
        opening = facing * (bar[1] - closed[1])
        # A vertical descent needs space for the front wall, overhanging
        # rail, and closed-loop tracking error on both sides.
        if facing < 0 and opening < 2 * rim.radius + .047:
            # Allow a shorter pull only if both existing clearance requirements hold.
            available = float(bar[1] - rim.center[1] - rim.radius - .012)
            travel = min(2 * rim.radius + .057 - opening, available - .001)
            sweep = float(bar[1] - travel - rim.center[1] - rim.radius)
            bot = self.bot
            bot.event("entry_conflict", opening=opening, diameter=2*rim.radius,
                      pull_m=travel, swept_clearance=sweep)
            if sweep < .012 or travel > .04 or opening + travel < 2 * rim.radius + .047:
                # Preserve all clearance & opening margins: try parking the bowl outside
                # the post-pull swept corridor before pulling the bottom drawer open.
                need_pull = float(2 * rim.radius + .057 - opening)
                if need_pull <= 0.06 and bot.limit - bot.steps >= 1450:
                    bar_after = bar.copy()
                    bar_after[1] += facing * need_pull
                    pts = self.frame.xyz[(self.frame.xyz[:, :, 2] > -0.006) & (self.frame.xyz[:, :, 2] < 0.24)]
                    obs_pts = pts[np.linalg.norm(pts[:, :2] - rim.center[:2], axis=1) > rim.radius + 0.015]
                    park_cands = []
                    for px in np.linspace(0.32, 0.76, 10):
                        for py in np.linspace(-0.34, 0.02, 10):
                            dest = np.array([px, py, -0.004], dtype=float)
                            if np.linalg.norm(dest[:2]) > 0.74:
                                continue
                            clr = float(np.linalg.norm(obs_pts[:, :2] - dest[:2], axis=1).min(initial=0.2))
                            if clr <= 0.075:
                                continue
                            fake_rim = type("_R", (), {"center": dest, "radius": rim.radius})()
                            sw_after = drawer_sweep(fake_rim, roof, bar_after, facing)
                            if sw_after < 0.015:
                                continue
                            park_cands.append((float(np.linalg.norm(dest[:2] - rim.center[:2])), -clr, sw_after, dest))
                    park_anchor = None
                    for _, _, sw_after, dest in sorted(park_cands, key=lambda c: (c[0], c[1])):
                        # Verify both park reachability and post-park pull reachability
                        rt_park = Route.start(bot, capability=self.capability).extend(
                            [np.r_[rim.center[:2], 0.22], np.r_[dest[:2], 0.22], np.r_[dest[:2], 0.05]], down()
                        )
                        if rt_park is not None:
                            park_anchor = dest
                            bot.event("bottom_drawer_park_plan", temporary=dest.tolist(),
                                      swept_clearance_after=round(sw_after, 4), need_pull=round(need_pull, 4))
                            break
                    if park_anchor is None:
                        raise SolverBlocked("no safe empty-hand access adjustment", category="geometric_conflict")
                    self.invalidate_role(goal.subject.label, reason="bottom_drawer_corridor_park")
                    self._rim_transfer_v5(rim, park_anchor, reserve=1050)
                    self.refresh("bottom drawer temporary park")
                    roof, bar, closed, facing = self._rails(target_role)
                    opening = facing * (bar[1] - closed[1])
                    travel = min(need_pull, 0.06)
                    high = bar + [.0, .067, .15]
                    start = bar + [.0, .067, .024]
                    end = bar + [.0, .025 - travel, .024]
                    exits = end + [0., .020, .15]
                    path = Route.start(bot, capability=self.capability).extend([high, start, end, exits], down())
                    if path is None or path.ticks + 900 > bot.limit - bot.steps:
                        raise SolverBlocked("drawer adjustment infeasible after park", category="geometric_conflict")
                    if not bot.move(high, down()):
                        raise SolverBlocked("drawer approach failed", category="motion_stalled")
                    bot.close()
                    if not bot.move(start, down(), speed=.005):
                        raise SolverBlocked("drawer hook obstructed", category="motion_stalled")
                    bot.move(end, down(), speed=.003, max_steps=60)
                    if not bot.move(bot.p + [0., .018, .14], down(), speed=.005):
                        raise SolverBlocked("drawer exit obstructed", category="motion_stalled")
                    bot.open()
                    self.refresh("measure adjusted access after park", clear=True)
                    roof, bar, closed, facing = self._rails(target_role)
                    self.fixtures[target_role] = roof, bar, closed, facing
                    opening = facing * (bar[1] - closed[1])
                    rim, _ = self.bind_bowl_for_goal(goal, near=park_anchor)
                    bot.event("access_remeasured", opening=opening, radius=rim.radius, parked=True)
                    if opening < 2 * rim.radius + .047:
                        raise SolverBlocked("insufficient measured opening after park", category="geometric_conflict")
                else:
                    raise SolverBlocked("no safe empty-hand access adjustment", category="geometric_conflict")
            else:
                if bot.limit - bot.steps < 1150:
                    raise SolverBlocked("drawer adjustment exceeds remaining control budget", category="budget_exhausted")
                # Pull from inside the front wall, away from the central bars.
                high = bar + [.0, .067, .15]
                start = bar + [.0, .067, .024]
                end = bar + [.0, .025 - travel, .024]
                exits = end + [0., .020, .15]
                path = Route.start(bot, capability=self.capability).extend([high,start,end,exits],down())
                if path is None:
                    raise SolverBlocked("drawer adjustment infeasible", category="geometric_conflict")
                if path.ticks + 940 > bot.limit - bot.steps:
                    raise SolverBlocked("drawer adjustment exceeds remaining control budget", category="budget_exhausted")
                if not bot.move(high,down()):
                    raise SolverBlocked("drawer approach failed", category="motion_stalled")
                bot.close()
                if not bot.move(start,down(),speed=.005):
                    raise SolverBlocked("drawer hook obstructed", category="motion_stalled")
                bot.move(end,down(),speed=.003,max_steps=42)
                if not bot.move(bot.p + [0.,.018,.14],down(),speed=.005):
                    raise SolverBlocked("drawer exit obstructed", category="motion_stalled")
                bot.open()
                self.refresh("measure adjusted access",clear=True)
                roof, bar, closed, facing = self._rails(target_role)
                self.fixtures[target_role] = roof, bar, closed, facing
                opening = facing * (bar[1] - closed[1])
                rim, _ = self.bind_bowl_for_goal(goal)
                bot.event("access_remeasured", opening=opening, radius=rim.radius)
                if opening < 2*rim.radius + .047:
                    raise SolverBlocked("insufficient measured opening",category="geometric_conflict")
        access_rel = Relation("open", target_role, "access", "temporary" if close else "maintain")
        self.scene.facts[access_rel.key] = Fact(
            bool(opening >= 2 * rim.radius + 0.026), (target_role,), self.bot.steps
        )
        if facing < 0:
            target, offset = bowls._bottom_entry(bar, closed, roof, rim.radius)
            # The rail centre is not the inner face. A protruding front panel
            # can touch the released rim even after a collision-free descent.
            target, offset = bowls.refine_drawer_release(
                self.frame, bar, closed, rim.radius, target, offset
            )
        else:
            target, offset = bowls._drawer_target(bar, closed, roof, facing), 0.0
        lip = bowls.DrawerLip.measure(self.frame, bar, facing, rim, target)
        if lip is None:
            raise SolverBlocked("drawer inner face unobserved", category="insufficient_evidence")
        original = target
        if facing > 0:
            target = lip.landing(target, closed)
            target = lip.lower_over_visible_floor(self.frame, target)
        self.bot.event("drawer_lip", depth=lip.depth, facing=facing,
                       planned=lip.clearance(bar, target, rim.radius), adjustment=target-original)
        suffix = ()
        if close:
            if facing != -1:
                raise SolverBlocked("unsupported push direction", category="geometric_conflict")
            suffix = ((bar + [0.014, -0.029, 0.15], turn("x", 33.0) @ down()),)
        self._rim_transfer_v5(
            rim,
            target,
            facing=facing,
            offset=offset,
            suffix=suffix,
            reserve=240 if close else 0,
            drawer_bounds=(lip, closed) if facing > 0 else None,
            avoid_sides=avoid_sides,
            grasp_side=grasp_side,
        )
        self.refresh("drawer release")
        if close:
            p, R = suffix[0]
            if not bowls._move(self.bot, p, R):
                raise SolverBlocked("closure approach failed", category="motion_stalled")
            self._drawer_at_approach.add(target_role)
            self.refresh("pre-contact")
        else:
            end = vision.rail(self.frame, roof, target_role.split("_")[0])
            still_open = None if end is None else bool(facing * (end[1] - closed[1]) >= 0.14)
            self.check(access_rel.key, still_open, handle=end)

        placed, _ = self.bind_bowl_for_goal(goal, near=target)
        self.measure(goal.subject.label, "rim", placed.center, 0.01)
        if close:
            end = vision.rail(self.frame, roof, target_role.split("_")[0])
        gap = lip.released_clearance(end, placed)
        inside = bool(np.linalg.norm(placed.center[:2] - target[:2]) < 0.052)
        clear = gap is not None and gap > .001
        self.verify_goal(
            goal,
            inside if clear or not inside else None,
            diagnosis="drawer_wall_clearance_unknown" if inside and not clear else None,
            wall_clearance=gap,
            observed=placed.center,
        )

    # ------------------------------------------------------------------
    # Unified Public Receiver & Color-Faithful Mug Helpers (5A-A2)
    # ------------------------------------------------------------------

    def _resolve_flat_receiver(
        self,
        target: EntityRef | str,
        *,
        scene: Scene | None = None,
        require_fresh: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Resolve any supported flat receiver strictly by full EntityRef (role + qualifiers + instance binding).

        Handles plate[rightmost], plate[leftmost], left_plate, right_plate, dual-plate ties,
        occlusion, movement detection, stale cache expiration, and fresh re-measurement.
        Never silently defaults to plates[0] on qualified/ambiguous/stale receivers!
        Returns (surface_xyz, surface_radius_m).
        """
        if isinstance(target, EntityRef):
            target_role = target.role
            qualifiers = tuple(target.qualifiers)
            label = target.label
        else:
            target_role = str(target)
            qualifiers = ()
            if "[" in target_role and target_role.endswith("]"):
                base, qpart = target_role[:-1].split("[", 1)
                target_role = base
                qualifiers = tuple(q.strip() for q in qpart.split(",") if q.strip())
            label = str(target)

        sc = scene if scene is not None else Scene(self.frame)
        if target_role in ("plate", "left_plate", "right_plate"):
            plates = sorted(sc.plates(), key=lambda p: float(p.xy[1]))
            selector: str | None = None
            if target_role == "right_plate" or "rightmost" in qualifiers or "right" in qualifiers:
                selector = "rightmost"
            elif target_role == "left_plate" or "leftmost" in qualifiers or "left" in qualifiers:
                selector = "leftmost"

            def _bind_plate(bind_label: str, plate_obj: Circle, visible_n: int) -> tuple[np.ndarray, float]:
                xyz = np.r_[plate_obj.xy, plate_obj.z]
                prev = self.instance_bindings.get(bind_label)
                if prev is not None:
                    prev_xyz = np.asarray(prev["latest_xyz"], dtype=float)
                    moved_dist = float(np.linalg.norm(xyz[:2] - prev_xyz[:2]))
                    if moved_dist > .030 and (prev.get("stale") or any(
                        np.linalg.norm(p.xy - prev_xyz[:2]) < moved_dist for p in plates if p is not plate_obj
                    )):
                        raise SolverBlocked("ambiguous receiver after displacement", category="insufficient_evidence",
                                            alternatives=("rescan",))
                    if moved_dist > 0.030:
                        self.bot.event(
                            "instance_moved",
                            role=bind_label,
                            previous_xyz=prev_xyz.tolist(),
                            new_xyz=xyz.tolist(),
                            displacement_m=round(moved_dist, 4),
                            step=self.frame_step,
                        )
                        self.invalidate_dependents(bind_label, reason="receiver_moved")
                self.instance_bindings[bind_label] = {
                    "instance_id": prev["instance_id"] if prev else f"{bind_label}@step{self.frame_step}",
                    "initial_xyz": (prev["initial_xyz"] if prev is not None else xyz.tolist()),
                    "latest_xyz": xyz.tolist(),
                    "observed_at": self.frame_step,
                    "stale": False,
                    "visible_count": visible_n,
                }
                self.fixtures[bind_label] = plate_obj
                return xyz, float(plate_obj.radius)

            # When >= 2 plates are visible, bind left/right cleanly AND check lateral ties!
            if len(plates) >= 2:
                if selector == "rightmost":
                    gap = float(plates[-1].xy[1] - plates[-2].xy[1])
                    if gap < 0.035:
                        raise SolverBlocked(
                            f"ambiguous {label}: tied rightmost plates (y_gap={gap:.4f}m)",
                            category="insufficient_evidence",
                            alternatives=("observe", "rescan"),
                            evidence={"label": label, "y_gap_m": round(gap, 4), "plate_count": len(plates)},
                        )
                    # Seed sibling left_plate binding too so covering right_plate never loses left_plate
                    if "left_plate" not in self.instance_bindings or self.instance_bindings["left_plate"].get("stale"):
                        _bind_plate("left_plate", plates[0], len(plates))
                    self.fixtures["right_plate"] = plates[-1]
                    if label != "right_plate":
                        _bind_plate("right_plate", plates[-1], len(plates))
                    return _bind_plate(label, plates[-1], len(plates))
                if selector == "leftmost":
                    gap = float(plates[1].xy[1] - plates[0].xy[1])
                    if gap < 0.035:
                        raise SolverBlocked(
                            f"ambiguous {label}: tied leftmost plates (y_gap={gap:.4f}m)",
                            category="insufficient_evidence",
                            alternatives=("observe", "rescan"),
                            evidence={"label": label, "y_gap_m": round(gap, 4), "plate_count": len(plates)},
                        )
                    # Seed sibling right_plate binding too so covering left_plate never loses right_plate
                    if "right_plate" not in self.instance_bindings or self.instance_bindings["right_plate"].get("stale"):
                        _bind_plate("right_plate", plates[-1], len(plates))
                    self.fixtures["left_plate"] = plates[0]
                    if label != "left_plate":
                        _bind_plate("left_plate", plates[0], len(plates))
                    return _bind_plate(label, plates[0], len(plates))
                # Unqualified 'plate' with >=2 visible plates is ambiguous!
                raise SolverBlocked(
                    f"ambiguous unqualified plate receiver ({len(plates)} plates visible)",
                    category="insufficient_evidence",
                    alternatives=("observe", "rescan"),
                    evidence={"label": label, "plate_count": len(plates)},
                )

            # Fewer than 2 plates visible (< 2): check whether we have a fresh, non-stale prior binding
            if selector is not None:
                alias_key = "right_plate" if selector == "rightmost" else "left_plate"
                prior_binding = self.instance_bindings.get(label) or self.instance_bindings.get(alias_key)
                is_stale = bool(prior_binding.get("stale", False)) if prior_binding is not None else True
                bound_plate = self.fixtures.get(label) or self.fixtures.get(alias_key)
                if not require_fresh and not is_stale and bound_plate is not None and prior_binding is not None and prior_binding.get("visible_count", 0) >= 2:
                    near = [q for q in plates if np.linalg.norm(q.xy - bound_plate.xy) < 0.05]
                    if near:
                        return _bind_plate(label, near[0], len(plates))
                    # Bound plate itself is temporarily occluded after already being confirmed from >=2 plates
                    return np.r_[bound_plate.xy, bound_plate.z], float(bound_plate.radius)
                # NEVER silently pick a single visible plate or stale cache for rightmost/leftmost!
                raise SolverBlocked(
                    f"missing or occluded {label} receiver (visible_plates={len(plates)}, stale={is_stale})",
                    category="insufficient_evidence",
                    alternatives=("rescan", "observe"),
                    evidence={"label": label, "visible_plates": len(plates), "stale": is_stale},
                )

            # Single unqualified plate
            if len(plates) == 1:
                return _bind_plate(label, plates[0], 1)
            prior_p = self.instance_bindings.get(label)
            if not require_fresh and prior_p is not None and not prior_p.get("stale", False) and label in self.fixtures:
                p = self.fixtures[label]
                return np.r_[p.xy, p.z], float(p.radius)
            surf = reacquire.plate_surface(self.frame)
            if surf is None:
                surf = vision.find_plate(self.frame)
            if surf is not None:
                return np.asarray(surf, dtype=float), 0.062
            raise SolverBlocked(
                "missing plate receiver",
                category="insufficient_evidence",
                alternatives=("rescan",),
            )

        if target_role == "stove":
            prior_s = self.instance_bindings.get(label)
            if not require_fresh and "stove" in self.fixtures and not (prior_s and prior_s.get("stale")):
                st = self.fixtures["stove"]
                burner = st.burner if hasattr(st, "burner") else np.asarray(st, dtype=float)
                return burner, 0.075
            try:
                st = sc.stove()
                self.fixtures["stove"] = st
                self.instance_bindings[label] = {"latest_xyz": st.burner.tolist(), "observed_at": self.frame_step, "stale": False}
                return st.burner, 0.075
            except Unresolved:
                burner = vision.find_stove(self.frame)
                if burner is not None:
                    self.fixtures["stove"] = burner
                    self.instance_bindings[label] = {"latest_xyz": np.asarray(burner, dtype=float).tolist(), "observed_at": self.frame_step, "stale": False}
                    return np.asarray(burner, dtype=float), 0.075
                raise SolverBlocked(
                    "missing stove receiver",
                    category="insufficient_evidence",
                    alternatives=("rescan",),
                ) from None

        if target_role == "cabinet_top":
            prior_c = self.instance_bindings.get(label)
            if not require_fresh and "cabinet_top" in self.fixtures and not (prior_c and prior_c.get("stale")):
                return np.asarray(self.fixtures["cabinet_top"], dtype=float), 0.11
            roof = vision.cabinet(self.frame)
            if roof is None:
                try:
                    roof = sc.cabinet()
                except Unresolved:
                    roof = None
            if roof is None:
                raise SolverBlocked(
                    "missing cabinet_top receiver",
                    category="insufficient_evidence",
                    alternatives=("rescan",),
                )
            self.fixtures["cabinet_top"] = np.asarray(roof, dtype=float)
            self.instance_bindings[label] = {"latest_xyz": np.asarray(roof, dtype=float).tolist(), "observed_at": self.frame_step, "stale": False}
            return np.asarray(roof, dtype=float), 0.11

        raise SolverBlocked(
            f"unsupported flat receiver: {label}",
            category="capability_missing",
            evidence={"target": label},
        )

    def _detect_mugs_all_colors(self, scene: Scene) -> dict[str, Circle]:
        """Detect white, yellow_white, and red mugs without aliasing red onto white."""
        mugs = dict(scene.mugs())
        # A patterned wall and a pale inner rim need not form a connected
        # red patch. Fit the upper lip in depth and classify the entire wall.
        red = (scene.red > 42) & (scene.red > scene.green + 26) & (scene.red > scene.blue + 26)
        for region in components(scene.room & (scene.h > 0.085) & (scene.h < 0.19), 100):
            if np.mean(red[region]) < 0.15:
                continue
            pts = scene.xyz[region]
            high = float(np.quantile(pts[:, 2], 0.994))
            upper = pts[pts[:, 2] > high - 0.008]
            span = np.ptp(upper[:, :2], axis=0)
            if len(upper) < 60 or not np.all((span > 0.070) & (span < 0.125)):
                continue
            center, r = circle(upper)
            if not 0.036 <= r <= 0.058:
                continue
            if any(np.linalg.norm(center - existing.xy) < 0.04 for existing in mugs.values()):
                continue
            if "red" in mugs:
                raise Unresolved("ambiguous red mugs")
            mugs["red"] = Circle(center, high, r)
        return mugs

    def _bind_mug_by_role(self, scene: Scene, role: str) -> tuple[str, Circle]:
        mugs = self._detect_mugs_all_colors(scene)
        if role == "white_mug":
            key = "white"
        elif role == "yellow_white_mug":
            key = "yellow"
        elif role == "red_mug":
            key = "red"
        elif role == "mug":
            if len(mugs) == 1:
                key = next(iter(mugs))
            else:
                raise SolverBlocked(
                    f"ambiguous generic mug ({len(mugs)} mugs visible)",
                    category="insufficient_evidence",
                    alternatives=("rescan", "observe"),
                )
        else:
            raise SolverBlocked(f"unsupported mug role {role}", category="capability_missing")
        if key not in mugs:
            raise SolverBlocked(
                f"unresolved {role} (expected color={key}, visible={sorted(mugs)})",
                category="insufficient_evidence",
                alternatives=("rescan",),
                evidence={"role": role, "expected_color": key, "visible": sorted(mugs)},
            )
        return key, mugs[key]

    def _detect_mug_handle(self, scene: Scene, cup: Circle, color_key: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Detect mug handle protrusion direction & grasp point strictly from public RGB-D."""
        dx = scene.x - cup.xy[0]
        dy = scene.y - cup.xy[1]
        r = np.hypot(dx, dy)
        # Handle loop protrudes radially beyond cylinder wall (r_wall + 10..48 mm), below lip
        band = (
            scene.room
            & (r > cup.radius + 0.009)
            & (r < cup.radius + 0.048)
            & (scene.z > cup.z - 0.072)
            & (scene.z < cup.z - 0.012)
        )
        # Restrict to pixels consistent with mug ceramic/yellow/red color so unrelated objects aren't mistaken
        if color_key == "white":
            color_ok = (scene.red > 85) & (scene.green > 85) & (scene.blue > 85) & (abs(scene.red - scene.blue) < 35)
        elif color_key == "yellow":
            color_ok = (scene.red > 85) & (scene.green > 75)
        else:
            color_ok = (scene.red > 75) & (scene.red > scene.blue + 25)
        pts = scene.xyz[band & color_ok]
        if len(pts) < 12:
            # Fallback to geometric protrusion close to the cylinder wall
            pts = scene.xyz[band & (r < cup.radius + 0.036)]
        if len(pts) < 12:
            return None
        # Find angular cluster with highest count (12 bins of 30 deg) to ignore distant clutter
        rel_xy = pts[:, :2] - cup.xy
        angles = np.arctan2(rel_xy[:, 1], rel_xy[:, 0])
        best_dir = None
        best_count = 0
        for center_ang in np.linspace(-np.pi, np.pi, 24, endpoint=False):
            diff = np.abs((angles - center_ang + np.pi) % (2 * np.pi) - np.pi)
            in_wedge = diff < np.deg2rad(28.0)
            cnt = int(np.count_nonzero(in_wedge))
            if cnt > best_count:
                best_count = cnt
                mean_vec = np.mean(rel_xy[in_wedge], axis=0)
                norm = float(np.linalg.norm(mean_vec))
                if norm > 1e-4:
                    best_dir = mean_vec / norm
        if best_dir is None or best_count < 12:
            return None
        # Snap near cardinal ±Y/±X if close, preserving actual observed unit direction
        p_handle = np.r_[cup.xy + best_dir * (cup.radius + 0.023), cup.z - 0.034]
        return best_dir, p_handle

    def _via_segment_clear(
        self,
        start_high: np.ndarray,
        via: np.ndarray,
        end_high: np.ndarray,
        payload_half: tuple[float, float, float],
        *,
        exclude_xy: tuple[np.ndarray, ...] = (),
        min_hit_points: int = 3,
    ) -> bool:
        """Sweep side-detour transit segments against visible scene point cloud."""
        frame = self.frame
        if frame is None or not hasattr(frame, "xyz"):
            return True
        xyz = np.asarray(frame.xyz, dtype=float).reshape(-1, 3)
        valid = np.isfinite(xyz).all(axis=1)
        if hasattr(frame, "depth") and frame.depth is not None:
            dep = np.asarray(frame.depth, dtype=float).reshape(-1)
            if dep.shape[0] == xyz.shape[0]:
                valid &= np.isfinite(dep) & (dep > 0.0)
        pts = xyz[valid]
        if len(pts) == 0:
            return True
        tcp = np.asarray(self.bot.p, dtype=float)
        # Exclude the robot's own hovering gripper/wrist at observation time.
        own_hand = (np.sum((pts[:, :2] - tcp[:2]) ** 2, axis=1) < 0.125**2) & (pts[:, 2] > tcp[2] - 0.022)
        pts = pts[~own_hand]
        for ex in exclude_xy:
            ex_a = np.asarray(ex, dtype=float)[:2]
            pts = pts[np.linalg.norm(pts[:, :2] - ex_a, axis=1) >= 0.075]
        if len(pts) == 0:
            return True
        tx, ty, tz = self.capability.tool_envelope_m
        r_xy = max(float(payload_half[0]), float(payload_half[1])) + min(float(tx), float(ty)) + 0.010
        z_dn = float(payload_half[2]) + 0.026
        z_up = float(tz)
        for a, b in ((start_high, via), (via, end_high)):
            pa = np.asarray(a, dtype=float)
            pb = np.asarray(b, dtype=float)
            seg_len = float(np.linalg.norm(pb - pa))
            steps = max(2, min(25, int(np.ceil(seg_len / 0.03)) + 1))
            for t in np.linspace(0.0, 1.0, steps):
                c = pa + t * (pb - pa)
                hits = (
                    (np.linalg.norm(pts[:, :2] - c[:2], axis=1) < r_xy)
                    & (pts[:, 2] > c[2] - z_dn)
                    & (pts[:, 2] < c[2] + z_up)
                )
                if int(np.count_nonzero(hits)) >= min_hit_points:
                    return False
        return True

    def _mug_rim_corridor_obstacles(
        self, scene: Scene, cup: Circle, side: int, angle: float = 0.
    ) -> int:
        """Count non-mug obstacle RGB-D points inside the rim-pinch outer finger & wrist corridor."""
        normal = side * np.array([-np.sin(angle), np.cos(angle)])
        wall_xy = cup.xy + normal * (cup.radius - .0035)
        outer_pad_xy = wall_xy + normal * .034
        dx_c = scene.x - cup.xy[0]
        dy_c = scene.y - cup.xy[1]
        r_cup = np.hypot(dx_c, dy_c)
        # Exclude the mug's own cylinder body
        non_mug = scene.room & (r_cup > cup.radius + 0.014) & (scene.h > 0.018)
        # Outer finger pad sweep box & wrist descent envelope above the rim wall
        d_pad = np.hypot(scene.x - outer_pad_xy[0], scene.y - outer_pad_xy[1])
        pad_hit = non_mug & (d_pad < 0.034) & (scene.z < cup.z + 0.090)
        d_wall = np.hypot(scene.x - wall_xy[0], scene.y - wall_xy[1])
        overhead_hit = non_mug & (d_wall < 0.048) & (scene.z > cup.z + 0.012) & (scene.z < cup.z + 0.145)
        return int(np.count_nonzero(pad_hit | overhead_hit))

    def _rim_options(self, scene, cup, side, goal, *, travel=None):
        count = self._mug_rim_corridor_obstacles(scene, cup, side)
        origin = getattr(self.frame, "camera_origin", None)
        profiles = [self.cup_profiles[k] for k in self.stationary_mugs if k in self.cup_profiles]
        predict = travel is not None and profiles and origin is not None and np.isfinite(origin).all()
        if (not self.stationary_mugs or (not predict and count < 35)
                or self.goal.grasp_sides.get(goal.subject.role) == "handle"
                or self.goal.approaches.get(goal.subject.role) == "side"):
            return [(0., count)]
        options = []
        for degrees in (0, 30, -30, 45, -45, 60, -60):
            angle = np.deg2rad(degrees)
            hits = self._mug_rim_corridor_obstacles(scene, cup, side, angle) if degrees else count
            if hits >= 35:
                continue
            risk = 0.
            if predict:
                wall = side * np.array([-np.sin(angle), np.cos(angle)]) * (cup.radius - .0035)
                pinch = np.r_[cup.xy + wall, cup.z - .024]
                risk = max(profile.lift_occlusion(origin, pinch, down(OPEN_Y + angle), travel,
                                                  self.capability.tool_envelope_m)
                           for profile in profiles)
            self.bot.event("alternate_rim", role=goal.subject.role, degrees=degrees, hits=hits,
                           lift_occlusion=risk if predict else None)
            options.append((risk, angle, hits))
            if risk == 0 and not degrees:
                break
        return [(a, h) for _, a, h in sorted(options, key=lambda x: x[0])] or [(0., count)]

    def _rim_heading(self, scene, cup, side, goal):
        return self._rim_options(scene, cup, side, goal)[0]

    def _compute_scene_hints(self, pending: list[GoalSpec]) -> dict[str, Any]:
        """Compute public RGB-D clearance hints for multi-method skill ranking."""
        if self.frame is None:
            return {}
        hints: dict[str, Any] = {}
        mug_goals = [
            g for g in pending
            if g.verb == "place" and g.subject.role in ("white_mug", "yellow_white_mug", "red_mug", "mug")
        ]
        if mug_goals and not self.defer_rim_clearance_to_backtrack:
            try:
                scene = Scene(self.frame)
            except Exception:
                scene = None
            if scene is not None:
                blocked_rims = []
                for g in mug_goals:
                    try:
                        ckey, cup = self._bind_mug_by_role(scene, g.subject.role)
                    except SolverBlocked:
                        continue
                    handle_info = self._detect_mug_handle(scene, cup, ckey)
                    if handle_info is not None:
                        u_h, _ = handle_info
                        rim_side = -1 if u_h[1] >= 0 else 1
                    else:
                        rim_side = 1 if ckey == "yellow" else -1
                    if len(mug_goals) == 1:
                        _, obs_pts = self._rim_heading(scene, cup, rim_side, g)
                    else:
                        obs_pts = self._mug_rim_corridor_obstacles(scene, cup, rim_side)
                    hints[g.subject.role] = {
                        "rim_obstructed": obs_pts >= 35,
                        "rim_obstacle_points": obs_pts,
                        "handle_visible": handle_info is not None,
                        "rim_side": rim_side,
                    }
                    self.bot.event(
                        "mug_clearance_probe",
                        role=g.subject.role,
                        rim_side=rim_side,
                        rim_obstacle_points=obs_pts,
                        rim_obstructed=obs_pts >= 35,
                        handle_visible=handle_info is not None,
                    )

                    if obs_pts >= 35:
                        blocked_rims.append((g, cup, rim_side))
                # Two blocked default headings are not proof that both rims
                # are unusable. Reuse the single-cup candidates before ranking.
                if (self.rank_whole_layout and not self.successor_lookahead
                        and len(blocked_rims) == 2 and independent_mug_pair(self.goal, pending)):
                    for g, cup, side in blocked_rims:
                        angle, hits = self._rim_heading(scene, cup, side, g)
                        hints[g.subject.role].update(rim_obstructed=hits >= 35, rim_obstacle_points=hits)
                        self.bot.event("paired_rim_probe", role=g.subject.role, angle=angle,
                                       rim_obstacle_points=hits, rim_obstructed=hits >= 35)

        pkg_roles = {
            "alphabet_soup",
            "tomato_sauce",
            "cream_cheese",
            "butter",
            "chocolate_pudding",
            "orange_juice",
            "milk",
            "ketchup",
            "bbq_sauce",
            "salad_dressing",
        }
        pkg_goals = [
            g for g in pending
            if g.verb == "place" and g.subject.role in pkg_roles and g.relation in ("in", "on")
        ]
        if pkg_goals and not self.defer_package_clearance_to_backtrack:
            try:
                objects = groceries.detect(self.frame)
                cloud = groceries._obstacle_cloud(self.frame, self.bot.p, objects)
            except Exception:
                objects = {}
                cloud = None
            if cloud is not None:
                for g in pkg_goals:
                    role = g.subject.role
                    part = objects.get(role)
                    if part is None:
                        continue
                    avoid = self.goal.avoid_sides.get(role, ())
                    top_g = constrained_package_grasp(part, cloud, avoid_sides=avoid, approach="top_only")
                    tilt_g = constrained_package_grasp(part, cloud, avoid_sides=avoid, approach="tilted")
                    top_risk = int(top_g[2]) if top_g is not None else 999
                    tilt_risk = int(tilt_g[2]) if tilt_g is not None else 999
                    if (self.bottle_profile is not None and part.kind == "box" and g.target
                            and g.target.role in ("plate", "left_plate", "right_plate")
                            and self.landing_mode == "cond" and tilt_risk == 0
                            and self.goal.approaches.get(role) != "top"):
                        plate = vision.find_plate(self.frame)
                        if plate is not None and sightline_side(self.bottle_profile, part.top, plate) is not None:
                            hints[role] = {"prefer_side_entry": True}
                    hints[role] = {
                        **hints.get(role, {}),
                        "top_obstructed": top_risk >= 15,
                        "tilted_better": tilt_g is not None and tilt_risk < top_risk,
                        "top_risk": top_risk,
                        "tilted_risk": tilt_risk,
                    }
                    self.bot.event(
                        "package_clearance_probe",
                        role=role,
                        top_risk=top_risk,
                        tilted_risk=tilt_risk,
                        top_obstructed=top_risk >= 15,
                        tilted_better=bool(tilt_g is not None and tilt_risk < top_risk),
                    )
        return hints

    def _execute_mug_rim_transfer(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        assert goal.target is not None
        adjacent = goal.target.role == "caddy"
        since = self.bot.steps
        if adjacent and self.frame_step != since:
            self.refresh("fresh caddy-side landing after opening")
            self._check_explicit_protections(stage="before_caddy_approach")
        scene = public_binding.visible_scene(self.frame) if adjacent else Scene(self.frame)
        color_key, cup = self._bind_mug_by_role(scene, goal.subject.role)
        if adjacent:
            anchor, target_xyz = public_binding.adjacent_target(self, scene, cup)
        else:
            target_xyz, _ = self._resolve_flat_receiver(goal.target, scene=scene)

        handle_info = self._detect_mug_handle(scene, cup, color_key)
        if handle_info is not None and abs(handle_info[0][1]) > 0.35:
            side = -1 if handle_info[0][1] > 0 else 1
        elif goal.target.role == "right_plate" or color_key == "yellow":
            side = 1
        else:
            side = -1

        z = cup.z - .024
        seat_z = z + float(target_xyz[2]) - scene.table
        end_z = seat_z + .004
        on_plate = goal.target.role in ("plate", "left_plate", "right_plate")
        travel = max(end_z + .078, .198)
        # Public RGB-D transit-corridor clearance check: if another tall object sits between
        # cup and target surface, elevate transit above it rather than clipping sideways.
        seg = target_xyz[:2] - cup.xy
        seg_len = float(np.linalg.norm(seg))
        if seg_len > 0.12:
            # Restrict to tabletop obstacle heights (< 0.30 m) so the robot's own hovering wrist/arm is never treated as an obstacle!
            pts = scene.xyz[scene.room & (scene.h > 0.055) & (scene.h < 0.30)]
            if len(pts) > 0:
                rel_s = pts[:, :2] - cup.xy
                t_proj = np.clip((rel_s @ seg) / (seg_len * seg_len), 0.0, 1.0)
                closest = cup.xy + t_proj[:, None] * seg[None, :]
                dist_seg = np.linalg.norm(pts[:, :2] - closest, axis=1)
                away_ends = (
                    (np.linalg.norm(pts[:, :2] - cup.xy, axis=1) > cup.radius + 0.025)
                    & (np.linalg.norm(pts[:, :2] - target_xyz[:2], axis=1) > 0.075)
                )
                in_corridor = (dist_seg < cup.radius + 0.055) & away_ends
                if np.any(in_corridor):
                    obs_top = float(np.quantile(pts[in_corridor, 2], 0.98))
                    mug_height = max(0.085, float(cup.z - scene.table))
                    travel = max(travel, min(obs_top + mug_height + 0.022, float(scene.table) + 0.36))
        rim_opts = list(self._rim_options(scene, cup, side, goal, travel=travel))
        origin = getattr(self.frame, "camera_origin", None)
        profiles = [self.cup_profiles[k] for k in self.stationary_mugs if k in self.cup_profiles]
        predict_vis = bool(profiles and origin is not None and np.isfinite(origin).all())
        travel_options = [travel, min(travel + 0.08, float(scene.table) + 0.36), min(travel + 0.14, float(scene.table) + 0.42)] if predict_vis else [travel]
        travel_options = list(dict.fromkeys(round(float(h), 4) for h in travel_options))
        perp = np.array([-seg[1], seg[0]], dtype=float) / seg_len if seg_len > 0.08 else None
        side_offsets = (0.0, 0.10, -0.10, 0.16, -0.16) if (predict_vis and perp is not None) else (0.0,)
        mug_specs: list[CandidateSpec] = []
        mug_sweeps: dict[str, Any] = {}
        for idx, (angle, obs_pts) in enumerate(rim_opts):
            self.bot.event("mug_rim_preflight", angle=angle, role=goal.subject.role,
                           target=goal.target.role, side=side, rim_obstacle_points=obs_pts,
                           feasible=obs_pts < 35)
            wall = side * np.array([-np.sin(angle), np.cos(angle)]) * (cup.radius - .0035)
            start_p = np.r_[cup.xy + wall, z]
            end_p = np.r_[target_xyz[:2] + wall, end_z]
            pregrasp = above(start_p, z + .086)
            entry = cup_approach(profiles, self.bot.p, pregrasp, self.capability.tool_envelope_m)
            for h_idx, h_cand in enumerate(travel_options):
                for s_idx, s_off in enumerate(side_offsets):
                    via_p = None
                    if s_off != 0.0 and perp is not None:
                        mid_xy = 0.5 * (start_p[:2] + end_p[:2]) + s_off * perp
                        if not (0.20 < float(mid_xy[0]) < 0.85 and abs(float(mid_xy[1])) < 0.45):
                            continue
                        via_p = np.r_[mid_xy, h_cand]
                        if not self._via_segment_clear(
                            above(start_p, h_cand),
                            via_p,
                            above(end_p, h_cand),
                            (0.045, 0.045, 0.060),
                            exclude_xy=(cup.xy, target_xyz[:2]),
                        ):
                            continue
                    mid_pts = (via_p,) if via_p is not None else ()
                    # Check reachability down to the deepest possible release.
                    landing = above(end_p, seat_z) if on_plate else end_p
                    poses_p = (pregrasp, start_p, above(start_p, h_cand), *mid_pts,
                               above(end_p, h_cand), end_p + [0., 0., .036], landing, above(end_p, h_cand))
                    vis_risk = 0.0
                    if predict_vis:
                        vis_risk = max(
                            sum(profile.carry_occlusion_metrics(
                                origin, poses_p[1:], down(OPEN_Y + angle),
                                self.capability.tool_envelope_m, (0.045, 0.045, 0.060),
                            ))
                            + 0.25 * profile.lift_occlusion(
                                origin, start_p, down(OPEN_Y + angle), h_cand,
                                self.capability.tool_envelope_m,
                            )
                            for profile in profiles
                        )
                    for rot_idx, cand_R in enumerate((down(OPEN_Y + angle), down(OPEN_Y + angle + np.pi))):
                        cid = f"mug_{goal.subject.role}_a{int(round(np.rad2deg(angle)))}_h{h_idx}_s{s_idx}_r{rot_idx}"
                        mug_sweeps[cid] = [{"rim_corridor": 0 if obs_pts < 35 else int(obs_pts)}]
                        mug_specs.append(
                            CandidateSpec(
                                candidate_id=cid,
                                caller="mug_transfer",
                                goal_keys=(goal.key,),
                                order=(goal.subject.role,),
                                method="mug_rim_pinch",
                                legs=(((*entry, *poses_p), cand_R),),
                                # The current carry must keep the stationary cup
                                # observable. Prefer a clear view at equal grasp risk.
                                ordering_score=-float(obs_pts) - .5 * (vis_risk >= 1.),
                                clearance_kind="non_metric_pixel_count",
                                visibility_risk=float(vis_risk),
                                grasp_risk=int(obs_pts),
                                overhead_ticks=50,
                                successor_constraints={
                                    "heading_deg": float(round(np.rad2deg(angle), 1)),
                                    "side": side,
                                    "travel_m": float(h_cand),
                                    "via_offset_m": float(s_off),
                                },
                                required_observations=("source:mug_rim", "target:flat_surface", "neighbors:cup_wall"),
                                require_cloud=False,
                                payload=(start_p, end_p, cand_R, float(h_cand), via_p, entry),
                            )
                        )
        selection = select_candidate(
            mug_specs,
            Route.start(self.bot, capability=self.capability),
            None,
            caller="mug_transfer",
            remaining_ticks=int(self.bot.limit - self.bot.steps),
            ranking_mode=self.ranking_mode,
            sweep_fn=lambda spec: mug_sweeps.get(spec.candidate_id),
            emit=self.bot.event,
        )
        if selection.chosen is None:
            if any(ev.rejection_stage == "entry_sweep" for ev in selection.evaluations):
                worst_obs = max(obs_pts for _, obs_pts in rim_opts)
                raise SolverBlocked(
                    f"mug rim grasp corridor obstructed ({worst_obs} obstacle points on side={side})",
                    category="geometric_conflict", alternatives=("grasp_side", "approach"),
                    evidence={"role": goal.subject.role, "side": side, "obstacle_points": worst_obs},
                )
            raise SolverBlocked("unreachable mug rim transfer", category="geometric_conflict")
        start, end, chosen_R, chosen_travel, chosen_via, entry = selection.chosen.candidate.payload
        # Update payload envelope radius from the actual measured mug radius (+handle if seen) + 15 mm margin.
        cup_r = float(cup.radius)
        far_edge = float(np.linalg.norm(cup.xy - start[:2])) + cup_r
        if handle_info is not None:
            u_h, _ = handle_info
            handle_tip = cup.xy + u_h * (cup_r + 0.042)
            far_edge = max(far_edge, float(np.linalg.norm(handle_tip - start[:2])))
            self._payload_radius = max(2.0 * cup_r + 0.015, far_edge + 0.015)
        else:
            # Handle orientation unknown: include worst-case handle reach (38.5 mm).
            self._payload_radius = max(2.0 * cup_r + 0.0385 + 0.015, far_edge + 0.015)
        self.measure(goal.subject.role, "mug_rim", np.r_[cup.xy, cup.z], 0.008)
        self.measure(goal.target.role, "flat_surface", target_xyz, 0.010)
        self.invalidate_role(goal.subject.role, reason="mug_rim_transfer")
        if entry:
            self.bot.event("cup_approach", waypoints=entry)
            for waypoint in entry:
                goto(self.bot, waypoint, chosen_R)
        kitchen_transfer(self.bot, start, end, chosen_R, chosen_travel, via=chosen_via,
                         rim_seat=above(end, seat_z) if on_plate else None)
        self.refresh("mug rim release")
        after = public_binding.visible_scene(self.frame) if adjacent else Scene(self.frame)
        after_mugs = self._detect_mugs_all_colors(after)
        placed = after_mugs.get(color_key)
        released = public_binding.released(self.bot, since) if adjacent else getattr(self.bot, "width", 1.0) > 0.55
        if placed is None:
            verdict, diag = None, "mug_not_reobserved"
        elif not released:
            verdict, diag = False, "not_released"
        elif adjacent:
            verdict, diag = public_binding.adjacent_effect(after, cup, placed, anchor, target_xyz)
        elif np.linalg.norm(placed.xy - target_xyz[:2]) < 0.068:
            verdict, diag = True, "confirmed"
        else:
            verdict, diag = False, "wrong_support"
        self.verify_goal(
            goal,
            verdict,
            diagnosis=diag,
            method="mug_rim_transfer",
            observed=placed.xy if placed else None,
            target=target_xyz[:2],
        )

    def _execute_mug_handle_transfer(self, candidate: SkillCandidate) -> None:
        """Alternative grasp method for the SAME mug placement goal using the visible handle loop."""
        goal = candidate.primary_goal
        assert goal.target is not None
        bot = self.bot
        scene = Scene(self.frame)
        color_key, cup = self._bind_mug_by_role(scene, goal.subject.role)
        target_xyz, _ = self._resolve_flat_receiver(goal.target, scene=scene)

        handle_info = self._detect_mug_handle(scene, cup, color_key)
        if handle_info is None:
            raise SolverBlocked(
                f"mug handle not visible for {goal.subject.role}",
                category="insufficient_evidence",
                alternatives=("rescan", "grasp_side"),
            )
        u_handle, p_handle = handle_info
        # Orient gripper fingers across the handle loop, checking both 180-deg parallel-jaw
        # wrist symmetries so joint-7 limits never prematurely reject a feasible handle grasp.
        theta = float(np.arctan2(u_handle[1], u_handle[0]))
        base_yaw = ((theta + np.pi / 2 + np.pi / 2) % np.pi) - np.pi / 2
        tilt_axis = np.array([-u_handle[1], u_handle[0], 0.0], dtype=float)
        from scipy.spatial.transform import Rotation

        best_plan = None
        for tilt_deg in (42.0, 34.0, 26.0, 18.0):
            for yaw_sym in (0.0, np.pi):
                yaw = base_yaw + yaw_sym
                R = Rotation.from_rotvec(np.deg2rad(tilt_deg) * tilt_axis).as_matrix() @ down(yaw)
                p_pick = p_handle.copy()
                p_pre = p_pick + np.r_[u_handle * 0.055, 0.095]
                p_end = np.r_[
                    target_xyz[:2] + (p_pick[:2] - cup.xy),
                    p_pick[2] + (target_xyz[2] - scene.table) + 0.006,
                ]
                high = max(float(p_end[2]) + 0.095, float(p_pick[2]) + 0.095, 0.225)
                p_lift = np.r_[p_pick[:2], high]
                p_transit = np.r_[p_end[:2], high]
                p_retreat = p_end + np.r_[u_handle * 0.055, 0.095]
                route = Route.start(bot, capability=self.capability).extend(
                    [p_pre, p_pick, p_lift, p_transit, p_end, p_retreat], R
                )
                if route is not None and route.ticks + 60 <= bot.limit - bot.steps:
                    best_plan = (R, p_pre, p_pick, p_lift, p_transit, p_end, p_retreat, tilt_deg, route.ticks)
                    break
            if best_plan is not None:
                break

        if best_plan is None:
            raise SolverBlocked(
                f"mug handle route unreachable for {goal.subject.role}->{goal.target.role}",
                category="geometric_conflict",
                alternatives=("grasp_side", "approach"),
            )

        R, p_pre, p_pick, p_lift, p_transit, p_end, p_retreat, tilt_deg, est_ticks = best_plan
        self.measure(goal.subject.role, "mug_handle", p_pick, 0.008)
        self.measure(goal.target.role, "flat_surface", target_xyz, 0.010)
        bot.event(
            "mug_handle_plan",
            role=goal.subject.role,
            target=goal.target.role,
            handle_dir=u_handle,
            pick=p_pick,
            release=p_end,
            tilt_deg=tilt_deg,
            estimated_ticks=est_ticks,
        )
        self.invalidate_role(goal.subject.role, reason="mug_handle_transfer")

        # Execute handle grasp -> lift -> transit -> release -> lateral retreat
        goto(bot, p_pre, R)
        goto(bot, p_pick, R, 0.004)
        bot.empty_opening = getattr(bot, "width", None)
        bot.close(18)
        goto(bot, p_lift, R, 0.005)
        if getattr(bot, "width", 0.5) < 0.020:
            bot.open()
            raise SolverBlocked(
                "mug handle grasp slipped on lift",
                category="motion_stalled",
                alternatives=("rescan", "grasp_side"),
            )
        goto(bot, p_transit, R, 0.006)
        goto(bot, p_end, R, 0.0035, contact=0.012)
        let_go(bot, p_retreat, R)
        goto(bot, above(p_retreat, max(float(p_retreat[2]) + 0.04, 0.24)), down(OPEN_Y))
        self.refresh("mug handle release")
        after_mugs = self._detect_mugs_all_colors(Scene(self.frame))
        placed = after_mugs.get(color_key)
        released = getattr(bot, "width", 1.0) > 0.55
        if placed is None:
            verdict, diag = None, "mug_not_reobserved"
        elif not released:
            verdict, diag = False, "not_released"
        elif np.linalg.norm(placed.xy - target_xyz[:2]) < 0.072:
            verdict, diag = True, "confirmed"
        else:
            verdict, diag = False, "wrong_support"
        self.verify_goal(
            goal,
            verdict,
            diagnosis=diag,
            method="mug_handle_transfer",
            observed=placed.xy if placed else None,
            target=target_xyz[:2],
        )

    def _execute_pot_handle_transfer(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        assert goal.target is not None
        if goal.subject.qualifiers:
            if "ordered_pots" in self.fixtures:
                public_binding.execute_ordered_pot(self, goal)
                return
            public_binding.execute_selected_pot(self, goal)
            return
        target_role = goal.target.role
        scene = None
        target_xyz = None
        unplaced: list[Any] = []
        last_reason = "unresolved unplaced moka pot"
        for attempt in range(2):
            try:
                scene = Scene(self.frame)
                target_xyz, _ = self._resolve_flat_receiver(goal.target, scene=scene)
                pots = scene.pots()
                unplaced = [
                    p for p in pots
                    if np.linalg.norm(p[0][:2] - target_xyz[:2]) > 0.125
                    and all(np.linalg.norm(p[0][:2] - q) > 0.075 for q in self.placed_pot_xy)
                ]
                if unplaced:
                    break
                last_reason = "unresolved unplaced moka pot"
            except (Unresolved, SolverBlocked) as exc:
                last_reason = str(exc)
            if attempt == 0:
                self.bot.event("local_recovery", reason=last_reason, role="moka_pot")
                self.bot.hold(3)
                self.refresh("retry pot detection")
        if not unplaced or scene is None or target_xyz is None:
            raise SolverBlocked(
                last_reason,
                category="insufficient_evidence",
                alternatives=("rescan", "observe"),
            )
        total_pots = sum(
            1 for g in self.goal.goals
            if g.subject.role == "moka_pot" and g.target is not None and g.target.role == target_role
        )
        pot = unplaced[0]
        source_xy = pot[0][:2].copy()
        if total_pots == 2:
            from ..libero40.kettle_release import landing_pair

            if self.pot_slots_used == 0:
                if len(unplaced) != 2:
                    raise Unresolved("both pot handles required before first placement")
                self.fixtures["pot_landings"] = landing_pair(unplaced[1])
            if "pot_landings" not in self.fixtures or self.pot_slots_used >= 2:
                raise Unresolved("unverified pot landing order")
            offset = self.fixtures["pot_landings"][self.pot_slots_used]
        else:
            offset = (0.0, 0.0)
        self.measure(goal.subject.label, "pot_handle", pot[1], 0.010)
        self.measure(target_role, "flat_surface", target_xyz, 0.010)
        self.invalidate_role(goal.subject.label, reason="pot_handle_transfer")
        landing = target_xyz + [offset[0], offset[1], 0.0]
        prior = None
        if self.placed_pot_xy:
            from ..libero40.kettle_release import prior_envelope

            prior = prior_envelope(self.frame, self.placed_pot_xy[-1], landing[2])
        kitchen.kettle(self.bot, pot, landing, scene.table, prior=prior)
        self.pot_slots_used += 1
        self.placed_pot_xy.append(np.asarray(landing[:2], float).copy())
        self.refresh("pot release")
        after = Scene(self.frame)
        after_pots = after.pots()
        pts = after.xyz.reshape(-1, 3)
        # Verify every previously placed pot remains physically present at its landing XY.
        # (Scene.pots() filters for table-height knobs and misses pots seated on the stove.)
        for prev_idx, prev_xy in enumerate(self.placed_pot_xy[:-1], start=1):
            above_prev = (
                (np.linalg.norm(pts[:, :2] - prev_xy, axis=1) < 0.048)
                & (pts[:, 2] > target_xyz[2] + 0.040)
                & (pts[:, 2] < target_xyz[2] + 0.220)
            )
            if int(above_prev.sum()) < 60:
                self.bot.event(
                    "retained_check",
                    role=f"moka_pot#{prev_idx}",
                    stage="pot_release",
                    target_points=int(above_prev.sum()),
                    status="unknown",
                )
                raise SolverBlocked(
                    "retained moka pot missing or displaced after release",
                    category="insufficient_evidence",
                    alternatives=("observe", "rescan"),
                )
        # Verify vacated source AND elevated body points centered over the ACTUAL bound target!
        still_at_source = any(np.linalg.norm(p[0][:2] - source_xy) < 0.055 for p in after_pots)
        above_target = (
            (np.linalg.norm(pts[:, :2] - landing[:2], axis=1) < 0.075)
            & (pts[:, 2] > target_xyz[2] + 0.040)
            & (pts[:, 2] < target_xyz[2] + 0.220)
        )
        released = getattr(self.bot, "width", 1.0) > 0.55
        on_target = released and (not still_at_source) and int(above_target.sum()) >= 60
        diag = (
            "confirmed"
            if on_target
            else ("not_released" if not released else ("still_at_source" if still_at_source else "wrong_support"))
        )
        self.verify_goal(
            goal,
            on_target,
            diagnosis=diag,
            target=landing,
            still_at_source=still_at_source,
            target_points=int(above_target.sum()),
        )

    def _execute_bottle_neck_transfer(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        assert goal.target is not None
        bot = self.bot
        scene = Scene(self.frame)
        target_role = goal.target.role
        cap = scene.bottle()
        source_xy = cap[:2].copy()
        self.measure(goal.subject.role, "bottle_neck", cap, 0.010)

        if target_role == "wine_rack":
            shelf = scene.rack()
            self.measure(target_role, "sloped_rack", shelf.center, 0.010)
            self.invalidate_role(goal.subject.role, reason="bottle_neck_transfer")
            kitchen.wine(bot, scene, sloped=True)
            check_center = shelf.center
            check_radius = max(0.11, float(shelf.width) * 0.65)
            z_lo, z_hi = float(shelf.center[2] - 0.06), float(shelf.center[2] + 0.14)
        elif target_role == "cabinet_top":
            surface = scene.cabinet()
            self.measure(target_role, "flat_surface", surface, 0.010)
            self.invalidate_role(goal.subject.role, reason="bottle_neck_transfer")
            kitchen.wine(bot, scene, sloped=False)
            check_center = surface
            check_radius = 0.12
            z_lo, z_hi = float(surface[2] + 0.04), float(surface[2] + 0.24)
        elif target_role in ("plate", "left_plate", "right_plate", "stove"):
            surface, _ = self._resolve_flat_receiver(goal.target, scene=scene)
            self.measure(target_role, "flat_surface", surface, 0.010)
            pick = cap - [0.0, 0.0, 0.079]
            R = turn("x", -70.0) @ down(OPEN_X)
            high_pick = pick + [0.0, 0.085, 0.19]
            near = pick + [0.0, 0.085, 0.035]
            target_place = surface + [0.0, 0.0, pick[2] - scene.table + 0.008]
            height = max(float(target_place[2]) + 0.085, 0.36)
            self.invalidate_role(goal.subject.role, reason="bottle_neck_transfer")
            goto(bot, high_pick, R)
            goto(bot, near, R)
            goto(bot, pick, R, 0.004)
            bot.close(18)
            if not 0.06 <= bot.width <= 0.78:
                raise SolverBlocked("wine neck pinch failed", category="motion_stalled")
            goto(bot, above(pick, 0.36), R, 0.005)
            goto(bot, above(target_place, height), R, 0.005)
            if bot.width < 0.06:
                raise SolverBlocked("wine neck hold lost", category="motion_stalled")
            goto(bot, target_place, R, 0.003, contact=0.015)
            let_go(bot, above(target_place, height), R)
            check_center = surface
            check_radius = 0.10
            z_lo, z_hi = float(surface[2] + 0.04), float(surface[2] + 0.24)
        else:
            raise SolverBlocked(
                f"bottle_neck_transfer has no supported receiver for {target_role}",
                category="capability_missing",
            )

        self.refresh("wine release")
        # Honest postcondition verification: NEVER assume disappearance == success!
        # Require open gripper, vacated source, AND visible dark-green bottle points on the bound target.
        after_pts = self.frame.xyz.reshape(-1, 3)
        valid_frame = int(np.count_nonzero(np.linalg.norm(after_pts, axis=1) > 1e-4))
        released = getattr(bot, "width", 1.0) > 0.55
        if valid_frame < 200:
            self.verify_goal(
                goal,
                None,
                diagnosis="occluded",
                source=cap,
                target=check_center,
            )
            return

        after_scene = Scene(self.frame)
        still_at_source = False
        try:
            remaining = after_scene.bottle()
            if np.linalg.norm(remaining[:2] - source_xy) <= 0.08:
                still_at_source = True
        except Unresolved:
            still_at_source = False

        dark_green = (
            (after_scene.green >= after_scene.red)
            & (after_scene.green >= after_scene.blue)
            & (after_scene.green < 55)
        )
        near_target = (
            after_scene.room
            & (np.hypot(after_scene.x - check_center[0], after_scene.y - check_center[1]) < check_radius)
            & (after_scene.z > z_lo)
            & (after_scene.z < z_hi)
        )
        bottle_target_pts = int(np.count_nonzero(near_target & dark_green))
        elevated_target_pts = int(np.count_nonzero(near_target))

        if not released:
            verdict, diag = False, "not_released"
        elif still_at_source:
            verdict, diag = False, "still_at_source"
        elif bottle_target_pts >= 25 or (target_role == "wine_rack" and elevated_target_pts >= 90):
            verdict, diag = True, "confirmed"
        else:
            verdict, diag = False, "missing_at_target"

        self.verify_goal(
            goal,
            verdict,
            diagnosis=diag,
            source=cap,
            target=check_center,
            still_at_source=still_at_source,
            bottle_target_points=bottle_target_pts,
            elevated_target_points=elevated_target_pts,
            released=released,
        )

    def _execute_edge_slot_insertion(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        bot = self.bot
        scene = Scene(self.frame)
        move = edge_insertion(scene)
        self.measure(goal.subject.role, move.part, move.pick, 0.008)
        self.measure(goal.target.role, "entry", move.entry, 0.010)
        self.fixtures[goal.target.role] = move.fixture
        move.predict(bot, 0)
        self.invalidate_role(goal.subject.role, reason="edge_slot_insertion")
        move.execute(bot)
        self.refresh("after slot insertion")
        self.verify_goal(goal, move.observe_effect(bot, frame=self.frame))

    def _execute_handle_cavity_insertion(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        bot = self.bot
        close = bool(candidate.successor_constraints.get("reserve_closure", False))
        scene = Scene(self.frame)
        oven = door.measure_oven(scene)
        angle = door.door_angle(scene, oven)
        color_key, cup = self._bind_mug_by_role(scene, goal.subject.role)
        neighbours = [c for k, c in self._detect_mugs_all_colors(scene).items() if k != color_key]
        if close or angle > -2.0:
            for other in neighbours:
                # For insertion alone the open leaf moves away from the closed
                # position. Only reserve the return arc for a requested closure.
                _check_door_clearance(bot, scene, oven, other, min(angle, -2.06),
                                      end_angle=0. if close else angle)
        if angle > -2.0:
            door.sweep_door(bot, oven, angle, opening=True)
            # Record door-opening open() so a pre-pick planning error is not misattributed as payload release_unknown.
            self._non_payload_open_step = int(getattr(self.bot, "last_open_step", -1))
            self.refresh("after microwave open")
            scene = Scene(self.frame)
            oven = door.measure_oven(scene)
        color_key, cup = self._bind_mug_by_role(scene, goal.subject.role)
        neighbours = [c for k, c in self._detect_mugs_all_colors(scene).items() if k != color_key]
        move = handle_insertion(scene, oven, color_key=color_key, mug_override=cup, close=close)
        height = cup.z - scene.table
        cloud = scene.xyz[scene.room]
        move = fit_cavity(
            bot, move, cloud, cup, height, neighbours, 600 if close else 0,
            capability=self.capability, ranking_mode=self.ranking_mode,
        )
        bot.event("carry_corridor", offset=move.bypass, neighbours=len(neighbours))
        if move.part == "handle" and move.mid_rot is None:
            reach = np.linalg.norm(move.pick[:2] - cup.xy) + cup.radius
            vertical = max(cup.z - move.pick[2], move.pick[2] - scene.table)
            self._pinch_envelope = move.jaw, float(np.hypot(reach, vertical) + .015)
        self.measure(goal.subject.role, move.part, move.pick, 0.008)
        self.measure(goal.target.role, "entry", move.entry, 0.010)
        self.fixtures[goal.target.role] = move.fixture
        room = oven.top - oven.shelf[2] - 0.025
        if close and height >= room:
            raise SolverBlocked("insufficient headroom before grasp", category="geometric_conflict")
        self.invalidate_role(goal.subject.role, reason="handle_cavity_insertion")

        def check_lift():
            expected = bot.p + np.r_[cup.xy, cup.z] - move.pick
            for camera in ("agentview", "robot0_eye_in_hand"):
                frame = bot.observe(camera)
                pts = frame.xyz.reshape(-1, 3) - expected
                wall = abs(np.linalg.norm(pts[:, :2], axis=1) - cup.radius) < 0.009
                wall &= (pts[:, 2] < 0.006) & (pts[:, 2] > -0.045)
                wall &= np.linalg.norm(pts[:, :2] + expected[:2] - bot.p[:2], axis=1) > 0.045
                bot.event(
                    "payload_view",
                    item=goal.subject.label,
                    camera=camera,
                    points=int(wall.sum()),
                    expected=expected,
                    width=bot.width,
                )
                if wall.sum() >= 40 and np.ptp(pts[wall, 0]) > cup.radius:
                    rim = pts[wall & (pts[:, 2] > -0.008), :2]
                    if len(rim) < 40 or np.ptp(rim[:, 0]) < cup.radius:
                        continue
                    xy = np.linalg.lstsq(
                        np.column_stack([2 * rim, np.ones(len(rim))]),
                        np.sum(rim**2, axis=1),
                        rcond=None,
                    )[0][:2]
                    radius = float(np.median(np.linalg.norm(rim - xy, axis=1)))
                    offset = move.final @ move.jaw.T @ np.r_[xy, 0.0]
                    bot.event(
                        "lift_fit",
                        observed_offset=xy,
                        rotated_offset=offset,
                        radius=radius,
                        remaining=bot.limit - bot.steps,
                    )
                    if abs(radius - cup.radius) <= 0.009 and np.linalg.norm(xy) <= 0.008:
                        return offset
            raise SolverBlocked("cup wall not seen at lift", category="insufficient_evidence")

        def check_loaded(fitted, offset):
            hits = cavity_sweep(fitted, cloud, cup, height, offset=offset, capability=self.capability)
            bot.event("loaded_cavity_sweep", segments=hits)
            if any(any(h.values()) for h in hits):
                raise Unresolved("loaded cavity corridor obstructed")

        try:
            released_at = move.execute(
                bot, on_lift=check_lift, check_loaded=check_loaded, contact_state=self.contact_state,
                capability=self.capability
            )
        except Unresolved as exc:
            raise SolverBlocked(
                str(exc),
                category="motion_stalled",
                evidence={"residual": (move.release - bot.p).tolist(), "width": bot.width},
            ) from exc
        self.release_unknown = goal.key
        self.refresh("inspect insertion")
        low, high = door.exposed_handle(
            Scene(self.frame), released_at, oven.shelf[2], color_key=color_key
        )
        # Top silhouette can lie in front of the actual panel. Use the
        # farther of the measured lip and the hinge envelope.
        edge = max(oven.hinge[1] + 0.010, oven.shelf[1] - 0.082)
        setback = float(low[1] - edge)
        bot.event("panel_gap", edge=edge, handle_front=low[1], clearance=setback)
        bot.event("exposed_handle", low=low, high=high, color=color_key, setback=setback)
        if (self.contact_state.phase is ContactPhase.OPEN_UNCONFIRMED
                and (getattr(bot, "release_verified_at", -1) < getattr(bot, "last_open_step", 0)
                     or not .90 <= bot.width <= 1.)):
            raise SolverBlocked("unverified jaw after insertion", category="insufficient_evidence")
        self.verify_goal(goal, True, diagnosis="exposed_handle_after_withdrawal", setback=setback)
        self.release_unknown = None
        if close:
            # Keep the rear of the wrist above a neighbouring cup on the
            # approach to the lower bar. The handle arc stays in the YZ plane.
            pitch, yaw = 80.0, 0.0
            for name, other in scene.mugs().items():
                dx, dy = move.release[:2] - other.xy
                if name != color_key and 0 < dy < 0.32 and abs(dx) < other.radius + 0.06:
                    pitch, yaw = 69.0, float(np.copysign(14.0, dx))
            allowed = closure_envelope(height, cup.radius, room, setback, tolerance=0.004)
            bot.event(
                "closure_clearance", room=room, height=height, angles=allowed, pitch=pitch, yaw=yaw
            )
            if allowed is None:
                raise SolverBlocked(
                    "insufficient headroom for handle", category="geometric_conflict"
                )
            if allowed:
                door.seat_handle(bot, oven, low, high, edge, move.final, pitch, yaw)
                self.refresh("inspect final handle setback")
                low2, high2 = door.exposed_handle(
                    Scene(self.frame), released_at, oven.shelf[2], color_key=color_key
                )
                bot.event("panel_recheck", low=low2, high=high2, clearance=low2[1] - edge)
                if low2[1] - edge < 0.004:
                    raise SolverBlocked(
                        "handle still in panel envelope",
                        category="geometric_conflict",
                        evidence={"recoverable": False},
                    )
            else:
                # The handle is already behind the closed edge. Move above the
                # neighbouring cup before changing wrist orientation.
                goto(bot, above(move.entry, oven.top + 0.09), move.final, 0.006)
        self.refresh("after cavity insertion")

    def _execute_prismatic_drawer_close(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        bot = self.bot
        target_role = goal.subject.role
        level = target_role.split("_")[0]
        standalone = target_role not in self.fixtures
        if standalone:
            roof, bar, closed, facing = self._rails(target_role)
            self.fixtures[target_role] = (roof, bar, closed, facing)
        else:
            roof, bar, closed, facing = self.fixtures[target_role]

        opening = facing * (bar[1] - closed[1])
        # Already closed: verify directly without unnecessary contact
        if abs(float(bar[1] - closed[1])) < 0.008:
            self.verify_goal(
                goal,
                True,
                diagnosis="already_closed",
                handle=bar,
                residual=float(abs(bar[1] - closed[1])),
                standalone=standalone,
            )
            return

        if facing != -1:
            raise SolverBlocked(
                f"drawer close unsupported for facing={facing} on {target_role}",
                category="capability_missing",
                evidence={"target": target_role, "facing": facing, "opening": float(opening)},
            )

        at_approach = target_role in self._drawer_at_approach
        self._drawer_at_approach.discard(target_role)
        # Only enforce bowl-inside pre-check when a preceding bowl->drawer placement completed
        require_bowl_inside = any(
            g.verb == "place"
            and g.subject.role == "bowl"
            and g.target is not None
            and g.target.role == target_role
            and g.key in self.completed
            for g in self.goal.goals
        )

        key = Relation("open", target_role, "access").key
        self.scene.facts.pop(key, None)
        self.completed.pop(key, None)
        bot.event("retire", relation=key)
        self.invalidate_role(
            target_role,
            reason="prismatic_drawer_close",
            clear_binding=False,
            preserve_containment=True,
        )
        if not bowls._close_drawer(
            bot,
            roof,
            bar,
            closed,
            at_approach=at_approach,
            level=level,
            require_bowl_inside=require_bowl_inside,
            state_machine=self.contact_state,
        ):
            raise SolverBlocked("drawer closure interrupted", category="motion_stalled")
        self.refresh("after drawer close")
        end = vision.rail(self.frame, roof, level)
        self.verify_goal(
            goal,
            None if end is None else bool(abs(end[1] - closed[1]) < 0.008),
            handle=end,
            standalone=standalone,
        )

    def _measure_microwave_closed_edge(self, scene: Scene, hinge: np.ndarray) -> int:
        dx, dy = scene.x - hinge[0], scene.y - hinge[1]
        edge = (
            (dx > 0.10)
            & (dx < 0.23)
            & (abs(dy) < 0.035)
            & (scene.h > 0.07)
            & (scene.h < 0.22)
            & (scene.red < 100)
        )
        return int(edge.sum())

    def _execute_hinged_door_close(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        bot = self.bot
        target_role = goal.subject.role
        standalone = target_role not in self.fixtures
        if standalone:
            scene = Scene(self.frame)
            try:
                fixture = door.measure_oven(scene)
                _ = door.door_angle(scene, fixture)
                self.fixtures[target_role] = fixture
            except Unresolved:
                # Open door edge not detected: distinguish already-closed door vs missing/occluded oven
                upper = scene.room & (scene.h > 0.185) & (scene.h < 0.23) & (scene.red < 103)
                if int(np.count_nonzero(upper)) < 100:
                    raise SolverBlocked(
                        "microwave roof not visible for standalone close",
                        category="insufficient_evidence",
                        alternatives=("rescan", "observe"),
                    ) from None
                top = float(np.median(scene.z[upper]))
                body = scene.xyz[upper & (abs(scene.z - top) < 0.002) & (scene.y > 0.23)]
                if len(body) < 500:
                    raise SolverBlocked(
                        "microwave body occluded for standalone close",
                        category="insufficient_evidence",
                        alternatives=("rescan", "observe"),
                    ) from None
                low = np.quantile(body, 0.004, axis=0)
                hinge = np.array([float(low[0]), float(low[1])])
                edge_pts = self._measure_microwave_closed_edge(scene, hinge)
                if edge_pts > 80:
                    self.verify_goal(
                        goal,
                        True,
                        diagnosis="already_closed",
                        edge_points=edge_pts,
                        standalone=True,
                    )
                    return
                raise SolverBlocked(
                    "microwave door angle unresolved (occluded or ambiguous state)",
                    category="insufficient_evidence",
                    alternatives=("rescan", "observe"),
                    evidence={"edge_points": edge_pts},
                ) from None
        else:
            fixture = self.fixtures[target_role]

        if self.stationary_mugs:
            self.refresh("check bystanders before door sweep")
            self._check_explicit_protections(stage="before_door_sweep")
            scene = Scene(self.frame)
            angle = door.door_angle(scene, fixture)
            for role in self.stationary_mugs:
                _, other = self._bind_mug_by_role(scene, role)
                _check_door_clearance(bot, scene, fixture, other, angle)
        self.invalidate_role(
            target_role,
            reason="hinged_door_close",
            clear_binding=False,
            preserve_containment=True,
        )
        door.close_door(bot, fixture)
        self.refresh("withdraw from door")
        seen = Scene(self.frame)
        edge_pts = self._measure_microwave_closed_edge(seen, fixture.hinge)
        self.verify_goal(goal, bool(edge_pts > 80), edge_points=edge_pts, standalone=standalone)

    def _execute_rotary_dial_activate(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        bot = self.bot
        scene = Scene(self.frame)
        stove = scene.stove(before_pull=self._before_drawer_pull)
        self.measure(goal.subject.role, "dial", stove.dial, 0.01)
        if not scene.lit(stove.burner):
            kitchen.activate(bot, stove)
        self.refresh("dial activated")
        seen = Scene(self.frame)
        try:
            yaw = seen.stove().yaw
        except Unresolved:
            yaw = seen.turned_bar_yaw(stove, before=scene)
        angle = (yaw - stove.yaw + np.pi / 2) % np.pi - np.pi / 2
        self.verify_goal(
            goal, bool((angle > 0.3 or scene.lit(stove.burner)) and seen.lit(stove.burner)), angle_rad=angle
        )

    def _execute_corridor_push(self, candidate: SkillCandidate) -> None:
        goal = candidate.primary_goal
        bot = self.bot
        scene = Scene(self.frame)
        plates = scene.plates()
        if len(plates) != 1:
            raise SolverBlocked("unbound plate", category="insufficient_evidence", alternatives=("rescan",))
        start = plates[0].xy
        started = bot.steps
        try:
            target_xy = push_along_corridor(
                bot, scene, state_machine=self.contact_state,
                follow_contact=any(g.key != goal.key for g in self.remaining()),
            )
            end = plate_center(bot)
        except Unresolved as exc:
            if bot.steps == started:
                raise
            # A nominally open gripper may still be pressing on the dish.
            # A generic rescan/hold must not continue an interrupted push.
            raise SolverBlocked(
                str(exc),
                category="motion_stalled",
                evidence={
                    "recoverable": False,
                    "contact_phase": self.contact_state.phase.value,
                    "secondary_view": self.contact_state.last_secondary_view,
                },
            ) from exc
        delta = end - start
        if self.contact_state.phase is ContactPhase.CONTACT_ADVANCING:
            self.contact_state.transition(ContactPhase.EMPTY_HAND, step=bot.steps,
                                          reason="push_withdrawn_and_reobserved",
                                          evidence={"retreated": True, "reobserved": True})
        self.verify_goal(
            goal,
            bool(delta @ (target_xy - start) > 0 and np.linalg.norm(end - target_xy) < 0.06),
            displacement=delta,
            residual=end - target_xy,
            observed_at=bot.steps,
        )
        self.refresh("push complete")

    # ------------------------------------------------------------------
    # Constraint-driven dispatch & backtracking loop
    # ------------------------------------------------------------------

    def _execute_generic_block_transfer(self, candidate: SkillCandidate) -> None:
        """Cross-platform (MuJoCo / ManiSkill 3 / Panda / IIWA / UR5e) block transfer via shared component."""
        from .calibration import execute_mobile_transfer, execute_shared_block_transfer

        goal = candidate.primary_goal
        if self.capability.supports("mobile_base"):
            ok = execute_mobile_transfer(self.bot)
            evidence = dict(verdict=True if ok else None, camera="mobile_rgbd",
                            diagnosis="confirmed" if ok else "mobile_transfer_unresolved")
        elif hasattr(self.bot, "drive") and hasattr(self.bot, "hold_arm"):
            evidence = execute_shared_block_transfer(
                self.bot,
                self.frame,
                guide=self.bot.guide if goal.target.role=="square_socket" else None,
                target_zone=self.bot.target_zone,
                half_height=self.bot.half_height,
                settle_ticks=getattr(self.bot, "settle_ticks", 10),
                target_radius=getattr(self.bot, "target_radius", 0.03),
            )
        elif hasattr(self.bot, "execute_block_transfer"):
            evidence = self.bot.execute_block_transfer(goal, self.frame)
        else:
            raise SolverBlocked(
                "embodiment bot does not expose generic block transfer primitives",
                category="capability_missing",
            )
        self.frame = self.bot.observe()
        self.frame_step = self.bot.steps
        self.verify_goal(
            goal,
            evidence.get("verdict"),
            diagnosis=evidence.get("diagnosis"),
            evidence_source=evidence.get("camera", "bench"),
            **{k: v for k, v in evidence.items() if k not in ("verdict", "diagnosis")},
        )

    def _execute_dual_arm_handover(self, candidate: SkillCandidate) -> None:
        """Cross-platform dual-arm handover via shared component (un-clamped visual/drift + multi-cue support)."""
        from .calibration import execute_shared_dual_arm_handover

        goal = candidate.primary_goal
        if hasattr(self.bot, "drive") and hasattr(self.bot, "hold_arm"):
            evidence = execute_shared_dual_arm_handover(
                self.bot,
                self.frame,
                handover_zone=self.bot.handover_zone,
                half_height=self.bot.half_height,
                settle_ticks=getattr(self.bot, "settle_ticks", 10),
                receiver_approach_offset=getattr(self.bot, "receiver_approach_offset", None),
                spoof_receiver_aperture=getattr(self.bot, "spoof_receiver_aperture", None),
                drop_primary_probe_frame=bool(getattr(self.bot, "drop_primary_probe_frame", False)),
                drop_receiver_probe_frame=bool(getattr(self.bot, "_drop_receiver_probe_frame", False)),
                receiver_loose_grip=bool(getattr(self.bot, "receiver_loose_grip", False)),
                receiver_probe_stroke_limit_m=getattr(
                    self.bot, "receiver_probe_stroke_limit_m", None
                ),
            )
        elif hasattr(self.bot, "execute_dual_arm_handover"):
            evidence = self.bot.execute_dual_arm_handover(goal, self.frame)
        else:
            raise SolverBlocked(
                "embodiment bot does not expose dual_arm_handover primitives",
                category="capability_missing",
            )
        self.frame = self.bot.observe()
        self.frame_step = self.bot.steps
        self.verify_goal(
            goal,
            evidence.get("verdict"),
            diagnosis=evidence.get("diagnosis"),
            evidence_source=evidence.get("camera", "bench"),
            **{k: v for k, v in evidence.items() if k not in ("verdict", "diagnosis")},
        )

    def _dispatch_skill(self, candidate: SkillCandidate) -> None:
        handlers = {
            "package_transfer": self._execute_package_transfer,
            "package_tilted_transfer": self._execute_package_tilted_transfer,
            "rim_transfer": self._execute_rim_transfer,
            "mug_rim_transfer": self._execute_mug_rim_transfer,
            "mug_handle_transfer": self._execute_mug_handle_transfer,
            "pot_handle_transfer": self._execute_pot_handle_transfer,
            "bottle_neck_transfer": self._execute_bottle_neck_transfer,
            "edge_slot_insertion": self._execute_edge_slot_insertion,
            "handle_cavity_insertion": self._execute_handle_cavity_insertion,
            "prismatic_drawer_open": self._execute_prismatic_drawer_open,
            "prismatic_drawer_close": self._execute_prismatic_drawer_close,
            "hinged_door_close": self._execute_hinged_door_close,
            "rotary_dial_activate": self._execute_rotary_dial_activate,
            "corridor_push": self._execute_corridor_push,
            "generic_block_transfer": self._execute_generic_block_transfer,
            "guided_block_insertion": self._execute_generic_block_transfer,
            "dual_arm_handover": self._execute_dual_arm_handover,
        }
        fn = handlers.get(candidate.skill.name)
        if fn is None:
            raise SolverBlocked(
                f"no executor registered for skill {candidate.skill.name}",
                category="capability_missing",
            )
        try:
            contract = candidate.execution_contract(self.capability)
        except ValueError as exc:
            raise SolverBlocked(str(exc), category="capability_missing") from exc
        start = self.bot.steps
        if self.bot.limit - start < contract["min_remaining_ticks"]:
            raise SolverBlocked("insufficient skill budget", category="budget_exhausted")
        self.bot.event("skill_entry", skill=candidate.skill.name, contract=contract,
                       position=self.bot.p, remaining=self.bot.limit - start)
        effects = {}
        reason = None
        try:
            self._payload_radius = None
            if candidate.skill.name == "mug_rim_transfer":
                self._payload_radius = .155
            elif candidate.primary_goal.relation in ("right_of", "left_of"):
                if candidate.primary_goal.subject.role in ("chocolate_pudding", "butter"):
                    self._payload_radius = .09
            fn(candidate)
            effects = candidate.fresh_effects(
                self.scene.facts, self.completed, start=start, stop=self.bot.steps
            )
            if not effects:
                raise SolverBlocked(
                    "skill returned without a current effect witness",
                    category="insufficient_evidence", evidence={"recoverable": False},
                )
        except (Blocked, SolverBlocked, Unresolved, ReleaseUnconfirmed) as exc:
            reason = str(exc)
            raise
        finally:
            self._payload_radius = None
            self._pinch_envelope = None
            self.bot.event("skill_exit", skill=candidate.skill.name, position=self.bot.p,
                           elapsed_ticks=self.bot.steps - start, remaining=self.bot.limit - self.bot.steps,
                           witnesses=effects, stop_reason=reason)

    def advance(self, pending: list[GoalSpec]) -> None:
        if self.bot.limit - self.bot.steps < _MIN_SKILL_TICKS:
            raise SolverBlocked("insufficient step budget", category="budget_exhausted")
        scene_hints = self._compute_scene_hints(pending)
        decision = self.registry.select_candidates(
            pending,
            set(self.completed),
            self.goal,
            self.capability,
            scene_hints=scene_hints,
            successor_lookahead=self.successor_lookahead,
            rank_whole_layout=self.rank_whole_layout,
        )
        if decision is None:
            raise SolverBlocked(
                "no feasible skill candidate for remaining goals",
                category="capability_missing",
                evidence={"pending": [g.key for g in pending]},
            )
        self.bot.event("candidate_ranking", **decision.to_event())

        # Try top-ranked candidate, backtracking across ranked alternatives if a
        # geometric/pre-contact conflict occurs before irreversible state change.
        last_error: SolverBlocked | None = None
        for idx, cand in enumerate(decision.ranked):
            steps_before = self.bot.steps
            self.bot.event(
                "skill",
                skill=cand.skill.name,
                requires=cand.skill.preconditions,
                propose=cand.skill.propose,
                effects=cand.skill.effects,
                predict=[g.key for g in cand.goals],
                execute=cand.skill.name,
                check=cand.skill.postcondition_check,
                allowed_contacts=list(cand.skill.allowed_contacts),
                successor_constraints=cand.successor_constraints,
                remaining=self.bot.limit - self.bot.steps,
                attempt_rank=idx,
            )
            try:
                if cand.primary_goal.condition is not None:
                    if not self._eval_goal_condition(cand.primary_goal.condition):
                        deps = (cand.primary_goal.subject.label,)
                        self.scene.record_skipped(cand.primary_goal.key, deps, self.bot.steps)
                        self.skipped[cand.primary_goal.key] = self.bot.steps
                        self.bot.event("condition_skipped", goal=cand.primary_goal.key)
                        return
                self._non_payload_open_step = -1
                try:
                    self._dispatch_skill(cand)
                except (Blocked, SolverBlocked, Unresolved, ReleaseUnconfirmed):
                    # An open command followed by an interrupted retreat is not
                    # evidence that the payload is back at its original source.
                    # Ignore non-payload fixture opens (e.g. door sweep before pick).
                    last_open = int(getattr(self.bot, "last_open_step", -1))
                    non_payload_open = int(getattr(self, "_non_payload_open_step", -1))
                    if (cand.primary_goal.verb == "place"
                            and last_open > steps_before
                            and last_open > non_payload_open
                            and not any(g.key in self.completed for g in cand.goals)):
                        self.release_unknown = cand.primary_goal.key
                        if self.contact_state.phase is not ContactPhase.OPEN_UNCONFIRMED:
                            self.contact_state.transition(
                                ContactPhase.OPEN_UNCONFIRMED,
                                step=int(self.bot.steps),
                                reason="interrupted_after_open",
                                target_role=cand.primary_goal.subject.role,
                            )
                    raise
                self._clear_obstructed_view()
                if self._explicit_protected_roles() and self.frame_step < self.bot.steps:
                    self.refresh("protection at skill exit")
                self._check_explicit_protections(stage=f"after:{cand.skill.name}")
                return
            except SolverBlocked as exc:
                last_error = exc
                # Only a pre-motion observation fault may resume at this decision.
                key = cand.primary_goal.key
                rdec = select_recovery_decision(
                    reason=str(exc),
                    category=exc.category,
                    barrier=self.recovery_barrier(),
                    recoverable=exc.evidence.get("recoverable") is not False,
                    digest=exc.digest,
                    seen_digests=set(),
                    steps_before=steps_before,
                    steps_now=self.bot.steps,
                    remaining_ticks=int(self.bot.limit - self.bot.steps),
                    completed_keys=tuple(self.completed),
                    historical_losses=tuple(self.protection_losses),
                    observation_retry_available=not self.local_only and key not in self.observation_retries,
                    deterministic_resolve_available=bool(
                        not self.local_only and key not in self.observation_retries
                        and self.bot.steps == steps_before and exc.evidence.get("missing")
                    ),
                    has_alternative_candidate=not self.local_only and idx + 1 < len(decision.ranked),
                    allow_model_recovery=False,
                    author_channel_available=self.author_channel_available,
                    alternatives=exc.alternatives,
                )
                self.bot.event("recovery_decision", **rdec.to_event())
                if rdec.layer in (RecoveryLayer.LOCAL_ADJUST, RecoveryLayer.REMEASURE_AND_RESOLVE):
                    self.observation_retries.add(key)
                    self.refresh("reacquire before dispatch")
                    if rdec.layer is RecoveryLayer.REMEASURE_AND_RESOLVE:
                        observed = groceries.detect(self.frame)
                        if not all(name in observed for name in exc.evidence["missing"]):
                            raise SolverBlocked("package still unobserved", category="insufficient_evidence",
                                                evidence={"recoverable": False}) from exc
                    self.bot.event("resume_stage", goal=key, retained=dict(self.completed),
                                   observed_at=self.frame_step, ticks=0)
                    return
                if rdec.layer is RecoveryLayer.SAFE_STOP:
                    raise
                # Only backtrack automatically if no robot motion was issued yet and another alternative exists
                if rdec.layer is RecoveryLayer.CHANGE_METHOD_OR_ORDER and idx + 1 < len(decision.ranked):
                    nxt = decision.ranked[idx + 1]
                    self.bot.event(
                        "backtrack",
                        failed_skill=cand.skill.name,
                        failed_goal=cand.primary_goal.key,
                        reason=str(exc),
                        category=exc.category,
                        next_skill=nxt.skill.name,
                        next_goal=nxt.primary_goal.key,
                        same_goal=([g.key for g in cand.goals] == [g.key for g in nxt.goals]),
                    )
                    continue
                raise
        if last_error is not None:
            raise last_error

    def execute(self) -> None:
        if self.protection_losses or self.protection_gap or self.scene.has_loss():
            raise SolverBlocked("prior protection loss", category="protection_violated")
        self._check_explicit_protections(stage="before_execution")
        max_iters = max(1, len(self.goal.goals) * 2 + 2)
        for _ in range(max_iters):
            pending = self.remaining()
            if not pending:
                break
            self._check_retained_mugs("before_successor")
            self.advance(pending)
        self._check_retained_mugs("before_completion")
        if self.masked_neighbors:
            raise SolverBlocked("unresolved hidden cup", category="insufficient_evidence")
        if self.remaining():
            raise SolverBlocked(
                "unresolved remaining goals",
                category="search_exhausted",
                evidence={"pending": [g.key for g in self.remaining()]},
            )


def solve_v5(
    bot,
    instruction: str,
    author,
    *,
    lesson: RimRule | None = None,
    capability: EmbodimentCapability | None = None,
    registry: SkillRegistry | None = None,
    require_explicit_park: bool = False,
    allow_model_recovery: bool = True,
    defer_rim_clearance_to_backtrack: bool = False,
    defer_package_clearance_to_backtrack: bool = False,
    landing_mode: str = "cond",
    successor_lookahead: bool = True,
    ranking_mode: str | None = None,
    rank_whole_layout: bool = False,
    local_only: bool = False,
    author_channel_available: bool = True,
) -> bool:
    """Stage 5 execution loop: 1 opening call + at most 2 bounded feedback recovery calls."""
    cap = capability or resolve_bot_capability(bot)
    reg = registry or default_skill_registry()
    frame = bot.observe()
    if _missing_depth(frame):
        bot.event("depth_missing", reason="opening view", retained={})
        frame = bot.observe()
        if _missing_depth(frame):
            bot.event("stop_before_author", reason="opening_depth_unavailable", reads=2)
            return False
        bot.event("depth_reacquired", reason="opening view", observed_at=bot.steps)
    session: SolverV5 | None = None
    reason = ""
    failure_category = ""
    alternatives: tuple[str, ...] = ()
    failure_evidence: dict[str, Any] = {}
    seen_digests: set[str] = set()
    allow_model_recovery = allow_model_recovery and not local_only
    max_turns = 3 if allow_model_recovery else 1
    # A recovery-only author's opening is local and consumes no online allowance.
    if hasattr(author, "max_attempts"):
        max_turns = min(max_turns, author.max_attempts + int(getattr(author, "recovery_only", False)))
    attempts_used = 0

    from .author_backend import (
        AuthorAttemptError,
        AuthorTimeoutError,
        sanitize_diagnostic,
    )

    prev_callback = getattr(author, "attempt_callback", None)
    prior_monitor = getattr(bot, "after_control", None)
    has_builtin_attempt_journal = hasattr(author, "attempt_callback")
    if has_builtin_attempt_journal:
        def _forward_attempt(rec: dict[str, Any]) -> None:
            bot.event("author_attempt", **rec)
            if prev_callback is not None:
                prev_callback(rec)

        author.attempt_callback = _forward_attempt

    try:
        for turn_id in range(max_turns):
            if attempts_used >= max_turns:
                bot.event("stop_budget_exhausted", attempts_used=attempts_used, max_attempts=max_turns)
                return False
            prompt = PROMPT_V5 if session is None else RECOVERY_PROMPT_V5
            request = public_request(
                instruction,
                bot,
                turn_id,
                session.completed if session else {},
                reason,
                prompt,
                capability=cap,
            )
            if session is not None or turn_id > 0:
                request["failure_category"] = failure_category
                request["alternatives"] = list(alternatives)
                request["failure_evidence"] = dict(failure_evidence)
                if session is not None:
                    request["remaining_goals"] = [g.key for g in session.remaining()]
                elif failure_evidence.get("conflict_report"):
                    request["conflict_report"] = dict(failure_evidence["conflict_report"])

            attempts_used += 1
            local_attempt_id = f"local_t{turn_id}_a{attempts_used}"
            if not has_builtin_attempt_journal:
                bot.event(
                    "author_attempt",
                    attempt_id=local_attempt_id,
                    phase="queued",
                    status="queued",
                    turn=turn_id,
                    attempt_number=attempts_used,
                    author_mode=getattr(author, "author_mode", "custom"),
                    delivery_channel=getattr(author, "delivery_channel", "custom"),
                )
            try:
                author_reply = author(request, session.frame if session else frame)
            except (AuthorTimeoutError, AuthorAttemptError, TimeoutError, RuntimeError) as exc:
                rec = getattr(exc, "attempt_record", None)
                safe_msg = sanitize_diagnostic(str(exc))
                if not has_builtin_attempt_journal:
                    bot.event(
                        "author_attempt",
                        attempt_id=local_attempt_id,
                        phase="finished",
                        status="timed_out" if isinstance(exc, TimeoutError) else "failed",
                        turn=turn_id,
                        attempt_number=attempts_used,
                        timed_out=isinstance(exc, TimeoutError),
                        delivery_uncertain=isinstance(exc, TimeoutError),
                        usage=None,
                        usage_status="missing",
                        usage_unknown=True,
                        audit_evidence_complete=False,
                        zero_violation_certified=False,
                        sanitized_error=safe_msg,
                    )
                bot.event(
                    "author_error",
                    turn=turn_id,
                    attempts_used=attempts_used,
                    max_attempts=max_turns,
                    timed_out=bool(isinstance(exc, TimeoutError) or getattr(exc, "timed_out", False)),
                    rate_limited=bool(getattr(exc, "rate_limited", False)),
                    delivery_uncertain=bool(
                        isinstance(exc, TimeoutError) or getattr(exc, "delivery_uncertain", True)
                    ),
                    audit_missing=bool(getattr(exc, "audit_missing", False)),
                    isolation_violation=bool(getattr(exc, "isolation_violation", False)),
                    sanitized_error=safe_msg,
                    attempt_id=rec.get("attempt_id") if isinstance(rec, dict) else None,
                )
                # Do NOT blindly retry failed/timed-out/delivery-uncertain model requests!
                bot.event("stop_author_error", turn=turn_id, attempts_used=attempts_used, reason=safe_msg)
                return False

            if isinstance(author_reply, tuple) and len(author_reply) == 2:
                code, meta = author_reply
            else:
                code, meta = author_reply, {}
            if not has_builtin_attempt_journal:
                bot.event(
                    "author_attempt",
                    attempt_id=local_attempt_id,
                    phase="finished",
                    status="succeeded",
                    turn=turn_id,
                    attempt_number=attempts_used,
                    author_mode=meta.get("author_mode", getattr(author, "author_mode", "custom")),
                    delivery_channel=meta.get("delivery_channel", getattr(author, "delivery_channel", "custom")),
                    usage=meta.get("usage") or None,
                    usage_status="recorded" if meta.get("usage") else "missing",
                    usage_unknown=not bool(meta.get("usage")),
                )
            bot.event("proposal", **request, code=code, author_meta=meta)

            try:
                if session is None:
                    ver = verify_program(code, instruction, skill_checker=reg, capability=cap)
                    bot.event("verification", **ver.to_dict())
                    if not ver.ok_to_execute or ver.plan is None:
                        non_recoverable = ver.skill_status == "missing_skill" or ver.error_category in (
                            "missing_skill",
                            "unresolvable_binding",
                            "unsupported_action",
                            "contradiction",
                        )
                        cat = (
                            ver.error_category or ("missing_skill" if ver.skill_status == "missing_skill" else "invalid_program")
                            if non_recoverable
                            else "semantic_conflict"
                        )
                        alts: tuple[str, ...] = () if non_recoverable else ("revise_program",)
                        raise SolverBlocked(
                            ver.summary_error(),
                            category=cat,
                            alternatives=alts,
                            evidence={
                                "skill_status": ver.skill_status,
                                "error_category": ver.error_category,
                                "resolution": ver.resolution,
                                "conflict_report": ver.conflict_report,
                                "permission_errors": list(ver.permission_errors),
                                "coverage_errors": list(ver.coverage_errors),
                                "missing_skills": list(ver.missing_skills),
                                "recoverable": not non_recoverable,
                            },
                        )
                    plan = ver.plan
                    bot.event("program", **plan.to_dict())
                    session = SolverV5(
                        bot,
                        plan,
                        frame,
                        lesson=lesson,
                        registry=reg,
                        capability=cap,
                        require_explicit_park=require_explicit_park,
                        defer_rim_clearance_to_backtrack=defer_rim_clearance_to_backtrack,
                        defer_package_clearance_to_backtrack=defer_package_clearance_to_backtrack,
                        landing_mode=landing_mode,
                        successor_lookahead=successor_lookahead,
                        local_only=local_only,
                        ranking_mode=ranking_mode or ("successor_aware" if successor_lookahead else "current_only"),
                        rank_whole_layout=rank_whole_layout,
                        author_channel_available=author_channel_available,
                    )
                    session.check_opening_protection()
                    if session.protected_baselines and hasattr(bot, "after_control"):
                        def monitor():
                            session.monitor_control()
                            if prior_monitor is not None:
                                prior_monitor()
                        bot.after_control = monitor
                    # Open gripper briefly at episode start unless starting directly with open-bin package pickup or non-LIBERO bench
                    first_target = plan.goals[0].target.role if plan.goals[0].target else ""
                    first_verb = plan.goals[0].verb
                    if (
                        hasattr(bot, "open")
                        and first_target not in ("basket", "target_zone", "secondary_arm")
                        and first_verb not in ("turn_on", "handover")
                    ):
                        opening_ticks = 5
                        if bot.limit - bot.steps < opening_ticks + _MIN_SKILL_TICKS:
                            raise SolverBlocked("insufficient opening budget", category="budget_exhausted")
                        bot.open(opening_ticks)
                else:
                    ver = verify_program(
                        code,
                        instruction,
                        skill_checker=reg,
                        capability=cap,
                        completed=session.completed,
                        is_recovery=True,
                    )
                    bot.event("recovery_verification", **ver.to_dict())
                    if not ver.ok_to_execute or ver.plan is None:
                        raise SolverBlocked(
                            f"invalid recovery program: {ver.summary_error()}",
                            category="invalid_recovery",
                            alternatives=(),
                        )
                    new_plan = ver.plan
                    if not set(new_plan.protect).issubset(session.goal.protect):
                        raise SolverBlocked("cannot establish a new baseline after motion",
                                            category="invalid_recovery")
                    # Apply observation/rescan directives AND update session frames & stale bindings!
                    for cam in new_plan.observe_cameras:
                        obs_frame = bot.observe(cam)
                        session.aux_frames[cam] = obs_frame
                        if cam == "agentview":
                            session.frame = obs_frame
                            session.frame_step = bot.steps
                        valid_px = 0
                        if hasattr(obs_frame, "xyz"):
                            pts = obs_frame.xyz.reshape(-1, 3)
                            valid_px = int(np.count_nonzero(np.linalg.norm(pts, axis=1) > 1e-4))
                        bot.event(
                            "recovery_observe_updated",
                            camera=cam,
                            step=bot.steps,
                            valid_depth_pixels=valid_px,
                        )
                    if new_plan.rescan_ticks is not None:
                        session._check_retained_mugs("before_rescan")
                        if bot.limit - bot.steps < new_plan.rescan_ticks + _MIN_SKILL_TICKS:
                            raise SolverBlocked("insufficient rescan budget", category="budget_exhausted")
                        bot.hold(new_plan.rescan_ticks)
                        session.refresh("model rescan")
                        # Invalidate stale bindings for pending goals so retry re-binds from fresh RGB-D
                        for g in session.remaining():
                            session.invalidate_role(g.subject.label, reason="model_rescan")
                        bot.event(
                            "recovery_rescan_updated",
                            ticks=new_plan.rescan_ticks,
                            frame_step=session.frame_step,
                        )
                    # Merge recovery directives & remaining goals while preserving completed goals!
                    done_goals = tuple(
                        g for g in session.goal.goals
                        if g.key in session.completed or g.legacy_key in session.completed
                    )
                    merged_goals = done_goals + tuple(
                        g for g in new_plan.goals if g.key not in {d.key for d in done_goals}
                    )
                    session.goal = ProgramPlan(
                        instruction=new_plan.instruction,
                        goals=merged_goals,
                        ordered=new_plan.ordered,
                        causal_edges=tuple(dict.fromkeys((*session.goal.causal_edges, *new_plan.causal_edges))),
                        directives=new_plan.directives,
                        clearance_m=max(session.goal.clearance_m, new_plan.clearance_m),
                        preferred_order=new_plan.preferred_order or session.goal.preferred_order,
                        avoid_sides={**session.goal.avoid_sides, **new_plan.avoid_sides},
                        grasp_sides={**session.goal.grasp_sides, **new_plan.grasp_sides},
                        approaches={**session.goal.approaches, **new_plan.approaches},
                        park_roles=tuple(dict.fromkeys((*session.goal.park_roles, *new_plan.park_roles))),
                        rescan_ticks=new_plan.rescan_ticks,
                        observe_cameras=new_plan.observe_cameras,
                        protect=tuple(dict.fromkeys((*session.goal.protect, *new_plan.protect))),
                        is_recovery=True,
                    )
                    bot.event(
                        "recovery_plan_applied",
                        directives=[d.to_dict() for d in new_plan.directives],
                        remaining_goals=[g.key for g in new_plan.goals],
                        preserved_completed=dict(session.completed),
                    )

                session.execute()
                bot.event("stop", completed=session.completed)
                return True
            except (Blocked, SolverBlocked, Unresolved, ReleaseUnconfirmed) as exc:
                if isinstance(exc, SolverBlocked):
                    reason = str(exc)
                    failure_category = exc.category
                    alternatives = exc.alternatives
                    failure_evidence = exc.evidence
                    digest = exc.digest
                else:
                    reason = str(exc)
                    failure_category = "insufficient_evidence"
                    alternatives = ("rescan", "observe")
                    failure_evidence = {}
                    digest = hashlib.sha256(f"unresolved:{reason}".encode()).hexdigest()[:16]

                bot.event(
                    "blocked",
                    reason=reason,
                    category=failure_category,
                    alternatives=list(alternatives),
                    evidence=failure_evidence,
                    digest=digest,
                )
                barrier = session.recovery_barrier() if session else None
                rdec = select_recovery_decision(
                    reason=reason,
                    category=failure_category,
                    barrier=barrier,
                    recoverable=failure_evidence.get("recoverable") is not False,
                    digest=digest,
                    seen_digests=seen_digests,
                    steps_before=bot.steps - 1 if session else bot.steps,
                    steps_now=bot.steps,
                    remaining_ticks=int(bot.limit - bot.steps),
                    completed_keys=tuple(session.completed) if session else (),
                    historical_losses=tuple(session.protection_losses) if session else (),
                    allow_model_recovery=allow_model_recovery,
                    author_channel_available=author_channel_available,
                    alternatives=alternatives,
                )
                recovery_event = rdec.to_event()
                if rdec.layer is RecoveryLayer.MODEL_PATCH and getattr(author, "author_mode", None) == "rule":
                    recovery_event.update(layer="remeasure_and_resolve", action="bounded_rule_rescan")
                bot.event("recovery_decision", **recovery_event)
                if session and barrier:
                    bot.event("stop_recovery_barrier", reason=barrier, completed=dict(session.completed),
                              lost=dict(session.protection_losses), unresolved=session.release_unknown)
                    return False
                # Stop cleanly on repeated failure with unchanged evidence, no recovery allowed, or terminal block
                if rdec.layer is RecoveryLayer.SAFE_STOP:
                    bot.event("stop_repeat_or_terminal", reason=reason, digest=digest)
                    return False
                seen_digests.add(digest)
                if session is not None and turn_id + 1 < max_turns and session.frame_step < bot.steps:
                    # Refresh before constructing a recovery request. Its image
                    # must not describe a payload that has since moved.
                    try:
                        session.refresh("post-action recovery evidence")
                    except SolverBlocked as fault:
                        bot.event("stop_recovery_barrier", reason=fault.category)
                        return False
        return False
    finally:
        if hasattr(bot, "after_control"):
            bot.after_control = prior_monitor
        if has_builtin_attempt_journal:
            author.attempt_callback = prev_callback
