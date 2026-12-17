"""Managed grasp and placement with public evidence checked at dependencies."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.ndimage import label as connected_components

from cap_harness.artifacts import atomic_json
from cap_harness.contracts import ArmCommand, Pose, RobotAction
from cap_harness.registry import SHARED_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.runtime import ProgramExecutor

from .calibration import calibrated_for
from .evidence import AttachmentHandoff, Requirement, candidate_ticks, choose_mode, depth_patch_offset, point_bounds
from .evidence import predicted_total, visible_surface_fraction
from .release import Manifest, matching_pairs, read_json
from .stages import GRASP, PLACE
from .task import Scene, StageGraph, task_declaration

PUBLIC_NAMES = SHARED_PUBLIC_TOOL_NAMES | {
    "vericap_grasp", "vericap_place", "vericap_point_bounds",
}
SUPPORT_TOLERANCE_M = 0.025


@dataclass(frozen=True)
class GeometryWitness:
    low: tuple[float, ...]
    center: tuple[float, ...]
    high: tuple[float, ...]
    frame: str
    point_count: int
    evidence_ref: str

    def trace_summary(self) -> dict:
        return {**asdict(self), "units": "m", "quantiles": (0.05, 0.5, 0.95)}


def geometry_witness(cloud, evidence_ref: str) -> GeometryWitness | None:
    bounds = point_bounds(cloud)
    if bounds is None:
        return None
    low, center, high = (tuple(float(x) for x in value) for value in bounds)
    return GeometryWitness(low, center, high, cloud.frame, len(cloud.points), evidence_ref)


def changed_from(current: GeometryWitness | None, before: GeometryWitness | None) -> bool | None:
    if current is None or before is None or current.frame != before.frame:
        return None
    # The visible center shifts upward on a fully seen cube and downward
    # when its top becomes occluded. Use the lower edge as the z reference.
    current_anchor = (*current.center[:2], current.low[2])
    before_anchor = (*before.center[:2], before.low[2])
    distance = np.linalg.norm(np.subtract(current_anchor, before_anchor))
    if distance <= SUPPORT_TOLERANCE_M - 0.005:
        return False
    if distance > SUPPORT_TOLERANCE_M + 0.005:
        return True
    return None


def basket_placement(
    can: GeometryWitness, basket: GeometryWitness, initial: GeometryWitness,
) -> bool | None:
    """Use visible bounds to distinguish clear exterior from uncertain containment."""
    if len({can.frame, basket.frame, initial.frame}) != 1:
        return None
    outside = max(
        max(can.low[axis] - basket.high[axis], basket.low[axis] - can.high[axis])
        for axis in (0, 1)
    )
    if outside > 0.03:
        return False
    if can.point_count < 0.45 * initial.point_count:
        return None
    margin = min(
        min(can.low[axis] - basket.low[axis], basket.high[axis] - can.high[axis])
        for axis in (0, 1)
    )
    if margin >= 0.01 and basket.low[2] <= can.low[2] <= can.high[2] <= basket.high[2]:
        return True
    return None


def verified_wrist_containment(can, basket, initial, external_can, reference_basket) -> bool | None:
    """Require another view of the target plus a consistent receiver footprint."""
    wrist_placed = basket_placement(can, basket, initial)
    if wrist_placed is not True:
        return wrist_placed
    if external_can is None or external_can.frame != can.frame or reference_basket.frame != basket.frame:
        return None
    if np.linalg.norm(np.subtract(external_can.center, can.center)) > .075:
        return None
    for axis in (0, 1):
        if max(reference_basket.low[axis], basket.low[axis]) >= min(reference_basket.high[axis], basket.high[axis]):
            return None
        if not basket.low[axis] -.008 <= external_can.center[axis] <= basket.high[axis] + .008:
            return None
    return True


class ManagedSession:
    def __init__(
        self, manifest: Manifest, recorder, *, max_steps: int, clock=None, audit_boundary=None,
    ) -> None:
        self.manifest = manifest
        self.corrected = manifest.execution_profile in {"stage3", "stage4"}
        self.scene = Scene(**task_declaration(manifest.scope)["policy"])
        self.recorder = recorder
        self.max_steps = max_steps
        self.clock = clock or (lambda: recorder.step_count)
        self.audit_boundary = audit_boundary or (lambda _name, _step: None)
        self.handoff = None
        self.start = None
        self.keeper = None
        self.keeper_patch = None
        self.destination = None
        self.controlled = False
        self.caller = None
        self.contract = None
        self.flow = StageGraph()
        self.attachment = ("holding", self.scene.target)
        self.protection = ("preserved", self.scene.protected)
        self.events = []
        self.observed = {}
        self.observed_tick = None
        self.receipt = {
            "scope": manifest.scope, "manifest": asdict(manifest), "protocol": "pick-place-v3",
            "mode": None, "caller": None, "holding": None, "stage_protected": None, "episode_protected": None,
            "placed": None, "ticks": None, "handoff": None, "terminal": None,
            "stages": self.events,
        }
        pool = read_json(Path(manifest.pairs_file)) if manifest.pairs_file else {}
        self.pool = {
            "pairs": [
                pair for pair in pool.get("pairs", [])
                if all("layout_id" in row and row.get("protocol") == self.receipt["protocol"] for row in pair)
            ],
            "calibration": pool.get("calibration", {}),
        }

    def executor(self, tools: ToolRegistry) -> ProgramExecutor:
        for name, function, layer in (
            ("vericap_grasp", self.grasp, "vericap_stage"),
            ("vericap_place", self.place, "vericap_stage"),
            ("vericap_point_bounds", geometry_witness, "vericap_geometry"),
        ):
            tools.add(name, function, layer=layer, capability="vericap", public=True)
        executor = ProgramExecutor(tools, recorder=self.recorder, before_motion=self.before_motion)
        self.tools = executor.public_namespace()
        self.grasp_stage = executor.shared_stage(GRASP, "grasp")
        self.transit = executor.shared_stage(PLACE, "transit")
        return executor

    def before_motion(self, name: str) -> None:
        if not self.controlled or name not in {"move_to_pose", "move_to_joints"}:
            self._invalidate_attachment(name)

    def _invalidate_attachment(self, reason: str) -> None:
        if self.handoff is not None:
            self._event("attachment_expired", tool=reason)
        self.handoff = None
        self.flow.relations[self.attachment] = None

    def _event(self, kind: str, **fields) -> None:
        self.events.append({"event": kind, "step": self.clock(), **fields})

    def _reject(self, stage: str, reason: str, *, unknown: bool = True) -> dict:
        self._event("blocked", stage=stage, reason=reason, unknown=unknown)
        if self.recorder is not None:
            self.recorder.retain_diagnostics = True
        return {"ok": False, "reason": reason}

    def _call(self, name, *args, **kwargs):
        return self.tools[name](*args, **kwargs)

    def _wrist(self):
        return self._call("get_robot_state").end_effector_poses["primary"]

    def _find(self, label: str, *, held_near: Pose | None = None, cameras=None):
        tick = self.clock()
        if tick != self.observed_tick:
            self.observed.clear()
            self.observed_tick = tick
        if cameras is None:
            cameras = ("agentview", "robot0_eye_in_hand") if held_near is not None else ("agentview",)
        for camera in cameras:
            key = camera, label
            if key not in self.observed:
                result = self._call("localize_object", label, camera_name=camera)
                ref = f"step:{tick}/{camera}/{label}/event:{len(self.events)}"
                self.observed[key] = (
                    self._call("vericap_point_bounds", result.point_cloud, ref) if result.ok else None
                )
                if (self.corrected and self.keeper is None and label == self.scene.protected
                        and camera == "agentview" and self.observed[key] is not None):
                    frame = self._call("get_observation", camera).cameras[camera]
                    self.keeper_patch = result.point_cloud, frame
                if not result.ok:
                    self._event("observation_unknown", role=label, camera=camera,
                                reason=result.error.code.value if result.error else "empty")
            measured = self.observed[key]
            if measured is None:
                continue
            if held_near is not None and (
                measured.frame != held_near.frame
                or np.linalg.norm(np.subtract(measured.center, held_near.position)) > 0.14
            ):
                continue
            self._event("observed", role=label, camera=camera, evidence_ref=measured.evidence_ref,
                        frame=measured.frame, center_m=measured.center, point_count=measured.point_count)
            return measured
        return None

    def _protection(self, *, second_view=False) -> bool | None:
        if self.manifest.execution_profile == "stage4" and self.keeper_patch is not None:
            moved = self._protected_surface_moved(second_view)
        elif self.corrected and self.scene.protected.endswith("cube") and self.keeper_patch is not None:
            moved = self._cube_moved("agentview")
            if moved is None and second_view:
                moved = self._cube_moved("robot0_eye_in_hand")
            if moved is None and second_view and self.manifest.scope == "robosuite:cube_stack:0":
                moved = self._cube_moved("sideview")
        else:
            moved = changed_from(self._find(self.scene.protected), self.keeper)
        if moved is None and second_view and self.manifest.execution_profile != "stage4":
            if self.keeper_patch is not None:
                cloud, reference = self.keeper_patch
                current = self._call("get_observation", "agentview").cameras["agentview"]
                delta = depth_patch_offset(cloud, reference, current, np.array((1., 0., 0.)))
                if delta == 0.:
                    moved = False
            witness = (None if self.scene.protected.endswith("cube") else
                       self._find(self.scene.protected, cameras=("robot0_eye_in_hand",)))
            if (moved is None and witness is not None
                    and np.linalg.norm(np.subtract(witness.center, self.keeper.center)) <= .08):
                source_extent = np.subtract(self.keeper.high, self.keeper.low)
                view_extent = np.subtract(witness.high, witness.low)
                if np.all(view_extent >= .65 * source_extent):
                    moved = changed_from(witness, self.keeper)
        result = None if moved is None else not moved
        if self.receipt["episode_protected"] is not False:
            self.receipt["episode_protected"] = result
        self.flow.relations[self.protection] = self.receipt["episode_protected"]
        self._event("protection", verdict=result, role=self.scene.protected, window="boundary")
        return result

    def _protected_surface_moved(self, second_view):
        cloud, _ = self.keeper_patch
        cameras = ("agentview", "robot0_eye_in_hand") if second_view else ("agentview",)
        held = self._wrist().position if self.handoff is not None else None
        displaced = False
        for camera in cameras:
            current = self._call("get_observation", camera).cameras[camera]
            support, exposed = visible_surface_fraction(cloud, current, exclude_near=held)
            if support >= .55:
                return False
            result = self._call("localize_object", self.scene.protected, camera_name=camera,
                                near=self.keeper.center, near_radius_m=.08)
            if not result.ok:
                continue
            observed = geometry_witness(result.point_cloud, f"step:{self.clock()}/{camera}/protected")
            if observed is None or (held is not None and np.linalg.norm(observed.center - held) < .045):
                continue
            extent = np.subtract(observed.high, observed.low)
            if np.all(extent >= .55 * np.subtract(self.keeper.high, self.keeper.low)):
                moved = changed_from(observed, self.keeper)
                if moved is False:
                    return False
                displaced |= moved is True and exposed >= .55
        return True if displaced else None

    def _cube_moved(self, camera):
        """Match the protected cube's observed color before using its geometry."""
        template, _ = self.keeper_patch
        if template.colors is None:
            return None
        frame = self._call("get_observation", camera).cameras[camera]
        color = np.asarray(template.colors, dtype=float)
        signature = np.median(color / np.maximum(color.sum(axis=1, keepdims=True), 1e-6), axis=0)
        pixels = frame.rgb.astype(float)
        chroma = pixels / np.maximum(pixels.sum(axis=2, keepdims=True), 1e-6)
        mask = np.linalg.norm(chroma - signature, axis=2) < .10
        components, n = connected_components(mask)
        if n == 0:
            return None
        counts = np.bincount(components.ravel(), minlength=n+1)
        counts[0] = 0
        index = int(np.argmax(counts))
        if counts[index] < 40:
            return None
        cloud = self._call("mask_to_point_cloud", components == index, camera, target_frame=self.keeper.frame)
        seen = geometry_witness(cloud, f"step:{self.clock()}/{camera}/protected_color")
        if seen is None:
            return None
        extent = np.subtract(seen.high, seen.low)
        expected = np.subtract(self.keeper.high, self.keeper.low)
        if np.any(extent > 1.5 * expected) or np.any(extent < .55 * expected):
            return None
        verdict = changed_from(seen, self.keeper)
        self._event("protected_color_witness", camera=camera, role=self.scene.protected,
                    evidence_ref=seen.evidence_ref, points=seen.point_count, moved=verdict)
        return verdict

    def _candidate_poses(self, initial: Pose, measured: GeometryWitness) -> dict:
        _, y, center_z = measured.center
        x = self._localization_x
        z = measured.high[2] if self.scene.height_anchor == "top" else center_z
        depths = [z + depth for depth in self.scene.contact_depths_m]
        heights = self.scene.approach_heights_m
        return {
            mode: (
                Pose((x, y, z + above), initial.quaternion_wxyz, initial.frame),
                Pose((x, y, depth), initial.quaternion_wxyz, initial.frame),
            )
            for mode, above, depth in zip(("old", "new"), heights, depths, strict=True)
        }

    def _planned_ticks(self, path, joints=None) -> tuple[int | None, object, bool]:
        ticks, collision_aware = 0, True
        for goal in path:
            plan = self._call("plan_motion", goal, start_joints=joints)
            if not plan.ok or plan.trajectory is None:
                return None, joints, False
            trajectory = plan.trajectory
            # Waypoints are followed by controller convergence, plus a native
            # jaw operation outside the planned path.
            ticks += len(trajectory.joint_positions) + (28 if self.scene.embodiment == "robosuite" else 13)
            joints = trajectory.joint_positions[-1]
            collision_aware &= trajectory.collision_aware
        return ticks, joints, collision_aware

    def _preflight(self, poses: dict, start: GeometryWitness) -> dict:
        preflight = {}
        object_radius = 0.5 * float(np.linalg.norm(np.subtract(start.high[:2], start.low[:2])))
        protected_radius = 0.5 * float(
            np.linalg.norm(np.subtract(self.keeper.high[:2], self.keeper.low[:2]))
        )
        for index, (mode, (pre, contact)) in enumerate(poses.items()):
            total_rise = 0.0
            lifts = []
            for lift in self.scene.lifts_m[index]:
                total_rise += lift
                lifts.append(Pose(contact.position + (0, 0, total_rise), contact.quaternion_wxyz, contact.frame))
            goal = self._goal(self.destination)
            offset = contact.position[2] - start.low[2]
            lateral = np.subtract(start.center[:2], contact.position[:2])
            release = Pose(
                (goal[0] - lateral[0], goal[1] - lateral[1], goal[2] + offset + 0.012),
                contact.quaternion_wxyz, contact.frame,
            )
            grasp_ticks, joints, grasp_collision = self._planned_ticks((pre, contact, *lifts))
            clearance = float(np.linalg.norm(np.subtract(contact.position[:2], self.keeper.center[:2])))
            clearance -= object_radius + protected_radius
            suffix_ticks, suffix_collision = None, False
            if grasp_ticks is not None and clearance >= 0:
                path, retreat = self._placement_path(lifts[-1], release, self.destination)
                suffix_ticks, _, suffix_collision = self._planned_ticks((*path, retreat), joints)
            jaw_ticks = 30 if self.scene.embodiment == "robosuite" else 16
            preflight[mode] = None if suffix_ticks is None else {
                "grasp_ticks": grasp_ticks + jaw_ticks,
                "suffix_ticks": suffix_ticks + jaw_ticks + 10,
                "protected_clearance_m": clearance,
                "collision_aware": grasp_collision and suffix_collision,
            }
            self._event("preflight", mode=mode, clearance_m=clearance, grasp_ticks=grasp_ticks,
                        suffix_ticks=suffix_ticks, prediction=preflight[mode], target_relation=self.contract)
        return preflight

    def grasp(self, caller: str = "support", probe: str | None = None, *, caller_id: str | None = None) -> dict:
        if caller not in {"support", "table"} or not self.flow.ready("grasp") or caller_id == "":
            return self._reject("grasp", "caller_or_stage_invalid")
        self.contract = self.receipt["contract"] = caller
        self.caller = self.receipt["caller"] = caller_id or caller
        self.receipt["origin"] = (
            "constructed_probe" if probe else "constructed_contract" if caller == "table" else "native"
        )
        if probe:
            self._event("constructed_probe", name=probe)
        self.audit_boundary(f"initial:{caller}", self.clock())
        if not self._call("open_gripper").ok or not self._settle_open():
            return self._reject("grasp", "open_or_settle_failed")
        raw = self._call("localize_object", self.scene.target, camera_name="agentview")
        if not raw.ok:
            return self._reject("grasp", "target_unbound")
        self.start = self._call("vericap_point_bounds", raw.point_cloud, f"grasp-start:{self.clock()}")
        self._localization_x = float(np.quantile(raw.point_cloud.points[:, 0], self.scene.x_quantile))
        self.keeper = self._find(self.scene.protected)
        if self.start is None or self.keeper is None:
            return self._reject("grasp", "target_or_protection_unobserved")
        self.destination = self.keeper if self.scene.receiver == self.scene.protected else self._find(self.scene.receiver)
        if caller == "support" and self.destination is None:
            return self._reject("grasp", "receiver_unbound")
        poses = self._candidate_poses(self._wrist(), self.start)
        self.audit_boundary("decision", self.clock())
        start_step = self.clock()
        preflight = self._preflight(poses, self.start)
        reserve = 230 if caller == "support" else 170
        suffix_class = "table_surface" if caller == "table" else {
            "surface": "small_support_stack", "container": "basket_drop",
        }[self.scene.placement]
        requirement = Requirement(
            self.scene.max_error_m, True, self.max_steps - start_step, reserve,
            protected_role=self.scene.protected, target_relation=suffix_class,
        )
        if self.corrected:
            for prediction in preflight.values():
                if prediction is not None:
                    prediction.update(
                        candidate_ticks=candidate_ticks(prediction, requirement),
                        reserved_ticks=predicted_total(prediction, requirement),
                    )
        features = {
            "shape": self.scene.target, "observable": True, "contact_family": "vertical",
            "width_m": self.start.high[1] - self.start.low[1],
            "frame": self.start.frame,
            "grasp_contract": "/".join((
                self.scene.target, self.manifest.old_implementation, self.manifest.new_implementation,
                str(self.scene.contact_depths_m), str(self.scene.lifts_m),
            )),
        }
        rows = matching_pairs(
            self.pool, self.manifest.scope, features, self.caller,
            direct=self.manifest.strategy == "direct_tau", requirement=requirement,
        )
        if self.manifest.requested_mode is not None or self.manifest.strategy == "reference":
            mode = self.manifest.requested_mode or self.manifest.reference
            total = predicted_total(preflight[mode], requirement)
            mode = mode if total is not None and total <= requirement.remaining_ticks else None
            reason = "paired_execution" if self.manifest.requested_mode else "frozen_reference"
        else:
            mode, reason = choose_mode(
                self.manifest.strategy, requirement, preflight, rows,
                min_support=self.manifest.min_support,
                calibrated=calibrated_for(self.pool, self.manifest.scope, self.caller, features, requirement),
                rank_candidate_cost=self.corrected,
            )
        self.receipt.update(
            mode=mode, features=features, requirement=asdict(requirement), preflight=preflight,
            protected_role=self.scene.protected, protection_window="boundary",
        )
        self._event("dispatch", mode=mode, reason=reason, features=features)
        if mode is None:
            return self._reject("grasp", "preflight_infeasible")
        lifts = self.scene.lifts_m[int(mode == "new")]
        self.controlled = True
        try:
            failure = self.grasp_stage(*poses[mode], lifts)
        finally:
            self.controlled = False
            self.receipt["ticks"] = self.clock() - start_step
            self.audit_boundary("grasp", self.clock())
        self.receipt["stage_protected"] = self._protection()
        if failure is not None:
            return self._reject("grasp", failure)
        wrist = self._wrist()
        seen = self._find(self.scene.target, held_near=wrist)
        if seen is None:
            self._event("recovery", action="reobserve_handoff")
            self.observed.clear()
            seen = self._find(self.scene.target, held_near=wrist)
        if seen is None:
            stationary = self._find(self.scene.target)
            if changed_from(stationary, self.start) is False:
                self.receipt["holding"] = False
                return self._reject("grasp", "target_did_not_lift", unknown=False)
            return self._reject("grasp", "handoff_unobserved")
        lifted = seen.center[2] - self.start.center[2]
        self.receipt["holding"] = lifted > 0.045
        self._event("holding", verdict=self.receipt["holding"], lifted_m=lifted,
                    evidence_ref=seen.evidence_ref)
        if not self.receipt["holding"]:
            return self._reject("grasp", "target_did_not_lift", unknown=False)
        if self.receipt["stage_protected"] is not True:
            return self._reject("grasp", "protection_not_established")
        bottom_uncertainty = 0.010 + abs(
            (seen.high[2] - seen.low[2]) - (self.start.high[2] - self.start.low[2])
        )
        self.handoff = AttachmentHandoff(
            self.scene.target, "primary", mode, wrist.frame, self.clock(), self.max_steps,
            seen.evidence_ref, tuple(map(float, wrist.quaternion_wxyz)),
            float(wrist.position[2] - seen.low[2]), float(bottom_uncertainty),
            tuple(map(float, np.subtract(seen.center[:2], wrist.position[:2]))),
        )
        self.receipt["handoff"] = asdict(self.handoff)
        self.flow.relations[self.attachment] = True
        self.flow.commit("grasp")
        return {"ok": True, "handoff": self.handoff}

    def _verify_attachment(self, wrist: Pose) -> bool | None:
        witness = self._find(self.scene.target, held_near=wrist)
        if witness is None:
            return None
        expected = wrist.position[2] - self.handoff.eef_to_bottom_m
        lateral = np.subtract(witness.center[:2], wrist.position[:2])
        drift = max(
            abs(witness.low[2] - expected),
            float(np.linalg.norm(lateral - self.handoff.lateral_offset_m)),
        )
        angle_cos = abs(np.dot(wrist.quaternion_wxyz, self.handoff.wrist))
        result = drift <= max(0.025, self.handoff.error_m) and angle_cos >= 0.996
        self._event("attachment_recheck", verdict=bool(result), drift_m=float(drift),
                    evidence_ref=witness.evidence_ref)
        return bool(result)

    def _confirm_attachment(self, wrist: Pose, *, boundary: str) -> bool:
        verdict = self._verify_attachment(wrist)
        if verdict is None:
            self._event("recovery", action=f"reobserve_{boundary}")
            self.observed.clear()
            verdict = self._verify_attachment(wrist)
        if verdict is not True:
            self._invalidate_attachment(boundary)
            self.flow.reopen("transport")
        return verdict is True

    def _goal(self, receiver: GeometryWitness | None) -> tuple[float, float, float]:
        if (self.contract or self.caller) == "table":
            start = (*self.start.center[:2], self.start.low[2])
            return tuple(a + b for a, b in zip(start, self.scene.table_offset_m, strict=True))
        surface = (*receiver.center[:2], receiver.high[2])
        return tuple(a + b for a, b in zip(surface, self.scene.receiver_offset_m, strict=True))

    def _placement_path(self, wrist: Pose, release: Pose, receiver):
        cruise_z = max(wrist.position[2], release.position[2] + 0.105)
        halfway = (self.contract or self.caller) == "support" and self.scene.midway
        high_xy = receiver.center[:2] if halfway else release.position[:2]
        high = Pose((*high_xy, cruise_z), release.quaternion_wxyz, release.frame)
        clear = Pose((wrist.position[0], wrist.position[1], cruise_z),
                     release.quaternion_wxyz, release.frame)
        path = (clear,) if cruise_z - wrist.position[2] > 0.02 else ()
        if halfway:
            path += (Pose(
                (wrist.position[0], (wrist.position[1] + high.position[1]) / 2, cruise_z),
                release.quaternion_wxyz, release.frame,
            ),)
        return (*path, high, release), high

    def _transport(self, waypoints) -> bool:
        self.controlled = True
        try:
            return self.transit(waypoints)
        except Exception:
            self._invalidate_attachment("transport_exception")
            self.flow.reopen("transport")
            raise
        finally:
            self.controlled = False

    def _restage_transport(self, high: Pose, release: Pose) -> bool:
        """After a partial move, confirm attachment before taking a different route."""
        wrist = self._wrist()
        if self._verify_attachment(wrist) is not True or self._protection() is not True:
            return False
        self.handoff = replace(self.handoff, step=self.clock())
        z = max(float(wrist.position[2]), float(high.position[2]))
        midway = Pose(
            (wrist.position[0], (wrist.position[1] + high.position[1]) / 2, z),
            self.handoff.wrist, wrist.frame,
        )
        self._event("recovery", action="verified_alternate_transit")
        return self._transport((midway, high, release))

    def _settle_open(self, ticks: int = 10) -> bool:
        state = self._call("get_robot_state")
        action = RobotAction({"primary": ArmCommand(
            "joint_position", state.joint_positions["primary"], 1.0, self.scene.embodiment,
        )})
        for _ in range(ticks):
            result = self._call("step", action)
            if result.terminated:
                return True
            if not result.ok or result.truncated:
                return False
        return True

    def place(self, caller: str = "support") -> dict:
        contract = self.contract or self.caller
        if caller == contract and self.keeper is not None and self._protection() is False:
            return self._reject("place", "protected_relation_broken", unknown=False)
        if caller != contract or self.handoff is None or not self.flow.ready("transport", self.attachment):
            return self._reject("place", "missing_current_attachment")
        wrist = self._wrist()
        if not self.handoff.usable(self.scene.target, "primary", wrist.frame, self.clock(), self.scene.max_error_m):
            return self._reject("place", "attachment_outside_validity")
        if not self._confirm_attachment(wrist, boundary="before_transport"):
            return self._reject("place", "attachment_lost_before_transport")
        receiver = self._find(self.scene.receiver) if caller == "support" else None
        if (caller == "support" and receiver is None) or self._protection() is not True:
            return self._reject("place", "release_zone_or_protection_unknown")
        goal = self._goal(receiver)
        release = self.handoff.placement_pose(goal, 0.012)
        path, high = self._placement_path(wrist, release, receiver)
        self._event("release_pose", position_m=tuple(map(float, release.position)), frame=release.frame,
                    bottom_offset_m=self.handoff.eef_to_bottom_m, goal_m=goal)
        if not self._transport(path) and not self._restage_transport(high, release):
            self._invalidate_attachment("transport_failed")
            return self._reject("place", "transport_failed", unknown=False)
        self.flow.commit("transport")
        if not self._confirm_attachment(self._wrist(), boundary="before_release"):
            return self._reject("place", "attachment_lost_before_release")
        protection = self._protection(second_view=self.corrected)
        if protection is None and self.corrected and caller == "table":
            away = np.subtract(goal[:2], self.keeper.center[:2])
            away = .018 * away / max(np.linalg.norm(away), .018)
            alternative = Pose(release.position + (*away, .032), release.quaternion_wxyz, release.frame)
            self._event("recovery", action="raise_release_view", position_m=alternative.position.tolist())
            if not self._transport((alternative,)):
                self._invalidate_attachment("release_view_motion_failed")
                return self._reject("place", "release_view_motion_failed")
            if not self._confirm_attachment(self._wrist(), boundary="alternate_release"):
                return self._reject("place", "attachment_lost_before_release")
            protection = self._protection(second_view=True)
        if protection is not True:
            broken = protection is False and self.corrected
            return self._reject("place", "protected_relation_broken" if broken else
                                "protection_not_established_before_release", unknown=not broken)
        if caller == "support" and changed_from(self._find(self.scene.receiver), receiver) is not False:
            return self._reject("place", "receiver_changed_or_occluded")
        if not self.flow.ready("release", self.attachment, self.protection):
            return self._reject("place", "release_preconditions_missing")
        opened = self._call("open_gripper")
        if not opened.ok and not opened.terminated:
            return self._reject("place", "release_failed", unknown=False)
        self.flow.commit("release")
        if not opened.terminated:
            retreat = self._call("move_to_pose", high, tolerance=0.022, max_steps=450)
            if not retreat.ok and not retreat.terminated:
                return self._reject("place", "retreat_failed", unknown=False)
            if not retreat.terminated and not self._settle_open():
                return self._reject("place", "settling_failed", unknown=False)
        self.flow.commit("settle")
        self.audit_boundary("place", self.clock())
        observed = self._find(self.scene.target)
        if caller == "support" and self.scene.placement == "container":
            placed = basket_placement(observed, receiver, self.start) if observed else None
            if placed is not True:
                wrist_view = self._find(self.scene.target, cameras=("robot0_eye_in_hand",))
                wrist_receiver = self._find(self.scene.receiver, cameras=("robot0_eye_in_hand",))
                if wrist_view and wrist_receiver:
                    corroboration = self._call(
                        "localize_object", self.scene.target, camera_name="agentview", workspace=True,
                        near=wrist_view.center, near_radius_m=.075,
                    )
                    external_can = geometry_witness(corroboration.point_cloud, "wrist-corroboration") if corroboration.ok else None
                    wrist_placed = verified_wrist_containment(wrist_view, wrist_receiver, self.start, external_can, receiver)
                    # A clear containment view can disambiguate an exterior lookalike.
                    placed = True if wrist_placed is True else (
                        False if placed is False and wrist_placed is False else None
                    )
                else:
                    placed = None
            self.receipt["placed"] = placed
        elif observed is not None:
            xy_error = np.linalg.norm(np.subtract(observed.center[:2], goal[:2]))
            self.receipt["placed"] = bool(xy_error < 0.04 and abs(observed.low[2] - goal[2]) < 0.03)
        self._protection()
        conditions = (self.receipt["placed"], self.receipt["episode_protected"])
        self.receipt["terminal"] = False if False in conditions else True if all(conditions) else None
        self._event("placement", verdict=self.receipt["placed"], caller=caller)
        if self.receipt["terminal"] is not True:
            return self._reject("place", "terminal_unobserved_or_failed")
        return {"ok": True}

    def save(self, audit: dict) -> None:
        if self.recorder is None:
            return
        atomic_json(self.recorder.root / "evaluation/vericap.json", audit)
        if self.receipt["terminal"] is not True:
            self.recorder.retain_diagnostics = True
        atomic_json(self.recorder.root / "source/vericap.json", self.receipt)
