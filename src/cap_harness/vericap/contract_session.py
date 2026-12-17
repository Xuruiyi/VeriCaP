"""Execute declarative manipulation dependencies using public observations."""

from dataclasses import asdict
import json
from math import ceil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from cap_harness.artifacts import atomic_json
from cap_harness.contracts import ArmCommand, MotionStrategy, PointCloud, Pose, RobotAction
from cap_harness.geometry import invert_transform, matrix_to_pose, pose_to_matrix
from cap_harness.runtime import ProgramExecutor

from .calibration import calibrated_for
from .clearance import closure_correction, shelf_entry
from .continuation import (
    choose_load_route,
    closure_decision,
    coupled_progress,
    external_handle,
    initial_handle_visible,
    measured_closure,
    nested_bottom_offset,
    phase_response,
    rim_adjustment,
    track_segment,
)
from .evidence import (
    DAG_CHECKER,
    DAG_PROTOCOL,
    LEGACY_DAG_CHECKER,
    AttachmentHandoff,
    Requirement,
    candidate_ticks,
    choose_mode,
    depth_patch_offset,
    observed_cylinder_handoff,
    point_bounds,
    predicted_total,
    robust_points,
)
from .release import PAIRED_PROFILES, matching_pairs, read_json
from .stages import joint_path, reached_pose
from .task import StageGraph


def xyz(cloud, fractions):
    return np.array([np.quantile(cloud.points[:, axis], fraction) for axis, fraction in enumerate(fractions)])


def center_of_rim(cloud):
    low, _, high = point_bounds(cloud)
    return (low + high) / 2


def rotated(pose, axis, degrees, *, tool=False):
    transform = pose_to_matrix(pose).copy()
    delta = Rotation.from_rotvec(np.eye(3)[axis] * np.deg2rad(degrees)).as_matrix()
    rotation = transform[:3, :3]
    transform[:3, :3] = rotation @ delta if tool else delta @ rotation
    return matrix_to_pose(transform, frame=pose.frame).quaternion_wxyz


class ContractSession:
    """Manage grasp, articulated movement, release, and protection across a DAG."""

    def __init__(self, manifest, declaration, recorder, max_steps, audit_boundary, *, diagnostic_pose=None):
        if manifest.checker == LEGACY_DAG_CHECKER:
            raise ValueError("the revoked DAG checker cannot run a contract")
        self.manifest = manifest
        self.coupled = manifest.execution_profile == "coupled"
        self.repair = manifest.execution_profile in {"paired_10", "paired_11"}
        self.tracking = manifest.execution_profile in {"paired_01", "paired_11", "withdraw_track"}
        self.close_profile = {"view_precision": "precision_close", "view_guarded": "guarded_close",
                              "rail_precision": "precision_close", "rail_guarded": "guarded_close"}.get(
            manifest.execution_profile, manifest.execution_profile)
        self.check_after_withdrawal = self.close_profile in {
            "withdraw_check", "withdraw_track", "precision_close", "guarded_close",
        }
        self.regrasp = self.repair or manifest.execution_profile == "regrasp"
        self.landing = self.repair or manifest.execution_profile == "landing"
        self.adaptive = self.coupled or manifest.execution_profile in {"adaptive", "measured", "fused"}
        self.corrected = manifest.execution_profile in {"stage3", "stage4"}
        self.diagnostic_pose = diagnostic_pose
        self.recorder = recorder
        self.max_steps = max_steps
        self.deadline = max_steps
        self.audit_boundary = audit_boundary
        self.policy = declaration["policy"]
        self.stages = {stage["name"]: stage for stage in self.policy["stages"]}
        self.graph = StageGraph({name: tuple(stage.get("after", ())) for name, stage in self.stages.items()})
        decisions = [name for name, stage in self.stages.items() if "candidates" in stage]
        if len(decisions) > 1:
            raise ValueError("a contract declares at most one paired decision")
        self.decision_node = decisions[0] if decisions and manifest.checker == DAG_CHECKER else None
        if self.decision_node is None and manifest.requested_mode is not None:
            raise ValueError("a forced mode requires a declared DAG decision and checker")
        self.pool = read_json(Path(manifest.pairs_file)) if self.decision_node and manifest.pairs_file else {}
        self.observations = {}
        self.observation_cameras = {}
        self.protection_patches = {}
        self.relations = {}
        self.stage_verdicts = {}
        self.handoff = None
        self.held_cloud = None
        self.held_wrist = None
        self.suffix_clearance = {}
        self.active = False
        self.probe = None
        self.events = []
        self.receipt = {
            "scope": manifest.scope, "manifest": asdict(manifest),
            "protocol": DAG_PROTOCOL if self.decision_node is not None else "stage-dag-v1",
            "stages": self.events, "terminal": None, "handoffs": [], "relations": self.relations,
            "stage_verdicts": self.stage_verdicts,
        }
        if self.decision_node is not None:
            self.receipt.update(dict.fromkeys(
                ("mode", "features", "preflight", "requirement", "ticks", "holding", "handoff",
                 "stage_protected", "episode_protected", "protected_role", "protection_window"),
            ))

    def executor(self, tools):
        tools.add("vericap_run", self.run, layer="vericap_stage", capability="vericap", public=True)
        executor = ProgramExecutor(tools, recorder=self.recorder, before_motion=self.before_motion)
        self.tools = executor.public_namespace()
        return executor

    def before_motion(self, _name):
        if not self.active:
            self.handoff = None
            if "caller" in self.receipt:
                self.receipt["terminal"] = None
                if self.decision_node is not None:
                    self.receipt["episode_protected"] = None

    def call(self, tool, *args, **kwargs):
        return self.tools[tool](*args, **kwargs)

    def wrist(self):
        return self.call("get_robot_state").end_effector_poses["primary"]

    def event(self, kind, **fields):
        self.events.append({"event": kind, "step": self.recorder.step_count, **fields})

    def fail(self, category, reason):
        self.failure = {"category": category, "reason": reason}
        self.event("blocked", stage=self.node, **self.failure)
        self.recorder.retain_diagnostics = True
        return False

    def locate(self, role, *, near=None, cameras=None, rank=True, radius=.14):
        conf = self.policy["roles"][role]
        names = conf.get("cameras", ("agentview", "robot0_eye_in_hand")) if cameras is None else cameras
        for camera in names:
            for name in conf["labels"]:
                candidate = self.call(
                    "localize_object", name, camera_name=camera, workspace=True, near=near,
                    near_radius_m=radius, height_range_m=conf.get("height_range_m"),
                    instance_rank=conf.get("rank") if rank and near is None else None,
                    sort_axis=conf.get("sort_axis", 1), expected_instances=conf.get("expected_instances", 2),
                )
                if candidate.ok and len(candidate.point_cloud.points) >= 40:
                    cloud = candidate.point_cloud
                    self.observation_cameras[role] = camera
                    self.event("observed", role=role, camera=camera, center_m=xyz(cloud, (.5, .5, .5)).tolist(),
                               bounds_m=[item.tolist() for item in point_bounds(cloud)], points=len(cloud.points))
                    return cloud
                if candidate.error is not None:
                    self.event("localization_rejected", role=role, camera=camera,
                               code=candidate.error.code.value, details=dict(candidate.error.details))
        return None

    def poses(self, points, orientation=None):
        return tuple(Pose(point, self.home.quaternion_wxyz if orientation is None else orientation,
                          self.home.frame) for point in points)

    def execute(self, poses, *, bounded=True, precision=.018, contact=False, collision_trial=False, joints=None,
                stop_on_stall=False, segment=None):
        planned_stage = self.stages[self.node]["op"] in {"place", "articulate"}
        approach_planner = self.planner if planned_stage and (not contact or collision_trial) else "pyroki"
        if approach_planner == "pyroki" and joints is None:
            path = joint_path(self.call, poses)
            if path is None:
                return self.fail("motion", "ik_path_missing")
            joints = path[1]
        for index, target in enumerate(poses):
            mark = self.recorder.step_count
            if approach_planner == "curobo":
                strategy = MotionStrategy(pose_planner="curobo-integrated")
                load = None
                if self.held_cloud is not None:
                    moved = pose_to_matrix(self.wrist()) @ invert_transform(pose_to_matrix(self.held_wrist))
                    load = PointCloud(points=self.held_cloud.points @ moved[:3,:3].T + moved[:3,3],
                                      frame=self.held_cloud.frame)
                plan = self.call("plan_motion", target, strategy=strategy, target_point_cloud=load)
                if not plan.ok:
                    self.event("planner_rejected", stage=self.node, planner=approach_planner,
                               code=plan.error.code.value, message=plan.error.message)
                    return self.fail(
                        "infrastructure" if plan.error.code.value.startswith("provider_") else "motion",
                        plan.error.code.value,
                    )
                result = self.call("execute_trajectory", plan.trajectory)
            else:
                state = self.call("get_robot_state")
                delta = np.max(np.abs(joints[index] - state.joint_positions["primary"]))
                steps = min(self.deadline - mark, max(180, int(delta / .015) + 80))
                if steps <= 0:
                    return self.fail("motion", "step_limit")
                stop = {"stall_steps": 12} if stop_on_stall and index == len(poses) - 1 else {}
                if contact and (self.tracking or (self.adaptive and self.handoff is not None)
                                or track_segment(self.manifest.execution_profile, segment)):
                    stop["track_path"] = True
                tolerance = .014 if contact else .025
                if (segment == "close_push" and index == len(poses) - 1
                        and self.close_profile == "precision_close"):
                    tolerance = .006
                    stop["stall_steps"] = 12
                if segment == "nested_lower" and self.manifest.execution_profile in {"nested_slow", "nested_soft"}:
                    stop["descent_limit"] = (self.brake_height_m, .018)
                if segment is not None:
                    self.event("segment_request", segment=segment, index=index,
                               tolerance_rad=tolerance, stall_steps=stop.get("stall_steps"),
                               track=stop.get("track_path", False), target_joints=joints[index].tolist())
                result = self.call("move_to_joints", joints[index], tolerance=tolerance,
                                   max_steps=steps, **stop)
            position, angle = reached_pose(target, self.wrist())
            code = result.error.code.value if result.error else None
            converged = position <= precision and angle <= .14
            stalled = code == "timeout" and result.error.details.get("reason") == "joint_stalled"
            accepted_endpoint = bounded and code == "timeout" and converged and not result.truncated
            self.event("motion", stage=self.node, index=index, start_step=mark, target_m=target.position.tolist(),
                       position_error_m=position, angular_error_rad=angle, tool_ok=result.ok, code=code,
                       completion=("stall_endpoint" if accepted_endpoint and stalled else
                                   "bounded_pose" if accepted_endpoint else "controller" if result.ok else "failed"),
                       intended_contact=contact, planner=approach_planner)
            if not (result.ok or accepted_endpoint) or not converged:
                return self.fail(
                    "infrastructure" if code in {"provider_unavailable", "provider_error"} else "motion",
                    code or "endpoint_error",
                )
        return True

    def grip(self, tool):
        result = self.call(tool)
        return result.ok or self.fail("handoff", result.error.code.value if result.error else tool)

    def observe_held(self, role, predicted=None):
        center = self.wrist().position if predicted is None else predicted
        return self.locate(role, near=center, cameras=("robot0_eye_in_hand", "agentview"), rank=False)

    def cylinder(self, role):
        wrist = self.wrist()
        external = self.locate(role, near=wrist.position, cameras=("agentview",), rank=False)
        closeup = self.locate(role, near=wrist.position, cameras=("robot0_eye_in_hand",), rank=False)
        label = self.locate("label", near=wrist.position, cameras=("robot0_eye_in_hand",), rank=False)
        if external is None or closeup is None or label is None:
            return None
        camera = self.call("get_observation", "robot0_eye_in_hand").cameras["robot0_eye_in_hand"].camera_pose
        handoff, metrics = observed_cylinder_handoff(
            role, wrist, external, closeup, label, camera, step=self.recorder.step_count, valid_until=self.max_steps,
            depth_floor_m=self.policy.get("depth_floor_m", .008),
        )
        self.event("se3_observation", role=role, **metrics)
        if handoff is None:
            return None
        if handoff.error_m > self.policy.get("translation_tolerance_m", .055):
            return None
        self.half_height = metrics["half_height_m"]
        self.latest_se3_observation = metrics
        return handoff

    def pick_options(self, stage, original, object_center, handle):
        low, median, high = point_bounds(original)
        kind = stage["grasp"]
        options = []
        if kind == "side":
            for axis, degrees, offset, spin in stage["approaches"]:
                z = xyz(original, (.5, .5, .70))[2]
                x, y = median[:2]
                sx, sy = x + offset[0], y + offset[1]
                side = Pose((x,y,z), rotated(self.home, axis, degrees), self.home.frame)
                orientation = rotated(side, 2, spin, tool=True)
                options.append(self.poses(((sx, sy, z+.19), (sx, sy, z+.035),
                                           (x, y, z), (x, y, z+.15)), orientation))
        else:
            contact_pos = object_center.copy()
            orientation = self.home.quaternion_wxyz
            if kind == "handle":
                contact_pos = xyz(handle, (.5, .55, .42)) + (0, 0, stage.get("handle_height_offset_m", -.017))
                orientation = rotated(self.home, 2, 90)
            elif kind in {"rim", "nested_rim"}:
                # Pinch through the near rim, where inside and outside are visibly distinct.
                contact_pos[1] = high[1] - (.005 if kind == "rim" else .002)
                contact_pos[2] = high[2] - (.010 if kind == "rim" else .030)
                if self.regrasp and kind == "nested_rim":
                    # Keep the inner finger away from the upper bowl and pinch lower on the pair.
                    contact_pos[1] += .003
                    contact_pos[2] -= .003
            else:
                contact_pos[2] = high[2] - stage.get("grip_depth_m", .029)
                if stage.get("align_grasp"):
                    # Use the box's horizontal envelope instead of the
                    # density centroid of the face closest to the camera.
                    contact_pos[:2] = (low[:2] + high[:2]) / 2
            amount = np.array((0, 0, stage.get("lift_height_m", .15)))
            source = Pose(contact_pos, orientation, self.home.frame)
            yaws = list(stage.get("grasp_yaw_deg", (0,)))
            if kind == "upright" and stage.get("align_grasp"):
                xy = robust_points(original.points)[:, :2]
                values, vectors = np.linalg.eigh(np.cov(xy.T))
                if values[1] > 1.2 * values[0]:
                    short = vectors[:, 0]
                    jaw = pose_to_matrix(source)[:2, 0]
                    yaw = np.rad2deg(np.arctan2(short[1], short[0]) - np.arctan2(jaw[1], jaw[0]))
                    yaw = (yaw + 90) % 180 - 90
                    yaws[:0] = [yaw, (yaw + 360) % 360 - 180]
            depths = (stage.get("grip_depth_m", .029), *stage.get("retry_grip_depths_m", ()))
            for depth in depths:
                contact = contact_pos.copy()
                if kind == "upright":
                    contact[2] = high[2] - depth
                for yaw in yaws:
                    options.append(self.poses((contact + amount, contact, contact + amount),
                                              rotated(source, 2, yaw)))
        return options

    def pick(self, stage):
        role = stage["role"]
        near = self.relations.get(stage.get("near_relation"), {}).get("center")
        original = self.observations.get(role) if near is None else None
        if original is None:
            original = self.locate(role, near=near, radius=.085 if near is not None else .14)
        if original is None:
            return self.fail("perception", "target_unlocalized")
        self.observations[role] = original
        low, median, high = point_bounds(original)
        kind = stage["grasp"]
        if kind == "nested_rim" and self.manifest.execution_profile in {"nested_base", "nested_soft", "nested_seat"}:
            lower = self.observations.get("lower")
            self.bottom_offset = None
            if (lower is not None and lower.frame == original.frame
                    and self.observation_cameras.get("lower") == self.observation_cameras.get(role) == "agentview"
                    and self.stage_verdicts.get("nest") is True):
                self.bottom_offset = nested_bottom_offset(point_bounds(lower), (low, median, high))
            self.event("bottom_reference", correction_m=self.bottom_offset,
                       source="initial_lower" if self.bottom_offset is not None else "composite")
        object_center = center_of_rim(original) if kind in {"rim", "nested_rim"} else median
        handle = self.locate(stage["handle"]) if kind == "handle" else None
        if kind == "handle" and handle is None:
            return self.fail("perception", "handle_unlocalized")
        route_cloud, route_center = original, object_center
        if self.probe == "wrong_object" and self.node == self.probe_stage:
            route_cloud = self.observations.get(self.probe_role)
            if route_cloud is None:
                return self.fail("perception", "challenge_role_unobserved")
            route_center = center_of_rim(route_cloud)
        if self.node == self.decision_node:
            selected = self.decide_pick(stage, original, object_center, handle)
            if selected is None:
                return self.fail("motion", "preflight_infeasible")
            options = (selected,)
        else:
            options = ((poses, None) for poses in self.pick_options(stage, route_cloud, route_center, handle))
        for poses, prepared in options:
            planned = prepared if prepared is not None else joint_path(self.call, poses)
            if planned is None:
                continue
            joint_targets = planned[1]
            if not self.grip("open_gripper"):
                return False
            if not self.execute(poses[:1], precision=.026, joints=joint_targets[:1]):
                continue
            approach = {"nested_rim": "nested_grip", "handle": "pan_grip"}.get(kind)
            if not self.execute(poses[1:-1], contact=True, precision=stage.get("contact_precision_m", .019),
                                segment=approach,
                                joints=joint_targets[1:-1]):
                continue
            grasp_wrist = self.wrist()
            diagnostic_start = self.diagnostic_pose(role) if self.diagnostic_pose is not None else None
            empty = self.probe == "empty_grasp" and self.node == self.probe_stage
            if not empty and not self.grip("close_gripper"):
                continue
            if self.regrasp and kind == "nested_rim":
                self.event("nested_regrasp", contact_m=grasp_wrist.position.tolist())
                if not self.execute(self.poses((grasp_wrist.position + (0, 0, .012),),
                                               grasp_wrist.quaternion_wxyz), contact=True, precision=.012):
                    return False
            lift = {"nested_rim": "nested_lift", "handle": "pan_grip"}.get(kind)
            if self.node == "lift_bowl" and self.manifest.execution_profile in PAIRED_PROFILES:
                lift = "drawer_lift"
            if not self.execute(poses[-1:], contact=True, precision=.023, segment=lift, joints=joint_targets[-1:]):
                continue
            wrist = self.wrist()
            delta = wrist.position - grasp_wrist.position
            empty_aperture = stage.get("empty_gripper_aperture")
            if empty_aperture is not None:
                aperture = self.call("get_robot_state").gripper_positions["primary"]
                if aperture < empty_aperture:
                    self.stage_verdicts[self.node] = False
                    self.event("holding", role=role, verdict=False, gripper_aperture=aperture)
                    continue
            if self.policy["roles"][role].get("rank") is not None:
                view = self.observation_cameras[role]
                stationary = self.locate(role, near=object_center, rank=False, radius=.035, cameras=(view,))
                if stationary is not None and abs(xyz(stationary, (.5, .5, .5))[2] - median[2]) < .012:
                    self.stage_verdicts[self.node] = False
                    self.event("holding", role=role, verdict=False)
                    self.audit_boundary(f"grasp:{self.node}", self.recorder.step_count)
                    return self.fail("handoff", "target_still_at_source")
            held = self.observe_held(role, object_center + delta if kind == "handle" else None)
            if held is None:
                stationary = self.locate(role, near=object_center, rank=False, radius=.06)
                if stationary is not None and abs(xyz(stationary, (.5, .5, .5))[2] - median[2]) < .018:
                    self.stage_verdicts[self.node] = False
                    self.event("holding", role=role, verdict=False)
                    self.audit_boundary(f"grasp:{self.node}", self.recorder.step_count)
                return self.fail("perception", "held_object_unobserved")
            held_low, held_median, held_high = point_bounds(held)
            if held_median[2] - median[2] < .045:
                self.stage_verdicts[self.node] = False
                self.event("holding", role=role, verdict=False)
                return self.fail("handoff", "lift_not_observed")
            self.failure = None
            if kind == "side":
                self.handoff = self.cylinder(role)
                if self.handoff is None:
                    return self.fail("handoff", "se3_unverified")
            else:
                held_center = center_of_rim(held) if kind in {"rim", "nested_rim"} else held_median
                observed_low = held_low.copy()
                prior_low = low + delta
                coverage = (held_high - held_low)[:2] / np.maximum((high - low)[:2], .001)
                if self.manifest.execution_profile in PAIRED_PROFILES:
                    self.event("carry_geometry", role=role, source="translated_pre_grasp",
                               camera=self.observation_cameras[role], xy_coverage=coverage.tolist(),
                               bottom_difference_m=float(observed_low[2] - prior_low[2]),
                               narrow_view=bool(np.min(coverage) < .25))
                shift = None
                if self.manifest.execution_profile == "nest_align" and role == "upper":
                    expected = object_center + delta
                    outside = self.locate(role, near=expected, radius=.09, rank=False, cameras=("agentview",))
                    if outside is not None:
                        rim_low, _, rim_high = point_bounds(outside)
                        shift = rim_adjustment(expected, high - low, rim_low, rim_high)
                    self.event("rim_offset", correction_m=shift, expected_m=expected.tolist())
                observed_handle = self.corrected and kind == "handle" and bool(np.all(coverage >= .65))
                if kind in {"rim", "nested_rim", "handle", "upright"}:
                    if not observed_handle:
                        held_center = object_center + delta
                        held_low = prior_low
                        if shift is not None:
                            held_center[0] -= shift
                extra_error = 0.
                if self.corrected and kind == "handle":
                    if not observed_handle:
                        extra_error = abs(float(observed_low[2] - prior_low[2]))
                    source = "post_grasp" if observed_handle else "translated_pre_grasp"
                    if diagnostic_start is not None:
                        transform = self.diagnostic_pose(role) @ invert_transform(diagnostic_start)
                        transformed = original.points @ transform[:3,:3].T + transform[:3,3]
                        held_low, held_center, held_high = np.quantile(transformed, (.05,.5,.95), axis=0)
                        source = "audit_pose_transformed_source_cloud"
                        extra_error = 0.
                    self.event("handoff_geometry", role=role, camera=self.observation_cameras[role],
                               source=source, used_bottom_m=float(held_low[2]),
                               xy_coverage=coverage.tolist(), post_grasp_bottom_m=float(observed_low[2]),
                               translated_bottom_m=float(prior_low[2]), wrist_z_m=float(wrist.position[2]))
                self.handoff = AttachmentHandoff(
                    role, "primary", kind, wrist.frame, self.recorder.step_count, self.max_steps, self.node,
                    tuple(wrist.quaternion_wxyz), float(wrist.position[2] - held_low[2]),
                    .012 + min(.026, abs(float((held_high - held_low)[2] - (high - low)[2]))) + extra_error,
                    tuple((held_center - wrist.position)[:2]),
                )
            self.held_cloud = held
            self.held_wrist = wrist
            payload = asdict(self.handoff)
            if self.handoff.object_in_eef is not None:
                pose = self.handoff.object_in_eef
                payload["object_in_eef"] = {
                    "frame": pose.frame, "position": pose.position.tolist(),
                    "quaternion_wxyz": pose.quaternion_wxyz.tolist(),
                }
            self.receipt["handoffs"].append(payload)
            self.stage_verdicts[self.node] = True
            self.event("holding", role=role, verdict=True)
            self.audit_boundary(f"grasp:{self.node}", self.recorder.step_count)
            return True
        if self.stage_verdicts.get(self.node) is False:
            return self.fail("handoff", "empty_grasp")
        return self.fail("motion", "grasp_route_failed")

    def decide_pick(self, stage, original, object_center, handle):
        suffixes = [other for other in self.stages.values() if self.node in other.get("after", ())]
        if len(suffixes) != 1 or suffixes[0]["op"] != "place" or suffixes[0].get("rotation"):
            raise ValueError("paired pick needs one downstream vertical placement")
        suffix = suffixes[0]
        target = self.place_target(suffix, stage["role"])[0]
        start = self.recorder.step_count
        self.audit_boundary("decision", start)
        self.decision_step = start
        actual_joints = self.call("get_robot_state").joint_positions["primary"]
        low, _, high = point_bounds(original)
        spec = stage["requirement"] | self.policy.get("caller_requirements", {}).get(self.receipt["caller"], {})
        budget = min(spec.pop("remaining_ticks", self.max_steps - start), self.max_steps - start)
        requirement = Requirement(remaining_ticks=budget, **spec)
        features = {
            "shape": stage["role"], "observable": True, "contact_family": stage["grasp"],
            "width_m": float(np.min((high - low)[:2])), "frame": original.frame,
            "grasp_contract": json.dumps(
                {name: value for name, value in stage.items() if name not in {"after", "protect", "requirement"}},
                sort_keys=True, separators=(",", ":"),
            ),
        }
        routes, preflight = {}, {}
        for mode in ("old", "new"):
            candidate = stage | stage["candidates"][mode]
            prediction = None
            for poses in self.pick_options(candidate, original, object_center, handle):
                plan = joint_path(self.call, poses, start_joints=actual_joints)
                if plan is None or target is None:
                    continue
                contact, lifted = poses[-2:]
                estimate = AttachmentHandoff(
                    stage["role"], "primary", mode, lifted.frame, start, self.deadline, self.node,
                    tuple(lifted.quaternion_wxyz), float(contact.position[2] - low[2]), .012,
                    tuple((object_center - contact.position)[:2]),
                )
                margin = candidate.get("suffix_transfer_clearance_m", .115) if self.corrected else .115
                raised, transit, final, retreat = self.vertical_path(suffix, target, estimate, lifted, margin=margin)
                suffix_plan = joint_path(self.call, (*raised, *transit, *final, *retreat),
                                         start_joints=plan[1][-1])
                if suffix_plan is None:
                    continue
                protected = self.relations.get(requirement.protected_role, {}).get("center")
                clearance = None
                if protected is not None:
                    clearance = float(min(np.linalg.norm(pose.position[:2] - protected[:2]) for pose in poses)
                                      - np.linalg.norm((high - low)[:2]) / 2)
                if requirement.protect and (clearance is None or clearance < 0):
                    continue
                jaw = 30 if self.policy["embodiment"] == "robosuite" else 16
                prediction = {
                    "grasp_ticks": ceil(plan[0] / .015) + 10 * len(poses) + 2 * jaw,
                    "suffix_ticks": ceil(suffix_plan[0] / .015) + 10 * (
                        len(raised) + len(transit) + len(final) + len(retreat)
                    ) + jaw + 10,
                    "protected_clearance_m": clearance, "collision_aware": False,
                }
                if self.corrected:
                    prediction.update(
                        candidate_ticks=candidate_ticks(prediction, requirement),
                        reserved_ticks=predicted_total(prediction, requirement),
                        transfer_clearance_m=margin,
                    )
                routes[mode] = (poses, plan)
                break
            preflight[mode] = prediction
            self.event("preflight", mode=mode, prediction=prediction)

        caller = self.receipt["caller"]
        strategy = self.manifest.strategy
        scope = self.manifest.scope
        pairs = matching_pairs(self.pool, scope, features, caller, direct=strategy == "direct_tau",
                               requirement=requirement, protocol=DAG_PROTOCOL)
        if self.coupled and not self.manifest.requested_mode:
            # Compare complete routes, not just the cheapest grasp IK solution.
            feasible = [(predicted_total(value, requirement), key)
                        for key, value in preflight.items() if value is not None]
            feasible = [(ticks, key) for ticks, key in feasible if ticks is not None and ticks <= budget]
            mode = min(feasible, key=lambda item: item[0])[1] if feasible else None
            reason = "suffix_budget"
        elif self.manifest.requested_mode or strategy == "reference":
            mode = self.manifest.requested_mode or self.manifest.reference
            predicted = predicted_total(preflight[mode], requirement)
            mode = mode if predicted is not None and predicted <= budget else None
            reason = "paired_execution" if self.manifest.requested_mode else "frozen_reference"
        else:
            mode, reason = choose_mode(
                strategy, requirement, preflight, pairs, min_support=self.manifest.min_support,
                calibrated=calibrated_for(self.pool, scope, caller, features, requirement, protocol=DAG_PROTOCOL),
                rank_candidate_cost=self.corrected,
            )
        self.deadline = start + budget
        if self.corrected and mode is not None:
            self.suffix_clearance[suffix["name"]] = preflight[mode]["transfer_clearance_m"]
        self.receipt.update(mode=mode, features=features, requirement=asdict(requirement), preflight=preflight,
                            protected_role=requirement.protected_role, protection_window=requirement.protection_window)
        self.event("dispatch", mode=mode, reason=reason, decision_step=start)
        return routes.get(mode)

    def settle(self, n=10):
        state = self.call("get_robot_state")
        action = RobotAction({"primary": ArmCommand(
            "joint_position", state.joint_positions["primary"], 1.0, state.embodiment,
        )})
        for _ in range(n):
            if self.recorder.step_count >= self.deadline:
                return self.fail("motion", "step_limit")
            result = self.call("step", action)
            if not result.ok or result.truncated:
                return self.fail("motion", "settle_stopped")
        return True

    def goal(self, stage, destination):
        if "relative_goal_m" in stage:
            return np.asarray(self.relations[stage["near_relation"]]["center"]) + stage["relative_goal_m"]
        q = stage.get("quantiles", (.5,.5,.5))
        measured = xyz(destination, q)
        if stage.get("center_bbox"):
            measured[:2] = center_of_rim(destination)[:2]
        height_role = stage.get("surface_height_role")
        if height_role is not None:
            height = self.observations.get(height_role)
            if height is None:
                return None
            measured[2] = xyz(height, (.5,.5,.95))[2]
            if stage.get("support_footprint"):
                near_low, _, near_high = point_bounds(destination)
                far_low, _, far_high = point_bounds(height)
                measured[:2] = (np.minimum(near_low, far_low) + np.maximum(near_high, far_high))[:2] / 2
        return measured + np.asarray(stage.get("offset_m", (0,0,0)))

    def transfer_se3(self, stage, target):
        wrist = self.wrist()
        eef_object = pose_to_matrix(self.handoff.object_in_eef)
        current_object = matrix_to_pose(pose_to_matrix(wrist) @ eef_object, frame=wrist.frame)
        options = []
        angular_tolerance = self.policy.get("angular_tolerance_rad", .48)
        if self.handoff.angular_error_rad > angular_tolerance:
            return self.fail("handoff", "rotation_uncertainty_exceeds_contract")
        for turn in stage["yaw_deg"]:
            angle = np.deg2rad(turn) / 2
            upright = (np.cos(angle), 0, 0, np.sin(angle))
            high_goal = Pose(target + (0, 0, .125), upright, wrist.frame)
            low_goal = Pose(target + (0, 0, .012), upright, wrist.frame)
            point = current_object.position + (0, 0, .15)
            turn_goal = Pose(point, upright, wrist.frame)
            rotation_goals = [Pose(point, current_object.quaternion_wxyz, wrist.frame)]
            if reached_pose(current_object, Pose(current_object.position, upright, wrist.frame))[1] > np.pi / 2:
                rotations = Rotation.from_matrix([
                    pose_to_matrix(current_object)[:3, :3], pose_to_matrix(turn_goal)[:3, :3],
                ])
                midpoint = Slerp([0, 1], rotations)(.5).as_quat()
                rotation_goals.append(Pose(point, midpoint[[3, 0, 1, 2]], wrist.frame))
            rotation_goals.append(turn_goal)
            wrist_goals = tuple(self.handoff.placement_pose(
                tuple(target), 0, object_goal=p, angular_tolerance_rad=angular_tolerance,
            ) for p in (*rotation_goals, high_goal, low_goal))
            if None in wrist_goals:
                continue
            # Keep the selected yaw branch while planning the complete suffix.
            path = joint_path(self.call, wrist_goals)
            if path is not None:
                options.append((path[0], turn, wrist_goals, path[1]))
        if not options:
            return self.fail("motion", "se3_suffix_infeasible")
        _, turn, poses, joints = min(options, key=lambda route: route[0])
        if not self.execute(poses[:-2], precision=.032, joints=joints[:-2]):
            return False
        self.audit_boundary(f"rotation:{self.node}", self.recorder.step_count)
        predicted_object = pose_to_matrix(self.wrist()) @ eef_object
        predicted = predicted_object[:3, 3] + self.half_height * predicted_object[:3, 2]
        verified = self.locate(self.handoff.role, near=predicted, rank=False,
                               radius=.085, cameras=("robot0_eye_in_hand", "agentview"))
        if verified is None:
            return self.fail("handoff", "rotated_attachment_unobserved")
        if np.linalg.norm(xyz(verified, (.5,.5,.5)) - predicted) > .066:
            return self.fail("handoff", "rotated_attachment_outside_envelope")
        self.event("rotated_attachment", turn_deg=turn, verdict=True, handoff_step=self.handoff.step,
                   wrist_rotation_rad=reached_pose(wrist, self.wrist())[1])
        self.held_cloud = verified
        self.held_wrist = self.wrist()
        if not self.execute(poses[-2:-1], precision=.032, joints=joints[-2:-1]):
            return False
        if not self.execute(poses[-1:], contact=True, precision=.021, joints=joints[-1:]):
            return False
        role = self.handoff.role
        if not self.release_and_retreat((poses[-2],)):
            return False
        self.placement_witness(stage, role, target)
        return True

    def settle_before_opening(self):
        """Damp residual motion without commanding further descent or inferring support."""
        initial = self.call("get_robot_state")
        action = RobotAction({"primary": ArmCommand(
            "joint_position", initial.joint_positions["primary"], 0., initial.embodiment,
        )})
        previous = initial
        steady = 0
        mark = self.recorder.step_count
        for _ in range(6):
            if self.recorder.step_count >= self.deadline:
                return self.fail("motion", "step_limit")
            result = self.call("step", action)
            if not result.ok or result.truncated or result.terminated:
                return self.fail("motion", "pre_open_hold_interrupted")
            state = self.call("get_robot_state")
            distance = float(np.linalg.norm(state.end_effector_poses["primary"].position
                                            - previous.end_effector_poses["primary"].position))
            aperture = abs(float(state.gripper_positions["primary"] - previous.gripper_positions["primary"]))
            steady = steady + 1 if distance <= .00035 and aperture <= .002 else 0
            if steady == 2:
                break
            previous = state
        self.event("pre_open_hold", start_step=mark, steady=steady == 2,
                   wrist_delta_m=distance, aperture_delta=aperture)
        return True

    def release_and_retreat(self, retreat):
        if (self.manifest.execution_profile == "nested_seat" and self.handoff.role == "nested"
                and not self.settle_before_opening()):
            return False
        if not self.grip("open_gripper"):
            return False
        self.handoff = None
        self.held_cloud = None
        if not self.execute(retreat, contact=True, precision=.030):
            return False
        return self.settle()

    def placement_witness(self, stage, role, target, *, released=True):
        hidden = self.probe == "occluded_placement" and self.node == self.probe_stage
        visible = None if hidden else self.locate(role, near=target, rank=False, radius=.10)
        verdict = None
        if visible is not None:
            low, center, high = point_bounds(visible)
            xy_error = float(np.linalg.norm(center[:2] - target[:2]))
            bottom_delta = float(low[2] - target[2])
            xy_limit = stage.get("witness_xy_m", .04)
            min_z, max_z = stage.get("witness_bottom_m", (-.025, .035))
            if released and xy_error < xy_limit and min_z <= bottom_delta <= max_z:
                verdict = True
            if bottom_delta < min_z - .04 or bottom_delta > max_z + .05:
                verdict = False
            if self.corrected:
                exterior = np.maximum(np.maximum(low[:2] - target[:2], target[:2] - high[:2]), 0.)
                if np.linalg.norm(exterior) > xy_limit + .012:
                    verdict = False
            self.event("placement_witness", stage=self.node, role=role, verdict=verdict,
                       xy_error_m=xy_error, bottom_delta_m=bottom_delta)
        else:
            self.event("placement_witness", stage=self.node, role=role, verdict=None, controlled_occlusion=hidden)
        self.relations[self.node] = {"verdict": verdict, "center": target.tolist()}
        self.stage_verdicts[self.node] = verdict
        if verdict is not True:
            self.recorder.retain_diagnostics = True
        return visible

    def place_target(self, stage, held_role):
        role = stage.get("receiver")
        if "park_offset_m" in stage:
            original = self.observations[held_role]
            base = center_of_rim(original)
            base[2] = point_bounds(original)[0][2]
            target = base + stage["park_offset_m"]
            destination = None
        else:
            destination = self.observations.get(role)
            if destination is None:
                near = self.relations.get(stage.get("near_relation"), {}).get("center")
                destination = self.locate(role, near=near, radius=.20)
            if destination is None:
                return None, None
            target = self.goal(stage, destination)
            clearance = stage.get("insertion_clearance_m", 0.)
            if target is not None and clearance and "surface_height_role" in stage:
                roof = self.observations[stage["surface_height_role"]]
                low, _, high = point_bounds(self.observations[held_role])
                if target[2] + stage.get("gap_m", .013) + clearance + high[2] - low[2] > xyz(roof, (.5, .5, .95))[2] - .015:
                    self.event("insertion_clearance_insufficient", role=held_role)
                    return None, destination
        return target, destination

    def vertical_path(self, stage, target, handoff, start, *, margin=.115):
        release = handoff.placement_pose(tuple(target), stage.get("gap_m", .013))
        insertion = np.asarray(stage.get("insertion_m", (0,0,0)))
        clearance = stage.get("insertion_clearance_m", 0.)
        inserted = release.position + (0., 0., clearance)
        entering = inserted + insertion
        high_z = max(start.position[2], entering[2] + margin - clearance)
        high = np.array([entering[0], entering[1], high_z])
        raised = ()
        if stage.get("lift_before_transfer") and high_z - start.position[2] > .025:
            start = Pose((*start.position[:2], high_z), release.quaternion_wxyz, release.frame)
            raised = (start,)
        splits = max(1, ceil(np.linalg.norm(high - start.position) / .24))
        transit = tuple(Pose(
            start.position + (high - start.position) * (i + 1) / splits, release.quaternion_wxyz, release.frame,
        ) for i in range(splits))
        approach = Pose(entering, release.quaternion_wxyz, release.frame)
        spacing = .024 if self.adaptive else .05
        steps = ceil(np.linalg.norm(insertion) / spacing)
        final_poses = (approach, *(
            Pose(entering - insertion * index / steps, release.quaternion_wxyz, release.frame)
            for index in range(1, steps + 1)
        )) if steps else (release,)
        if steps and clearance:
            final_poses = (*final_poses, release)
        retreat = tuple(reversed(final_poses[:-1])) if steps else (transit[-1],)
        return raised, transit, final_poses, retreat

    def place(self, stage):
        if self.handoff is None:
            return self.fail("handoff", "missing_handoff")
        target, destination = self.place_target(stage, self.handoff.role)
        if target is None:
            return self.fail("perception", "receiver_surface_unlocalized" if destination is not None
                             else "receiver_unlocalized")
        self.event("placement_goal", role=self.handoff.role, receiver=stage.get("receiver"),
                   position_m=target.tolist())
        if stage.get("rotation"):
            return self.transfer_se3(stage, target)
        start = self.wrist()
        if self.manifest.execution_profile == "fixed36" and self.handoff.role == "pan":
            target = target + (.036, 0., 0.)
            self.event("fixed_entry", offset_m=[.036, 0., 0.])
        if (self.adaptive or self.repair) and self.handoff.role == "pan" and "insertion_m" in stage:
            mouth = destination.points
            if self.repair or self.manifest.execution_profile in {"fused", "coupled"}:
                roof = self.observations[stage["surface_height_role"]]
                mouth = np.vstack((mouth, roof.points))
            corridor = shelf_entry(mouth, self.held_cloud.points,
                                   self.held_wrist.position, target, self.handoff.lateral_offset_m)
            target = target + corridor.offset
            if self.coupled or self.repair:
                choices = []
                routes = []
                for shift in (0., -.012, .012):
                    if shift and abs(shift) >= corridor.bound:
                        continue
                    shifted = target + (shift, 0., 0.)
                    up, way, entry, retreat = self.vertical_path(stage, shifted, self.handoff, start)
                    path = (*up, *way, *entry, *retreat)
                    plan = joint_path(self.call, path)
                    if plan is None:
                        continue
                    # The final lowering, release and retreat are checked for IK but
                    # deliberately excluded from the pre-contact load sweep.
                    sweep = (*up, *way, *entry[:-1])
                    choices.append((plan[0], [pt.position - self.held_wrist.position for pt in sweep]))
                    routes.append(shifted)
                proposal = choose_load_route(
                    self.held_cloud.points, mouth, choices, self.deadline - self.recorder.step_count,
                    uncertainty=self.handoff.error_m, reserve=90,
                )
                if proposal is None:
                    return self.fail("motion", "no_reachable_loaded_suffix")
                target = routes[proposal.index]
                self.event("loaded_suffix", alternatives=len(choices), **asdict(proposal))
            self.event("rim_centering", offset_m=corridor.offset.tolist(),
                       drift_m=corridor.obstruction, estimated_half_margin_m=corridor.bound)
        if (self.adaptive or self.repair) and "relative_goal_m" in stage and stage.get("protect"):
            # Preserve an open rail by clearing its front lip before letting the load settle.
            role = stage["near_relation"]
            ok, method, observed = self.protection_visible(role, self.relations[role])
            self.event("drawer_margin", observed=observed, method=method, visible=ok)
            if ok is False or (self.repair and ok is not True):
                return self.fail("protection","drawer_displaced_before_approach")
            # +Y follows the opening rail. Release above the lip instead of driving the bowl into it.
            target = target + np.asarray((0., .006, .010) if self.repair else (0., -.009, .009))
        margin = self.suffix_clearance.get(self.node, .115)
        raised, transit, final_poses, retreat = self.vertical_path(stage, target, self.handoff, start, margin=margin)
        if raised:
            if not self.execute(raised, precision=.025):
                return False
            start = self.wrist()
            _, transit, final_poses, retreat = self.vertical_path(stage, target, self.handoff, start, margin=margin)
        if self.probe == "premature_release" and self.node == self.probe_stage and not self.grip("open_gripper"):
            return False
        if not self.execute(transit, precision=.032):
            if self.corrected:
                self.placement_witness(stage, self.handoff.role, target, released=False)
            return False
        profile = self.manifest.execution_profile
        if self.handoff.role == "nested" and profile in {"nested_base", "nested_slow", "nested_soft", "nested_seat"}:
            # Preserve the entire transport prefix. Both treatments brake at the
            # same absolute height, independent of the release-height correction.
            end = final_poses[-1]
            self.brake_height_m = float(end.position[2] + .050)
            # The stack and the original lower bowl provide two uncertain
            # estimates. Split their difference to limit unsupported release.
            correction = .5 * (self.bottom_offset or 0.) if profile != "nested_slow" else 0.
            if correction:
                final_poses = (*final_poses[:-1], Pose(end.position + (0, 0, correction),
                                                       end.quaternion_wxyz, end.frame))
            self.event("tray_descent", shift_m=correction, initial_target_m=end.position.tolist(),
                       brake_height_m=self.brake_height_m if profile in {"nested_slow", "nested_soft"} else None,
                       lead_rad=.018 if profile in {"nested_slow", "nested_soft"} else None)
        elif self.landing and self.handoff.role == "nested":
            end = final_poses[-1]
            heights = (.038, .021, .011, .005)
            final_poses = (*final_poses[:-1], *self.poses(
                [end.position + (0, 0, h) for h in heights], end.quaternion_wxyz), end)
            self.event("nested_landing", heights_m=list(heights))
        elif self.adaptive and self.handoff.role == "nested":
            # Slow the approach to support. Do not assume one finger pair holds each bowl.
            end = final_poses[-1]
            last = Pose(end.position + (0,0,.023),end.quaternion_wxyz,end.frame)
            final_poses = (*final_poses[:-1],last,end)
            self.event("composite_lowering", role=self.handoff.role, approach_m=.023)
        if self.repair and "relative_goal_m" in stage and stage.get("protect"):
            end = final_poses[-1]
            above = Pose(end.position + (0, 0, .028), end.quaternion_wxyz, end.frame)
            if not self.execute((above,), contact=True, precision=stage["precision_m"]):
                return False
            if not self.check_protection(stage, static_only=True):
                return False
        segment = {"pan": "pan_entry", "nested": "nested_lower"}.get(self.handoff.role)
        if self.node == "put_in_drawer" and self.manifest.execution_profile in PAIRED_PROFILES:
            segment = "drawer_lower"
        if not self.execute(final_poses, contact=True, collision_trial=len(final_poses) > 1, segment=segment,
                            precision=stage.get("precision_m", .012)):
            if self.corrected:
                self.placement_witness(stage, self.handoff.role, target, released=False)
            return False
        placed_role = self.handoff.role
        if not self.release_and_retreat(retreat):
            return False
        if stage.get("protect") and len(retreat) == 1:
            self.protection_retreat = (*reversed(transit[:-1]), Pose(
                (*start.position[:2], transit[-1].position[2]), transit[-1].quaternion_wxyz, start.frame,
            ))
        visible = self.placement_witness(stage, placed_role, target)
        if self.probe == "already_satisfied" and self.node == self.probe_stage:
            self.audit_boundary("probe_start", self.recorder.step_count)
            visible = self.placement_witness(stage, placed_role, target)
        if stage.get("verify") == "nest":
            if visible is None:
                return self.fail("handoff", "nest_unobserved")
            upper = point_bounds(visible)[2]
            lower_top = point_bounds(destination)[2]
            measured = center_of_rim(visible)
            if upper[2] - lower_top[2] < .010 or np.linalg.norm(measured[:2] - target[:2]) > .035:
                self.stage_verdicts[self.node] = False
                return self.fail("protection", "nest_not_established")
            self.stage_verdicts[self.node] = True
            self.relations[self.node] = {"verdict": True, "center": measured.tolist()}
        return True

    def _withdraw_and_check(self, stage, start, touch, movement, orientation):
        """Leave the contact area before classifying closure. No press on unknown evidence."""
        axis = movement / np.linalg.norm(movement)
        clear = touch + movement - .08 * axis
        high = clear + (0, 0, .15)
        tolerance = stage["front_tolerance_m"]
        minimum = stage["minimum_displacement_m"]
        for attempt in range(2):
            if not self.grip("open_gripper"):
                return False
            if not self.execute(self.poses((clear,), orientation), contact=True, precision=.030):
                return False
            if not self.execute(self.poses((high,), orientation), contact=True, precision=.033):
                return False
            self.event("withdrawn", attempt=attempt)
            if not self.settle():
                return False
            handle = self.locate(stage["role"], near=start + movement, radius=.09, rank=False,
                                 cameras=("robot0_eye_in_hand",))
            face = self.locate("cabinet_face", cameras=("agentview",))
            if handle is None or face is None:
                return self.fail("articulation", "closure_unobserved_after_withdrawal")
            center = xyz(handle, (.5, .5, .85))
            travel = float((center - start) @ axis)
            residual = float(np.quantile(face.points @ axis, .12) - center @ axis - stage["front_reference_m"])
            profile = self.close_profile
            remaining = self.deadline - self.recorder.step_count
            if profile in {"precision_close", "guarded_close"}:
                far_gap = float(np.quantile(face.points @ axis, .95) - center @ axis)
                low, _, top = point_bounds(handle)
                width = float(top[0] - low[0])
                decision = measured_closure(residual, travel, minimum, remaining=remaining,
                                            far_gap=far_gap, handle_width=width,
                                            allow_retry=profile == "guarded_close" and attempt == 0)
                self.event("closure_geometry", far_gap_m=far_gap, handle_width_m=width)
            else:
                decision = closure_decision(residual, travel, minimum, tolerance,
                                            remaining=remaining, retried=attempt > 0)
            self.event("withdrawal_check", attempt=attempt, residual_m=residual,
                       travel_m=travel, decision=decision)
            if decision == "closed":
                self.relations[self.node] = {"verdict": True, "center": center.tolist(), "travel_m": travel}
                self.stage_verdicts[self.node] = True
                return True
            if decision != "recontact":
                return self.fail("articulation", "closure_not_verified")
            # Re-enter along the original axis, preserving the original grasp orientation.
            extra = min(.010, residual + .005)
            endpoint = touch + movement + extra * axis
            poses = self.poses((clear, endpoint, clear, high), orientation)
            if joint_path(self.call, poses) is None:
                return self.fail("motion", "no_return_path")
            if not self.execute(poses[:1], contact=True, precision=.030):
                return False
            self.event("closure_recontact", extra_m=extra)
            if not self.execute(poses[1:2], contact=True, precision=stage["travel_precision_m"],
                                stop_on_stall=True):
                # Never force another advance. Only a nonterminal timeout allows this retreat.
                if (self.failure.get("reason") == "timeout" and not self.recorder.terminated
                        and not self.recorder.truncated and self.deadline-self.recorder.step_count >= 360):
                    self.execute(poses[2:], contact=True, precision=.030)
                return False
        return False

    def articulate(self, stage):
        handle = self.observations.get(stage["role"])
        if handle is None:
            handle = self.locate(stage["role"])
        layered = self.manifest.execution_profile in {"rail_precision", "rail_guarded"}
        if (layered or self.manifest.execution_profile in {"view_precision", "view_guarded"}) and (
            handle is None or not initial_handle_visible(point_bounds(handle), len(handle.points))
        ):
            frame = self.call("get_observation", "agentview").cameras["agentview"]
            start = (external_handle(frame, separate_rail=layered)
                     if frame.camera_pose.frame == self.home.frame else None)
            self.event("handle_reacquired", camera="agentview",
                       contact_reference_m=None if start is None else start.tolist())
            if start is None:
                return self.fail("perception", "top_handle_geometry_unknown")
        else:
            if handle is None:
                return self.fail("perception", "articulation_handle_unobserved")
            start = xyz(handle, stage.get("quantiles", (.5,.5,.90)))
        axis = np.array(stage["direction"], dtype=float)
        movement = axis * stage["travel_m"]
        orientation = rotated(self.home, 0, stage["tip_deg"])
        pre = start + axis * .10 + (0,0,.04)
        touch = start + axis * stage.get("contact_offset_m", -.010)
        poses = self.poses((pre + (0,0,.11), pre, touch), orientation)
        if not self.grip("open_gripper") or not self.execute(poses[:2], precision=.025):
            return False
        if not self.execute(poses[2:], contact=True, precision=.013):
            return False
        if stage.get("close", False) and not self.grip("close_gripper"):
            return False
        monitor = self.corrected and stage.get("close", False) and stage.get("minimum_displacement_m") is not None
        aperture_at_contact = self.call("get_robot_state").gripper_positions["primary"] if monitor else None
        wrist_at_contact = self.wrist() if monitor else None
        path = self.poses([touch + fraction * movement for fraction in (.33, .66, 1)], orientation)
        segment = ("close_push" if self.node == "close_drawer"
                   and self.manifest.execution_profile in PAIRED_PROFILES else None)
        if not self.execute(path, contact=True, precision=stage.get("travel_precision_m", .021),
                            stop_on_stall=monitor, segment=segment):
            return False
        if self.check_after_withdrawal:
            return self._withdraw_and_check(stage, start, touch, movement, orientation)
        if monitor:
            aperture = self.call("get_robot_state").gripper_positions["primary"]
            found = self.locate(stage["role"], near=start + movement, rank=False, radius=.09)
            travel = None if found is None else float((xyz(found, stage.get("quantiles", (.5,.5,.90))) - start) @ axis)
            wrist_motion = self.wrist().position - wrist_at_contact.position
            along = float(wrist_motion @ axis)
            rail_supported = (along >= stage["minimum_displacement_m"] + .010
                              and np.linalg.norm(wrist_motion - along * axis) <= .025)
            attached = aperture >= .04 and abs(aperture - aperture_at_contact) <= .12
            reached = None if travel is None else travel >= stage["minimum_displacement_m"]
            self.event("articulation_before_release", role=stage["role"], travel_m=travel,
                       aperture=aperture, contact_aperture=aperture_at_contact,
                       gripper_consistent=attached, reached=reached, wrist_travel_m=along,
                       rail_supported=bool(rail_supported))
            if not attached:
                return self.fail("articulation", "grip_lost_during_travel")
            if reached is None and not rail_supported:
                return self.fail("articulation", "handle_unobserved_at_endpoint")
            if reached is False:
                return self.fail("articulation", "handle_short_of_required_travel")
        if self.coupled or self.repair:
            displacement = float((self.wrist().position - touch) @ (movement / np.linalg.norm(movement)))
        if (self.adaptive or self.repair) and not stage.get("close",False):
            witness = closure_correction(touch, self.wrist().position, movement,
                                         np.linalg.norm(movement),
                                         self.manifest.execution_profile == "measured")
            self.event("closure_residual", axial_m=witness.obstruction, lateral_m=witness.bound,
                       correction_m=witness.offset.tolist())
            if self.repair and np.linalg.norm(witness.offset) > 0:
                # Measure the object separately. Wrist motion alone cannot justify another push.
                seen = self.locate(stage["role"], near=start + movement, rank=False, radius=.09)
                progress = None if seen is None else float((xyz(seen, (.5,.5,.85))-start) @
                                                            (movement/np.linalg.norm(movement)))
                following = coupled_progress(displacement, progress)
                self.event("closure_before_withdrawal", travel_m=progress, following=following)
                if following is not True or progress < stage["minimum_displacement_m"]:
                    return self.fail("articulation", "closure_motion_unverified")
                if self.deadline - self.recorder.step_count < 270:
                    return self.fail("motion", "insufficient_withdrawal_budget")
            if np.linalg.norm(witness.offset) > 0:
                adjusted = touch + movement + witness.offset
                if not self.execute(self.poses((adjusted,), orientation), contact=True,
                                    stop_on_stall=True, precision=stage["travel_precision_m"]):
                    return False
        if not self.grip("open_gripper"):
            return False
        clear = touch + movement + .08 * axis
        if not self.execute(self.poses((clear,), orientation), contact=True, precision=.030):
            return False
        # Keep the side orientation until the open fingers clear the drawer.
        # Rotating during this separate lift can sweep a jaw into the handle.
        if not self.execute(self.poses((clear + (0,0,.15),), orientation), contact=True,
                            precision=.033) or not self.settle():
            return False
        found = self.locate(stage["role"], near=start + movement, rank=False, radius=.09)
        if (self.coupled or self.repair) and found is None:
            fresh = phase_response(
                terminated=bool(self.recorder.terminated or self.recorder.truncated),
                preserved=True, observed=False, progressed=False, relation=None,
                remaining=self.deadline-self.recorder.step_count, reserve=30, tried=False,
            )
            if fresh == "observe":
                prior = self.observation_cameras.get(stage["role"])
                other = "agentview" if prior != "agentview" else "robot0_eye_in_hand"
                found = self.locate(stage["role"], near=start+movement, rank=False, radius=.09, cameras=(other,))
                self.event("articulation_reobserve", alternative_camera=other, visible=found is not None)
        if found is None:
            return self.fail("articulation", "handle_displacement_unobserved")
        center = xyz(found, (.5,.5,.85))
        axis = movement / np.linalg.norm(movement)
        travel = float((center - start) @ axis)
        minimum = stage.get("minimum_displacement_m", .045)
        if (self.adaptive or self.repair) and not stage.get("close",False):
            # The cabinet front provides a repeatable depth reference in the external view.
            front = self.locate("cabinet_face", cameras=("agentview",)) if "cabinet_face" in self.policy["roles"] else None
            if front is not None:
                axis_points = front.points @ axis
                gap = float(np.quantile(axis_points, .12) - center @ axis)
                self.event("front_gap", relative_depth_m=gap, travel_m=travel)
                if (self.coupled or self.repair) and "front_reference_m" in stage:
                    residual = gap - stage["front_reference_m"]
                    coupled = coupled_progress(displacement, travel)
                    decision = phase_response(
                        terminated=bool(self.recorder.terminated or self.recorder.truncated), preserved=True,
                        relation=abs(residual) <= stage["front_tolerance_m"] and travel>=minimum,
                        observed=True, progressed=coupled is True,
                        remaining=self.deadline-self.recorder.step_count, reserve=30, tried=False,
                    )
                    self.event("closure_reference", residual_m=residual, coupled=coupled, decision=decision)
                    if decision != "advance":
                        # After the hand has withdrawn do not blindly repeat a push.
                        # Expose the required intervention to the next development revision.
                        return self.fail("articulation", "change_contact" if decision=="change_contact" else "closure_not_observed")
            elif (self.coupled or self.repair) and "front_reference_m" in stage:
                return self.fail("articulation", "cabinet_unobserved")
        if travel < minimum:
            self.stage_verdicts[self.node] = False
            self.event("articulated", role=stage["role"], travel_m=travel, verdict=False)
            return self.fail("articulation", "handle_did_not_move")
        self.stage_verdicts[self.node] = True
        self.event("articulated", role=stage["role"], travel_m=travel, verdict=True)
        self.relations[self.node] = {
            "verdict": True, "center": center.tolist(), "travel_m": travel,
            "watch": stage["role"], "static": True, "watch_axis": axis.tolist(),
            "watch_step": self.recorder.step_count,
            "watch_minimum_m": minimum,
            "watch_camera": self.observation_cameras[stage["role"]],
        }
        camera = self.observation_cameras[stage["role"]]
        if any(self.node in other.get("protect", ()) for other in self.stages.values()):
            self.protection_patches[self.node] = (found, self.call("get_observation", camera).cameras[camera])
        return True

    def protection_visible(self, relation, expected):
        camera = expected["watch_camera"]
        axis = np.asarray(expected["watch_axis"])
        if relation in self.protection_patches:
            cloud, reference = self.protection_patches[relation]
            actual = self.call("get_observation", camera).cameras[camera]
            displacement = depth_patch_offset(cloud, reference, actual, axis)
            if displacement is not None:
                travel = expected["travel_m"] + displacement
                if abs(travel - expected["watch_minimum_m"]) > .006:
                    return travel >= expected["watch_minimum_m"], "rgbd_patch", displacement
        current = self.locate(expected["watch"], near=expected["center"], rank=False, radius=.08,
                              cameras=(camera,))
        if current is None:
            return None, "localization", None
        delta = xyz(current, (.5, .5, .85)) - expected["center"]
        displacement = float(delta @ axis)
        if np.linalg.norm(delta - displacement * axis) > .025:
            return None, "localization", displacement
        travel = expected["travel_m"] + displacement
        verdict = None if abs(travel - expected["watch_minimum_m"]) <= .006 else travel >= expected["watch_minimum_m"]
        return verdict, "localization", displacement

    def check_protection(self, stage, *, static_only=False):
        for role in stage.get("protect", ()):
            expected = self.relations.get(role, {})
            if static_only and not expected.get("static"):
                continue
            if expected.get("verdict") is not True:
                return self.fail("protection", "required_relation_unverified")
            if "watch" in expected:
                verdict, method, distance = self.protection_visible(role, expected)
                if verdict is None and static_only and self.protection_retreat:
                    retreat, self.protection_retreat = self.protection_retreat, ()
                    if self.execute(retreat, precision=.032):
                        verdict, method, distance = self.protection_visible(role, expected)
                self.event("preserved", role=role, camera=expected["watch_camera"], method=method,
                           delta_m=distance, verdict=verdict)
                expected["watch_step"] = self.recorder.step_count
                expected["verdict"] = verdict
                if verdict is None:
                    return self.fail("protection", "protected_role_unobserved")
                if verdict is False:
                    return self.fail("protection", "protected_role_displaced")
        return True

    def run(self, caller="natural", *, planner="pyroki", probe=None, probe_stage=None, probe_role=None):
        if "caller" in self.receipt or planner not in {"pyroki", "curobo"}:
            raise ValueError("a managed contract runs once with a registered planner")
        alternatives = self.policy.get("caller_stages", {})
        if caller not in {"natural", *self.policy.get("caller_requirements", {}), *alternatives}:
            raise ValueError(f"undeclared contract caller: {caller!r}")
        if self.decision_node is not None and planner != "pyroki":
            raise ValueError("paired DAG candidates use the configured PyRoki planner")
        if probe is not None:
            if (
                probe not in {"empty_grasp", "wrong_object", "premature_release", "occluded_placement",
                              "already_satisfied"}
                or probe_stage not in self.stages
                or (probe == "wrong_object" and probe_role not in self.policy["roles"])
            ):
                raise ValueError("a constructed probe needs a declared stage and probe type")
            self.probe, self.probe_stage, self.probe_role = probe, probe_stage, probe_role
            self.event("constructed_probe", name=probe, stage=probe_stage, substitute_role=probe_role)
        self.stages.update({name: self.stages[name] | fields for name, fields in alternatives.get(caller, {}).items()})
        origin = "constructed_contract" if caller in alternatives else "native"
        if self.diagnostic_pose is not None:
            origin = "constructed_probe"
        self.receipt.update(caller=caller, planner=planner, origin="constructed_probe" if probe else origin)
        self.planner = planner
        self.home = self.wrist()
        self.active = True
        self.failure = None
        self.audit_boundary(f"initial:{caller}", self.recorder.step_count)
        if self.decision_node is None:
            self.audit_boundary("decision", self.recorder.step_count)
        try:
            for role in self.policy.get("bind_at_start", ()):
                self.observations[role] = self.locate(role)
            for name in self.graph.order:
                self.node = name
                self.protection_retreat = ()
                stage = self.stages[name]
                self.event("stage_started", stage=name)
                self.audit_boundary(f"stage_start:{name}", self.recorder.step_count)
                success = self.graph.ready(name) and self.check_protection(stage)
                if success:
                    success = {"pick": self.pick, "place": self.place, "articulate": self.articulate}[stage["op"]](stage)
                if success:
                    success = self.check_protection(stage, static_only=True)
                if name == self.decision_node and self.receipt["requirement"] is not None:
                    self.audit_boundary("decision_end", self.recorder.step_count)
                    step = self.recorder.step_count
                    requirement = Requirement(**self.receipt["requirement"])
                    protection = self.relations.get(requirement.protected_role, {}).get("verdict")
                    self.receipt.update(
                        ticks=step - self.decision_step, holding=self.stage_verdicts.get(name),
                        handoff=self.receipt["handoffs"][-1] if self.handoff is not None else None,
                        stage_protected=protection, episode_protected=protection,
                    )
                    if success and not self.handoff.usable(stage["role"], "primary", self.wrist().frame,
                                                           step, requirement.handoff_error_m):
                        success = self.fail("handoff", "uncertainty_exceeds_contract")
                if not success:
                    self.receipt["failure"] = self.failure
                    return {"ok": False, "stage": self.node, "failure": self.failure}
                if self.manifest.execution_profile in PAIRED_PROFILES:
                    relation = self.stage_verdicts.get(name)
                    self.event("stage_evidence", stage=name, motion_completed=True, relation=relation)
                    if relation is not True and any(name in s.get("after", ()) for s in self.stages.values()):
                        self.fail("verification", "precondition_not_confirmed")
                        self.receipt["failure"] = self.failure
                        return {"ok": False, "stage": name, "failure": self.failure}
                self.graph.commit(name)
                self.event("stage_completed", stage=name)
                self.audit_boundary(f"stage_end:{name}", self.recorder.step_count)
            report = {"ok": True, "completed": list(self.graph.order)}
            if self.manifest.execution_profile in PAIRED_PROFILES:
                # Public observations can establish the current relation. They
                # cannot certify uninterrupted protection between observations.
                report["execution_completed"] = True
                report["last_relation"] = self.stage_verdicts.get(self.node)
                report["continuous_protection"] = (
                    "unverified" if any(s.get("protect") for s in self.stages.values()) else "not_required"
                )
                report["ok"] = report["last_relation"] is True
            return report
        finally:
            for relation in self.relations.values():
                if (relation.get("static") and relation["verdict"] is True
                        and relation["watch_step"] != self.recorder.step_count):
                    # Motion after the last boundary observation invalidates
                    # the positive, even when the controller stops mid-stage.
                    relation["verdict"] = None
            checks = [self.stage_verdicts.get(name) for name in self.graph.order]
            checks.extend(value["verdict"] for value in self.relations.values())
            self.receipt["terminal"] = False if False in checks else True if all(checks) else None
            if self.decision_node is not None:
                protected = self.receipt["protected_role"]
                self.receipt["episode_protected"] = self.relations.get(protected, {}).get("verdict")
            self.active = False

    def save(self, audit):
        atomic_json(self.recorder.root / "evaluation/vericap.json", audit)
        atomic_json(self.recorder.root / "source/vericap.json", self.receipt)
