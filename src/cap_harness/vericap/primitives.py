"""Shared public-observation primitives for the Stage 3 simulation panel."""

from dataclasses import asdict, dataclass
from math import ceil

import numpy as np
from scipy.spatial import cKDTree

from cap_harness.contracts import Pose
from cap_harness.geometry import invert_transform, pose_to_matrix
from cap_harness.runtime import ProgramExecutor

from .contract_session import ContractSession, rotated, xyz
from .evidence import AttachmentHandoff, point_bounds, robust_points, visible_surface_fraction
from .stages import joint_path

CONTACT_PROTOCOL = "stage4-contact-v2"
CONTACT_ARMS = ("A", "C", "B", "BC", "D", "alternate")
ADJACENT = {"front_of": 0, "right_of": 1}
RECESSED = {"in", "shelf", "under"}


def held_bounds(cloud, predicted_center, source_extent):
    """Measure only depth samples compatible with the object lifted with the wrist."""
    if cloud is None:
        return None
    envelope = .65 * source_extent + .034
    near = cloud.points[np.all(np.abs(cloud.points - predicted_center) <= envelope, axis=1)]
    if len(near) < 40:
        return None
    points = robust_points(near, floor=.010)
    return np.quantile(points, (.05, .50, .95), axis=0) if len(points) >= 40 else None


@dataclass(frozen=True)
class ReceivingRegion:
    center: np.ndarray
    low: np.ndarray
    high: np.ndarray
    entry: np.ndarray | None = None

    def witness(self, relation, seen):
        if seen is None:
            return None
        low, center, high = point_bounds(seen)
        if relation in ADJACENT:
            axis = ADJACENT[relation]
            other = 1 - axis
            return bool(self.high[axis] < center[axis] < self.center[axis] + .055
                        and abs(center[other] - self.center[other]) < .055
                        and abs(low[2] - self.center[2]) < .025)
        supported = -.018 <= low[2] - self.center[2] <= .025
        inside = np.all((center[:2] >= self.low[:2]) & (center[:2] <= self.high[:2]))
        if relation == "in":
            inside &= np.all(low[:2] >= self.low[:2] - .018) and np.all(high[:2] <= self.high[:2] + .018)
        if relation in {"shelf", "under"}:
            inside &= high[2] <= self.high[2] + .02
        return bool(inside and supported)


class PrimitiveSession(ContractSession):
    def __init__(self, manifest, declaration, recorder, max_steps, audit_boundary, *, diagnostic=None):
        policy = {"embodiment": "libero", "roles": {}, "stages": [
            {"name": "grasp", "op": "pick"}, {"name": "transfer", "op": "place"},
            {"name": "fixture", "op": "articulate"},
        ]}
        super().__init__(manifest, {"policy": policy}, recorder, max_steps, audit_boundary)
        self.diagnostic = diagnostic
        self.diagnostic_kind = declaration.get("diagnostic")
        self.arm = manifest.contact_arm
        self.planner = "pyroki"
        self.failure = None
        self.home = None
        self.protected = {}
        self.held_position = None
        self.completed_protection = []
        self.protection_tick = None
        self.receipt.update(caller="primary", protocol=CONTACT_PROTOCOL, arm=self.arm,
                            mode=None, origin="constructed_probe" if self.arm in ("B", "BC") else "native",
                            transfers=[], episode_protected=None)

    def executor(self, tools):
        tools.add("vericap_transfer", self.transfer, layer="vericap_stage", capability="vericap", public=True)
        tools.add("vericap_fixture", self.fixture, layer="vericap_stage", capability="vericap", public=True)
        executor = ProgramExecutor(tools, recorder=self.recorder, before_motion=self.before_motion)
        self.tools = executor.public_namespace()
        self.home = self.wrist()
        self.audit_boundary("initial:primary", self.recorder.step_count)
        return executor

    def bind(self, label, *, use_diagnostic=False, **kwargs):
        self.policy["roles"].setdefault(label, {"labels": (label,)})
        if use_diagnostic and self.arm in ("B", "BC") and self.diagnostic_kind == "pregrasp":
            cloud = self.diagnostic.cloud(label)
            self.event("diagnostic_binding", role=label, available=cloud is not None)
            return cloud
        return self.locate(label, **kwargs)

    def ancestors(self, labels):
        self.protected = {label: self.bind(label) for label in dict.fromkeys(labels)}
        for label in self.protected:
            self.audit_boundary(f"preserve_start:{label}", self.recorder.step_count)
            self.event("protection", role=label, verdict=True if self.protected[label] is not None else None)
        if not self.protected:
            return True
        available = all(cloud is not None for cloud in self.protected.values())
        self.protection_tick = self.recorder.step_count
        self.receipt["episode_protected"] = True if available else None
        return available

    def before_motion(self, name):
        super().before_motion(name)
        if not self.active and self.receipt["episode_protected"] is True:
            self.receipt["episode_protected"] = None

    def bind_ordered_pair(self, label, receiver):
        order = {"back": 0, "middle": 1, "front": 2}
        for first, second in ((label, receiver), (receiver, label)):
            word, _, noun = first.partition(" ")
            other, _, other_noun = second.partition(" ")
            if noun == other_noun and word in order and other in order and word != other:
                self.policy["roles"][first] = {
                    "labels": (noun,), "rank": order[word], "sort_axis": ADJACENT["front_of"],
                    "expected_instances": 3,
                }

    def check_ancestors(self):
        if not self.protected:
            return True
        verdicts = []
        for label, before in self.protected.items():
            state = None
            if before is not None:
                a = point_bounds(before)
                contradicted = False
                for camera in ("agentview", "robot0_eye_in_hand"):
                    now = self.bind(label, near=a[1], radius=.08, rank=False, cameras=(camera,))
                    frame = self.call("get_observation", camera).cameras[camera]
                    support, exposed = visible_surface_fraction(before, frame, exclude_near=self.held_position)
                    if support >= .55:
                        state = True
                        break
                    if now is not None:
                        b = point_bounds(now)
                        drift = np.linalg.norm(b[1] - a[1])
                        if self.held_position is not None and np.linalg.norm(b[1] - self.held_position) < .045:
                            continue
                        if np.all(b[2] - b[0] >= .55 * (a[2] - a[0])):
                            if drift < .018:
                                state = True
                                break
                            contradicted |= drift > .035 and exposed >= .55
                if state is None and contradicted:
                    state = False
            self.event("protection", role=label, verdict=state)
            verdicts.append(state)
        current = False if False in verdicts else True if verdicts and all(verdicts) else None
        self.protection_tick = self.recorder.step_count
        if self.receipt["episode_protected"] is not False:
            self.receipt["episode_protected"] = current
        return not verdicts or self.receipt["episode_protected"] is True

    def finish_protection(self):
        if not self.protected:
            return
        for label in self.protected:
            self.audit_boundary(f"preserve_end:{label}", self.recorder.step_count)
        verdict = self.receipt["episode_protected"]
        if verdict is True and self.protection_tick != self.recorder.step_count:
            verdict = None
        self.completed_protection.append(verdict)
        self.receipt["episode_protected"] = (False if False in self.completed_protection else
                                             True if all(self.completed_protection) else None)
        self.protected.clear()

    def routes(self, mode, source, handle):
        low, _, high = point_bounds(source)
        mid = (low + high) / 2
        frame = self.home.frame
        datum = self.home.quaternion_wxyz
        size = high - low
        position = mid.copy()
        position[2] = high[2] - min(.026, .44 * size[2])
        lift = np.array((0., 0., .13))
        if mode == "rim":
            position[1] = high[1] - min(.012, .20 * size[1])
            position[2] = max(high[2] - .009, low[2] + .006)
        if mode == "edge":
            upper = source.points[source.points[:, 2] >= high[2] - .025]
            if len(upper) < 8:
                return ()
            position[:2] = np.median(upper[:, :2], axis=0)
            position[2] = high[2] - min(.020, .22 * size[2])
            datum = self.across(upper[:, :2])
            lift = np.array((0., 0., .095))
        if mode == "handle":
            if handle is None:
                return ()
            position = xyz(handle, (.50, .50, .42))
            position[2] = max(low[2] + .011, position[2] - .017)
            datum = self.across(handle.points[:, :2])
        if mode == "side":
            position[2] = max(position[2], low[2] + .027)
            side = np.array((0., size[1] / 2 + .043, 0.))
            wrist = self.wrist()
            above_wrist = Pose((*wrist.position[:2], max(wrist.position[2], position[2] + .16)), datum, frame)
            return tuple(
                (above_wrist,
                 *self.poses((position + offset + lift, position + .5 * offset + (0., 0., .049),
                              position, position + lift), rotated(self.home, 0, angle)))
                for offset, angle in ((side, -38.), (-side, 38.))
            )
        yaws = (0., 180.) if mode in {"handle", "edge"} else (0., 90.)
        if mode == "top" and min(size[:2]) > .094:
            return ()
        pose = Pose(position, datum, frame)
        paths = []
        for yaw in yaws:
            q = rotated(pose, 2, yaw)
            if mode == "top":
                jaw = pose_to_matrix(Pose(position, q, frame))[:2, 0]
                jaw_width = np.diff(np.quantile(source.points[:, :2] @ jaw, (.05, .95)))[0]
                if jaw_width > .072:
                    continue
            paths.append(self.poses((position + lift, position, position + lift), q))
        return tuple(paths)

    def across(self, xy):
        _, vectors = np.linalg.eigh(np.cov(xy.T))
        normal = vectors[:, 0]
        jaw = pose_to_matrix(self.home)[:2, 0]
        yaw = np.rad2deg(np.arctan2(normal[1], normal[0]) - np.arctan2(jaw[1], jaw[0]))
        return rotated(self.home, 2, (yaw + 90.) % 180. - 90.)

    def target(self, relation, receiver, source):
        low, center, high = point_bounds(receiver)
        goal = center.copy()
        goal[:2] = (low[:2] + high[:2]) / 2
        goal[2] = high[2]
        entry = None
        if relation in ADJACENT:
            low_load, _, high_load = point_bounds(source)
            axis = ADJACENT[relation]
            goal[axis] = high[axis] + .012 + (high_load - low_load)[axis] / 2
            goal[2] = min(low[2], low_load[2])
        elif relation == "in":
            half = .34 * (high - low)[:2]
            inner = receiver.points[np.all(np.abs(receiver.points[:, :2] - goal[:2]) <= half, axis=1)]
            goal[2] = float(np.quantile(inner[:, 2], .15)) if len(inner) >= 20 else low[2]
        elif relation in {"shelf", "under"}:
            goal[2] = low[2]
            toward_robot = self.home.position[:2] - goal[:2]
            axis = int(np.argmin((high - low)[:2]))
            entry = np.zeros(3)
            entry[axis] = np.copysign((high - low)[axis] / 2 + .10, toward_robot[axis])
        return ReceivingRegion(goal, low, high, entry)

    def suffix(self, relation, region, handoff, wrist):
        gap = .008 if relation in RECESSED else .012
        if relation == "in" and handoff.mode == "side":
            gap += min(.035, .45 * (region.high[2] - region.center[2]))
        drop = handoff.placement_pose(region.center, gap)
        high = max(wrist.position[2], drop.position[2] + .108)
        over = Pose((*drop.position[:2], high), drop.quaternion_wxyz, drop.frame)
        lift = Pose((*wrist.position[:2], high), drop.quaternion_wxyz, drop.frame)
        if region.entry is not None:
            mouth = drop.position + region.entry
            rim = Pose((*mouth[:2], high), drop.quaternion_wxyz, drop.frame)
            entrance = Pose(mouth, drop.quaternion_wxyz, drop.frame)
            middle = Pose((entrance.position + drop.position) / 2, drop.quaternion_wxyz, drop.frame)
            return (lift, rim, entrance, middle, drop), (middle, entrance, rim)
        return (lift, over, drop), (over,)

    def obstacles(self, source, receiver):
        frame = self.call("get_observation", "agentview").cameras["agentview"]
        ys, xs = np.mgrid[:frame.depth_m.shape[0]:8, :frame.depth_m.shape[1]:8]
        zs = frame.depth_m[ys, xs]
        focal = frame.intrinsics
        xyz = np.stack(((xs - focal[0,2]) / focal[0,0] * zs,
                        (ys - focal[1,2]) / focal[1,1] * zs, zs), axis=-1).reshape(-1, 3)
        xyz = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > .08)]
        camera = pose_to_matrix(frame.camera_pose)
        xyz = xyz @ camera[:3,:3].T + camera[:3,3]
        low, _, high = point_bounds(source)
        floor = low[2] + .019
        xyz = xyz[xyz[:, 2] > floor]
        for cloud in (source, receiver):
            low, _, high = point_bounds(cloud)
            xyz = xyz[~np.all((xyz >= low - .015) & (xyz <= high + .015), axis=1)]
        return cKDTree(xyz)

    def preflight(self, options, relation, source, receiver, region, handle, *, chart):
        low, center, high = point_bounds(source)
        scene = self.obstacles(source, receiver)
        start_joints = self.call("get_robot_state").joint_positions["primary"]
        plans = []
        for mode in options:
            best = None
            for path in self.routes(mode, source, handle):
                grip = path[-2]
                handoff = AttachmentHandoff("target", "primary", mode, grip.frame, self.recorder.step_count,
                                            self.deadline, "preflight", tuple(grip.quaternion_wxyz),
                                            float(grip.position[2] - low[2]), .020,
                                            tuple((center - grip.position)[:2]))
                suffix, retreat = self.suffix(relation, region, handoff, path[-1])
                # Include the hand path and a sparse envelope of the carried geometry.
                hand = path[:-1]
                carry = (path[-1], *suffix)
                span = (high - low) / 2
                envelope = np.asarray([(0, 0, 0), (-span[0], 0, 0), (span[0], 0, 0),
                                       (0, -span[1], 0), (0, span[1], 0), (0, 0, -span[2])])
                wrist_offset = center - grip.position
                payload = np.concatenate([
                    np.linspace(a.position, b.position, 8)[:, None, :] + (wrist_offset + envelope)[None, :, :]
                    for a, b in zip(carry, carry[1:])
                ]).reshape(-1, 3)
                tool = np.concatenate([np.linspace(a.position, b.position, 6) for a, b in zip(hand, hand[1:])])
                grasp_clearance = float(np.min(scene.query(tool)[0])) if scene.n else .5
                load_clearance = float(np.min(scene.query(payload)[0])) if scene.n else .5
                if mode == "side" and grasp_clearance < .015:
                    continue
                route = joint_path(self.call, (*path, *suffix, *retreat), start_joints=start_joints)
                if route is None:
                    continue
                ticks = ceil(route[0] / .015) + 10 * (len(path) + len(suffix) + len(retreat)) + 58
                reserved = ticks + 90
                if reserved > self.deadline - self.recorder.step_count:
                    continue
                penalty = 1200 * max(0., .033 - grasp_clearance) + 1000 * max(0., .024 - load_clearance)
                grasp_joints = route[1][:len(path)]
                grasp_distance = np.max(np.abs(np.diff((start_joints, *grasp_joints), axis=0)), axis=1).sum()
                grasp_ticks = ceil(grasp_distance / .015) + 10 * len(path) + 38
                candidate = {"mode": mode, "path": path, "grasp_joints": route[1][:len(path)], "ticks": ticks,
                             "predicted_grasp_ticks": grasp_ticks, "predicted_suffix_ticks": ticks - grasp_ticks,
                             "reserved_ticks": reserved, "grasp_clearance_m": grasp_clearance,
                             "load_clearance_m": load_clearance, "rank_cost": ticks + penalty}
                if best is None or candidate["rank_cost"] < best["rank_cost"]:
                    best = candidate
            if best is not None:
                plans.append(best)
        if chart is not None:
            chart.update(source_extent_m=(high - low).tolist(), source_points=len(source.points),
                         receiver_extent_m=(point_bounds(receiver)[2] - point_bounds(receiver)[0]).tolist(),
                         feasible=[{k: v for k, v in p.items() if k not in ("path", "grasp_joints")} for p in plans])
        return sorted(plans, key=lambda p: (p["rank_cost"], p["mode"]))

    def acquire(self, label, source, plan):
        self.node = "grasp"
        path, joints = plan["path"], plan["grasp_joints"]
        start = self.recorder.step_count
        if not self.grip("open_gripper") or not self.execute(path[:-2], precision=.025, joints=joints[:-2]):
            return None
        if not self.execute(path[-2:-1], precision=.019, contact=True, joints=joints[-2:-1]):
            return None
        wrist_at_contact = self.wrist()
        before_pose = None
        if self.arm in ("B", "BC") and self.diagnostic_kind == "postgrasp":
            before_pose = self.diagnostic.pose(label)
        if not self.grip("close_gripper") or not self.execute(path[-1:], precision=.023, contact=True, joints=joints[-1:]):
            return None
        wrist = self.wrist()
        low, center, high = point_bounds(source)
        delta = wrist.position - wrist_at_contact.position
        seen = self.bind(label, near=center + delta, cameras=("agentview", "robot0_eye_in_hand"), rank=False, radius=.13)
        self.audit_boundary(f"held:{label}", self.recorder.step_count)
        measured = held_bounds(seen, center + delta, high - low)
        if measured is None:
            self.fail("handoff", "target_not_observed_after_lift")
            return None
        if measured[1][2] - center[2] < .043:
            self.fail("handoff", "target_not_lifted")
            return None
        if before_pose is not None:
            moved = self.diagnostic.pose(label) @ invert_transform(before_pose)
            estimates = np.quantile(source.points @ moved[:3,:3].T + moved[:3,3], (.05,.5,.95), axis=0)
            origin = "postgrasp_pose_probe"
        elif np.all((measured[2] - measured[0])[:2] >= .65 * (high - low)[:2]):
            estimates, origin = measured, "postgrasp_rgbd"
        else:
            estimates, origin = (low + delta, center + delta, high + delta), "translated_source"
        handoff = AttachmentHandoff(label, "primary", plan["mode"], wrist.frame, self.recorder.step_count,
                                    self.deadline, origin, tuple(wrist.quaternion_wxyz),
                                    float(wrist.position[2] - estimates[0][2]), .025,
                                    tuple((estimates[1] - wrist.position)[:2]))
        self.event("handoff_geometry", role=label, source=origin, grasp_ticks=self.recorder.step_count - start,
                   measured_bottom_m=float(measured[0][2]), used_bottom_m=float(estimates[0][2]))
        return handoff

    def transfer(self, label, receiver, relation="on", *, contacts=("top", "side"), handle=None, preserve=()):
        if relation not in ("on", "in", "right_of", "front_of", "shelf", "under"):
            raise ValueError("unknown receiving relation")
        if not contacts or any(mode not in {"top", "side", "rim", "edge", "handle"} for mode in contacts):
            raise ValueError("unknown contact")
        self.node = "grasp"
        self.active = True
        self.failure = None
        item = {"role": label, "receiver": receiver, "relation": relation, "start": self.recorder.step_count,
                "reached": False, "selected": None, "recovered": False}
        self.receipt["transfers"].append(item)
        try:
            self.audit_boundary(f"transfer_start:{label}", self.recorder.step_count)
            self.bind_ordered_pair(label, receiver)
            if not self.ancestors(preserve):
                return {"ok": self.fail("protection", "preserved_role_unverified")}
            if len(self.receipt["transfers"]) == 1:
                self.audit_boundary("decision", self.recorder.step_count)
            item["reached"] = True
            source = self.bind(label, use_diagnostic=True)
            destination = self.bind(receiver, use_diagnostic=True)
            handle_cloud = self.bind(handle, use_diagnostic=True) if handle else None
            if source is None or destination is None:
                return {"ok": self.fail("perception", "source_or_receiver_unlocalized")}
            if np.linalg.norm(point_bounds(source)[1] - point_bounds(destination)[1]) < .025:
                return {"ok": self.fail("perception", "same_source_and_receiver")}
            region = self.target(relation, destination, source)
            item["receiving_region"] = {
                "center_m": region.center.tolist(), "low_m": region.low.tolist(), "high_m": region.high.tolist(),
                "entry_m": None if region.entry is None else region.entry.tolist(),
            }
            plans = self.preflight(contacts, relation, source, destination, region, handle_cloud, chart=item)
            if self.arm in ("A", "B"):
                choices = [p for p in plans if p["mode"] == contacts[0]]
            else:
                choices = plans[1:2] if self.arm == "alternate" else plans
            if not choices:
                return {"ok": self.fail("preflight", "candidate_unavailable")}
            plan = choices[0]
            item["selected"] = plan["mode"]
            self.receipt["mode"] = plan["mode"]
            handoff = self.acquire(label, source, plan)
            if handoff is None and self.arm == "D" and self.recorder.step_count < self.deadline - 240:
                stationary = self.bind(label, near=point_bounds(source)[1], rank=False, radius=.07)
                if stationary is not None and np.linalg.norm(point_bounds(stationary)[1] - point_bounds(source)[1]) < .022:
                    item["recovery_start"] = self.recorder.step_count
                    self.event("recovery", action="rebind_stationary_target")
                    retreat = self.wrist()
                    safe = Pose(retreat.position + (0.,0.,.095), retreat.quaternion_wxyz, retreat.frame)
                    if self.grip("open_gripper") and self.execute((safe,), precision=.023):
                        retries = self.preflight((plan["mode"],), relation, stationary, destination,
                                                 region, handle_cloud, chart=None)
                        if retries:
                            handoff = self.acquire(label, stationary, retries[0])
                            if handoff is not None:
                                self.failure = None
                    item["recovered"] = handoff is not None
                    item["recovery_ticks"] = self.recorder.step_count - item["recovery_start"]
            if handoff is None:
                return {"ok": False}
            item["handoff"] = asdict(handoff)
            item["grasp_end"] = self.recorder.step_count
            self.node = "transfer"
            path, retreat = self.suffix(relation, region, handoff, self.wrist())
            if not self.execute(path[:-1], precision=.025) or not self.execute(path[-1:], precision=.019, contact=True):
                return {"ok": False}
            item["release_at"] = self.recorder.step_count
            self.held_position = region.center + (0., 0., (point_bounds(source)[2][2] - point_bounds(source)[0][2]) / 2)
            if not self.check_ancestors():
                return {"ok": self.fail("protection", "preservation_unverified_at_release")}
            if not self.grip("open_gripper") or not self.execute(retreat, precision=.026) or not self.settle():
                return {"ok": False}
            self.audit_boundary(f"transfer_settled:{label}", self.recorder.step_count)
            self.held_position = None
            if not self.check_ancestors():
                return {"ok": self.fail("protection", "preservation_unverified_after_release")}
            seen = self.bind(label, near=region.center, rank=False, radius=.18)
            verdict = region.witness(relation, seen)
            item["online"] = verdict
            self.receipt["terminal"] = verdict
            return {"ok": verdict is True}
        finally:
            self.held_position = None
            self.finish_protection()
            self.active = False
            item["end"] = self.recorder.step_count
            item["failure"] = self.failure
            if "online" not in item:
                self.receipt["terminal"] = None
            self.receipt["failure"] = self.failure

    def fixture(self, handle, operation):
        """Operate a visually bound fixture with the shared linear contact primitive."""
        if operation not in ("open_drawer", "close_drawer", "turn_on_stove"):
            raise ValueError("unsupported fixture operation")
        self.node = "fixture"
        self.active = True
        self.failure = None
        self.receipt["terminal"] = None
        try:
            if operation == "turn_on_stove":
                return {"ok": self.fail("capability", "rotary_fixture_unavailable")}
            cloud = self.bind(handle)
            if cloud is None:
                return {"ok": self.fail("perception", "fixture_handle_unlocalized")}
            self.observations[handle] = cloud
            sign = 1 if operation == "open_drawer" else -1
            # Linear range is a shared Panda drawer calibration.
            result = self.articulate({"role": handle, "direction": (0, sign, 0), "travel_m": .18,
                                      "tip_deg": -90, "close": sign > 0, "minimum_displacement_m": .11,
                                      "travel_precision_m": .034})
            self.receipt["terminal"] = result
            return {"ok": result}
        finally:
            self.active = False
            self.receipt["failure"] = self.failure
