"""Independent simulator evidence for open programs and contact probes."""

from collections import deque
from itertools import product

import numpy as np

from cap_harness.contracts import PointCloud
from cap_harness.geometry import invert_transform, pose_to_matrix

from .contact_score import (
    SETTLEMENT_TICKS,
    conjunction,
    contact_terminal,
    settlement_complete,
    settlement_stability,
)

__all__ = ["SETTLEMENT_TICKS", "ContactAudit"]


class ContactAudit:
    def __init__(self, adapter, declaration, *, open_program=False, settlement_ticks=0):
        self.adapter = adapter
        self.env = adapter.native_env.env
        self.bindings = declaration["bindings"]
        self.layout = self.env.sim.data.qpos.tolist()
        self.decision_layout = self.decision_step = None
        self.protected = {}
        self.active_protection = {}
        self.protection_max_m = {}
        self.pose_samples = []
        self.transfer_starts = {}
        self.releases = {}
        self.goals = deque(maxlen=3)
        self.first_success = None
        self.base = adapter._base_from_world()
        self.initial_success = bool(adapter.check_success())
        if settlement_ticks and self.initial_success:
            self.first_success = 0
        self.open_program = open_program
        self.settlement_ticks = settlement_ticks
        self.settlement = None
        self.missing_steps = []
        required = declaration.get("required", {})
        releases = tuple(required.get("released", ()))
        keep = tuple(required.get("preserve_position", ()))
        if set(releases + keep) - self.bindings.keys():
            raise ValueError("every required audit role needs an independent binding")
        self.required_coverage = {label: deque(maxlen=3) for label in releases}
        self.required_preservation = set(keep)
        for label in keep:
            initial = self.pose(label)
            self.active_protection[label] = initial
            self.protected[label] = True if initial is not None else None
            self.protection_max_m[label] = 0.
        self.localizations = []
        self.tilt_limits = required.get('preserve_tilt_rad', {})
        self.joint_limits = required.get('preserve_joint_range', {})
        if (set(self.tilt_limits) | set(self.joint_limits)) - self.bindings.keys():
            raise ValueError('every required tilt and joint role needs an independent binding')
        for angle in self.tilt_limits.values():
            if not np.isfinite(angle) or not 0 < angle <= np.pi:
                raise ValueError('preserve_tilt_rad limits must be in (0, pi]')
        for band in self.joint_limits.values():
            if len(band) != 2 or not np.all(np.isfinite(band)) or band[0] > band[1]:
                raise ValueError('preserve_joint_range needs ordered finite endpoints')
        self.tilt_start = {role: self.pose(role) for role in self.tilt_limits}
        self.tilt_max = dict.fromkeys(self.tilt_limits)
        self.tilt_verdicts = dict.fromkeys(self.tilt_limits, True)
        self.joint_verdicts = dict.fromkeys(self.joint_limits, True)
        self.joint_samples = {}
        self.check_targets = declaration.get('open_check_targets', {})
        if set(self.check_targets.values()) - self.bindings.keys():
            raise ValueError('open_check_targets must name independent audit bindings')
        self.check_anchors = {}
        self.checks = []
        self._update_preservation()

    @staticmethod
    def _update_verdict(verdicts, role, satisfied):
        verdicts[role] = conjunction((verdicts[role], satisfied))

    def _update_preservation(self):
        for role, limit in self.tilt_limits.items():
            start, now = self.tilt_start[role], self.pose(role)
            if start is None or now is None:
                self._update_verdict(self.tilt_verdicts, role, None)
                continue
            angle = float(np.arccos(np.clip(start[:3, 2] @ now[:3, 2], -1., 1.)))
            self.tilt_max[role] = max(self.tilt_max[role] or 0., angle)
            self._update_verdict(self.tilt_verdicts, role, angle <= limit)
        for role, (low, high) in self.joint_limits.items():
            name = self.bindings[role].removeprefix('joint:')
            sim = self.env.sim
            value = float(sim.data.get_joint_qpos(name)) if name in sim.model.joint_names else None
            if value is not None and not np.isfinite(value):
                value = None
            if value is not None:
                seen_low, seen_high = self.joint_samples.get(role, (value, value))
                self.joint_samples[role] = (min(seen_low, value), max(seen_high, value))
            self._update_verdict(self.joint_verdicts, role, None if value is None else low <= value <= high)

    def open_checkpoint(
        self, kind, label, step, receiver=None, *, camera="agentview", event_id=None, anchor_event_id=None,
    ):
        role = self.check_targets.get(label)
        pose = self.pose(role)
        key = (label, camera)
        wrist = None
        if pose is not None and kind in ("anchor", "holding"):
            wrist = pose_to_matrix(self.adapter.get_robot_state().end_effector_poses["primary"])
        if kind == 'anchor':
            self.check_anchors[key] = (event_id, pose, wrist)
        ref_id, reference, start_wrist = self.check_anchors.get(key, (None, None, None))
        if ref_id != anchor_event_id or kind in ('anchor', 'contained'):
            reference = start_wrist = None
        released = self.released(role)
        displacement = None if reference is None or pose is None else float(np.linalg.norm(pose[:3, 3] - reference[:3, 3]))
        verdict, holding = None, {}
        if kind == 'anchor':
            verdict = True if pose is not None else None
        elif kind == 'holding':
            verdict, holding = self._holding(role, reference, pose, start_wrist, wrist, released)
        elif kind == 'released':
            verdict = released
        elif kind == 'preserved' and displacement is not None:
            verdict = displacement <= .025
        elif kind == 'contained' and role is not None and receiver in self.check_targets:
            states = self.env.object_states_dict
            target = self.bindings[role].removeprefix('site:')
            binding = self.bindings[self.check_targets[receiver]]
            container = binding.removeprefix('site:')
            if (target in states and container in states and
                    (binding.startswith('site:') or hasattr(self.env.get_object(container), 'in_box'))):
                verdict = bool(self.env._eval_predicate(('in', target, container)))
        self.checks.append({
            'step': step, 'check': kind, 'label': label, 'receiver': receiver, 'camera': camera,
            'event_id': event_id, 'anchor_event_id': anchor_event_id, 'role': role, 'truth': verdict,
            'object_displacement_m': displacement, 'gripper_contact': None if released is None else not released,
            **holding,
        })

    def _holding(self, role, reference, pose, start_wrist, wrist, released):
        if released is True:
            return False, {}
        if any(value is None for value in (reference, pose, start_wrist, wrist, released)):
            return None, {}
        item = self.env.objects_dict.get(self.bindings.get(role))
        grasp = getattr(self.env, "_check_grasp", None)
        bilateral = grasp(self.env.robots[0].gripper, item) if callable(grasp) else None
        lift = float(pose[2, 3] - reference[2, 3])
        wrist_lift = float(wrist[2, 3] - start_wrist[2, 3])
        start_relative = (invert_transform(start_wrist) @ reference)[:3, 3]
        relative = (invert_transform(wrist) @ pose)[:3, 3]
        drift = float(np.linalg.norm(relative - start_relative))
        metrics = {'bilateral_finger_contact': bilateral, 'object_lift_m': lift,
                   'wrist_lift_m': wrist_lift, 'wrist_relative_change_m': drift}
        if bilateral and lift >= .025 and wrist_lift >= .025 and drift <= .025:
            return True, metrics
        if wrist_lift >= .025 and (lift <= .010 or drift > .045):
            return False, metrics
        return None, metrics

    def binding(self, label):
        name = self.bindings.get(label)
        if name is None:
            return None, None
        if name.startswith("site:"):
            return "site", name.removeprefix("site:")
        if name.startswith("body:"):
            return "body", name.removeprefix("body:")
        if name.startswith("geom:"):
            return "geom", name.removeprefix("geom:")
        item = self.env.objects_dict.get(name)
        if item is None:
            item = self.env.fixtures_dict.get(name)
        return ("body", item.root_body) if item is not None else (None, None)

    def pose(self, label):
        kind, name = self.binding(label)
        if name is None:
            return None
        sim = self.env.sim
        data = sim.data
        transform = np.eye(4)
        if name not in getattr(sim.model, f"{kind}_names"):
            return None
        index = getattr(sim.model, f"{kind}_name2id")(name)
        transform[:3,:3] = getattr(data, f"{kind}_xmat")[index].reshape(3, 3)
        transform[:3,3] = getattr(data, f"{kind}_xpos")[index]
        return self.base @ transform if np.all(np.isfinite(transform)) else None

    def cloud(self, label):
        kind, name = self.binding(label)
        pose = self.pose(label)
        if pose is None:
            return None
        sim = self.env.sim
        grid = np.asarray(list(product(np.linspace(-1, 1, 7), repeat=3)))
        if kind == "site":
            size = np.maximum(sim.model.site_size[sim.model.site_name2id(name)], .003)
            points = grid * size @ pose[:3,:3].T + pose[:3,3]
        else:
            model, data = sim.model, sim.data
            if kind == "geom":
                ids = [model.geom_name2id(name)]
            else:
                bodies = {model.body_name2id(name)}
                for child in range(1, model.nbody):
                    if int(model.body_parentid[child]) in bodies:
                        bodies.add(child)
                ids = np.flatnonzero(np.isin(model.geom_bodyid, tuple(bodies)))
            points = []
            for geom in ids:
                if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                    continue
                mesh = int(model.geom_dataid[geom])
                if mesh >= 0:
                    start = int(model.mesh_vertadr[mesh])
                    local = np.asarray(model.mesh_vert[start:start + model.mesh_vertnum[mesh]])
                else:
                    center, size = model.geom_aabb[geom].reshape(2, 3)
                    surface = grid[np.any(np.abs(grid) == 1, axis=1)]
                    local = center + surface * size
                rotation = data.geom_xmat[geom].reshape(3, 3)
                points.append(local @ rotation.T + data.geom_xpos[geom])
            if not points:
                return None
            points = np.concatenate(points) @ self.base[:3,:3].T + self.base[:3,3]
        return PointCloud(points=points, frame=self.adapter.get_robot_state().end_effector_poses["primary"].frame)

    def mark(self, boundary, step):
        if boundary == "decision":
            self.decision_step = step
            self.decision_layout = self.env.sim.data.qpos.tolist()
        if boundary.startswith("preserve_start:"):
            label = boundary.split(":", 1)[1]
            if label not in self.required_preservation:
                pose = self.pose(label)
                self.active_protection[label] = pose
                self.protection_max_m.setdefault(label, 0.)
                self.protected.setdefault(label, True)
                self._update_verdict(self.protected, label, None if pose is None else True)
        if boundary.startswith("preserve_end:"):
            label = boundary.split(":", 1)[1]
            if label not in self.required_preservation and label in self.active_protection:
                self._update_position(label, self.active_protection[label])
                self.active_protection.pop(label)
        if boundary.startswith("transfer_start:"):
            label = boundary.split(":", 1)[1]
            self.transfer_starts[label] = self.pose(label)
            self.releases[label] = False
        if boundary.startswith("transfer_settled:"):
            label = boundary.split(":", 1)[1]
            self.releases[label] = self.released(label)
        if boundary.startswith("held:"):
            label = boundary.split(":", 1)[1]
            pose = self.pose(label)
            if pose is not None:
                wrist = self.adapter.get_robot_state().end_effector_poses["primary"]
                relative = invert_transform(pose_to_matrix(wrist)) @ pose
                truth = self.cloud(label)
                bottom = None if truth is None else float(wrist.position[2] - np.quantile(truth.points[:,2], .05))
                start = self.transfer_starts.get(label)
                tilt = None if start is None else float(np.arccos(np.clip(start[:3, 2] @ pose[:3, 2], -1., 1.)))
                self.pose_samples.append({"role": label, "step": step, "object_in_eef": relative.tolist(),
                                          "eef_to_bottom_m": bottom, "tilt_change_rad": tilt})

    def released(self, label):
        item = self.env.objects_dict.get(self.bindings.get(label))
        if item is None:
            return None
        return not self.env.check_contact(item, self.env.robots[0].gripper)

    def after_step(self, step):
        self._update_preservation()
        goal = self.adapter.check_success()
        if self.settlement is not None:
            self.settlement["native_goal_trace"].append({"step": step, "goal": bool(goal)})
        elif goal and self.first_success is None:
            self.first_success = step
        self.goals.append(bool(goal))
        for label, history in self.required_coverage.items():
            history.append(self.released(label))
        for label, initial in self.active_protection.items():
            self._update_position(label, initial)

    def _update_position(self, label, initial):
        now = self.pose(label)
        if initial is None or now is None:
            self._update_verdict(self.protected, label, None)
            return
        distance = float(np.linalg.norm(now[:3, 3] - initial[:3, 3]))
        self.protection_max_m[label] = max(self.protection_max_m[label], distance)
        self._update_verdict(self.protected, label, distance <= .025)

    def observation_gap(self, step):
        self.missing_steps.append(step)
        if self.settlement is not None:
            self.settlement["native_goal_trace"].append({"step": step, "goal": None})
        self.goals.append(None)
        for history in self.required_coverage.values():
            history.append(None)
        for label in self.active_protection:
            self._update_verdict(self.protected, label, None)
        for verdicts in (self.tilt_verdicts, self.joint_verdicts):
            for role in verdicts:
                self._update_verdict(verdicts, role, None)

    def begin_settlement(self):
        self.settlement = {
            "budget": self.settlement_ticks, "status": "pending",
            "native_at_policy_stop": bool(self.adapter.check_success()),
            "released_at_policy_stop": {label: self.released(label) for label in self.required_coverage},
            "native_goal_trace": [],
        }
        self.goals = deque(maxlen=self.settlement_ticks)
        self.required_coverage = {label: deque(maxlen=self.settlement_ticks) for label in self.required_coverage}

    def finish_settlement(self, status):
        self.settlement["status"] = status
        self.settlement["first_success_step"] = next((
            row["step"] for row in self.settlement["native_goal_trace"] if row["goal"] is True
        ), None)

    def report(self):
        final = bool(self.adapter.check_success())
        protected = self.protected
        protections = (*protected.values(), *self.tilt_verdicts.values(), *self.joint_verdicts.values())
        preserve = conjunction(protections)
        stable = conjunction((final, *self.goals))
        final_releases = {label: self.released(label) if value is True else value
                          for label, value in self.releases.items()}
        if self.settlement_ticks:
            settlement = self.settlement or {}
            completed = settlement_complete(settlement, self.settlement_ticks)
            if self.settlement is not None:
                stable = settlement_stability(final, settlement, self.settlement_ticks)
            else:
                stable = conjunction((stable, None))
        elif len(self.goals) < 3:
            stable = False
        for label, history in self.required_coverage.items():
            values = (*history, self.released(label))
            if self.settlement_ticks:
                values = (*values, settlement.get("released_at_policy_stop", {}).get(label),
                          True if completed else None)
            elif len(history) < 3:
                values = (*values, False)
            if not self.open_program:
                values = (*values, self.releases.get(label, False))
            final_releases[label] = conjunction(values)
        protocol = contact_terminal(stable, preserve, final_releases.values(), self.missing_steps)
        return {
            "layout": self.layout, "decision_layout": self.decision_layout, "decision_step": self.decision_step,
            "native_success": final, "native_initial": self.initial_success,
            "native_first": self.first_success, "stable": stable,
            "protection_required": bool(protections), "protected_relations": protected,
            "episode_protected": preserve if protections else None, "protection_max_translation_m": self.protection_max_m,
            "attachment_samples": self.pose_samples, "released_at_settlement_and_final": final_releases,
            "diagnostic_localizations": self.localizations, "protocol_success": protocol,
            'protected_tilt': dict(self.tilt_verdicts), 'protection_max_tilt_rad': dict(self.tilt_max),
            'protected_joints': dict(self.joint_verdicts), 'protection_joint_span': dict(self.joint_samples),
            'open_checkpoints': self.checks,
            "settlement": self.settlement, "missing_observation_steps": self.missing_steps,
        }
