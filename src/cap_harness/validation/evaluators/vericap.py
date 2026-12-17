"""Private native verification of declared scene roles and relations."""

from collections import deque
import json

import numpy as np

from cap_harness.vericap.task import declaration_path, task_declaration


def audit_declaration(scope: str) -> dict:
    path = declaration_path(scope, "vericap_audit")
    return {**task_declaration(scope), "audit": json.loads(path.read_text(encoding="utf-8"))}


class SubgoalAuditOracle:
    """Read the simulator through the audit declaration only."""

    def __init__(self, native_env, declaration: dict, *, window: int = 3) -> None:
        policy, audit = declaration["policy"], declaration["audit"]
        self.env = native_env.env if policy["embodiment"] == "libero" else native_env
        objects = self.env.objects_dict if policy["embodiment"] == "libero" else vars(self.env)
        self.window = window
        self.history = deque(maxlen=window)
        self.initial = None
        self.caller = None
        self.labels = {}
        self.unavailable = {}
        self.predicate = audit["predicate"]
        self.relation = tuple(audit.get("relation", ()))
        self.original_support_geom = audit.get("original_support_geom")
        self.table_offset_m = policy["table_offset_m"]
        self.target, self.receiver, self.protected = (
            objects.get(audit[role]) for role in ("target", "receiver", "protected")
        )
        for role in ("target", "receiver", "protected"):
            if getattr(self, role) is None:
                self.unavailable[role] = "unbound_native_entity"

    def _pose(self, item):
        if item is None:
            return None, None
        body = self.env.sim.model.body_name2id(item.root_body)
        data = self.env.sim.data
        return data.body_xpos[body].copy(), data.body_xquat[body].copy()

    def _layout(self) -> list:
        return np.round(self.env.sim.data.qpos, 4).tolist()

    def _sample(self, step: int) -> dict:
        target, _ = self._pose(self.target)
        protected, quat = self._pose(self.protected)
        receiver, _ = self._pose(self.receiver)
        return {
            "step": step, "target": target, "protected": protected, "quat": quat,
            "receiver": receiver, "holding": None if self.target is None else bool(
                self.env._check_grasp(self.env.robots[0].gripper, self.target)
            ),
        }

    def after_step(self, step: int) -> None:
        if self.initial is None:
            return
        row = self._sample(step)
        row["placed"] = self._placed(row)
        if row["target"] is not None and self.initial["target"] is not None and self.original_support_geom:
            row["lift_clear"] = bool(
                row["target"][2] - self.initial["target"][2] >= 0.02
                and not self.env.check_contact(self.target, self.original_support_geom)
            )
        elif self.original_support_geom is None:
            self.unavailable["lift_clear"] = "unbound_original_support"
        self.history.append(row)
        if row["protected"] is not None:
            protected_m, protected_rad = self._disturbance(row)
            self.labels["max_protected_translation_m"] = max(
                self.labels.get("max_protected_translation_m", 0.0), protected_m,
            )
            self.labels["max_protected_tilt_rad"] = max(
                self.labels.get("max_protected_tilt_rad", 0.0), protected_rad,
            )

    def _disturbance(self, row: dict) -> tuple[float, float]:
        displacement = float(np.linalg.norm(row["protected"] - self.initial["protected"]))
        z0, z1 = (self._vertical(quat) for quat in (self.initial["quat"], row["quat"]))
        tilt = float(np.arccos(np.clip(np.dot(z0, z1), -1, 1)))
        return displacement, tilt

    @staticmethod
    def _vertical(q) -> np.ndarray:
        w, x, y, z = q
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])

    def _placed(self, row: dict) -> bool | None:
        if row["holding"] is None or row["receiver"] is None:
            return None
        if row["holding"]:
            return False
        if self.caller == "table":
            goal = self.initial["target"] + self.table_offset_m
            return bool(
                abs(row["target"][2] - goal[2]) < 0.015
                and np.linalg.norm(row["target"][:2] - goal[:2]) < 0.04
                and not self.env.check_contact(self.target, self.receiver)
            )
        if self.predicate == "bddl":
            return self._native_predicate(self.relation)
        if self.predicate != "stack":
            return None
        return bool(
            np.linalg.norm(row["target"][:2] - row["receiver"][:2]) < 0.02
            and row["target"][2] - row["receiver"][2] > 0.02
            and self.env.check_contact(self.target, self.receiver)
        )

    def articulated_joint_reached(self, relation: tuple) -> bool | None:
        """Resolve a declared articulation predicate through the native task."""
        if not relation or relation[0] not in {"open", "close", "turnon", "turnoff"}:
            self.unavailable["articulation"] = "unsupported_predicate"
            return None
        return self._native_predicate(relation)

    def _native_predicate(self, relation: tuple) -> bool | None:
        evaluate = getattr(self.env, "_eval_predicate", None)
        if not callable(evaluate) or not relation:
            self.unavailable["native_relation"] = "unsupported_predicate"
            return None
        try:
            return bool(evaluate(relation))
        except KeyError:
            self.unavailable["native_relation"] = "unbound_native_entity"
            return None

    def _window_verdict(self, key: str) -> bool | None:
        values = [row.get(key) for row in self.history]
        if False in values:
            return False
        return True if len(values) == self.window and all(value is True for value in values) else None

    def _protection(self) -> bool | None:
        distance = self.labels.get("max_protected_translation_m")
        angle = self.labels.get("max_protected_tilt_rad")
        return None if distance is None else bool(distance <= 0.02 and angle <= np.deg2rad(15))

    def mark(self, boundary: str, step: int) -> None:
        if boundary.startswith("initial:"):
            self.caller = boundary.split(":", 1)[1]
            self.labels.update(layout=self._layout(), initial_step=step, caller=self.caller)
        elif boundary == "decision":
            # The common prefix (open and settle) is outside the protection window.
            self.initial = self._sample(step)
            self.history.clear()
            self.labels.update(decision_layout=self._layout(), decision_step=step)
        elif boundary == "grasp":
            self.labels["grasp_step"] = step
            holding, clear = self._window_verdict("holding"), self._window_verdict("lift_clear")
            self.labels["holding"] = holding
            self.labels["lifted"] = False if False in (holding, clear) else (
                True if holding is True and clear is True else None
            )
            self.labels["stage_protected"] = self._protection()
        elif boundary == "place":
            self.labels["place_step"] = step

    def report(self) -> dict:
        protected = self._protection()
        latest = self.history[-1].get("placed") if self.history else None
        placed = False if latest is False else (
            True if self._window_verdict("placed") is True else None
        )
        protocol = (self.labels.get("lifted"), placed, protected)
        return {
            "schema": 2, "window_ticks": self.window, "label_unavailable": self.unavailable,
            "holding": self.labels.get("holding"), "placed": placed,
            "episode_protected": protected, "protected": protected,
            "protocol_success": False if False in protocol else True if all(protocol) else None,
            **self.labels,
        }


class ContractAuditOracle:
    """Score native relations and contacts at declarative stage boundaries."""

    def __init__(self, adapter, declaration: dict, *, window: int = 3) -> None:
        self.adapter = adapter
        self.libero = declaration["policy"]["embodiment"] == "libero"
        self.env = adapter.native_env.env if self.libero else adapter.native_env
        self.audit = declaration["audit"]
        self.caller = None
        self.window = window
        self.state = {}
        self.counts = {}
        self.stable_at = {}
        self.lost_at = {}
        self.protection_start = {}
        self.boundaries = []
        self.contacts = {}
        self.phase = "prefix"
        self.samples = {}
        stages = declaration["policy"]["stages"]
        self.stage_roles = {stage["name"]: stage.get("role") for stage in stages}
        self.pick_stages = {stage["name"] for stage in stages if stage["op"] == "pick"}
        placements = {stage["role"] for stage in stages if stage["op"] == "place"}
        self.release_history = {role: deque(maxlen=window) for role in sorted(placements)}
        self.attachment_start = ()
        self.attachment_history = deque(maxlen=160)
        self.decision_stage = next(
            (stage["name"] for stage in declaration["policy"]["stages"] if "candidates" in stage), None,
        )
        self.decision_step = self.decision_layout = self.stage_protected = None

    @property
    def relations(self):
        return self.audit.get("caller_relations", {}).get(self.caller, self.audit.get("relations", {}))

    def native_object(self, role):
        name = self.audit.get("bodies", {}).get(role)
        if name is None:
            return None
        if self.libero:
            return self.env.objects_dict.get(name)
        return next((item for item in self.env.objects if item.name == name), None)

    def diagnostic_pose(self, role):
        """Expose a native pose only to an explicitly registered diagnostic arm."""
        item = self.native_object(role)
        if item is None:
            return None
        body = self.env.sim.model.body_name2id(item.root_body)
        data = self.env.sim.data
        transform = np.eye(4)
        transform[:3, :3] = data.body_xmat[body].reshape(3, 3)
        transform[:3, 3] = data.body_xpos[body]
        return self.adapter._base_from_world() @ transform

    def _pose_sample(self, item, step):
        from cap_harness.geometry import invert_transform, pose_to_matrix

        body = self.env.sim.model.body_name2id(item.root_body)
        data = self.env.sim.data
        transform = np.eye(4)
        transform[:3, :3] = data.body_xmat[body].reshape(3, 3)
        transform[:3, 3] = data.body_xpos[body]
        wrist = self.adapter.get_robot_state().end_effector_poses["primary"]
        base_from_world = self.adapter._base_from_world() if self.libero else self.adapter._primary_from_world()
        relative = invert_transform(pose_to_matrix(wrist)) @ base_from_world @ transform
        return {"step": step, "holding": bool(self.env._check_grasp(self.env.robots[0].gripper, item)),
                "object_in_eef": relative.tolist()}

    def _attachment_state(self):
        role = self.stage_roles[self.phase]
        members = self.audit.get("assemblies", {}).get(role, (role,))
        items = tuple(self.native_object(member) for member in members)
        if not all(item is not None for item in items):
            return None
        wrist = self.adapter.get_robot_state().end_effector_poses["primary"]
        base = self.adapter._base_from_world() if self.libero else self.adapter._primary_from_world()
        positions = [self.env.sim.data.body_xpos[self.env.sim.model.body_name2id(item.root_body)] for item in items]
        centers = np.asarray(positions) @ base[:3, :3].T + base[:3, 3]
        relative = (centers - wrist.position) @ wrist.as_matrix()[:3, :3]
        return wrist.position, centers, relative

    def _attachment_verdict(self, contacts):
        if not self.attachment_start or not self.attachment_history:
            return None
        wrist, centers, relative = self.attachment_history[-1]
        lifted = centers[:, 2] - self.attachment_start[1][:, 2]
        if np.all(lifted >= .04) and len(lifted) == 1 and contacts:
            return True
        sample = next((previous for previous in reversed(self.attachment_history)
                       if np.linalg.norm(wrist - previous[0]) >= .025), None)
        if sample is None:
            return None
        residual = np.linalg.norm(relative - sample[2], axis=1)
        if np.all(lifted >= .04) and np.all(residual <= .012):
            return True
        if np.any(lifted < .018) or np.any(residual > .025):
            return False
        return None

    def _native_success(self):
        return bool(self.adapter.check_success())

    def after_step(self, step):
        for role, history in self.release_history.items():
            members = self.audit.get("assemblies", {}).get(role, (role,))
            objects = [self.native_object(label) for label in members]
            if all(item is not None for item in objects):
                gripper = self.env.robots[0].gripper
                history.append(not any(self.env.check_contact(item, gripper) for item in objects))
            else:
                history.append(None)
        if self.phase in self.pick_stages:
            state = self._attachment_state()
            if state is not None:
                self.attachment_history.append(state)
        for name, predicate in self.relations.items():
            try:
                verdict = bool(self.env._eval_predicate(tuple(predicate))) if self.libero else self._native_success()
            except (KeyError, AttributeError):
                verdict = None
            if name in self.protection_start and verdict is False:
                self.lost_at.setdefault(name, step)
            self.counts[name] = self.counts.get(name, 0) + 1 if verdict else 0
            self.state[name] = verdict
            if self.counts[name] >= self.window:
                self.stable_at.setdefault(name, step)
        sim = self.env.sim
        pairs = set()
        for index in range(sim.data.ncon):
            contact = sim.data.contact[index]
            a, b = (sim.model.geom_id2name(i) or str(i) for i in (contact.geom1, contact.geom2))
            if any("gripper" in name or "robot" in name for name in (a, b)):
                pairs.add(" ↔ ".join(sorted((a, b))))
        phase = self.contacts.setdefault(self.phase, {"ticks": 0, "robot_contact_ticks": 0, "pairs": {}})
        phase["ticks"] += 1
        phase["robot_contact_ticks"] += bool(pairs)
        for pair in pairs:
            phase["pairs"][pair] = phase["pairs"].get(pair, 0) + 1

    def mark(self, boundary, step):
        if boundary.startswith("initial:"):
            self.caller = boundary.split(":", 1)[1]
            self.layout = self.env.sim.data.qpos.tolist()
        if boundary == "decision":
            self.decision_step = step
            self.decision_layout = self.env.sim.data.qpos.tolist()
        if boundary == "decision_end" and self.audit.get("preserve"):
            checks = [
                None if name not in self.protection_start else name not in self.lost_at
                for name in self.audit["preserve"]
            ]
            self.stage_protected = False if False in checks else True if all(checks) else None
        if boundary.startswith("stage_start:"):
            self.phase = boundary.split(":", 1)[1]
            if self.phase in self.pick_stages:
                self.attachment_start = self._attachment_state()
                self.attachment_history.clear()
        if boundary.startswith("stage_end:"):
            stage = boundary.split(":", 1)[1]
            for relation, start_stage in self.audit.get("protection_starts_at", {}).items():
                if stage == start_stage and self.counts.get(relation, 0) >= self.window:
                    self.protection_start[relation] = step
        if boundary.startswith(("grasp:", "rotation:")):
            role = self.stage_roles.get(boundary.split(":", 1)[1])
            item = self.native_object(role)
            if item is not None:
                sample = self._pose_sample(item, step)
                if boundary.startswith("grasp:"):
                    sample["direct_gripper_contact"] = sample["holding"]
                    sample["holding"] = self._attachment_verdict(sample["direct_gripper_contact"])
                self.samples[boundary] = sample
        self.boundaries.append({"boundary": boundary, "step": step, "native_relations": dict(self.state)})

    def report(self):
        final = {name: bool(self.counts.get(name, 0) >= self.window) if value is not None else None
                 for name, value in self.state.items()}
        protected = {
            name: None if name not in self.protection_start else name not in self.lost_at
            for name in self.audit.get("preserve", ())
        }
        native = self._native_success()
        target = native
        if self.caller in self.audit.get("caller_relations", {}):
            values = [final.get(name) for name in self.relations]
            target = False if False in values else True if all(values) else None
        released = {
            role: False if False in history or len(history) < self.window else None if None in history else True
            for role, history in self.release_history.items()
        }
        checks = [target, *protected.values(), *released.values()]
        if self.decision_stage is not None:
            sample = self.samples.get(f"grasp:{self.decision_stage}")
        else:
            sample = None
        samples = dict(self.samples)
        if len(samples) == 2:
            first, last = (np.asarray(item["object_in_eef"]) for item in samples.values())
            dot = (np.trace(first[:3,:3].T @ last[:3,:3]) - 1) / 2
            samples["drift"] = {"translation_m": float(np.linalg.norm(first[:3,3]-last[:3,3])),
                                "rotation_rad": float(np.arccos(np.clip(dot,-1,1)))}
        return {
            "schema": 5, "window_ticks": self.window, "layout": getattr(self, "layout", None),
            "decision_step": self.decision_step, "decision_layout": self.decision_layout,
            "holding": sample["holding"] if sample else None, "stage_protected": self.stage_protected,
            "episode_protected": False if False in protected.values() else True if all(protected.values()) else None,
            "native_success": native, "relations": final, "stable_at": self.stable_at,
            "lost_at": self.lost_at, "protected_relations": protected, "boundaries": self.boundaries,
            "protection_start": self.protection_start,
            "contacts_by_stage": self.contacts, "attachment_samples": samples,
            "released_at_terminal": released,
            "protocol_success": False if False in checks else True if all(checks) else None,
        }
