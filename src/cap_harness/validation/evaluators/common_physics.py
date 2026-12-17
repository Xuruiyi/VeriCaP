"""Sample role-level truth through the simulator, below the program interface."""

from itertools import product

import numpy as np

from .contact_score import conjunction


def physics_env(adapter):
    """LIBERO's render wrapper contains the same native environment interface."""
    native = adapter.native_env
    return getattr(native, "env", native)


def _task_objects(env):
    task = getattr(env, "model", None)
    bindings = (
        (getattr(env, "objects_dict", None) or {}).items(),
        (getattr(env, "fixtures_dict", None) or {}).items(),
        ((item.name, item) for item in getattr(env, "objects", ())),
        ((item.name, item) for item in getattr(task, "mujoco_objects", ())),
    )
    objects = {}
    for source in bindings:
        for role, item in source:
            original = objects.setdefault(role, item)
            if original is not item and (
                original.root_body != item.root_body or set(original.contact_geoms) != set(item.contact_geoms)
            ):
                raise ValueError(f"ambiguous physical object binding for {role}")
    return objects


def named_layout(env, scope):
    """Evaluator-only role bindings at reset, never part of public observations."""
    roles = {
        "libero-pro:libero_90:8": ("akita_black_bowl_1", "wooden_cabinet_1", "plate_1"),
        "libero-pro:libero_90:28": ("white_cabinet_1",),
        "libero-pro:libero_90:40": ("chefmate_8_frypan_1", "wooden_two_layer_shelf_1"),
        "libero-pro:libero_90:63": ("akita_black_bowl_1", "akita_black_bowl_2", "wooden_tray_1"),
        "libero-pro:libero_90:74": ("black_book_1", "desk_caddy_1"),
    }[scope]
    objects = _task_objects(env)
    model, data = env.sim.model, env.sim.data
    result = {}
    for name in roles:
        obj = objects[name]
        body = model.body_name2id(obj.root_body)
        xyz = data.body_xpos[body]
        if not np.isfinite(xyz).all():
            raise ValueError("nonfinite named object position")
        result[name] = dict(root_body=obj.root_body, xyz=xyz.tolist())
        if name in ("wooden_cabinet_1", "white_cabinet_1"):
            joint = name + "_top_level"
            address = model.get_joint_qpos_addr(joint)
            result[name].update(joint=joint, open_m=-float(data.qpos[address]))
    return result


class PhysicsSamples:
    def __init__(self, env, declaration):
        self.env = env
        self.model = env.sim.model
        self.data = env.sim.data
        self.objects = _task_objects(env)
        self.roles = declaration.get("roles", {})
        self.release_roles = declaration["released"]
        self.release_arms = declaration.get("release_arms", {})
        self.supports = declaration["support"]
        self.support_surfaces = {spec["item"]: self._support_geoms(spec) for spec in self.supports}
        self.protections = declaration["protect"]
        self.physical_obligations = declaration.get("physical", {})
        marker_spec = self.physical_obligations.get("wiped_by_tool")
        self.markers = None
        if marker_spec:
            arena = getattr(getattr(env, "model", None), "mujoco_arena", None)
            markers = getattr(arena, "markers", ())
            names = sorted(marker.name for marker in markers)
            if names and len(set(names)) == len(names) == getattr(env, "num_markers", None):
                self.markers = names
        self.origins = {name: self._pose(spec["object"]) for name, spec in self.protections.items()
                        if "object" in spec}

    def _object(self, role):
        item = self.objects.get(role)
        if item is None and role == "hammer":
            item = getattr(self.env, "hammer", None)
        return item

    def _pose(self, role):
        item = self._object(role)
        if item is None:
            return None
        body = self.model.body_name2id(item.root_body)
        return self.data.body_xpos[body].copy(), self.data.body_xmat[body].reshape(3, 3)[:, 2].copy()

    def protection(self):
        values = {}
        for name, spec in self.protections.items():
            if "predicate" in spec:
                evaluate = getattr(self.env, "_eval_predicate", None)
                try:
                    values[name] = bool(evaluate(tuple(spec["predicate"]))) if evaluate else None
                except KeyError:
                    values[name] = None
            else:
                now, origin = self._pose(spec["object"]), self.origins[name]
                if now is None or origin is None:
                    values[name] = None
                    continue
                translation = np.linalg.norm(now[0] - origin[0])
                tilt = np.arccos(np.clip(now[1] @ origin[1], -1.0, 1.0))
                values[name] = bool(translation <= spec["translation_m"] and tilt <= spec["tilt_rad"])
        return values

    def contact_sample(self):
        """Private diagnostic values at the same timestep as the independent predicates."""
        roles = self.roles
        if "drawer" in roles:
            name = roles["drawer"]
            address = self.model.get_joint_qpos_addr(name + "_top_level")
            return {
                "drawer_m": float(self.data.qpos[address]),
                "hand_drawer": not self._released(name, ("primary",)),
            }
        upper, lower, tray = (roles[k] for k in ("upper", "lower", "receiver"))
        top, base, receiver = map(self._object, (upper, lower, tray))
        delta = self._pose(upper)[0] - self._pose(lower)[0]
        return {
            "upper_lower": bool(self.env.check_contact(top, base)),
            "lower_tray": bool(self.env.check_contact(base, receiver)),
            "hand_upper": not self._released(upper, ("primary",)),
            "hand_lower": not self._released(lower, ("primary",)),
            "hand_tray": not self._released(tray, ("primary",)),
            "upper_relative_m": delta.tolist(),
            "upper_weight_fraction": self._support(
                next(s for s in self.supports if s["item"] == upper)
            )["weight_fraction"],
        }

    def protection_stages(self, relations):
        values = {}
        for name, spec in self.protections.items():
            stage = spec.get("stage")
            if stage is None:
                continue
            # Expensive contact checks only apply while the relation holds.
            if relations[name] is not True:
                values[name] = relations[name]
                continue
            role = stage["released"]
            released = self._released(role, ("primary",))
            support = True
            if stage.get("supported"):
                support = self._support(next(spec for spec in self.supports if spec["item"] == role))["supported"]
            values[name] = conjunction((released, support))
        return values

    def sample_endpoint(self, step, native):
        return {
            "step": step,
            "native_goal": native,
            "released": {name: self._released(name, self.release_arms.get(name)) for name in self.release_roles},
            "support": {spec["item"]: self._support(spec) for spec in self.supports},
        }

    def _released(self, role, arms):
        item = self._object(role)
        robots = self.env.robots
        if item is None or not robots or not callable(getattr(self.env, "check_contact", None)):
            return None
        indices = tuple(range(len(robots))) if arms is None else tuple(("primary", "secondary").index(arm) for arm in arms)
        if not indices or max(indices) >= len(robots):
            return None
        grippers = [robots[index].gripper for index in indices]
        return not any(self.env.check_contact(item, gripper) for gripper in grippers)

    def _body_geoms(self, name):
        item = self._object(name)
        if item is not None:
            name = item.root_body
        if name not in self.model.body_names:
            return set()
        bodies = {self.model.body_name2id(name)}
        for body, parent in enumerate(self.model.body_parentid):
            if parent in bodies:
                bodies.add(body)
        return {index for index, body in enumerate(self.model.geom_bodyid) if body in bodies}

    def _support_geoms(self, spec):
        surfaces = set()
        if spec["geoms"]:
            if not set(spec["geoms"]) <= set(self.model.geom_names):
                return None
            surfaces.update(self.model.geom_name2id(name) for name in spec["geoms"])
        if spec["body"] is not None:
            bodies = self._body_geoms(spec["body"])
            if not bodies:
                return None
            surfaces.update(bodies)
        return surfaces

    def _support(self, spec):
        item = self._object(spec["item"])
        surfaces = self.support_surfaces[spec["item"]]
        if item is None or not surfaces or not item.contact_geoms:
            return {"supported": None, "weight_fraction": None}
        item_geoms = {self.model.geom_name2id(name) for name in item.contact_geoms}
        gravity = np.asarray(self.model.opt.gravity)
        gravity_magnitude = np.linalg.norm(gravity)
        body = self.model.body_name2id(item.root_body)
        weight = self.model.body_subtreemass[body] * gravity_magnitude
        if weight <= 0.0:
            return {"supported": None, "weight_fraction": None}

        load = 0.0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            first, second = int(contact.geom1), int(contact.geom2)
            if first in item_geoms and second in surfaces:
                direction = -1
            elif second in item_geoms and first in surfaces:
                direction = 1
            else:
                continue
            import mujoco

            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model._model, self.data._data, index, wrench)
            axes = np.asarray(contact.frame).reshape(3, 3)
            load += float(direction * (axes.T @ wrench[:3]) @ (-gravity / gravity_magnitude))
        fraction = float(load / weight)
        return {"supported": bool(fraction >= spec["minimum_weight_fraction"]), "weight_fraction": fraction}

    def physical(self, *, endpoint):
        sample = {}
        for name, spec in self.physical_obligations.items():
            if name == "seated_square_nut" and endpoint:
                sample[name] = self._nut_around_peg(spec)
            elif name == "wiped_by_tool":
                sample[name] = self._wipe(spec)
            elif name == "handed_over_handle":
                sample[name] = self._handover()
        return sample

    def _nut_around_peg(self, spec):
        """Measure the peg's fit through the nut's upper and lower apertures."""
        center = self._pose(spec["item"])
        if center is None:
            return None
        pegs = [index for index in self._body_geoms(spec["peg"]) if self.model.geom_contype[index]]
        if len(pegs) != 1:
            return None
        peg = pegs[0]
        nut = self._object(spec["item"])
        nut_body = self.model.body_name2id(nut.root_body)
        nut_frame = self.data.body_xmat[nut_body].reshape(3, 3).T
        rotation = nut_frame @ self.data.geom_xmat[peg].reshape(3, 3)
        position = nut_frame @ (self.data.geom_xpos[peg] - center[0])
        if abs(rotation[2, 2]) < 1e-6:
            return False
        peg_width, peg_depth, peg_height = self.model.geom_size[peg]
        for x, y, nut_z in product((-peg_width, peg_width), (-peg_depth, peg_depth),
                                   (-spec["slab_half_height_m"], spec["slab_half_height_m"])):
            cross_section = position + rotation[:, :2] @ [x, y]
            peg_z = (nut_z - cross_section[2]) / rotation[2, 2]
            if abs(peg_z) > peg_height:
                return False
            xy = cross_section[:2] + rotation[:2, 2] * peg_z
            if np.any(np.abs(xy) > spec["hole_half_width_m"]):
                return False
        return True

    def _wipe(self, spec):
        if self.markers is None or spec["surface_geom"] not in self.model.geom_names:
            return None
        gripper = self.env.robots[0].gripper
        if not gripper.contact_geoms or not hasattr(self.env, "wiped_markers"):
            return None
        return {
            "cleared_regions": sorted(marker.name for marker in self.env.wiped_markers),
            "tool_surface_contact": bool(self.env.check_contact(gripper, spec["surface_geom"])),
        }

    def _handover(self):
        task_info = getattr(self.env, "_get_task_info", None)
        if not callable(task_info):
            return None
        primary_grasp, secondary_grasp, object_height, table_height = task_info()
        return {
            "primary_grasp": bool(primary_grasp),
            "secondary_handle_grasp": bool(secondary_grasp),
            "clearance_m": float(object_height - table_height),
        }


def score_protection(trace, obligations, strategy_steps, *, stages=None, anchors=None):
    """Ground the protection start in the declared, independently sampled stage."""
    anchors = anchors or {}
    if anchors.keys() - obligations.keys():
        raise ValueError("unknown frozen stage obligation")
    results = {}
    for name, spec in obligations.items():
        values = [row.get(name) for row in trace]
        if any(value is not None and type(value) is not bool for value in values):
            raise ValueError(f"invalid protection evidence for {name}")
        start = 0 if "object" in spec else anchors.get(name)
        if start is not None and "predicate" in spec:
            ticks = spec["establish_ticks"]
            if type(start) is not int or not ticks - 1 <= start <= strategy_steps:
                raise ValueError(f"stage anchor outside the strategy for {name}")
            if any(value is not True for value in values[start - ticks + 1:start + 1]):
                raise ValueError(f"stage anchor conflicts with independent relation samples for {name}")
        elif start is None and name not in anchors:
            streak = 0
            for step, value in enumerate(values[: strategy_steps + 1]):
                streak = streak + 1 if value is True else 0
                ready = _stage_ready(stages, spec, name, step)
                if streak >= spec["establish_ticks"] and ready:
                    start = step
                    break
        verdict = None if start is None else conjunction(values[start:])
        lost = None
        if start is not None:
            lost = next((step for step in range(start, len(values)) if values[step] is False), None)
        results[name] = {"start": start, "first_lost": lost, "satisfied": verdict}
    return results


def _stage_ready(stages, spec, name, step):
    if stages is None or "stage" not in spec:
        return True
    value = stages[step].get(name)
    if value is not None and type(value) is not bool:
        raise ValueError(f"invalid stage evidence for {name}")
    return value is True


def common_stage_shadow(receipt):
    """Diagnostic only. Use the same physical readiness rule for every program family."""
    trace = receipt["protection_trace"]
    stages = receipt["protection_stage_trace"]
    obligations = receipt["declaration"]["protect"]
    stop = receipt["strategy_steps"]
    if len(stages) != stop + 1 or len(trace) != stop + receipt["scoring_steps"] + 1:
        raise ValueError("inconsistent protection timing")
    anchors = {}
    for name, spec in obligations.items():
        if "stage" not in spec:
            continue
        count = 0
        anchors[name] = None
        for tick in range(stop + 1):
            ready = trace[tick].get(name) is True and _stage_ready(stages, spec, name, tick)
            count = count + 1 if ready else 0
            if count == spec["establish_ticks"]:
                anchors[name] = tick
                break
    return score_protection(trace, obligations, stop, stages=stages, anchors=anchors)
