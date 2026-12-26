"""Read native objects directly during replay. Never consume policy claims as physics."""

from __future__ import annotations

import numpy as np

from .contacts import mujoco_loads, physx_loads
from .obligations import obligations, score
from .substeps import handover_score


def _bool(value):
    if hasattr(value, "item"):
        value = value.item()
    if type(value) is not bool:
        raise ValueError("missing scalar boolean")
    return value


def _kitchen_object(env, name):
    return env.objects[name] if name in env.objects else getattr(env, name)


def _grippers(env):
    return [r.gripper["right"] if isinstance(r.gripper, dict) else r.gripper for r in env.robots]


def _support(env, item, surface):
    loads, _ = mujoco_loads(env, item, dict(surface=surface))
    return loads["surface"] >= .5


class IndependentJudge:
    """Collect a separate native diagnostic, physical predicates and protection history."""

    def __init__(self, sim, task):
        self.task = task
        self.env = sim.env
        self.spec = obligations(sim.engine, task, count=getattr(sim.env, "num_fruit", None))
        self.frames = []
        self.handover = []
        self.established = set()
        self.reference = {}
        if sim.engine == "robosuite" and task in {"Stack", "NutAssemblySquare", "PickPlaceMilk", "PickPlaceCereal"}:
            from cap_harness.robosuite.registry import RobosuiteTaskRegistry
            from cap_harness.validation.evaluators.common_declarations import common_declaration
            from cap_harness.validation.evaluators.common_physics import PhysicsSamples

            meta = RobosuiteTaskRegistry.formal().resolve_environment(task)
            declaration = common_declaration("robosuite:" + meta.task_ref)
            self.common = PhysicsSamples(sim.env, declaration)

    def observe(self, sim, result):
        env = self.env
        if sim.steps != len(self.frames):
            raise ValueError("missing observation or reused monitor")
        if sim.physx:
            # Repeated evaluate() can advance drawing state. Reuse the engine's result once.
            info = env.get_info() if result is None else result[-1]
            facts = dict(native=_bool(info.get("success")))
            self._maniskill(facts, info)
        else:
            facts = dict(native=_bool(env._check_success()))
            if sim.engine == "robosuite":
                self._robosuite(facts)
            else:
                self._kitchen(facts)
        self.frames.append(dict(step=sim.steps, facts=facts))

    def _robosuite(self, facts):
        env, task = self.env, self.task
        grips = _grippers(env)
        if task == "Door":
            clear = not env.check_contact(grips[0], env.door)
            facts.update({"released/door": clear, "mechanism_contact": not clear,
                          "joint_target": not env.use_latch and float(env.sim.data.qpos[env.hinge_qpos_addr]) > .3})
        elif task in ("Lift", "TwoArmLift", "TwoArmHandover"):
            item = {"Lift": "cube", "TwoArmLift": "pot", "TwoArmHandover": "hammer"}[task]
            obj = getattr(env, item)
            groups = {name: g.contact_geoms for name, g in zip(("giver", "receiver"), grips)}
            groups["surface"] = ["table_collision"]
            loads, touched = mujoco_loads(env, obj, groups)
            if task == "Lift":
                h = env.sim.data.body_xpos[env.cube_body_id, 2] - env.model.mujoco_arena.table_offset[2]
                facts.update(lifted=bool(h > .04), true_hold=bool(env._check_grasp(grips[0], obj)
                             and loads["giver"] >= .5 and "surface" not in touched))
            elif task == "TwoArmLift":
                h = env.sim.data.site_xpos[env.pot_center_id, 2] - obj.top_offset[2]
                h -= env.sim.data.site_xpos[env.table_top_id, 2]
                facts.update(raised_pot=bool(h > .1), two_handles_loaded=bool(
                    env._check_grasp(grips[0], obj.handle0_geoms) and env._check_grasp(grips[1], obj.handle1_geoms)
                    and min(loads["giver"], loads["receiver"]) > 0.
                    and loads["giver"] + loads["receiver"] >= .5 and "surface" not in touched))
            else:
                a, b, z, table = env._get_task_info()
                clear = float(z - table)
                high = clear > env.height_threshold
                facts.update(elevated_hammer=high, donor=bool(high and a and "receiver" not in touched),
                             overlap=bool(high and a and b and min(loads["giver"], loads["receiver"]) > 0.),
                             independent_receiver=bool(high and b and "giver" not in touched and loads["receiver"] >= .5))
                self.handover.append(dict(cube=[0., 0., clear], grasp=bool(a), receiver=bool(b),
                                          loads=loads, touched=sorted(touched)))
        else:
            data = self.common.sample_endpoint(len(self.frames), facts["native"])
            for k, v in data["released"].items():
                facts["released/" + k] = v
            for item, base in self.spec.supports:
                if item in data["support"]:
                    facts[f"supported/{item}/{base}"] = data["support"][item]["supported"]
            if task == "Stack":
                facts["lower_stable"] = self.common.protection()["lower_cube"]
                facts["released/cubeB"] = not env.check_contact(grips[0], env.cubeB)
                facts["supported/cubeB/table"] = _support(env, env.cubeB, ["table_collision"])
                facts["upper_above_lower"] = bool(env.sim.data.body_xpos[env.cubeA_body_id, 2]
                                                   > env.sim.data.body_xpos[env.cubeB_body_id, 2])
            elif task == "NutAssemblySquare":
                facts.update(self.common.physical(endpoint=True))
            else:
                item, index = ("Milk", 0) if task == "PickPlaceMilk" else ("Cereal", 2)
                pos = env.sim.data.body_xpos[env.obj_body_id[item]]
                facts[f"{item.lower()}_in_bin_{index}"] = not env.not_in_bin(pos, index)

    def _retain(self, facts, key, predicate):
        if predicate:
            self.established.add(key)
        facts[key] = key not in self.established or bool(predicate)

    def _kitchen(self, facts):
        import robocasa.utils.object_utils as ou

        env, task = self.env, self.task
        grip = _grippers(env)[0]
        for role in self.spec.release:
            item = _kitchen_object(env, role)
            facts["released/" + role] = not env.check_contact(grip, item)
        for item, base in self.spec.supports:
            if base == "any_counter":
                from robocasa.models.fixtures import FixtureType, fixture_is_type

                surface = [g for f in env.fixtures.values() if fixture_is_type(f, FixtureType.COUNTER)
                           for g in f.contact_geoms]
            else:
                surface = _kitchen_object(env, base).contact_geoms
            facts[f"supported/{item}/{base}"] = _support(env, env.objects[item], surface)
        if "joint_target" in self.spec.endpoint:
            facts["mechanism_contact"] = not facts["released/" + self.spec.release[0]]
            if task == "OpenDrawer":
                joints = env.drawer.get_door_state(env=env)
                facts["joint_target"] = bool(joints) and all(v >= .95 for v in joints.values())
            elif task == "OpenCabinet":
                facts["joint_target"] = bool(env.fxtr.is_open(env=env))
            elif task == "OpenStandMixerHead":
                facts["joint_target"] = bool(env.stand_mixer.get_state(env)["head"] > .99)
            elif task == "TurnOnSinkFaucet":
                facts["joint_target"] = bool(env.sink.get_handle_state(env=env)["water_on"])
            else:
                rack = env.dishwasher.get_state(env)["rack"]
                facts["joint_target"] = bool(rack >= .95 if env.should_pull else rack <= .05)
        elif task == "CoffeeSetupMug":
            facts["pouring_position"] = bool(env.coffee_machine.check_receptacle_placement_for_pouring(env, "obj"))
        elif task == "ArrangeBreadBasket":
            facts["bread_in_basket"] = bool(ou.check_obj_in_receptacle(env, "bread", "basket"))
            facts["basket_delivered"] = facts["supported/basket/dining_table"]
            self._retain(facts, "bread_retained", facts["bread_in_basket"])
        elif task == "CategorizeCondiments":
            facts["matching_neighbors"] = all(env._xy_dist(f"obj{i}", f"cab_obj{i}") <= .15 for i in (1, 2))
            facts["reference_bottles"] = all(not env.check_contact(grip, env.objects[k])
                                               for k in ("cab_obj1", "cab_obj2"))
        elif task == "LoadDishwasher":
            facts["dishes_in_rack"] = all(env.dishwasher.check_rack_contact(env, role) for role in self.spec.release)
            facts["door_closed"] = bool(env.dishwasher.is_closed(env, th=.05))
            self._retain(facts, "dishes_retained", facts["dishes_in_rack"])
        elif task == "RecycleBottlesByType":
            def xy(role):
                return env.sim.data.body_xpos[env.obj_body_id[role], :2]
            labels = {"bottle_plastic_middle": "plastic", "bottle_glass_middle": "glass",
                      "mystery_middle": "glass" if env.choice == "alcohol" else "plastic"}
            facts["correct_clusters"] = all(
                min(np.linalg.norm(xy(role) - xy(f"bottle_{group}{i}")) for i in (1, 2)) <= .3
                for role, group in labels.items())
        elif task == "WeighIngredients":
            facts.update(upright=bool(ou.check_obj_upright(env, "obj")), cabinet_closed=bool(env.cab.is_closed(env=env)))
        elif task == "GetToastedBread":
            pairs = range(len(env.toaster.get_state(env)))
            on = [i for i in pairs if env.toaster.check_slot_contact(env, "obj", slot_pair=i)
                  and env.toaster.get_state(env, slot_pair=i)["turned_on"]]
            if on:
                self.reference["slot"] = on[0]
            slot = self.reference.get("slot")
            facts.update(toaster_on_with_bread=bool(on),
                         lever_returned=slot is not None and not env.toaster.get_state(env, slot_pair=slot)["turned_on"],
                         on_plate=facts["supported/obj/plate"])
        elif task == "KettleBoiling":
            pos = env.sim.data.body_xpos[env.obj_body_id["obj"], :2]
            facts["matching_burner"] = any(
                site is not None and name in env.stove.get_knobs_state(env=env)
                and np.linalg.norm(env.sim.data.get_site_xpos(site.get("name"))[:2] - pos) < .15
                and env.stove.is_burner_on(env=env, burner_loc=name)
                for name, site in env.stove.burner_sites.items())
        elif task == "MakeIceLemonade":
            facts["ice_in_cup"] = any(ou.check_obj_in_receptacle(env, role, "glass_cup", th=.5)
                                       and not env.check_contact(grip, env.objects[role])
                                       and _support(env, env.objects[role], env.objects["glass_cup"].contact_geoms)
                                       for role in ("ice_cube1", "ice_cube2"))
        elif task == "WashFruitColander":
            facts["all_fruit_loaded"] = all(ou.check_obj_in_receptacle(env, k, "colander") for k in self.spec.release)
            facts["under_water"] = bool(env.sink.check_obj_under_water(env, "colander"))
            self._retain(facts, "fruit_retained", facts["all_fruit_loaded"])

    def finish(self, stop):
        if self.handover:
            result = handover_score(self.handover, steps=len(self.handover), per_step=1,
                                    minimum_height=self.env.height_threshold)
            for row in self.frames:
                row["facts"]["continuous_handover"] = result.get("first_bad") != row["step"] + 1
            if not result["passed"]:
                self.frames[-1]["facts"]["continuous_handover"] = False
        return score(self.spec, self.frames, stop=stop)

    def _maniskill(self, facts, info):
        env, task = self.env, self.task
        agents = list(env.agent.agents) if hasattr(env.agent, "agents") else [env.agent]
        links = [link for agent in agents for link in agent.robot.get_links()]

        def forces(item, parts):
            return np.asarray([env.scene.get_pairwise_contact_forces(item, p)[0].cpu().numpy() for p in parts])

        def contact(item, parts):
            f = forces(item, parts)
            if not f.size or not np.isfinite(f).all():
                raise ValueError("invalid PhysX contacts")
            return bool(np.any(f))

        for role in self.spec.release:
            facts["released/" + role] = not contact(getattr(env, role), links)
        for name, surface in self.spec.supports:
            item = getattr(env, name)
            if surface == "table":
                table = env.scene_builder.table if hasattr(env, "scene_builder") else env.table_scene.table
                parts = [table]
            elif surface == "both_bases":
                parts = [env.cubeA, env.cubeB]
            elif surface == "assembly":
                parts = [env.board, env.peg, env.purple_u, env.blue_u]
            elif surface == "kit":
                parts = [env.scene.actors["kit_0"], env.table_scene.table]
            else:
                parts = [getattr(env, surface)]
            loads, _ = physx_loads(env, item, {i: [p] for i, p in enumerate(parts)})
            ok = sum(loads.values()) >= .5 and (surface != "both_bases" or min(loads.values()) > 0.)
            facts[f"supported/{name}/{surface}"] = bool(ok)
        if task in {"PushCube-v1", "PullCube-v1", "RollBall-v1", "PushT-v1"}:
            role = self.spec.release[0]
            item = getattr(env, role)
            velocity = item.linear_velocity[0].cpu().numpy()
            if task == "PushT-v1":
                motion = np.linalg.norm(velocity) > .001 or np.linalg.norm(item.angular_velocity[0].cpu().numpy()) > .01
            else:
                offset = (env.goal_region.pose.p - item.pose.p)[0, :2].cpu().numpy()
                motion = velocity[:2] @ offset > 0.
            facts[self.spec.ordered[0]] = not facts["released/" + role] and bool(motion)
        elif task in {"PokeCube-v1", "PullCubeTool-v1"}:
            tool = env.peg if task == "PokeCube-v1" else env.l_shape_tool
            facts["held_tool_contact"] = _bool(env.agent.is_grasping(tool)[0]) and contact(env.cube, [tool])
        elif task == "TwoRobotStackCube-v1":
            offset = (env.cubeB.pose.p - env.goal_region.pose.p)[0, :2]
            facts["base_in_target"] = bool(float(offset.norm()) < env.goal_radius)
        elif task == "LiftPegUpright-v1":
            rot = env.peg.pose.to_transformation_matrix()[0, :3, :3].cpu().numpy()
            facts["upright"] = bool(abs(rot[2, 0]) >= np.cos(.08))
        elif task == "PegInsertionSide-v1":
            local = (env.box_hole_pose.inv() * env.peg_head_pose).to_transformation_matrix()[0].cpu().numpy()
            radius = float(env.box_hole_radii[0])
            facts["peg_depth_orientation"] = bool(local[0, 3] >= -.015 and np.max(abs(local[1:3, 3])) <= radius
                                                   and local[0, 0] > .98)
        elif task == "PlugCharger-v1":
            facts["plug_depth_orientation"] = (float(info["obj_to_goal_dist"][0]) <= .005
                                               and float(info["obj_to_goal_angle"][0]) <= .2)
        elif task == "AssemblingKits-v1":
            facts["kit_fit"] = all(_bool(info[k][0]) for k in ("pos_correct", "rot_correct", "in_slot"))
        elif task == "FMBAssembly1Easy-v1":
            rel = (env.goal_bridge_pose.inv() * env.bridge.pose).to_transformation_matrix()[0].cpu().numpy()
            facts["bridge_alignment"] = bool(np.linalg.norm(rel[:3, 3]) < .005 and rel[2, 2] > .98)
            stable = True
            for name in ("peg", "purple_u", "blue_u"):
                pos = getattr(env, name).pose.p[0].cpu().numpy()
                first = self.reference.setdefault(name, pos.copy())
                stable &= bool(np.linalg.norm(pos - first) <= .02)
            facts["assembly_retained"] = stable
        elif "joint_target" in self.spec.endpoint:
            facts["mechanism_contact"] = not facts["released/" + self.spec.release[0]]
            if task == "TurnFaucet-v1":
                facts["joint_target"] = bool(float(env.current_angle[0]) > float(env.target_angle[0]))
            else:
                facts["joint_target"] = bool(float(env.handle_link.joint.qpos[0]) >= float(env.target_qpos[0]))
        elif task in {"DrawTriangle-v1", "DrawSVG-v1"}:
            points = env.triangles if task == "DrawTriangle-v1" else env.points
            goal = points[0, :, :2].cpu().numpy()
            # The collision cylinder belongs to panda_hand. The TCP is a bare fixed link.
            tip_height = float(env.agent.tcp.pose.p[0, 2])
            touch = contact(env.canvas, [env.agent.robot.links_map["panda_hand"]]) and (
                abs(tip_height - env.CANVAS_THICKNESS) <= .005
            )
            facts["brush_contact"] = touch
            visited = self.reference.setdefault("visited", [])
            if touch:
                visited.append(env.agent.tcp.pose.p[0, :2].cpu().numpy().copy())
            facts["ordered_stroke_coverage"] = ordered_coverage(visited, goal)


def ordered_coverage(samples, reference, tolerance=.01):
    """Require a contact sample near every point in order, rejecting off-path strokes."""
    points = np.asarray(reference, dtype=float)
    if (len(samples) < 2 or points.ndim != 2 or len(points) < 2 or points.shape[1] != 2
            or not np.isfinite(points).all() or not np.isfinite(samples).all()):
        return False
    i = 0
    for sample in samples:
        distances = np.linalg.norm(points - sample, axis=1)
        if distances.min() > tolerance:
            return False
        while i < len(points) and distances[i] <= tolerance:
            i += 1
    return i == len(points)
