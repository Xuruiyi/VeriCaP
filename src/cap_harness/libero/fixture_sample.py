"""Read-only evidence for the fixture side of a rejected development placement."""

from __future__ import annotations

import math

import numpy as np


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _vector(values, count):
    array = np.asarray(values)
    _require(array.shape == (count,) and array.dtype.kind in "iuf" and np.isfinite(array).all(),
             "invalid_numeric_evidence")
    return array.astype(float)


def _root_pose(host, model, fixture, root):
    from libero.envs.regions import MultiRegionRandomSampler

    name = fixture.name
    problem = host.parsed_problem
    bindings = [fact[2] for fact in problem["initial_state"]
                if len(fact) == 3 and fact[0] == "on" and fact[1] == name]
    _require(len(bindings) == 1, "missing_or_ambiguous_root_region")
    region = problem["regions"][bindings[0]]
    _require(region["target"] == host.workspace_name, "wrong_workspace")
    primary = host.placement_initializer
    key = name + "_sampler"
    sampler = primary.samplers[key]
    options = primary.sample_args[key] or {}
    _require(type(sampler) is MultiRegionRandomSampler and len(sampler.mujoco_objects) == 1
             and sampler.mujoco_objects[0] is fixture and options.get("reference") is None
             and options.get("on_top", True) is True and sampler.ensure_object_boundary_in_range is False
             and sampler.rotation_axis == "z", "wrong_fixture_sampler")
    index = sampler.idx
    _require(isinstance(index, (int, np.integer)) and not isinstance(index, bool)
             and 0 <= index < len(region["ranges"]), "invalid_region_index")
    box = _vector(region["ranges"][index], 4)
    origin = _vector(sampler.reference_pos, 3)
    _require(np.array_equal(origin, host.workspace_offset) and sampler.z_offset == host.z_offset
             and np.array_equal(box[::2], sampler.x_ranges[index])
             and np.array_equal(box[1::2], sampler.y_ranges[index])
             and np.all(box[:2] <= box[2:]), "wrong_fixture_domain")
    pos = _vector(model.body_pos[root], 3)
    z = origin[2] + sampler.z_offset - _vector(fixture.bottom_offset, 3)[2]
    _require(np.all(pos[:2] >= origin[:2]+box[:2]) and np.all(pos[:2] <= origin[:2]+box[2:])
             and abs(pos[2]-z) <= 1e-9, "fixture_outside_region")
    yaw = _vector(region["yaw_rotation"], 2)
    quat = _vector(model.body_quat[root], 4)
    _require(yaw[0] <= yaw[1] and np.array_equal(yaw, sampler.rotation)
             and abs(np.linalg.norm(quat)-1.) <= 1e-9 and np.linalg.norm(quat[1:3]) <= 1e-9,
             "invalid_fixture_rotation")
    # q and -q describe the same pose. Select an equivalent angle at or above the lower limit.
    angle = 2 * math.atan2(quat[3], quat[0])
    angle += math.tau * math.ceil((yaw[0]-angle-1e-9)/math.tau)
    _require(angle <= yaw[1]+1e-9, "fixture_yaw_outside_region")
    return dict(region=bindings[0], workspace=region["target"], range_index=int(index),
                bounds_xyxy=box.tolist(), origin=origin.tolist(), world_xyz=pos.tolist(),
                expected_z=float(z), quaternion_wxyz=quat.tolist(), yaw_range=yaw.tolist(), yaw=angle)


def _joint_state(host, model, fixture, body, joint, address, raw):
    from libero.envs.regions import OpenCloseSampler

    name = fixture.name
    sites = host.object_sites_dict
    scopes = {name}
    for key, site in sites.items():
        if joint in (getattr(site, "joints", None) or ()):
            _require(site.parent_name == name and site.name == key and site.joints == [joint]
                     and model.site(key).bodyid[0] == body, "wrong_joint_site")
            scopes.add(key)
    facts = []
    for fact in host.parsed_problem["initial_state"]:
        if fact[0] not in ("open", "close", "turnon", "turnoff"):
            continue
        subject = fact[1]
        if subject not in scopes:
            region = host.parsed_problem["regions"].get(subject, {})
            if region.get("target") == name or subject.startswith(name + "_"):
                _require(subject in sites and sites[subject].parent_name == name
                         and sites[subject].joints and joint not in sites[subject].joints
                         and model.site(subject).bodyid[0] != body, "unresolved_fixture_declaration")
            continue
        _require(len(fact) == 2 and fact[0] in ("open", "close"), "invalid_declaration")
        facts.append(tuple(fact))
    props = [s for s in host.object_property_initializers if s.name in scopes]
    value = float(_vector(raw, model.nq)[address])
    current = float(host.sim.data.qpos[address])
    default = float(model.qpos0[address])
    jid = model.joint(joint).id
    limits = _vector(model.jnt_range[jid], 2)
    _require(model.jnt_limited[jid] and limits[0] < limits[1] and limits[0] <= value <= limits[1]
             and limits[0] <= default <= limits[1] and current == value, "invalid_joint_state")
    opened, closed = fixture.is_open(value), fixture.is_close(value)
    _require(type(opened) in (bool, np.bool_) and type(closed) in (bool, np.bool_)
             and not (opened and closed), "unknown_fixture_state")
    state = dict(qpos=value, live_qpos=current, qpos0=default, limits=limits.tolist(),
                 open=bool(opened), close=bool(closed), declarations=[list(f) for f in facts],
                 sampler_count=len(props))
    if not facts:
        _require(not props and value == default, "not_declared_default")
        return dict(state, source="qpos0")
    _require(len(facts) == 1 and props, "ambiguous_or_missing_initializer")
    kind, subject = facts[0]
    if subject != name:
        _require(host.parsed_problem["regions"][subject]["target"] == name, "wrong_site_target")
    role = host.object_states_dict[subject]
    _require(role.is_fixture and role.object_name == subject and role.env is host
             and getattr(role, "parent_name", name) == name, "wrong_state_binding")
    bounds = _vector(fixture.object_properties["articulation"][f"default_{kind}_ranges"], 2)
    # Hard reconstruction may append another identical initializer. Every copy must agree.
    _require(all(type(s) is OpenCloseSampler and s.state_type == kind and s.name == subject
                 and np.array_equal(s.joint_ranges, bounds) for s in props), "wrong_initializer")
    _require(bounds[0] <= value <= bounds[1] and (opened if kind == "open" else closed),
             "unsatisfied_declared_state")
    return dict(state, source=subject, sample_range=bounds.tolist())


def _prove(host, evidence, result):
    from libero.envs.base_object import OBJECTS_DICT
    import mujoco as mj

    _require(evidence["reason"] == "constrained" and len(evidence["members"]) == 2, "wrong_conflict")
    constrained = [m for m in evidence["members"] if m["free_address"] is None]
    _require(len(constrained) == 1, "nonunique_constrained_body")
    member = constrained[0]
    geom, body = member["geometry"], member["welded_body"]
    model = host.sim.model._model
    _require(type(geom) is int and 0 <= geom < model.ngeom and type(body) is int and 0 < body < model.nbody,
             "invalid_contact_indices")
    result.update(geometry=geom, welded_body=body)
    owner = int(model.geom_bodyid[geom])
    geometry = model.geom(geom).name
    _require(geometry and geometry == member["geometry_name"] and owner == member["geometry_body"]
             and model.body_weldid[owner] == body and model.body(body).name == member["body_name"]
             and (model.geom_contype[geom] or model.geom_conaffinity[geom]), "wrong_contact_binding")
    jid = int(model.body_jntadr[body])
    _require(model.body_jntnum[body] == 1 and model.jnt_type[jid] == mj.mjtJoint.mjJNT_SLIDE
             and model.jnt_bodyid[jid] == body and member["joint_types"] == ["mjJNT_SLIDE"], "not_one_slide")
    joint = model.joint(jid).name
    address = int(model.jnt_qposadr[jid])
    _require(joint and not joint.startswith(("robot", "gripper"))
             and host.sim.model.get_joint_qpos_addr(joint) == address, "unverified_slide_address")
    matches = [(name, f) for name, f in host.fixtures_dict.items() if joint in f.joints or geometry in f.contact_geoms]
    _require(len(matches) == 1, "unknown_or_ambiguous_fixture")
    name, fixture = matches[0]
    categories = [kind for kind, names in host.parsed_problem["fixtures"].items() for key in names if key == name]
    _require(categories == [fixture.category_name] and type(fixture) is OBJECTS_DICT.get(categories[0])
             and fixture.name == name and name not in host.objects_dict and joint in fixture.joints
             and geometry in fixture.contact_geoms, "unregistered_fixture")
    root = int(host.obj_body_id[name])
    _require(0 < root < model.nbody and model.body(root).name == fixture.root_body
             and model.body_parentid[root] == 0 and model.body_weldid[root] == 0
             and model.body(body).name in fixture.bodies and model.body(owner).name in fixture.bodies,
             "wrong_fixture_root")
    parent = body
    while parent and parent != root:
        parent = int(model.body_parentid[parent])
    _require(parent == root, "unrelated_slide")
    result.update(scope=name, category=categories[0], root_body=root, root_name=fixture.root_body,
                  geometry_name=geometry, geometry_body=owner, body_name=member["body_name"],
                  joint=joint, joint_id=jid, qpos_index=address)
    result["pose"] = _root_pose(host, model, fixture, root)
    result["state"] = _joint_state(host, model, fixture, body, joint, address, evidence["raw_sample"]["qpos"])


def fixture_sample(host, evidence):
    """Describe only the constrained member. A diagnostic failure must not mask PlacementConflict."""
    result = dict(valid=False, geometry=-1, welded_body=-1)
    try:
        _prove(host, evidence, result)
    except Exception as exc:
        result["reason"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
    else:
        result["valid"] = True
    return result
