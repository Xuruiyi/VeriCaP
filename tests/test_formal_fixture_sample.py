"""Synthetic MJCF plus public drawer metadata. No task, environment reset or stepping."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

from cap_harness.libero.fixture_sample import fixture_sample
from cap_harness.libero.seeded_placement import _conflict

mj = pytest.importorskip("mujoco")
config = Path(os.environ.get("LIBERO_CONFIG_PATH", Path(__file__).resolve().parents[1] / ".libero"))
if not (config / "config.yaml").exists():
    pytest.skip("requires a configured LIBERO development runtime", allow_module_level=True)
with patch.dict(os.environ, LIBERO_CONFIG_PATH=str(config)):
    native = pytest.importorskip("libero.envs.bddl_base_domain")
    objects = pytest.importorskip("libero.envs.objects")

NAME = "synthetic_1"
JOINT = NAME + "_top_level"
SITE = NAME + "_top_region"


def scene(*, kind=None, value=0., subject=SITE, joint_type="slide"):
    cabinet = objects.WoodenCabinet(name=NAME, joints=None)
    part = NAME + "_cabinet_top"
    geom = cabinet.contact_geoms[10]
    xml = f"""<mujoco><worldbody>
    <body name="prop"><freejoint/><geom name="ball" size=".02"/></body>
    <body name="{cabinet.root_body}" pos=".1 .05 .955">
      <body name="{part}">
        <joint name="{JOINT}" type="{joint_type}" axis="0 1 0" range="-.16 .01" limited="true"/>
        <geom name="{geom}" type="box" size=".03 .04 .05"/>
        <site name="{SITE}" size=".01"/>
      </body>
    </body>
    <body name="robot0_hand"><joint name="robot0_grip" type="slide"/>
      <geom name="robot0_geom" size=".03"/></body>
    </worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    data.qpos[7] = value
    wrapped = NS(_model=model, get_joint_qpos_addr=lambda j: int(model.jnt_qposadr[model.joint(j).id]))
    site = NS(name=SITE, parent_name=NAME, joints=[JOINT], object_properties=cabinet.object_properties)
    region = dict(target="desk", ranges=[[.08, .02, .12, .08]], yaw_rotation=[0., 0.])
    problem = dict(fixtures={"desk": ["desk"], "wooden_cabinet": [NAME]}, objects={},
                   problem_name="libero_tabletop_manipulation", regions={"desk_area": region, SITE: {"target": NAME}},
                   initial_state=[("on", NAME, "desk_area")])
    host = NS(fixtures_dict={NAME: cabinet}, objects_dict={}, object_sites_dict={SITE: site},
              obj_body_id={NAME: model.body(cabinet.root_body).id}, sim=NS(model=wrapped, data=data),
              parsed_problem=problem, workspace_name="desk", workspace_offset=[0., 0., .9],
              z_offset=.01, object_property_initializers=[])
    host.is_fixture = lambda key: key in host.fixtures_dict
    host.get_object = lambda key: native.BDDLBaseDomain.get_object(host, key)
    host._add_placement_initializer = lambda: native.BDDLBaseDomain._add_placement_initializer(host)
    if kind:
        problem["initial_state"].append((kind, subject))
    native.BDDLBaseDomain._generate_object_state_wrapper(host)
    native.BDDLBaseDomain._setup_placement_initializer(host, None)
    contact = (-.003, model.body(part).id, model.body("prop").id, .2, model.geom(geom).id, model.geom("ball").id)
    evidence = _conflict(model, data, data, contact, []).evidence
    evidence["raw_sample"] = dict(qpos=data.qpos.tolist())
    return host, evidence


@pytest.mark.parametrize(("kind", "subject", "value"), [
    (None, SITE, 0.), ("open", SITE, -.15), ("close", SITE, .002), ("open", NAME, -.15)])
def test_registered_fixture_and_rail(kind, subject, value):
    host, evidence = scene(kind=kind, subject=subject, value=value)
    if kind:
        host.object_property_initializers *= 2
    before = deepcopy(evidence)
    qpos = host.sim.data.qpos.copy()
    answer = fixture_sample(host, evidence)
    assert answer["valid"], answer
    assert answer["scope"] == NAME and answer["joint"] == JOINT and answer["qpos_index"] == 7
    assert answer["geometry"] == evidence["members"][0]["geometry"]
    assert answer["welded_body"] == evidence["members"][0]["welded_body"]
    assert answer["state"]["source"] == (subject if kind else "qpos0")
    assert answer["state"]["sampler_count"] == (2 if kind else 0)
    if not kind:
        assert not answer["state"]["close"]
    assert evidence == before and np.array_equal(host.sim.data.qpos, qpos)
    assert json.loads(json.dumps(answer, allow_nan=False)) == answer
    evidence["members"].reverse()
    assert fixture_sample(host, evidence) == answer


@pytest.mark.parametrize(("kind", "value"), [
    (None, .002), ("open", -.14), ("open", -.13), ("close", 0.), ("close", .007), ("open", -.2)])
def test_invalid_initial_state(kind, value):
    host, evidence = scene(kind=kind, value=value)
    answer = fixture_sample(host, evidence)
    assert not answer["valid"] and answer["reason"]


@pytest.mark.parametrize("fault", ["role", "geometry_name", "geometry_body", "owner", "body_name", "joint",
                                    "address", "yaw", "xy", "z", "region", "unknown", "missing", "site",
                                    "sampler", "declaration", "nonfinite", "stale", "pair", "robot", "hinge"])
def test_bad_bindings_and_missing_evidence(fault):
    host, evidence = scene(kind="open", value=-.15, joint_type="hinge" if fault == "hinge" else "slide")
    member = evidence["members"][0]
    model = host.sim.model._model
    root = host.obj_body_id[NAME]
    if fault == "role":
        host.parsed_problem["fixtures"]["wooden_cabinet"] = []
    elif fault == "geometry_name":
        member["geometry_name"] = "ball"
    elif fault == "geometry_body":
        member["geometry_body"] = root
    elif fault == "owner":
        host.obj_body_id[NAME] += 1
    elif fault == "body_name":
        member["body_name"] = "other"
    elif fault == "joint":
        member["joint_types"] = ["mjJNT_HINGE"]
    elif fault == "address":
        host.sim.model.get_joint_qpos_addr = lambda _: 6
    elif fault == "yaw":
        model.body_quat[root] = [0., 0., 0., 1.]
    elif fault in ("xy", "z"):
        model.body_pos[root, 0 if fault == "xy" else 2] += .1
    elif fault == "region":
        host.parsed_problem["regions"]["desk_area"]["ranges"][0][0] = .09
    elif fault == "unknown":
        host.fixtures_dict.clear()
    elif fault == "missing":
        evidence.pop("raw_sample")
    elif fault == "site":
        host.object_sites_dict[SITE].joints = [NAME + "_middle_level"]
    elif fault == "sampler":
        host.object_property_initializers[0].state_type = "close"
    elif fault == "declaration":
        host.parsed_problem["initial_state"].append(("close", SITE))
    elif fault == "nonfinite":
        evidence["raw_sample"]["qpos"][7] = float("nan")
    elif fault == "stale":
        host.sim.data.qpos[7] += .001
    elif fault == "pair":
        evidence["members"][1]["free_address"] = None
    elif fault == "robot":
        member.update(body_name="robot0_hand", geometry_name="robot0_geom",
                      geometry=model.geom("robot0_geom").id, welded_body=model.body("robot0_hand").id,
                      geometry_body=model.body("robot0_hand").id)
    before = deepcopy(evidence)
    proof = fixture_sample(host, evidence)
    assert not proof["valid"] and proof["reason"] and evidence == before
    json.dumps(proof, allow_nan=False)


def test_same_slide_intersection_joins_the_registered_mechanical_chain(tmp_path, monkeypatch):
    import vericap_stage5_preflight as pre
    from vericap_subscription_panel import save_new
    import vericap_validation_geometry as geometry

    from cap_harness.libero.seeded_placement import (
        PlacementConflict,
        clear_seeded_overlaps,
        placement_state,
    )

    host, _ = scene()
    model = host.sim.model._model
    data = host.sim.data
    data.qpos[:3] = [.149, .05, .955]
    raw = placement_state(model, data)
    with pytest.raises(PlacementConflict, match="constrained") as caught:
        clear_seeded_overlaps(model, data)
    failure = caught.value
    e = failure.evidence
    bounds = [[.1, .2], [.0, .1]]
    area = dict(qpos_index=0, reference_xyz=[0., 0., 0.], sampled_local_xy=[.149, .05],
                sampled_world_xy=[.149, .05], ranges_xy=bounds, effective_ranges_xy=bounds,
                boundary_inset=False, inverted=False)
    e.update(before_clearance=deepcopy(raw), raw_sample=raw, workspace=[area], committed=False, settle_ticks=0)
    e["fixture"] = fixture_sample(host, e)
    assert e["fixture"]["valid"], e["fixture"]
    assert geometry.classify(e, fixture=True) == "fixture_sample"
    with pytest.raises(ValueError):
        geometry.classify(e)
    for change in (dict(fixture={"valid": False}), dict(rejected_contacts=[]),
                   dict(raw_sample=dict(raw, contacts=[])), dict(before_clearance=dict(raw, contacts=[])),
                   dict(raw_sample=dict(raw, qpos=[*raw["qpos"][:7], -.1, *raw["qpos"][8:]]))):
        with pytest.raises(ValueError):
            geometry.classify(dict(e, **change), fixture=True)
    assert data.time == 0 and data.qpos.tolist() == raw["qpos"]
    lock = dict(stage="5-validation", channel="codex_subscription", generator="general-v1",
                workspace_sampling=geometry.MODE, geometry_policy=geometry.MECHANICAL,
                rows=[dict(key="A", seed=1, rule_control=None)], geometry_retries={"A": [2, 3]})
    row = dict(case="A", arm="model", slot=0, episode=dict(seed=1))
    plan = dict(rows=[row], workspace_sampling=geometry.MODE, geometry_policy=geometry.MECHANICAL,
                ledger=str(tmp_path/"unused"))
    calls = []

    def reject(*args):
        raise failure

    def accept(folder, current, **kwargs):
        calls.append(current["rows"][0]["episode"]["seed"])
        return [dict(valid=True, cases=["A"])]

    monkeypatch.setattr(pre, "reset_check", reject)
    monkeypatch.setattr(geometry, "check_group", accept)
    check = dict(pre._attempt_reset(tmp_path, plan, row), cases=["A"])
    assert geometry.resolve(tmp_path, lock, plan, [check], lane=1, reserve=save_new) == 1
    assert calls == [2] and not (tmp_path/"unused").exists()
    assert (tmp_path/"geometry/A_1/rejected/0000/placement-conflict.json").is_file()
