"""Only synthetic developer geometry. No production task is reset."""

import hashlib
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import vericap_stage5_preflight as preflight

from cap_harness.libero.seeded_placement import ENGINE, PlacementConflict, clear_seeded_overlaps


def test_rejection_preserves_pair_and_raw_state_without_committing_or_leaking(tmp_path, monkeypatch):
    mj = pytest.importorskip("mujoco")
    if mj.mj_versionString() != ENGINE:
        pytest.skip("development engine 3.4.0 required")
    model = mj.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body name="fixture" pos="0 0 .12">
        <joint type="slide" axis="1 0 0"/>
        <geom name="rail" type="box" size=".04 .03 .02"/>
      </body>
      <body name="sample" pos="0 0 .15">
        <freejoint/>
        <geom name="block" type="box" size=".025 .025 .02"/>
      </body>
    </worldbody></mujoco>""")
    data = mj.MjData(model)
    initial = data.qpos.copy()
    with pytest.raises(PlacementConflict, match="constrained body") as failure:
        clear_seeded_overlaps(model, data)
    assert data.time == 0 and np.array_equal(initial, data.qpos)
    conflict = failure.value
    assert conflict.evidence["distance_m"] == pytest.approx(-.01)
    assert {m["geometry_name"] for m in conflict.evidence["members"]} == {"rail","block"}
    assert {tuple(m["joint_types"]) for m in conflict.evidence["members"]} == {
        ("mjJNT_FREE",), ("mjJNT_SLIDE",)}

    def reject(*args):
        raise conflict

    monkeypatch.setattr(preflight, "reset_check", reject)
    row = dict(case="standin", slot=0, episode={"init_mode":"seeded"})
    result = preflight._attempt_reset(tmp_path, {}, row)
    root = tmp_path/"check/standin/0000"
    private = root/"placement-conflict.json"
    assert private.stat().st_mode & 0o077 == 0
    assert result["placement_conflict_sha256"] == hashlib.sha256(private.read_bytes()).hexdigest()
    assert result["valid"] is False and not (root/"initial.json").exists()
    assert "sampled_qpos" not in json.dumps(result) and "rail" not in result["reset_error"]
    assert json.loads(private.read_bytes())["sampled_qpos"] == initial.tolist()
    with pytest.raises(FileExistsError):
        preflight._attempt_reset(tmp_path, {}, row)


def test_workspace_origin_and_radius_are_distinct_from_the_settled_object():
    obj = NS(name="item", horizontal_radius=.04)
    sampler = NS(idx=0, x_ranges=[[.08,.10]], y_ranges=[[.11,.15]],
                 reference_pos=(-.2,0.,.86), mujoco_objects=[obj], ensure_object_boundary_in_range=False)
    pipeline = NS(samplers={"test":sampler}, sample_args={"test":None})
    env = NS(placement_initializer=pipeline)
    state = dict(placement=dict(sampled_qpos=[0.,-.11,.125,.9]), qpos=[0.,.2,.3,.4])
    row, = preflight.workspace_sampling(env, state, {"item":1})
    np.testing.assert_allclose(row["sampled_local_xy"], [.09,.125])
    assert row["sampled_world_xy"] == [-.11,.125] and not row["inverted"]
    sampler.ensure_object_boundary_in_range = True
    row, = preflight.workspace_sampling(env, state, {"item":1})
    assert row["inverted"] and row["ranges_xy"] == [[.08,.10],[.11,.15]]
    np.testing.assert_allclose(row["effective_ranges_xy"], [[.12,.06],[.15,.11]])
    pipeline.sample_args["test"] = {"reference":"other"}
    assert preflight.workspace_sampling(env, state, {"item":1}) == []
    assert preflight.workspace_sampling(env, {"qpos":state["qpos"]}, {"item":1}) == []
