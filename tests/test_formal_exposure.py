"""Static history fixtures. No author, renderer or hidden inputs."""
from collections import Counter
import json

import pytest
from vericap_intervention_history import compare as compare_interventions
from vericap_intervention_history import identity
from vericap_platform_exposure import compare, measured, older_plan, registered, signature
from vericap_r12_design import r12_bench

from cap_harness.vericap.programs.exposure_index import load_prior_coords


def setup_geometry():
    bench = r12_bench()
    entries = [dict(family=f, case=k, coords=signature(f, v), seed=v.get("seed"), path="prior")
               for f, k, v in registered(bench)]
    reg = dict(schema="platform-exclusion-v1", incomplete=[], entries=entries,
               families=Counter(r["family"] for r in entries))
    return bench, dict(records=[], platform_exclusions=reg)


def test_layout_reuse_is_not_hidden_by_changing_mobile_seed_or_one_offset():
    bench, index = setup_geometry()
    for cfg in bench["mobile"]["poses"]:
        cfg["seed"] += 777
    bench["insertion"]["center_offsets_m"][1][0] += .01
    decision = compare(bench, index)
    assert {c["case"] for c in decision["collisions"]} == set(decision["checked"]) - {"Panda_socket_offset"}
    bench["transfer"]["target"][1] += .0005
    assert {x["case"] for x in compare(bench, index)["nearby"]} == {"Panda", "UR5e", "IIWA", "PhysX"}
    bench["mobile"]["poses"][0]["base_init_xy"][0] += .01
    assert "start_a" not in {c["case"] for c in compare(bench, index)["collisions"]}
    index["reserved_ranges"] = [dict(lo=1, hi=999999999)]
    assert "start_a" in {c["case"] for c in compare(bench, index)["collisions"]}
    index["platform_exclusions"]["entries"].pop()
    with pytest.raises(ValueError):
        compare(bench, index)


def test_legacy_handovers_and_old_guides():
    bench, index = setup_geometry()
    for r in index["platform_exclusions"]["entries"]:
        if r["family"] == "handover":
            del r["coords"]["handover"]
    bench["handover"]["handover_pos"][0] += .009
    assert "dual_handover" in {c["case"] for c in compare(bench, index)["collisions"]}
    guide = dict(center=[.0008, -.02])
    legacy = dict(cube=[0., -.14, .025], target=[0., -.02, .025], guides={"Panda_socket": guide})
    native = dict(start=legacy["cube"], target_zone=legacy["target"], guide=guide)
    assert older_plan("Panda_socket", legacy) == measured("Panda_socket", native)
    assert measured("Panda_socket", native)[1]["offset"] == [.0008, 0.]


def test_failed_restoration_keeps_measured_layout_separate_from_intended(tmp_path):
    empty = tmp_path / "early.json"
    empty.write_text("[]")
    row = dict(platform="libero_mujoco", batch="batch", case="case", seed=23, slot=0,
               init_mode="seeded", lineage={"stable_qpos": [0.] * 12}, initial_mismatch=True)
    data = dict(base_dir=str(tmp_path), records=[row, dict(row, seed=6, source_status="rejected_reset")])
    path = tmp_path / "batch/case/0000/native.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(seed=23, qpos=[0.] * 9 + [1., 2., 3.])) + "\n")
    pool, count = load_prior_coords(data, dict(prior_layout_index=str(empty)))
    assert pool["stable", 12] == [[1., 2., 3.]] and count["native_headers"] == 1
    assert count["missing_raw"] == 1
    row["seed"] = 21
    with pytest.raises(ValueError, match="native layout"):
        load_prior_coords(data, dict(prior_layout_index=str(empty)))


def test_same_effective_setting_survives_format_and_name_changes():
    old = dict(shift=["rack",-0.012], task_change="legacy_goal_name")
    goals = [["On","mug","plate"],["Turnon","stove"]]
    key = identity("suite",7,["Position","Task"],old,actual_goals=goals)
    current = dict(shift=dict(region="rack",dx_m=-.012,dy_m=0.,role="subject"),
                   task_change=[["turnon","stove"],["on","mug","plate"]])
    assert key == identity("suite",7,["Task","Position"],current)
    assert key != identity("suite",7,["Task"],current)
    assert key != identity("suite",8,["Task","Position"],current)
    row = dict(episode=dict(suite="suite",task_id=7,seed=101), case="new",
               axes=["Task","Position"],variant_v5=current)
    lib = dict(keys={key:[["earlier","old",0]]},unknown={})
    result = compare_interventions([row,dict(row,arm="rule"),dict(axes=[])],lib)
    assert result["matching"][0]["case"] == "new" and result["checked"] == 1
    current["shift"]["dx_m"] -= .001
    assert not compare_interventions([row],lib)["matching"]
    del current["shift"]
    assert compare_interventions([row],lib)["missing"] == ["new"]


def test_historical_color_is_not_a_scale_or_an_unresolved_intervention():
    color = dict(tint_object="mug",tint=[.9,.9,.95])
    scale = dict(scale_object="mug",scale_xyz=[.9,.9,.95])
    key = identity("suite",0,["Object"],color)
    assert key and key != identity("suite",0,["Object"],scale)
    a = identity("suite",1,["Semantic"],dict(paraphrase="Lift   cup."))
    assert a == identity("suite",1,["Semantic"],dict(instruction="lift cup"))
