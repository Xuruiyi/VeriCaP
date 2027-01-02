"""Synthetic geometry and interrupted admissions. No registered task or seed."""
from copy import deepcopy
import json

import numpy as np
import pytest
import vericap_stage5_preflight as pre
from vericap_subscription_panel import save_new
import vericap_validation_geometry as geometry

from cap_harness.libero.seeded_placement import (
    ENGINE,
    PlacementConflict,
    clear_seeded_overlaps,
    placement_state,
)
from cap_harness.vericap.programs.recovery_audit import compute_variant_params_digest


@pytest.fixture
def collision():
    mj = pytest.importorskip("mujoco")
    if mj.mj_versionString() != ENGINE:
        pytest.skip("requires development MuJoCo 3.4.0")
    xml = """<mujoco><worldbody>
      <body name="a" pos="0 0 .09"><freejoint/><geom type="box" size=".03 .025 .04"/></body>
      <body name="b" pos=".055 0 .09"><freejoint/><geom type="box" size=".03 .025 .04"/></body>
    </worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    raw = placement_state(model, data)
    with pytest.raises(PlacementConflict, match="lateral") as caught:
        clear_seeded_overlaps(model, data, on_surface={1, 2})
    assert data.time == 0 and np.array_equal(data.qpos, raw["qpos"])
    records = []
    for i in (0, 7):
        xy = raw["qpos"][i:i+2]
        box = [[-.1, .1]] * 2
        records.append(dict(qpos_index=i, reference_xyz=[0., 0., 0.], sampled_local_xy=xy,
                            sampled_world_xy=xy, ranges_xy=box, effective_ranges_xy=box,
                            boundary_inset=False, inverted=False))
    failure = caught.value
    failure.evidence.update(before_clearance=deepcopy(raw), raw_sample=raw, workspace=records,
                            committed=False, settle_ticks=0)
    return failure


def test_separate_original_intervention_and_trial_projection(collision):
    e = collision.evidence
    assert geometry.classify(e) == "sample"
    e["raw_sample"]["contacts"] = []
    assert geometry.classify(e) == "intervention"
    e["before_clearance"]["contacts"] = []
    with pytest.raises(ValueError, match="introduced"):
        geometry.classify(e)


@pytest.mark.parametrize("bad", ("inverted", "missing", "outside", "changes", "settled", "mixed"))
def test_invalid_failure_is_terminal(collision, bad):
    e = collision.evidence
    if bad == "inverted":
        e["workspace"][0]["effective_ranges_xy"][0] = [.02, -.02]
    elif bad == "missing":
        e["workspace"].pop()
    elif bad == "outside":
        e["workspace"][1]["effective_ranges_xy"][0] = [-.01, .01]
    elif bad == "changes":
        e["rejected_qpos"][2] += .01
    elif bad == "settled":
        e["settle_ticks"] = 1
    else:
        e["before_clearance"]["contacts"].append(dict(free=[None, 7], normal_z=.1))
    with pytest.raises(ValueError):
        geometry.classify(e)


def design(tmp_path):
    lock = dict(stage="5-validation", generator="general-v1", workspace_sampling=geometry.MODE,
                rows=[dict(key="A", seed=10, rule_control="v5")], geometry_retries={"A": [22, 37]})
    rows = [dict(case=name, slot=0, arm=arm, episode=dict(seed=10), variant_v5=dict(seed=10))
            for name, arm in (("A", "model"), ("A_rule", "rule"))]
    return lock, dict(rows=rows, ledger=str(tmp_path/"ledger"), workspace_sampling=geometry.MODE)


def test_only_full_deduplicated_preregistration(tmp_path):
    lock, _ = design(tmp_path)
    assert geometry.chains(lock) == [10, 22, 37]
    for changes in [dict(geometry_retries={"A": vals}) for vals in ([4], [22, True], [10, 3], [22, 22])] + [
            dict(stage="5-initial"), dict(workspace_sampling="legacy"), dict(prior_preflight=True)]:
        with pytest.raises(ValueError):
            geometry.chains(dict(lock, **changes))


@pytest.mark.parametrize("success", [10, 22, 37, None, "lost", "tamper", "broken"])
def test_first_valid_pair_and_terminal_stop(monkeypatch, tmp_path, collision, success):
    lock, plan = design(tmp_path)
    calls = []

    def reject(*args):
        raise collision

    def simulate(folder, current, **kwargs):
        row, pair = current["rows"]
        seed = row["episode"]["seed"]
        assert pair["episode"]["seed"] == seed
        if seed != 10:
            for member in (row, pair):
                v = member["variant_v5"]
                assert v["seed"] == seed and v["variant_params_sha256"] == compute_variant_params_digest(v)
        calls.append(seed)
        if success == "lost" and seed == 22:
            raise InterruptedError
        if seed == success:
            result = {"valid": True}
        else:
            result = pre._attempt_reset(folder, current, row)
        return [dict(result, cases=["A", "A_rule"])]

    monkeypatch.setattr(pre, "reset_check", reject)
    monkeypatch.setattr(geometry, "check_group", simulate)
    checks = simulate(tmp_path, plan)
    if success == "tamper":
        (tmp_path/"check/A/0000/placement-conflict.json").write_text("{}")
    if success == "broken":
        (tmp_path/"A.reserved").touch()

    def advance():
        return geometry.resolve(tmp_path, lock, plan, checks, lane=1, reserve=save_new)

    if success is None:
        with pytest.raises(ValueError, match="exhausted"):
            advance()
        assert calls == [10, 22, 37]
    elif success == "lost":
        with pytest.raises(InterruptedError):
            advance()
        assert calls == [10, 22] and (tmp_path/"geometry/A_1/reserved.json").exists()
    elif success in ("tamper", "broken"):
        with pytest.raises(ValueError):
            advance()
        assert calls == [10]
    else:
        position = [10, 22, 37].index(success)
        assert advance() == position and calls == [10, 22, 37][:position+1]
        rows = json.loads((tmp_path/"geometry/journal.json").read_bytes())["rows"]
        assert len(rows) == position
        assert lock["rows"][0]["seed"] == 10
        plan["rows"][0]["episode"]["seed"] = 0
        with pytest.raises(ValueError, match="effective seed"):
            geometry.host.verify_seed_derivation(lock, plan, rows)
    with pytest.raises(FileExistsError):
        advance()


@pytest.mark.parametrize("when", ["raw_sample", "before_clearance", "rejected_contacts"])
@pytest.mark.parametrize("reverse", [False, True])
def test_signed_contact_requires_a_lower_registered_workspace(collision, when, reverse):
    e = collision.evidence
    records = e[when] if when == "rejected_contacts" else e[when]["contacts"]
    contact = dict(geoms=[0, 2], bodies=[1, 3], free=[0, None], distance_m=-.001,
                   normal_z=1., workspace_base=[False, False])
    if reverse:
        for key in ("geoms", "bodies", "free", "workspace_base"):
            contact[key].reverse()
        contact["normal_z"] *= -1.
    records.append(contact)
    with pytest.raises(ValueError, match="mixed"):
        geometry.classify(e)
    # Welded and marked as a work surface, but pressing the object down from above.
    contact["bodies"][int(not reverse)] = 0
    contact["workspace_base"][int(not reverse)] = True
    with pytest.raises(ValueError, match="mixed"):
        geometry.classify(e)
    contact["normal_z"] *= -1.
    assert geometry.classify(e) == "sample"
    contact["workspace_base"][int(not reverse)] = False
    with pytest.raises(ValueError, match="mixed"):
        geometry.classify(e)


def test_mixed_free_pairs_cannot_trigger_geometry_alternative(collision):
    e = collision.evidence
    e["rejected_contacts"].append(dict(geoms=[0, 2], bodies=[1, 3], free=[0, 14],
                                        distance_m=-.001, normal_z=.1))
    with pytest.raises(ValueError, match="another intersecting"):
        geometry.classify(e)


def test_future_initial_and_integration_modes(tmp_path):
    lock, _ = design(tmp_path)
    mobile = {"poses": [{"seed": 123}, {"seed": 22}]}
    initial = dict(lock, stage="5-initial", platforms={"mobile": mobile})
    with pytest.raises(ValueError):
        geometry.chains(initial)
    initial.update(geometry_policy=geometry.MECHANICAL)
    with pytest.raises(ValueError, match="platform"):
        geometry.chains(initial)
    mobile["poses"][1]["seed"] = 124
    assert geometry.chains(initial) == [10, 22, 37]
    assert geometry.chains(dict(stage="5-integration", workspace_sampling=geometry.MODE)) == []
    for stage in ("5-integration", "5C-development-only", "6-qualification", "7-formal"):
        with pytest.raises(ValueError):
            geometry.chains(dict(initial, stage=stage))
