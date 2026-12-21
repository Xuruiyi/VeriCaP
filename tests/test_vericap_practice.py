"""Practice semantics, version loading and paired evidence gate."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from cap_harness.vericap.programs.lesson import RimRule


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import vericap_experience
    import vericap_variants

    return vericap_variants, vericap_experience


def test_variants_change_and_rebuild(modules):
    v, _ = modules
    template = (Path(__file__).parents[1] / v.TEMPLATE).read_text()
    records = {}
    for dims in ((), *((a,) for a in v.AXES), v.COMBINED):
        text, params = v.generate(template, dims, 13)
        assert (text, params) == v.generate(template, dims, 13)
        records[dims] = params
        assert len(params["contract"]["released"]) == (1 if "Task" in dims else 2)
    assert records[("Semantic",)]["instruction"] != records[()]["instruction"]
    assert records[("Object",)]["tint"] != v.generate(template, ("Object",), 17)[1]["tint"]
    with pytest.raises(ValueError):
        v.validate(template, records[("Task",)]["contract"])
    with pytest.raises(ValueError):
        v.generate(template, ("Unknown",), 8)


def test_load_reject_and_revert(modules, tmp_path):
    _, e = modules
    parent = RimRule("rim-v1", 0.013, 0.013, 0, 0)
    trial = RimRule("rim-v2-trial", 0.013, 0.009, 0.001, 0.006)
    for entry in (parent, trial):
        (tmp_path / (entry.version + ".json")).write_text(entry.export())
    (tmp_path / "after.json").write_text(json.dumps({"active": parent.version}))
    recovered = e.load_policy(tmp_path)
    assert recovered == "shared-rim=" + parent.export()
    assert trial.select(0.003, constrained=False, closing=False)[0] == 0.009
    assert trial.select(0.003, constrained=False, closing=True)[0] == 0.013
    assert trial.select(None, constrained=False, closing=False)[0] == 0.013
    assert (
        RimRule.load(recovered.split("=", 1)[1]).select(0.003, constrained=False, closing=False)[0]
        == 0.013
    )
    with pytest.raises(ValueError):
        replace(trial, adjusted_m=0.03)
    with pytest.raises(ValueError):
        e.load_policy(tmp_path, "shared-rim=" + replace(parent, adjusted_m=0.0).export())


def test_gate_needs_complete_net_rescues(modules):
    _, e = modules
    rescue = dict(kind="issued", explained=True, protection_loss=False, event="rescue")
    good = [dict(caller=x, geometric=rescue, fixed=rescue) for x in ("a", "b")]
    assert not e.decide(good)
    for change in (dict(event="loss"), dict(protection_loss=True), dict(explained=False)):
        assert e.decide([good[0], dict(good[1], fixed=dict(rescue, **change))])
    tied = [dict(row, fixed=dict(rescue, event="retained")) for row in good]
    assert "no net rescue vs fixed" in e.decide(tied)
