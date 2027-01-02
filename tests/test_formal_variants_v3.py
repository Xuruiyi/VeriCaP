"""Public development substitutions and phase separation. No private material."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from vericap_formal_variants import base_text, design, ordered_obligations, recipe, spec
from vericap_formal_variants_audit import check_goals
from vericap_formal_variants_v3 import (
    check_small,
    early_panels,
    expansion,
    intervention,
    public_keys,
    qualification,
    repeat_inventory,
)

from cap_harness.validation.evaluators.bddl_declarations import parse_bddl_text
from cap_harness.validation.evaluators.development import _order


@pytest.fixture(scope="module", autouse=True)
def registry():
    pytest.importorskip("libero")


@pytest.fixture(scope="module")
def initial():
    keys = public_keys(Path(__file__).parent / "fixtures/formal/perturbations.json")
    panels = early_panels(keys)
    return keys, panels


def test_no_old_or_cross_stage_interventions(initial):
    keys, panels = initial
    assert len(keys) == 194
    seen = set(keys)
    for stage, n in (("5-validation", 50), ("5-initial", 100)):
        rows = panels[stage]
        assert len(rows) == n and "seed" not in json.dumps(rows)
        assert sum(bool(r["rule_control"]) for r in rows) == n // 5
        for r in rows:
            if r["axes"]:
                k = intervention(r)
                assert k not in seen
                seen.add(k)
    assert len(seen) == 194 + 90


def test_unknown_history_and_missing_axis_cannot_use_fallback(tmp_path, initial):
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"keys": {"x": []}, "unknown": {"Task": 1}}))
    with pytest.raises(ValueError, match="incomplete"):
        public_keys(path)
    keys, panels = initial
    rows = deepcopy(panels["5-initial"])
    with pytest.raises(ValueError):
        check_small("5-initial", rows[:-1])
    first = next(r for r in rows if len(r["axes"]) == 1)
    first["axes"] = ["Position"]
    with pytest.raises(ValueError):
        check_small("5-initial", rows)
    occupied = {intervention(design(first["index"], ["Task"], level)) for level in (1, 2)}
    with pytest.raises(ValueError, match="both levels"):
        early_panels(keys | occupied)


@pytest.mark.parametrize("index", [6, 9])
@pytest.mark.parametrize("level", [1, 2])
def test_order_is_an_independently_scored_physical_relation(tmp_path, index, level):
    from libero.envs.bddl_utils import robosuite_parse_problem

    item = design(index, ["Task"], level)
    item["transform"] = recipe(index, ["Task"], level, revision="v3")
    meta, decl = spec(item, base_text(index), tmp_path, tag="order")
    order = meta["required_order"]
    assert len(order) == 2 and all(g[0] in ("in", "on") for g in order)
    if index == 6:
        assert decl["native_goal"][-1] == ["turnon", "flat_stove_1"]
        assert decl["protect"]["stove_on"]["establish_ticks"] == 1
    assert meta["design_obligations"] == ordered_obligations(decl, order)
    duties = meta["design_obligations"]
    first, second = duties["order"]
    samples = {first: {"start": 15}, second: {"start": 30}}
    if index == 6:
        with pytest.raises(ValueError, match="stove protection"):
            _order(duties, decl, samples)
        samples["stove_on"] = {"start": 0}
    assert _order(duties, decl, samples)["satisfied"] is True
    for start, result in ((14, False), (15, False), (None, None)):
        samples[second]["start"] = start
        assert _order(duties, decl, samples)["satisfied"] is result
    path = tmp_path / meta["bddl_relpath"]
    parsed = parse_bddl_text(path.read_text())
    native = robosuite_parse_problem(str(path))
    _, blocked = check_goals(parsed, native, meta, decl)
    assert blocked is None
    for key in ("missing", "duplicate"):
        mutated = deepcopy(decl)
        name = meta["design_obligations"]["order"][0]
        if key == "missing":
            del mutated["protect"][name]
        else:
            mutated["protect"]["duplicate"] = mutated["protect"][name]
        with pytest.raises(ValueError):
            ordered_obligations(mutated, order)
    with pytest.raises(ValueError):
        ordered_obligations(decl, order[::-1])
    with pytest.raises(ValueError, match="order"):
        check_goals(parsed, native, dict(meta, required_order=order[::-1]), decl)
    with pytest.raises(ValueError, match="order"):
        check_goals(
            parsed,
            native,
            dict(meta, instruction=meta["instruction"].replace(" then ", " and ")),
            decl,
        )


def test_5c_and_qualification_distinguish_repeats(initial):
    keys, panels = initial
    rows = expansion(keys, panels)
    assert len(rows) == 240 and "seed" not in json.dumps(rows)
    assert Counter(r["group"] for r in rows if r["transform"].get("revision") == "v3") == {
        "Position": 6,
        "Environment": 6,
        "Object": 6,
        "Semantic": 9,
        "Task": 10,
    }
    six = qualification(rows)
    refs = repeat_inventory(keys, panels, rows, six)
    assert len(refs) == 200 and all(len(d["repeats"]) == 1 for d in refs.values())
    row = next(r for r in six if r["axes"])
    row["repeat_of"] = "incorrect_source"
    with pytest.raises(ValueError):
        repeat_inventory(keys, panels, rows, six)


def test_unordered_predicate_permutation_does_not_create_a_task():
    from vericap_intervention_history import identity

    example = design(0, ["Task"], 1)
    goals = example["transform"]["task_replacement"][2]
    args = (example["suite"], example["task_id"], example["axes"])
    assert identity(*args, dict(task_change=goals)) == identity(
        *args, dict(task_change=goals[::-1])
    )
