"""Keep the dataset, evaluator and ordered current suites in agreement."""

import json
import math
from pathlib import Path

import pytest

from cap_harness.validation.common_replay import PROTOCOL, score_common_receipt
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.validation.evaluators.common_physics import score_protection
from cap_harness.validation.evaluators.libero40 import ADDITIONAL_TASKS

ROWS = json.loads((Path(__file__).resolve().parents[1] / "results/libero40/tasks.json").read_text())


def test_dataset_binding_and_historical_scope():
    assert [row["index"] for row in ROWS] == list(range(40))
    assert len({row["task"] for row in ROWS}) == len({row["bddl"] for row in ROWS}) == 40
    assert sum(row["episodes"] for row in ROWS) == 1693
    assert sum(row["frames"] for row in ROWS) == 273465
    assert {row["scope"] for row in ROWS} == set(ADDITIONAL_TASKS) | {"libero-pro:libero_goal:2"}
    assert "libero-pro:libero_goal:2" not in ADDITIONAL_TASKS
    assert common_declaration(ROWS[14]["scope"], version=1)["released"] == ["wine_bottle_1"]
    with pytest.raises(ValueError, match="no registered"):
        common_declaration(ROWS[4]["scope"], version=1)
    with pytest.raises(ValueError, match="no registered"):
        common_declaration("libero-pro:libero_goal:10")


@pytest.mark.parametrize("row", ROWS, ids=[r["scope"] for r in ROWS])
def test_obligations_bind_each_target(row):
    index, scope = row["index"], row["scope"]
    declaration = common_declaration(scope)
    assert declaration["native_goal"] == row["goal"]
    assert declaration["window_ticks"] == 10
    assert declaration["roles"]
    supports = {g[1] for g in row["goal"] if g[0] in {"on", "in"}}
    assert {s["item"] for s in declaration["support"]} == supports
    assert all(s["minimum_weight_fraction"] == .5 for s in declaration["support"])
    assert supports <= set(declaration["released"])
    assert declaration["release_arms"] == {name: ["primary"] for name in declaration["released"]}
    protections = declaration["protect"]
    objects = [s for s in protections.values() if "object" in s]
    for spec in objects:
        assert spec["object"] not in declaration["released"]
        assert spec["translation_m"] == .02
        assert spec["tilt_rad"] == math.radians(15)
    if index in range(20, 30):
        assert len(objects) == 5
    if index in range(30, 40):
        assert [s["object"] for s in objects] == ["akita_black_bowl_2"]
    if index in range(9):
        for item in supports:
            spec = protections[f"placed_{item}"]
            assert spec["stage"]["released"] == item
            assert spec["stage"]["supported"] is True
            assert spec["predicate"] in row["goal"]
    declaration["roles"].clear()
    assert common_declaration(scope)["roles"]


def test_drawers_are_specific_and_opening_cannot_be_skipped():
    bottom = common_declaration(ROWS[8]["scope"])
    top = common_declaration(ROWS[12]["scope"])
    assert bottom["support"][0]["geoms"] == ["white_cabinet_1_g38"]
    assert top["support"][0]["geoms"] == ["wooden_cabinet_1_g16"]
    assert "white_cabinet_1" in bottom["released"]
    assert "wooden_cabinet_1" in top["released"]
    assert top["protect"]["opened_top_drawer"]["predicate"] == ["open", "wooden_cabinet_1_top_region"]
    assert common_declaration(ROWS[2]["scope"])["support"][0]["geoms"] == ["microwave_1_g7"]


def test_dual_placement_checks_physical_readiness_and_late_loss():
    obligations = common_declaration(ROWS[5]["scope"])["protect"]
    first, second = "placed_alphabet_soup_1", "placed_tomato_sauce_1"
    trace = [dict.fromkeys(obligations, True) for _ in range(16)]
    stages = [{first: i >= 4, second: False} for i in range(6)]
    trace[8][first] = False
    result = score_protection(trace, obligations, 5, stages=stages)
    assert result[first] == {"start": 4, "first_lost": 8, "satisfied": False}
    assert result[second] == {"start": None, "first_lost": None, "satisfied": None}


def test_burner_cannot_turn_off_in_transit_even_when_fully_restored():
    declaration = common_declaration(ROWS[6]["scope"])
    trace = [dict.fromkeys(declaration["protect"], True) for _ in range(16)]
    stages = [dict.fromkeys(declaration["protect"], True) for _ in range(6)]
    endpoints = [
        {
            "step": i,
            "native_goal": True,
            "released": dict.fromkeys(declaration["released"], True),
            "support": {
                s["item"]: {"weight_fraction": 1., "supported": True} for s in declaration["support"]
            },
        } for i in range(5, 16)
    ]
    receipt = {
        "scoring_protocol": PROTOCOL, "replay_status": "complete",
        "declaration": declaration, "strategy_steps": 5,
        "strategy_native_trace": [False] * 5 + [True], "endpoints": endpoints,
        "replay_steps": 5, "scoring_steps": 10,
        "initial_layout_matches": True, "initial_state_max_error": {"qpos": 0., "qvel": 0.},
        "stop_state_max_error": {"qpos": 0., "qvel": 0.},
        "protection_trace": trace, "protection_stage_trace": stages,
        "physical_trace": [{} for _ in trace],
    }
    assert score_common_receipt(receipt)["independent_success"] is True
    trace[1]["stove_on"] = False
    result = score_common_receipt(receipt)
    assert result["independent_success"] is False
    assert result["protection"]["stove_on"] == {"start": 0, "first_lost": 1, "satisfied": False}
    trace[1]["stove_on"] = True
    endpoints[-1]["support"]["moka_pot_2"] = {"weight_fraction": .49, "supported": False}
    assert score_common_receipt(receipt)["independent_success"] is False
