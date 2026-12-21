"""The research panel uses saved LIBERO states, separately from the r01 rollout gate."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from vericap_aspire_worker import Episode
from vericap_evaluation_plan import CONFIG, build_plan, external_panels
from vericap_libero40_trial import reserve_reset


class Registry:
    states = np.arange(100).reshape(50, 2)

    def enumerate_tasks(self, names):
        (suite,) = names
        return [
            SimpleNamespace(
                task_id=i,
                suite_name=suite,
                task_ref=f"{suite}:{i}",
                init_state_count=len(self.states),
            )
            for i in range(90 if suite == "libero_90" else 10)
        ]

    def get_init_states(self, _):
        return self.states


def test_saved_research_roster():
    config = json.loads(CONFIG.read_text())
    plan = build_plan(Registry(), config)
    assert plan["author_settings"] == {"model": "gpt-6.3-astra", "reasoning_effort": "high"}
    assert plan["deferred_suffixes"] == ["env"]
    assert plan["summary"]["reliability"]["slots"] == 800
    assert plan["summary"]["cross_task"]["slots"] == 450
    assert len(plan["groups"]) == 250
    assert all(f"libero-pro:libero_90:{i}" in plan["groups"] for i in range(90))
    for scope, group in plan["groups"].items():
        assert [item["saved_index"] for item in group["slots"]] == list(range(5))
        for item in group["slots"]:
            ep = Episode(**item["episode"])
            assert (ep.scope, ep.seed, ep.init_mode, ep.max_steps) == (
                scope,
                item["saved_index"] + 1,
                "saved",
                2200,
            )
    assert {k: v["slots"] for k, v in plan["summary"].items()} == {
        "reliability": 800,
        "cross_task": 450,
        "cross_benchmark": 140,
        "cross_engine": 100,
        "cross_embodiment": 60,
    }
    assert plan["planned_slots"] == 1550
    external = plan["external_panels"]
    for panel, sources in external.items():
        assert plan["external_slots"][panel] == [
            {"source": source, "task": task, "saved_index": idx}
            for source, tasks in sources.items()
            for task in tasks
            for idx in range(5)
        ]
    assert set(external["cross_benchmark"]) == {"robosuite", "robocasa365"}
    assert len(set(external["cross_benchmark"]["robosuite"])) == 8
    assert len(set(external["cross_benchmark"]["robocasa365"])) == 20
    assert {k: len(v) for k, v in config["cross_benchmark"]["robocasa365"].items()} == {
        "atomic": 10,
        "composite": 10,
    }
    assert set(external["cross_engine"]) == {"maniskill3"}
    assert len(set(external["cross_engine"]["maniskill3"])) == 20
    assert set(external["cross_embodiment"]) == {"robosuite/IIWA", "robosuite/UR5e"}


@pytest.mark.parametrize("indices", [list(range(10)), [1, 2, 3, 4, 5], [False, 1, 2, 3, 4]])
def test_reject_obsolete_or_shifted_roster(indices):
    config = json.loads(CONFIG.read_text())
    with pytest.raises(ValueError, match="saved indices"):
        build_plan(Registry(), {**config, "saved_indices": indices})


def test_reject_sixth_state(tmp_path):
    ep = Episode(0, 6, init_mode="saved", max_steps=2200)
    header = {"internal_timestep": 10, "seed": 6, "selected_init_state_index": 5}
    with pytest.raises(ValueError, match="registered index"):
        reserve_reset(header, tmp_path / "extra", ep, 0, "evaluation", tmp_path, 5)


def test_external_tasks_must_be_distinct():
    config = json.loads(CONFIG.read_text())
    tasks = config["cross_engine"]["maniskill3"]
    tasks[-1] = tasks[0]
    with pytest.raises(ValueError, match="repeated task"):
        external_panels(config)


def test_environment_adds_only_reliability_slots():
    config = json.loads(CONFIG.read_text())
    config["libero"]["active_suffixes"] += config["libero"]["deferred_suffixes"]
    config["libero"]["deferred_suffixes"] = []
    plan = build_plan(Registry(), config)
    assert plan["summary"]["reliability"]["slots"] == 1000
    assert plan["summary"]["cross_engine"]["slots"] == 100
    assert plan["planned_slots"] == 1750


@pytest.mark.parametrize("states", [np.ones((4, 2)), np.ones((5, 2)), np.full((5, 1), np.nan)])
def test_do_not_cycle_or_substitute_unusable_saved_states(states):
    registry = Registry()
    registry.states = states
    with pytest.raises(ValueError, match="saved states"):
        build_plan(registry, json.loads(CONFIG.read_text()))


def test_check_state_before_policy_and_prevent_repeat(tmp_path):
    header = {"internal_timestep": 10, "seed": 5, "selected_init_state_index": 4}

    def register(task, saved, actual):
        ep = Episode(task, 5, init_mode="saved", max_steps=2200)
        reserve_reset(actual, tmp_path / str(task), ep, task, "evaluation", tmp_path, saved)

    with pytest.raises(ValueError, match="registered index"):
        register(0, 3, header)
    with pytest.raises(ValueError, match="registered index"):
        register(0, 4, {**header, "selected_init_state_index": None})
    register(0, 4, header)
    register(1, 4, header)
    with pytest.raises(FileExistsError):
        register(0, 4, header)


def test_separate_procedural_layout_path(tmp_path, monkeypatch):
    import vericap_libero40_trial as trial

    reserved = []
    monkeypatch.setattr(trial, "reserve", lambda *args, **kwargs: reserved.append(args))
    ep = Episode(0, 75, init_mode="seeded")
    header = {"internal_timestep": 10, "seed": 75, "selected_init_state_index": None}
    reserve_reset(header, tmp_path, ep, 0, "dev", tmp_path, None)
    assert len(reserved) == 1
    with pytest.raises(ValueError, match="unexpected saved"):
        reserve_reset(header, tmp_path, ep, 0, "dev", tmp_path, 1)


def test_formal_model_rejected_before_reset(tmp_path, monkeypatch):
    import vericap_libero40_trial as trial

    monkeypatch.setattr(trial, "common_declaration", lambda _scope: {})
    for mode, stage, index in [("saved", "evaluation", 0), ("seeded", "qualification", None)]:
        ep = Episode(0, 1, init_mode=mode)
        with pytest.raises(ValueError, match="requires v5-astra"):
            trial.native(tmp_path / stage, 0, ep, stage, planner="v5-agy", saved_index=index)
        assert not (tmp_path / stage).exists()


def test_model_profile_survives_policy_handoff(monkeypatch):
    import vericap_program_policy as policy

    from cap_harness.vericap.programs import solver_v5
    from cap_harness.vericap.programs.author_settings import author_settings

    calls, replies = [], []

    def solve(_bot, _text, backend, **_kw):
        calls.append((backend.model_id, backend.reasoning_effort))
        return True

    monkeypatch.setattr(policy, "connected_robot", lambda *_a, **_kw: object())
    monkeypatch.setattr(solver_v5, "solve_v5", solve)
    for qualification in (False, True):
        settings = author_settings("v5-astra", qualification=qualification)
        policy.main(SimpleNamespace(send=replies.append), "v5-astra", "Open", "2200", json.dumps(settings))
    assert calls == [("gpt-6.3-astra", "medium"), ("gpt-6.3-astra", "high")]
    assert replies == [("end", "ok", None)] * 2


def test_resume_rejects_effort_change(tmp_path):
    from vericap_program_pilot import registration

    from cap_harness.vericap.programs.recovery_audit import (
        RegistrationMismatchError,
        verify_slot_identity,
    )

    plan = registration(["single"], 1, 1, "v5-astra")
    row = plan["rows"][0]
    request = dict(row, planner=plan["planner"], author_settings=plan["author_settings"])
    (tmp_path / "request.json").write_text(json.dumps(request))
    for effort in ("medium", "high"):
        meta = {"model_id": "gpt-6.3-astra", "reasoning_effort": effort}
        (tmp_path / "events.jsonl").write_text(json.dumps(dict(event="proposal", author_meta=meta)) + "\n")
        if effort == "medium":
            assert verify_slot_identity(tmp_path, row, plan=plan)["verified"]
        else:
            with pytest.raises(RegistrationMismatchError, match="proposal model or effort"):
                verify_slot_identity(tmp_path, row, plan=plan)
