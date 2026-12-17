"""Regression cases for progress, executable retrieval, role isolation and voting."""

import numpy as np
import pytest

from cap_harness.libero.registry import LiberoRegistryError, LiberoSuiteRegistry
from cap_harness.progress import bounded_reference, progress_index
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.vericap.clearance import closure_correction, shelf_entry
from cap_harness.vericap.course import (
    affected_queue,
    ballots,
    frontier,
    recommendations,
    transfer_gate,
)
from cap_harness.vericap.release import Manifest


def sample(seed, native, independent, protect=True):
    return dict(
        task="same",
        seed=seed,
        registered_reset_matches=True,
        status="complete",
        steps=3,
        native_first_step=1 if native else None,
        native_stop=native,
        common=dict(independent_success=independent, protection={"a": {"satisfied": protect}}),
    )


def test_separate_eligibility_order_and_admission():
    old = [sample(1, True, True), sample(2, False, False)]
    unreliable = [sample(1, True, False, False), sample(2, True, False)]
    votes = ballots(dict(old=old, unreliable=unreliable), "old", [1, 2])
    assert votes["native"] == "unreliable"
    assert votes["physical"] == votes["guarded"] == votes["winner"] == "old"
    full = [sample(1, True, True), sample(2, True, True)]
    assert ballots(dict(old=old, new=full), "old", [1, 2])["winner"] == "new"
    assert ballots(dict(old=full, new=full), "old", [1, 2])["winner"] == "old"
    assert ballots(dict(old=unreliable), "old", [1, 2])["abstain"]
    with pytest.raises(ValueError):
        ballots(dict(old=old, new=full[::-1]), "old", [1, 2])


def test_prefix_can_continue_only_with_budget_or_earlier_rewind():
    b = dict(name="a", reached=True, behavior="top", stage=2, margin=3, next_action="align")
    cases = [b, b | dict(name="same"), b | dict(name="r", behavior="side", stage=4, margin=-55)]
    assert frontier(cases, "a") == []
    cases[-1]["rewind"] = True
    assert frontier(cases, "a") == ["r"]


def test_actual_progress_cannot_skip_lagging_arm():
    actual = np.zeros(3)
    target = np.array([0.5, 0.1, -0.05])
    np.testing.assert_allclose(bounded_reference(actual, target), [0.05, 0.01, -0.005])
    np.testing.assert_array_equal(bounded_reference(actual, target / 20), target / 20)
    paths = dict(a=[actual, target], b=[actual, target])
    assert progress_index(-1, paths, {}) == 0
    assert progress_index(0, paths, dict(a=actual, b=target)) == 0
    assert progress_index(0, paths, dict(a=actual, b=actual)) == 1
    assert progress_index(1, paths, dict(a=target, b=target)) == 1


def test_guarded_correction_is_bounded_and_directional():
    start = np.zeros(3)
    for d in [0, 0.001, 0.025]:
        assert not closure_correction(start, (0, 0.175 - d, 0), (0, 1, 0), 0.175).offset.any()
    for end in ((0, 0.165, 0), (0, 0.16, 0.02)):
        v = closure_correction(start, end, (0, 1, 0), 0.175)
        assert 0 <= v.offset[1] <= 0.010
        assert bool(v.offset[1]) == (end[2] == 0)
    mouth = np.array([[0.48, 0, 0], [0.84, 0, 0]])
    load = np.array([[0.62, 0, 0.1], [0.77, 0, 0.12]])
    corr = shelf_entry(mouth, load, [0.71, 0, 0], [0.59, 0, 0], [-0.02, 0])
    assert 0 < corr.offset[0] <= 0.024
    assert corr.bound > 0


def test_development_profile_does_not_grant_deployment():
    with pytest.raises(ValueError):
        Manifest(
            "trial", "libero-pro:libero_90:8", execution_profile="adaptive", permission="deployment"
        )


def test_only_explicit_new_suite_and_no_saved_states():
    registry = LiberoSuiteRegistry()
    for i in range(10):
        spec = registry.resolve(("libero_novel", i))
        assert spec.language and spec.init_state_count == 0
        assert registry.get_init_states(spec) == ()
        assert common_declaration(f"libero-pro:libero_novel:{i}")["window_ticks"] == 10
    with pytest.raises(LiberoRegistryError):
        registry.resolve(("libero_novel", 10))


def test_affected_old_tasks_include_successful_regressions_and_matching_guard():
    old = dict(library="before", requires=["transport"], development_rate=0.3)
    history = {
        "weak": old,
        "strong": old | dict(development_rate=1.0),
        "out": old | dict(requires=["grasp"]),
    }
    assert affected_queue(history, "after", ["transport"]) == dict(
        retry=["weak"], protect=["strong", "weak"], unaffected=["out"]
    )
    item = dict(
        skill="move",
        version="v1",
        source_task="one",
        tool="jaw",
        symptom="stall",
        suffix="slot",
        reserve=120,
    )
    req = dict(tool="jaw", symptom="stall", suffix="slot")
    assert not recommendations([item], remaining=119, **req)
    assert recommendations([item], remaining=120, **req)[0].version == "v1"
    assert not recommendations([item], remaining=120, **(req | dict(suffix="surface")))


def test_promotion_requires_actual_cross_caller_trigger():
    a = dict(
        before=False,
        after=True,
        triggered=True,
        attributable=True,
        protected=True,
        lineage="x",
        suffix="a",
    )
    b = a | dict(lineage="y", suffix="b")
    assert transfer_gate([a, a], verified=True)["status"] == "proposal"
    assert transfer_gate([a, b], verified=False)["status"] == "proposal"
    assert transfer_gate([a, b], verified=True)["status"] == "transfer_candidate"
    for event in [
        a | dict(before=True, after=False),
        b | dict(after=None),
        b | dict(protected=False),
    ]:
        assert transfer_gate([a, b, event], verified=True)["status"] == "blocked"
    assert transfer_gate([a, b | dict(attributable=False)], verified=True)["status"] == "proposal"


def test_common_stage_shadow_does_not_replace_official_anchor():
    from cap_harness.validation.evaluators.common_physics import common_stage_shadow

    rec = dict(
        strategy_steps=5,
        scoring_steps=1,
        declaration={
            "protect": {
                "pair": {
                    "predicate": ["on", "a", "b"],
                    "establish_ticks": 3,
                    "stage": {"supported": True},
                }
            }
        },
        protection_trace=[{"pair": True}] * 6 + [{"pair": False}],
        protection_stage_trace=[
            {"pair": flag} for flag in (False, False, True, True, True, True)
        ],
        protection_stage_anchors={"pair": 3},
    )
    assert common_stage_shadow(rec)["pair"] == {"start": 4, "satisfied": False, "first_lost": 6}
    assert rec["protection_stage_anchors"] == {"pair": 3}
    rec["protection_stage_trace"] = [{"pair": False}] * 6
    assert common_stage_shadow(rec)["pair"]["satisfied"] is None


def test_distinct_failed_prefix_is_actually_revised(tmp_path):
    import json

    from cap_harness.vericap.evolution import search
    from cap_harness.vericap.learning import Proposal

    root = Proposal("root", "base", "root", "incumbent")

    def grow(p, trace, generation):
        assert len(trace) == 1
        target = f"child{generation}_{p.name}"
        yield Proposal(target, "grasp", target, "reorient", p.name)

    def run(p, split, keys):
        folder = tmp_path / split / p.name
        (folder / "source").mkdir(parents=True)
        tools = ["move_to_joints"] if p.name == "root" else ["move_to_joints", "close_gripper"]
        (folder / "source/program-result.json").write_text(
            json.dumps(dict(calls=[{"tool": t} for t in tools]))
        )
        first = dict(
            controller={},
            internal_horizon=10,
            layout_state={},
            internal_timestep=0,
            qpos=[0.0],
            qvel=[0.0],
            goal=False,
        )
        control = [len(p.code)]
        (folder / "native.jsonl").write_text(
            json.dumps(first) + "\n" + json.dumps(dict(first, action=control)) + "\n"
        )
        (folder / "issued-native-actions.jsonl").write_text(
            json.dumps(dict(action=control, before_timestep=0)) + "\n"
        )
        success = p.name == "child2_child1_root"
        return [
            sample(keys[0], success, success)
            | dict(native_run=str(folder), native_journal=str(folder / "native.jsonl"), steps=1)
        ]

    winner, history, decision = search(
        root, run, grow, [1], [2], horizon=1000, observe=lambda r: r["native_stop"]
    )
    assert history[1]["parents"] == ["root", "child1_root"]
    assert winner.name == decision["winner"] == "child2_child1_root"
