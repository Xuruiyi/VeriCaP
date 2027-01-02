"""Non-control checks. Synthetic inputs only, with no access to the sealed study cases."""

from __future__ import annotations

from copy import deepcopy
from itertools import product
import json

import pytest
from vericap_selection import (
    ARMS,
    FAMILIES,
    NEGATIVE,
    PLANNERS,
    POSITIVE,
    SPLITS,
    WAVES,
    changed_bddl,
    check_exposure,
    make_variant,
    schedule,
)
from vericap_selection_run import check_layouts
from vericap_selection_score import (
    aggregate,
    author_trace,
    check_rank_events,
    decision_trace,
    first_difference,
    pair_result,
    refusal,
    statistic,
)
from vericap_stage5_preflight import verify_order_binding

from cap_harness.validation.evaluators.bddl_declarations import parse_bddl_text
from cap_harness.vericap.programs.recovery_audit import verified_variant_digest
from cap_harness.vericap.programs.semantics import rule_baseline_v5


def mock_callers():
    return [dict(family=f, split=s, seed=i, template=f"template{i}", boundary=800 + i,
                 original=dict(instruction="base", episode=dict(seed=i), reset_check=f"O{i}"),
                 changed=dict(instruction="changed", episode=dict(seed=i), reset_check=f"S{i}"))
            for i, (s, f) in enumerate(product(SPLITS, FAMILIES))]


def test_full_denominator_and_paired_gpu():
    groups = schedule(mock_callers())
    assert len(groups) == 8
    assert len({r["case"] for group in groups for r in group}) == 64
    assert len({r["pair"] for group in groups for r in group if r["condition"] in POSITIVE}) == 24
    for group, (split, condition) in zip(groups, WAVES, strict=True):
        assert {r["family"] for r in group} == set(FAMILIES)
        assert len(group) == 8
        for i in range(4):
            a, b = group[i], group[i + 4]
            assert a["rank"] != b["rank"]
            assert a["condition"] == condition and a["split"] == split
            assert a["planner"] == PLANNERS[a["rank"]]
            assert {k: v for k, v in a.items() if k not in ("rank", "planner", "case")} == {
                k: v for k, v in b.items() if k not in ("rank", "planner", "case")}
            assert a.get("fault") == ("opening_missing" if condition == NEGATIVE[0] else None)
            assert a["prereg_budget_limit"] == {
                "boundary": 800 + a["episode"]["seed"], "infeasible_budget": 49}.get(condition, 2200)
            assert (a["instruction"] == "changed") == (condition == "successor")


def test_exposure_rejects_seed_overlap_and_missing_records():
    design = mock_callers()
    index = dict(records=[{"seed": 87}], total_records=1, skipped_dirs=[],
                 prior_missing=0, coverage=dict(complete=True))
    check_exposure(design, index)
    with pytest.raises(ValueError, match="seed reuse"):
        check_exposure(design, dict(index, records=[{"seed": 0}]))
    with pytest.raises(ValueError, match="incomplete"):
        check_exposure(design, dict(index, prior_missing=1))
    design[4]["template"] = design[0]["template"]
    with pytest.raises(ValueError, match="repeated caller"):
        check_exposure(design, index)


def test_cross_form_layout_comparison():
    stable = [0.] * 9 + [0.2, 0.3]
    raw = [1.] * 9 + [0.1, 0.2]
    state = dict(qpos=stable, placement=dict(sampled_qpos=raw))
    assert check_layouts([dict(stable=[0.] * 11, raw=None)], [(state, state)])["fresh"] == 1
    with pytest.raises(ValueError, match="physical layout"):
        check_layouts([dict(stable=None, raw=[1.] * 9 + [0.2000001, 0.3])], [(state, state)])
    with pytest.raises(ValueError, match="physical layout"):
        check_layouts([dict(stable=raw, raw=None)], [(state, state)])
    with pytest.raises(ValueError, match="changed the initial state"):
        check_layouts([], [(state, dict(state, qpos=raw))])
    with pytest.raises(ValueError, match="physical layout"):
        check_layouts([], [(state, state), (state, state)])


def test_successor_replaces_true_goal_and_registers_stage_order(tmp_path):
    source = """(define (problem example)
       (:language move both items)
       (:objects
         fruit_1 - fruit
         can_1 - can
         plate_1 - plate
       )
       (:init (On can_1 table_1))
       (:goal (And (On can_1 plate_1) (On fruit_1 plate_1))))"""
    item = dict(instruction="put fruit on the plate then put a can on the plate",
                goals=[["on", "fruit_1", "plate_1"], ["on", "can_1", "plate_1"]],
                seed=7, template="synthetic", change="ordered")
    (tmp_path / "scenes").mkdir()
    v, decl = make_variant(item, source, "toy", tmp_path)
    parsed = parse_bddl_text((tmp_path / v["bddl_relpath"]).read_text())
    assert parsed.language == v["instruction"] and decl["native_goal"] == item["goals"]
    assert v["design_obligations"]["order"] == ["placed_fruit_1", "placed_can_1"]
    assert v["required_order"] == v["design_obligations"]["required_order"] == item["goals"]
    verify_order_binding(v, decl)
    verified_variant_digest(v)
    for field in ("outer", "inner", "both", "stage"):
        bad = deepcopy(v)
        if field == "inner":
            del bad["design_obligations"]["required_order"]
        elif field == "outer":
            del bad["required_order"]
        elif field == "both":
            bad["required_order"].reverse()
            bad["design_obligations"]["required_order"].reverse()
        else:
            bad["design_obligations"]["order"].reverse()
        with pytest.raises(ValueError, match="order"):
            verify_order_binding(bad, decl)
    legacy = deepcopy(v)
    del legacy["required_order"], legacy["design_obligations"]["required_order"]
    verify_order_binding(legacy, decl)
    with pytest.raises(ValueError, match="intervention"):
        verified_variant_digest(dict(v, instruction="other"))
    with pytest.raises(ValueError, match="invalid successor"):
        changed_bddl(dict(item, goals=item["goals"][::-1]), source)


def test_negative_requires_trigger_and_empty_motion():
    missing = [dict(event="fault_trigger", kind="opening_missing", step=0),
               *[dict(event="public_frame", step=0, depth_pixels=0, masked=True, camera="agentview")
                 for _ in range(2)], dict(event="stop_before_author", reason="opening_depth_unavailable")]
    assert refusal("opening_missing", missing, [])
    assert not refusal("opening_missing", missing[1:], [])
    assert not refusal("opening_missing", missing, [[1.]])
    block = [dict(event="blocked", category="budget_exhausted", step=5)]
    opens = [[0.] * 7 + [-1.]] * 5
    assert refusal("infeasible_budget", block, opens)
    assert refusal("infeasible_budget", [dict(block[0], step=0)], [])
    assert not refusal("infeasible_budget", block, [[.1] * 7 + [-1.]] * 5)
    assert not refusal("infeasible_budget", [*block, dict(event="skill")], opens)
    assert not refusal("infeasible_budget", missing, [])


def test_author_budget_must_reach_proposal(tmp_path):
    text = "Put the bowl on the plate"
    row = dict(condition="boundary", prereg_budget_limit=600, instruction=text)
    journal = [dict(event="author_attempt", phase=p, author_mode="rule", delivery_channel="rule",
                    attempt_id="test_1", status="succeeded") for p in ("queued", "finished")]
    (tmp_path / "author_attempts.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    events = [*journal, dict(event="proposal", code=rule_baseline_v5(text),
                             instruction=text, remaining=600, step=0, turn=0)]
    author_trace(tmp_path, events, row)
    events[-1]["remaining"] = 2200
    with pytest.raises(ValueError, match="actual budget"):
        author_trace(tmp_path, events, row)


def test_distinguish_rank_from_changed_pool():
    a, b = [dict(event="carried_plan_selection", caller="transfer", ranking_mode=mode,
                 step=4, chosen_id=chosen, total_candidates=2, feasible_count=2,
                 rejected_by_stage={}, candidates=[
                     dict(id=identifier, rank_tuple=[index], feasible=True, remaining_ticks=10)
                     for identifier in ("a", "b")])
            for index, (mode, chosen) in enumerate(zip(ARMS, ("a", "b"), strict=True))]
    assert decision_trace([a], [b], 5)["first_choice"]["step"] == 4
    assert decision_trace([a], [b], 4)["first_choice"] is None
    check_rank_events([a], ARMS[0])
    with pytest.raises(ValueError, match="wrong transfer arm"):
        check_rank_events([a, dict(a, step=8, ranking_mode="fixed_baseline")], ARMS[0])
    with pytest.raises(ValueError, match="unregistered"):
        check_rank_events([], "fixed_baseline")
    edited = deepcopy(b)
    edited["candidates"][1]["remaining_ticks"] = 11
    with pytest.raises(ValueError, match="hard-screen"):
        decision_trace([a], [edited], 5)
    with pytest.raises(ValueError, match="unequal decision"):
        decision_trace([a], [], 5)


def test_rank_does_not_hide_removed_closure():
    a, b = [dict(event="candidate_ranking", step=1, alternatives=[], rejected=[],
                 chosen=dict(skill="insert", goals=["item"], score=i,
                             successor_constraints=dict(successor_lookahead=bool(i),
                                                        closure_reserve_ticks=300))) for i in range(2)]
    assert decision_trace([a], [b], None)["multi_choice"] == 0
    b["chosen"]["successor_constraints"]["closure_reserve_ticks"] = 0
    with pytest.raises(ValueError, match="hard-screen"):
        decision_trace([a], [b], None)


def test_statistics_include_missing_untriggered_and_losses():
    assert first_difference([[0]], [[0], [1]]) == 2
    assert first_difference([[0]], [[1]]) == 1
    assert first_difference([], []) is None
    outcomes = [(True, True), (False, False), (True, False), (False, True), (False, True), (True, None)]
    result = statistic([dict(result=pair_result(*p)) for p in outcomes])
    assert result["net"] == 1 / 6 and result["bounds"] == [0, 2 / 6]
    assert result["counts"]["fixed_only"] == 1 and result["counts"]["unknown"] == 1
    pending = aggregate(dict(groups=schedule(mock_callers())), [])
    assert pending["positive"]["counts"]["unknown"] == pending["positive"]["denominator"] == 24
    assert pending["by_split"]["held"]["denominator"] == 12
    assert pending["negatives"] == dict(registered=16, correct=0, incorrect=0)


def test_unlocked_and_wrong_candidate_fail_before_preflight(monkeypatch, tmp_path):
    import vericap_selection_run as runner

    lock = tmp_path / "candidate.json"
    monkeypatch.setattr(runner, "LOCK", lock)
    with pytest.raises(FileNotFoundError):
        runner.frozen()
    lock.write_text(json.dumps(dict(code_dir=str(tmp_path / "code"))))
    with pytest.raises(ValueError, match="exact frozen"):
        runner.frozen()


def test_resume_rejects_action_prefix_and_completed_report(monkeypatch, tmp_path):
    import vericap_selection_run as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "PREFLIGHT", tmp_path)
    (tmp_path / "admitted.json").write_text("{}")
    monkeypatch.setattr(runner, "admit", lambda *_: ({}, {}))
    monkeypatch.setattr(runner, "wave_plan", lambda *_: (tmp_path, dict(rows=[dict(case="fake")])))
    monkeypatch.setattr(runner, "run", lambda *_a, **_k: pytest.fail("should not dispatch"))
    path = tmp_path / "fake" / "0000"
    path.mkdir(parents=True)
    (path / "request.json").write_text("{}")
    (path / "issued.jsonl").write_text('{"action":[0]}\n')
    with pytest.raises(ValueError, match="unreconciled control prefix"):
        runner.start({}, {}, 0, resume=True)
    (tmp_path / "wave_0.json").write_text("{}")
    with pytest.raises(ValueError, match="already reconciled"):
        runner.start({}, {}, 0, resume=True)


def test_cannot_issue_after_unresolved_or_unchecked_wave(monkeypatch, tmp_path):
    import vericap_selection_run as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "PREFLIGHT", tmp_path)
    (tmp_path / "admitted.json").write_text("{}")
    monkeypatch.setattr(runner, "admit", lambda *_: ({}, {}))
    monkeypatch.setattr(runner, "stage", lambda *_: pytest.fail("should not allocate new group"))
    with pytest.raises(FileNotFoundError):
        runner.start({}, {}, 1)
    (tmp_path / "wave_0.json").write_text(json.dumps(dict(number=0, lock={}, problems=["loss"])))
    with pytest.raises(ValueError, match="prior wave requires review"):
        runner.start({}, {}, 1)


def test_selection_uses_strict_references_and_separate_stage(tmp_path):
    from vericap_selection_run import plan
    from vericap_stage5_preflight import _initial_panel

    registered = plan(tmp_path, dict(snapshot_sha256="snapshot", seal_sha256="seal"),
                      dict(bundle=dict(bundle_sha256="bundle")), [])
    assert registered["stage"] == "5-selection"
    assert registered["phase"] == "dev" and registered["purpose"] == "r15_selection_v1_mechanism_only"
    assert registered["model_calls_allowed"] == registered["max_model_attempts"] == 0
    assert _initial_panel(registered)
