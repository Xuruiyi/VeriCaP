"""Closed, simulator-free cases for public scoring and the intervention ledger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cap_harness.registry import SHARED_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.runtime import ProgramExecutor
from cap_harness.vericap.open_skills import bind_open_skills, library_contract
from cap_harness.vericap.skill_evidence import compare_intervention, verify_action
from cap_harness.vericap.skill_review import review_scope

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "examples/vericap/adaptive_library/study.json"
PALM = dict(skill="palm_clearance", version="geometry-v2", phase="approach", tool="parallel_jaw")
ENV = dict(host="host", perception="p", controller="c", scorer="vericap-common-ten-v2", tcp="base")
CALLER = """
p = Pose([0,0,0], [1,0,0,0], "base")
q = Pose([0.1,0,0], [1,0,0,0], "base")
candidates = [[p], [q]]
decision = vericap_skill("palm_clearance", candidates, [[0,0,-0.08]], "approach", "cabinet_top", apply_score=True)
selected = decision["order"][0]
result = vericap_skill("palm_clearance", consume=decision["choice_id"], selected=selected, target=candidates[selected][0])
"""


def test_public_caller_gets_stable_ranking_and_cannot_reuse_receipt(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from vericap_transfer import direct_program

    tools = ToolRegistry(shared_public_names=SHARED_PUBLIC_TOOL_NAMES | {"vericap_skill"})
    for name in ("get_robot_state", "move_to_joints"):
        tools.add(name, lambda: None, layer="shared_atomic", capability="state", public=True)
    runner = ProgramExecutor(tools, check_public_names=True)
    assert "consume" in library_contract(STUDY, runner)["skills"]["palm_clearance"]["usage"]
    usage = []
    bind_open_skills(STUDY, runner, tools, tmp_path, usage=usage, step=lambda: 4)
    assert direct_program(CALLER) == CALLER
    result = runner.execute_program(CALLER)
    assert result.ok
    assert result.result.position[0] == 0.1
    assert [e["score"] for e in usage] == [3, 0]
    assert all(e["start_step"] == e["end_step"] == 4 for e in usage)
    d = usage[0]["decision"]
    assert d["selected_output"] == usage[1]["output_id"]
    assert d["order"] == [1, 0]
    assert d["before"] == [0, 1]
    assert not runner.execute_program(
        CALLER.splitlines()[-1]
        .replace('decision["choice_id"]', "1")
        .replace("selected=selected", "selected=1")
        .replace("candidates[selected][0]", "1")
    ).ok
    with pytest.raises(ValueError, match="literal"):
        direct_program('result = vericap_skill("undeclared")')


def _write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value) + "\n")


def _lines(path, values):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(v) + "\n" for v in values))


def _record(
    root,
    enabled,
    *,
    skill="palm_clearance",
    task=1,
    seed=3,
    suffix="cabinet_top",
    success=None,
    author="caller",
    changed=True,
):
    """Build a miniature native recorder fixture, including the raw replay receipt."""
    root = root / str(enabled)
    run = root / "native/runs/one"
    source = run / "source"
    common = dict(
        episode=dict(seed=seed, task_id=task, suite="suite", max_steps=600),
        strategy_steps=1,
        replay_status="complete",
        native_run=str(run),
        initial_layout_matches=True,
        independent_success=enabled if success is None else success,
        scoring_protocol="vericap-common-ten-v2",
        protection={},
        declaration={},
    )
    version = "geometry-v2" if skill == "palm_clearance" else "suffix-v3"
    base = dict(name=skill, version=version, start_step=0, returned=True, suffix=suffix)
    records = []
    spans = []

    def call(index, name, args, kwargs, output, end, parent=None):
        key = f"call-{index:06}-{name.replace('_', '-')}"
        records.append(dict(call=key, input=dict(args=args, kwargs=kwargs), output=output))
        span = dict(
            name=name, category="program", span_id=f"span-{index:06}", parent_id=parent, ok=True
        )
        spans.extend(
            [
                dict(span, simulator_time_s=0, event="span_start"),
                dict(span, simulator_time_s=end / 20, event="span_end"),
            ]
        )

    if skill == "palm_clearance":
        code = CALLER.replace("apply_score=True", f"apply_score={enabled}")
        scores = [3, 0] if changed else [0, 3]
        selected = int(enabled and changed)
        target = ["first", "second"][selected]
        d = dict(
            choice_id=1,
            outputs=["1.0", "1.1"],
            before=[0, 1],
            retry=0,
            applied=enabled,
            order=[selected, 1 - selected],
            selected=selected,
            request_step=0,
            selected_output=f"1.{selected}",
        )
        calls = [
            dict(base, phase="approach", end_step=0, output_id=f"1.{i}", score=s, choice_id=1)
            for i, s in enumerate(scores)
        ]
        calls[0]["decision"] = d
        call(
            1,
            "vericap_skill",
            [skill, [["first"], ["second"]], [[0, 0, -0.08]], "approach", suffix],
            dict(apply_score=enabled),
            dict(choice_id=1, order=d["order"], outputs=d["outputs"], scores=scores),
            0,
        )
        call(
            2,
            "vericap_skill",
            [skill],
            dict(consume=1, selected=selected, target=target),
            target,
            0,
        )
        call(3, "move_to_pose", [target], dict(max_steps=80), dict(steps_executed=1), 1)
    else:
        code = f'result=vericap_skill("route_joint", target, .01, 80, 500, "primary", "carry", "cabinet_top", 220, track_carry={enabled},track_entry=True)'
        calls = [
            dict(
                base,
                phase="carry",
                end_step=1,
                nominal=80,
                remaining=500,
                reserve=220,
                track_carry=enabled,
            )
        ]
        call(
            1,
            "vericap_skill",
            [skill, [1], 0.01, 80, 500, "primary", "carry", suffix, 220],
            dict(track_carry=enabled, track_entry=True),
            {},
            1,
        )
        call(
            2,
            "move_to_joints",
            [[1]],
            dict(arm="primary", tolerance=0.01, max_steps=80, track_path=enabled),
            dict(steps_executed=1),
            1,
            "span-000001",
        )
    _lines(run / "trace/calls.jsonl", records)
    _lines(run / "trace/events.jsonl", spans)
    _write(source / "vericap.json", dict(skill_calls=calls, skill_versions={skill: version}))
    _write(source / "open-skills/versions.json", {skill: version})
    (source / "open-skills" / f"{skill}.py").write_text("test fixture")
    (source / "program.py").write_text(f"caller={author!r}\n" + code)
    _write(source / "provenance.json", dict(harness_git=dict(commit="host", dirty=False)))
    score = root / "review/common-score.json"
    _write(score, common)
    state = dict(
        controller={"controller": "c"},
        internal_horizon=5,
        layout_state=[seed],
        internal_timestep=0,
        qpos=[0],
        qvel=[0],
        goal=True,
    )
    _write(
        root / "native/receipt.json",
        {"run": str(run), "tool_profile": "base", "episode": common["episode"]},
    )
    _write(source / "dependency-lock.json", {"dependencies": {"sam3": {"commit": "p"}}})
    journal = root / "native/native.jsonl"
    _lines(journal, [state, state])
    _lines(
        journal.with_name("issued-native-actions.jsonl"),
        [dict(before_timestep=0, action=[int(enabled)])],
    )
    row = dict(
        task=f"suite-{task}",
        seed=seed,
        status="complete",
        registered_reset_matches=True,
        policy=str(source / "program.py"),
        steps=1,
        common=common,
        independent_receipt=str(score),
        native_run=str(run),
        native_journal=str(journal),
        native_stop=common["independent_success"],
        library=dict(calls=calls, versions={skill: version}),
    )
    _write(root / "row.json", row)
    return row


@pytest.mark.parametrize("skill,phase", [("palm_clearance", "approach"), ("route_joint", "carry")])
def test_issued_change_requires_linked_program_and_replay(tmp_path, skill, phase):
    before, after = [_record(tmp_path, b, skill=skill) for b in (False, True)]

    def compare():
        return compare_intervention(before, after, skill=skill, phase=phase, lineage="caller")

    result = compare()
    assert result["attributable"], result
    assert result["requests"][1]["issued_range"] == [1, 1]
    source = Path(after["policy"])
    source.write_text(source.read_text() + "\nchanged = 1\n")
    assert compare()["reason"] == "multiple_program_changes"
    after["common"]["independent_success"] = False
    assert compare()["reason"] == "receipt_mismatch"


def test_unchanged_winner_and_wrong_phase_do_not_claim_fork(tmp_path):
    rows = [_record(tmp_path, b, changed=False) for b in (False, True)]
    assert (
        compare_intervention(*rows, skill="palm_clearance", phase="approach", lineage="x")["reason"]
        == "no_decision_effect"
    )
    route = [_record(tmp_path, b, skill="route_joint") for b in (False, True)]
    assert not compare_intervention(*route, skill="route_joint", phase="entry", lineage="x")[
        "attributable"
    ]


def test_development_queue_keeps_winners_and_missing_declarations(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from vericap_backtransfer import dependency_queue, development_history

    row = _record(tmp_path, True)
    history = {
        "won": development_history([row], library="old"),
        "undocumented": development_history([], library="old"),
        "other": development_history([], library="old", requires=["transport"]),
    }
    queue = dependency_queue(history, {}, {"palm_clearance": "v2"}, version="current")
    assert queue["protect"] == ["won"]
    assert queue["unknown"] == ["undocumented"]
    assert queue["unaffected"] == ["other"]
    with pytest.raises(ValueError, match="development"):
        development_history([dict(row, split="validation")], library="a")


def test_scoped_gate_replays_five_keys_and_ignores_other_skill(tmp_path):
    def pair(task, key, suffix, actor, success=None):
        root = tmp_path / actor / str(task) / str(key)
        for enabled in (False, True):
            _record(
                root, enabled, task=task, seed=key, suffix=suffix, author=actor, success=success
            )
        return dict(old=str(root / "False/row.json"), new=str(root / "True/row.json"))

    a = dict(PALM, task="suite-1", lineage="one", suffix="cabinet_top")
    b = dict(PALM, task="suite-2", lineage="two", suffix="drawer_and_close")
    plan = dict(
        environment=ENV,
        scope=dict(PALM, edges=[a, b], author="one"),
        studies=[
            dict(
                a,
                keys=[1, 2],
                pairs=[pair(1, 1, a["suffix"], "one"), pair(1, 2, a["suffix"], "one", True)],
            ),
            dict(b, keys=[1], pairs=[pair(2, 1, b["suffix"], "two")]),
            dict(a, skill="unrelated"),
        ],
    )
    initial = review_scope(plan, ENV)
    assert initial["reasons"] == ["no_independent_verifier"], initial
    assert review_scope(plan, dict(ENV, tcp="changed"))["status"] == "revalidation_required"
    packet = tmp_path / "packet.json"
    keys = [4, 5, 6, 7, 8]
    independent = dict(a, author="other", lineage="rewrite")
    _write(packet, dict(independent, materials=["public_api", "skill_card"]))
    plan["verifier"] = dict(
        independent,
        environment=ENV,
        keys=keys,
        packet=str(packet),
        drafts=[[pair(1, k, a["suffix"], "other") for k in keys]],
    )
    result = review_scope(plan, ENV)
    assert result["status"] == "shadow_candidate", result
    assert result["production"] is False
    plan["verifier"]["lineage"] = "one"
    assert review_scope(plan, ENV)["status"] == "blocked"
    plan["verifier"]["lineage"] = "rewrite"
    plan["verifier"]["drafts"][0].pop()
    assert review_scope(plan, ENV)["status"] == "blocked"
    plan["verifier"] = True
    assert review_scope(plan, ENV)["status"] == "blocked"


def test_source_verifier_single_arm_witness_never_claims_causality(tmp_path):
    row = _record(tmp_path, True, skill="route_joint")
    evidence = verify_action(row, phase="carry", suffix="cabinet_top")
    assert evidence["verified"]
    assert not evidence["attributable"]
    assert not verify_action(row, phase="entry")["verified"]


def test_independent_action_four_of_five_stays_proposal_without_other_suffix(tmp_path):
    base = dict(skill="route_joint", phase="carry", tool="parallel_jaw", version="suffix-v3")
    edge = dict(base, task="suite-1", suffix="cabinet_top", lineage="first")
    independent = dict(edge, lineage="new", author="verifier")
    packet = tmp_path / "packet.json"
    _write(packet, dict(independent, materials=["skill_card", "public_api"]))
    for enabled in (False, True):
        _record(tmp_path, enabled, skill="route_joint", author="first")
    pair = dict(old=str(tmp_path / "False/row.json"), new=str(tmp_path / "True/row.json"))
    draft = []
    for key in range(1, 6):
        path = tmp_path / str(key)
        _record(path, True, skill="route_joint", seed=key, author="verifier", success=key <= 4)
        draft.append(dict(new=str(path / "True/row.json")))
    plan = dict(
        scope=dict(base, author="first", edges=[edge]),
        environment=ENV,
        studies=[dict(edge, keys=[3], pairs=[pair])],
        verifier=dict(
            independent, environment=ENV, keys=[1, 2, 3, 4, 5], packet=str(packet), drafts=[draft]
        ),
    )
    result = review_scope(plan, ENV)
    assert result["status"] == "proposal", result
    assert result["certificate"]["trials"][0]["verified_count"] == 4
    assert result["certificate"]["status"] == "reproduced"
    assert "insufficient_cross_caller_rescues" in result["reasons"]
    file = Path(draft[-1]["new"])
    old = json.loads(file.read_text())
    for status in ("zero_actions", "technical_missing"):
        _write(file, dict(old, status=status, steps=0))
        audit = review_scope(plan, ENV)
        cert = audit["certificate"]
        assert len(cert["trials"][0]["pairs"]) == 5
        assert cert["trials"][0]["verified_count"] == 4
        assert cert["trials"][0]["unknown_count"] == 1
        assert cert["status"] == "unverified" and audit["status"] != "shadow_candidate"


def test_tool_change_cannot_receive_skill_credit(tmp_path):
    a, b = [_record(tmp_path, i, skill="route_joint") for i in (False, True)]
    native = Path(b["native_journal"]).with_name("receipt.json")
    manifest = json.loads(native.read_text())
    _write(native, {**manifest, "tool_profile": "changed"})
    evidence = compare_intervention(a, b, skill="route_joint", phase="carry", lineage="caller")
    assert evidence["reason"] == "different_runtime" and not evidence["attributable"]
