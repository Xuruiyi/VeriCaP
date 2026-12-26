from dataclasses import replace
import json

import numpy as np
import pytest
from vericap_codex_author import WARNING, audit_output, command, read_completion

from cap_harness.validation.evaluators.contact_path import diagnose
from cap_harness.vericap.libero40.kitchen_vision import Unresolved
from cap_harness.vericap.programs.author_settings import author_settings
from cap_harness.vericap.programs.expansion import (
    ANOMALIES,
    LEGACY_LIMITS,
    Completion,
    roll_window,
)
from cap_harness.vericap.programs.expansion import (
    checkpoint as expansion_checkpoint,
)
from cap_harness.vericap.programs.insertion import axial_insertion


def checkpoint(rows, *, version):
    return expansion_checkpoint(rows, version=version, denominator=560, legacy=True)


def model(i, group="Original", success=False):
    return Completion(
        str(i),
        "v",
        group,
        str(i % 10),
        str(i),
        "model",
        True,
        success,
        failure="" if success else str(i),
        requests=1,
        tokens=100,
    )


@pytest.mark.parametrize("group", LEGACY_LIMITS)
def test_stop_only_verified_model_failures(group):
    n = LEGACY_LIMITS[group]
    rows = [model(i, group) for i in range(n - 1)]
    assert checkpoint(rows, version="v")["decision"] == "continue"
    rows.extend(
        [
            replace(model(21, group), arm="rule", requests=0),
            replace(model(22, group), verified=False),
        ]
    )
    assert checkpoint(rows, version="v")["decision"] == "pause"
    report = checkpoint(rows + [model(n, group)], version="v")
    assert report["stop"] == [group] and report["groups"][group]["failures"] == n
    assert report["rules"]["failures"] == 1


def test_rate_threshold_and_distinct_layouts():
    rows = [model(i, success=i >= 3) for i in range(10)]
    assert not checkpoint(rows, version="v")["pause"]
    rows[3] = model(3)
    assert not checkpoint(rows[:9], version="v")["pause"]
    assert checkpoint(rows, version="v")["pause"] == ["low_rate/Original"]
    rows = [replace(model(i), failure="occlusion", task="a", layout=str(i % 2)) for i in range(3)]
    assert not checkpoint(rows, version="v")["pause"]
    rows[-1] = replace(rows[-1], layout="third")
    assert checkpoint(rows, version="v")["pause"] == ["systematic/occlusion"]
    with pytest.raises(ValueError):
        checkpoint(rows + rows[:1], version="v")
    with pytest.raises(ValueError):
        checkpoint(rows, version="other")


def expansion():
    rows = []
    for batch in range(1, 5):
        for group in LEGACY_LIMITS:
            for i in range(10 if group == "Combination" else 20):
                rows.append(
                    dict(
                        slot=str(len(rows)),
                        task=str(i % 10),
                        batch=batch,
                        group=group,
                        layout=str(len(rows)),
                        arm="model",
                    )
                )
        for r in rows[-10:]:
            rows.append(dict(r, arm="rule", slot=str(len(rows))))
    return dict(
        stage="5C-development-only",
        version="v",
        accepted_version="v",
        rows=rows,
        accepted_candidate="c",
        candidate="c",
        channel="codex_cli",
        author_settings=author_settings("v5-codex"),
    )


def complete(row):
    return model(int(row["slot"]), row["group"], True)


@pytest.mark.parametrize("alert", ANOMALIES)
def test_immediate_interlock(alert):
    events = []
    report = roll_window(
        expansion(),
        [],
        dispatch=lambda r: replace(complete(r), alerts=(alert,)),
        quota=lambda: 30,
        persist=events.append,
    )
    assert report["decision"] == "pause" and report["completed"] == 1
    assert [e["event"] for e in events] == ["reserved", "terminal", "review"]


def test_window_and_inflight():
    plan = expansion()
    events = []
    rows = []

    def window(dispatch=complete, quota=lambda: 70):
        return roll_window(plan, rows, dispatch=dispatch, quota=quota, persist=events.append)

    assert window()["decision"] == "checkpoint" and len(rows) == 20
    assert window(quota=lambda: 2)["decision"] == "pause" and len(rows) == 20
    with pytest.raises(TimeoutError):

        def timeout(_r):
            raise TimeoutError

        window(dispatch=timeout)
    assert plan["in_flight"] == "20"
    with pytest.raises(ValueError):
        window()
    with pytest.raises(ValueError):
        roll_window(
            dict(plan, stage="evaluation"),
            [],
            dispatch=complete,
            persist=events.append,
            quota=lambda: 1,
        )


def test_interrupted_denominator_stays_and_no_resubmission():
    plan = expansion()
    calls = []
    rows = []
    for _ in range(2):
        result = roll_window(
            plan,
            rows,
            dispatch=lambda r: model(int(r["slot"])),
            quota=lambda: 100,
            persist=calls.append,
        )
        assert result["decision"] == "stop" and result["unstarted"] == 555
        assert result["avoided_request_ceiling"] == 515 * 3
    assert sum(c["event"] == "reserved" for c in calls) == 5


def test_codex_receipt_and_isolation():
    args = command()
    assert (
        args[args.index("--model") + 1] == "gpt-6.3-astra"
        and 'model_reasoning_effort="high"' in args
    )
    assert args.count("-i") == 1 and "--no-subagents" in args
    events = [
        dict(type="thread.started", thread_id="demo"),
        dict(
            type="item.completed",
            item=dict(
                type="error",
                id="0",message=WARNING,
            ),
        ),
        dict(type="turn.started"),
        dict(type="item.completed", item=dict(type="agent_message", id="1",text="foo()")),
        dict(type="turn.completed", usage={"input_tokens": 3, "output_tokens": 1}),
    ]

    def output():
        return "\n".join(map(json.dumps, events)).encode()

    assert read_completion(output())[0] == "foo()"
    events.insert(2, dict(type="item.started", item=dict(type="command_execution")))
    with pytest.raises(PermissionError):
        read_completion(output())
    assert audit_output(output())["usage"]["input_tokens"] == 3
    assert audit_output(output())["raw_messages"] == ["foo()"]
    assert audit_output(b"broken")["usage_unknown"]
    assert author_settings("v5-codex-recovery") == author_settings("v5-astra")
    with pytest.raises(ValueError):
        author_settings("v5-codex", qualification=True)


def test_axial_margin():
    def solve(offset):
        return axial_insertion(offset, 0.01, 0.012, 0.055, error_m=0.0005, step_m=0.001)

    assert not solve([0.002, 0])["commands"]
    assert solve([0, 0])["commands"][-1] == 0.055
    with pytest.raises(Unresolved):
        solve([np.nan, 0])


def test_incomplete_pair_evidence():
    row = dict(
        trapped=False, load=1.0, other=0.0, total=1.0, dv=0.0, speed=0.0, z=0.0, axis=[0, 0, 1]
    )
    assert diagnose([[row] * 25 for _ in range(11)])["supported"] is None


def test_scalar_joint_settlement_and_missing():
    from types import SimpleNamespace

    from cap_harness.validation.evaluators.scene_audit import FixtureAudit

    m = SimpleNamespace(
        joint_names=["robot0_joint1", "payload", "drawer"],
        get_joint_qpos_addr={"payload": (0, 7), "drawer": 7}.get,
    )
    audit = FixtureAudit(m, [0.0] * 8)
    audit.observe([0.1] * 8)
    assert audit.report(2) == [dict(joint="drawer", index=7, samples=[0.0, 0.1], complete=True)]
    audit.observe([np.nan] * 8)
    assert audit.report(3)[0]["complete"] is False


def test_service_anomaly_is_not_a_confirmed_failure():
    n = LEGACY_LIMITS["Original"] - 1
    rows = [model(i) for i in range(n)]
    result = checkpoint(rows + [replace(model(n), alerts=("model_service",))], version="v")
    assert result["decision"] == "pause" and result["groups"]["Original"]["failures"] == n


def test_expansion_cannot_go_through_bulk_dispatch(tmp_path):
    from vericap_program_pilot import run

    with pytest.raises(ValueError, match="roll_window"):
        run(tmp_path, expansion(), 8)


def test_complete_rotation_with_rules_and_batch_reviews():
    plan = expansion()
    history = []
    window_sizes = []

    def dispatch(r):
        return replace(
            complete(r),
            arm=r["arm"],
            layout=r["layout"],
            task=r["task"],
            requests=int(r["arm"] == "model"),
        )

    while len(history) < 560:
        before = len(history)
        report = roll_window(
            plan, history, dispatch=dispatch, persist=lambda _: None, quota=lambda: 100
        )
        assert len(history) > before and report["unstarted"] == 560 - len(history)
        window_sizes.append(sum(r.arm == "model" for r in history[before:]))
    assert window_sizes == ([20] * 6 + [10]) * 4
    assert report["rules"]["completed"] == 40 and report["requests"] == 520
