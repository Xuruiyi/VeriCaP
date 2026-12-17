from types import SimpleNamespace

import numpy as np
import pytest
from vericap_familiar_dual import TASKS, assess, schedule

from cap_harness.contracts import Pose
from cap_harness.vericap import mechanisms
from cap_harness.vericap.continuation import measured_closure, rim_adjustment, track_segment
from cap_harness.vericap.contract_session import ContractSession
from cap_harness.vericap.release import Manifest
from cap_harness.vericap.task import task_declaration


def close(residual=0.0008, far=0.206, width=0.078, travel=0.15, remaining=800, retry=True):
    return measured_closure(
        residual,
        travel,
        0.125,
        far_gap=far,
        handle_width=width,
        remaining=remaining,
        allow_retry=retry,
    )


def test_require_both_face_statistics_and_a_full_handle():
    assert close(0.0002, 0.204) == "closed"
    assert close(-0.0002, 0.204) == "closed"
    assert close(0.0002, 0.206) == "unresolved"
    assert close(0.0009, 0.204) == "unresolved"
    assert close(0.0004, 0.206) == "unresolved"
    assert close() == "recontact"
    assert close(retry=False) == "unresolved"
    assert close(remaining=799) == "unresolved"
    assert close(0.009) == "unresolved"
    assert close(width=0.01) == "unknown"
    assert close(travel=0.05) == "unknown"
    assert close(far=float("nan")) == "unknown"
    assert close(None) == "unknown"


@pytest.mark.parametrize(
    ("task", "profile"),
    [(8, "drawer_lower"), (28, "precision_close"), (28, "guarded_close"), (63, "nest_align")],
)
def test_task_bound_and_no_promotion(task, profile):
    scope = f"libero-pro:libero_90:{task}"
    args = dict(execution_profile=profile, strategy="reference")
    assert Manifest("r", scope, **args).execution_profile == profile
    with pytest.raises(ValueError):
        Manifest("r", "libero-pro:libero_90:40", **args)
    with pytest.raises(ValueError):
        Manifest("r", scope, permission="default", **args)


def test_rim_correction_is_bounded_and_abstains_on_occlusion():
    span = np.array([0.10, 0.10, 0.05])
    expected = np.zeros(3)

    def offset(x, width=0.1):
        d = np.array([width, 0.1, 0.05]) / 2
        return rim_adjustment(expected, span, [x, 0, 0] - d, [x, 0, 0] + d)

    assert offset(-0.012) == pytest.approx(0.004)
    assert offset(0.006) == pytest.approx(-0.003)
    assert offset(0.001) == 0
    assert offset(0.008, 0.005) is None
    assert offset(0.035) is None
    assert offset(np.nan) is None


def test_only_terminal_close_waypoint_changes():
    scope = "libero-pro:libero_90:28"
    target = Pose((0, 0, 0), (1, 0, 0, 0), "base")
    for profile in ("precision_close", "guarded_close", "paired_00"):
        m = Manifest("r", scope, execution_profile=profile, strategy="reference")
        ctx = ContractSession(m, task_declaration(scope), SimpleNamespace(step_count=0), 2200, None)
        ctx.node = "close_drawer"
        ctx.planner = "pyroki"
        ctx.wrist = lambda: target
        calls = []

        def call(name, *a, **kw):
            if name == "get_robot_state":
                return SimpleNamespace(joint_positions={"primary": np.zeros(7)})
            assert name == "move_to_joints"
            calls.append(kw)
            return SimpleNamespace(ok=True, error=None)

        ctx.call = call
        assert ctx.execute(
            [target] * 3, contact=True, joints=[np.zeros(7)] * 3, segment="close_push"
        )
        assert ctx.execute([target], contact=True, joints=[np.zeros(7)])
        assert [x["tolerance"] for x in calls] == [
            0.014,
            0.014,
            0.006 if profile == "precision_close" else 0.014,
            0.014,
        ]
        assert [x.get("stall_steps") for x in calls] == [
            None,
            None,
            12 if profile == "precision_close" else None,
            None,
        ]
    assert track_segment("drawer_lower", "drawer_lower")
    assert not track_segment("drawer_lower", "nested_lower")
    assert not track_segment("drawer_lower", None)


def test_report_distinguishes_motion_and_relation():
    scope = "libero-pro:libero_90:63"
    m = Manifest("r", scope, execution_profile="nested_lift", strategy="reference")
    ctx = ContractSession(
        m, task_declaration(scope), SimpleNamespace(step_count=0), 2200, lambda *_: None
    )
    ctx.wrist = lambda: Pose((0, 0, 0), (1, 0, 0, 0), "base")
    ctx.locate = lambda *_: None
    ctx.check_protection = lambda *a, **k: True

    def finish(stage):
        ctx.stage_verdicts[ctx.node] = True if ctx.node != "transfer_nested" else None
        return True

    ctx.pick = ctx.place = finish
    answer = ctx.run()
    assert answer["execution_completed"] and not answer["ok"]
    assert answer["last_relation"] is None
    assert answer["continuous_protection"] == "unverified"


def test_test_schedule_preserves_duplicates_across_identical_arms():
    keys = {t: list(range(10)) for t in TASKS}
    programs = {v: dict.fromkeys(TASKS, "same") for v in "ab"}
    jobs = schedule(programs, keys)
    assert len(set(jobs)) == 100
    assert [x[0] for x in jobs[:4]] == ["a", "b", "b", "a"]
    assert [x[0] for x in jobs[10:12]] == ["b", "a"]
    keys[TASKS[-1]][0] = 1
    with pytest.raises(ValueError):
        schedule(programs, keys)


def sample(seed, passed):
    return dict(
        task="libero_90-40",
        seed=seed,
        steps=10,
        status="complete",
        registered_reset_matches=True,
        native_stop=passed,
        common=dict(independent_success=passed, protection={}),
    )


def test_policy_update_uses_attributable_gains_and_preserves_wins(monkeypatch):
    pool = {
        name: [sample(i, p) for i, p in enumerate(outcomes)]
        for name, outcomes in {
            "paired_00": [False, True],
            "pan_grip": [False, False],
            "entry_track": [True, True],
            "pan_both": [True, False],
        }.items()
    }
    monkeypatch.setattr(mechanisms, "segment_effect", lambda a, b, s: True)
    assert mechanisms.learn_pan_controls(pool, [0, 1])["choice"] == "entry_track"
    monkeypatch.setattr(mechanisms, "segment_effect", lambda a, b, s: False)
    assert mechanisms.learn_pan_controls(pool, [0, 1])["choice"] == "paired_00"
    with pytest.raises(ValueError):
        mechanisms.learn_pan_controls(pool, [0, 0])


def test_stopped_sibling_cannot_win_or_veto_other_intervention(monkeypatch):
    monkeypatch.setitem(assess.__globals__, "anchors", lambda r: {"agreement": True})
    monkeypatch.setitem(
        assess.__globals__,
        "first_change",
        lambda a, b: dict(kind="issued" if a is not b else "identical"),
    )
    pool = {
        "paired_00": [sample(1, True), sample(2, False)],
        "stopped": [sample(1, True)],
        "gained": [sample(1, True), sample(2, True)],
        "tied": [sample(1, True), sample(2, False)],
    }
    s = assess(pool, [1, 2])
    assert s["admissible"] == ["paired_00", "gained", "tied"]
    assert s["details"]["gained"]["strict_gain"]
    assert not s["details"]["tied"]["strict_gain"]
    assert not s["details"]["stopped"]["complete"]
