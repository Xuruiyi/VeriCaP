"""Side-specific protection requires separate, current, distinguishable plates."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs import solver_v5 as s
from cap_harness.vericap.programs.semantics import compile_program, verify_program

ROOT = Path("validation-artifacts/vericap-programs/r7a_retention")
PROGRAM = 'protect("left_plate")\nprotect("right_plate")\nplace("bowl", "plate")'


def public(name):
    root = ROOT / name / "0000"
    stem = root / "views/0000-agentview"
    if not stem.with_suffix(".npz").exists():
        pytest.skip("archived development frame not present")
    with Image.open(stem.with_suffix(".png")) as image, np.load(stem.with_suffix(".npz")) as arrays:
        frame = Frame.project(
            SimpleNamespace(
                rgb=np.asarray(image),
                depth_m=arrays["depth"],
                intrinsics=arrays["K"],
                camera_pose=SimpleNamespace(as_matrix=lambda: arrays["T"]),
            )
        )
    return frame, json.loads((root / "request.json").read_text())["instruction"]


def host(frames, events):
    available = iter(frames)

    def observe(*_):
        events.append(("read", {}))
        return next(available)

    def intercept(*args):
        pytest.fail("control before protection verification")

    return SimpleNamespace(
        steps=0,
        limit=2200,
        p=np.zeros(3),
        R=np.eye(3),
        grip=1.0,
        event=lambda name, **kw: events.append((name, kw)),
        observe=observe,
        step=intercept,
        hold=intercept,
        open=intercept,
        close=intercept,
        move=intercept,
    )


def test_archived_single_plate_cannot_be_both_sides():
    f, text = public("plate")
    events = []
    assert not s.solve_v5(host([f, f], events), text, lambda *_: PROGRAM)
    baselines = [r for k, r in events if k == "protection_baseline"]
    assert len(baselines) == 2 and not any(b["observed"] for b in baselines)
    assert len([1 for k, r in events if k == "read"]) == 2
    assert not any(
        k == "skill_entry" or (k == "protection_check" and r["status"] == "ok") for k, r in events
    )


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("ys", [[], [0.05], [-0.005, 0.004], [0.0, 0.0349], [0.0, float("nan")]])
def test_no_side_control_with_insufficient_separation(side, ys, monkeypatch):
    f = SimpleNamespace(xyz=np.ones((4, 4, 3)), depth=np.ones((4, 4)))
    monkeypatch.setattr(
        s,
        "Scene",
        lambda *_: SimpleNamespace(
            plates=lambda: [SimpleNamespace(xy=[0.5, y], z=0.1) for y in ys]
        ),
    )
    text = f"put the bowl on the stove without moving the {side} plate"
    events = []
    assert not s.solve_v5(host([f, f], events), text, lambda *_: 'place("bowl","stove")')
    assert any(k == "protection_check" and e["status"] == "unknown" for k, e in events)


def test_real_two_plates_and_stationary_second_read():
    first, text = public("plate")
    second, _ = public("mugs_plates")
    events = []
    bot = host([first, second], events)

    class Confirmed(Exception):
        pass

    def good(_):
        ok = [e for k, e in events if k == "protection_check" and e["status"] == "ok"]
        assert len(ok) == 2 and ok[1]["observed"][1] - ok[0]["observed"][1] > 0.035
        assert sum(k == "read" for k, _ in events) == 2
        raise Confirmed

    bot.open = good
    with pytest.raises(Confirmed):
        s.solve_v5(bot, text, lambda *_: PROGRAM)


def test_post_observation_recovery_preserves_lost_baseline(monkeypatch):
    f = SimpleNamespace(xyz=np.ones((4, 4, 3)))
    ys = [0.18, -0.18]
    monkeypatch.setattr(
        s,
        "Scene",
        lambda *_: SimpleNamespace(
            plates=lambda: [SimpleNamespace(xy=[0.5, y], z=0.1) for y in ys]
        ),
    )
    bot = host([], [])
    del bot.hold
    text = "put the bowl on the stove without moving the right plate"
    plan = compile_program('place("bowl","stove")', text)
    state = s.SolverV5(bot, plan, f)
    assert state.protected_baselines["right_plate"][1] == 0.18
    ys[:] = [-0.18]
    with pytest.raises(s.SolverBlocked, match="unobserved"):
        state._check_explicit_protections(stage="after")
    assert state.protected_baselines["right_plate"][1] == 0.18
    ys[:] = [-0.18, 0.25]
    with pytest.raises(s.SolverBlocked, match="violated"):
        state._check_explicit_protections(stage="after")
    assert verify_program('rescan("base","5")', text, is_recovery=True).ok_to_execute
    assert state.recovery_barrier() == "protection_lost"
    ys[:] = [-0.18, 0.18]
    with pytest.raises(s.SolverBlocked, match="prior protection loss"):
        state.execute()


@pytest.mark.parametrize("guard", ["left_plate", "right_plate"])
def test_one_guard_still_needs_two_actual_plates(guard):
    f, text = public("plate")
    events = []
    assert not s.solve_v5(
        host([f, f], events), text, lambda *_: f'protect("{guard}")\nplace("bowl","plate")'
    )
    assert [k for k, v in events if k == "read"] == ["read", "read"]


def test_plain_plate_still_valid_and_new_recovery_baseline_refused(monkeypatch):
    f, _ = public("plate")
    events = []
    bot = host([f], events)
    bot.open = lambda _: events.append(("first_control", {}))

    def blocked(self):
        raise s.SolverBlocked(
            "test interruption", category="geometric_conflict", alternatives=("rescan",)
        )

    monkeypatch.setattr(s.SolverV5, "execute", blocked)
    replies = iter(
        ['protect("plate")\nplace("bowl","stove")', 'protect("right_plate")\nrescan("base","5")']
    )
    assert not s.solve_v5(bot, "put the bowl on the stove", lambda *_: next(replies))
    assert any(k == "first_control" for k, _ in events)
    assert any(k == "blocked" and e["category"] == "invalid_recovery" for k, e in events)
    assert not any(k == "recovery_plan_applied" for k, _ in events)
