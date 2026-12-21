"""Round 7 regressions use synthetic language and frames only."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from vericap_platform_design import assignment, check_xyz, parameters

from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs.semantics import verify_program
from cap_harness.vericap.programs.solver_v5 import SolverV5, solve_v5

BASE = "put the bowl on the plate"
PLACE = 'place("bowl", "plate")'


@pytest.mark.parametrize("recovery", (False, True))
@pytest.mark.parametrize(
    ("instruction", "proposal"),
    [
        (BASE, 'place("bowl","plate#2")'),
        (BASE, 'place("bowl#2","plate")'),
        (BASE, 'p=select("plate","next_to","bowl")\nplace("bowl",p)'),
        (BASE + " next to the wine bottle", 'place("bowl","plate@next_to(ramekin)")'),
        (BASE + " next to the wine bottle", PLACE),
        (BASE + " near the bottle", PLACE),
        (BASE + " between the ramekin and the bottle", PLACE),
        (BASE, 'protect("bowl")\n' + PLACE),
        (BASE, 'if blocked("bowl"):\n    protect("milk")\n' + PLACE),
    ],
)
def test_wrong_receiver_or_protection_stays_out_of_control(instruction, proposal, recovery):
    assert not verify_program(proposal, instruction, is_recovery=recovery).ok_to_execute


def test_supported_receiver_and_order_preserved():
    assert verify_program(PLACE, BASE).ok_to_execute
    text = "put the bowl on the left plate"
    assert verify_program('place("bowl","left_plate")', text).ok_to_execute
    assert not verify_program('place("bowl","right_plate")', text).ok_to_execute


def synthetic_bot(log):
    frame = Frame(np.zeros((8, 8, 3), np.uint8), np.ones((8, 8, 3)), np.ones((8, 8)))

    def observe(*args):
        log.append("read")
        return frame

    def fail(*args, **kwargs):
        pytest.fail("attempted control before binding and protection")

    return SimpleNamespace(
        steps=0,
        limit=2200,
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(7),
        grip=1.0,
        width=1.0,
        observe=observe,
        event=lambda name, **kw: log.append(name),
        open=fail,
        close=fail,
        move=fail,
        hold=fail,
        step=fail,
    )


@pytest.mark.parametrize("baseline", [None, np.array([np.nan, 1, 2]), np.array([1, 2])])
def test_unknown_baseline_no_motion(monkeypatch, baseline):
    log = []
    monkeypatch.setattr(SolverV5, "_observe_protected_role_xyz", lambda *_: baseline)
    assert not solve_v5(
        synthetic_bot(log), BASE + " without moving the wine bottle", lambda *_: PLACE
    )
    assert log.count("read") == 2 and "skill_entry" not in log


def test_stationary_reread_and_control_after_confirmation(monkeypatch):
    log = []
    bot = synthetic_bot(log)
    monkeypatch.setattr(
        SolverV5,
        "_observe_protected_role_xyz",
        lambda *_: None if log.count("read") == 1 else np.ones(3),
    )

    class FirstControl(Exception):
        pass

    def opening(*_):
        assert log.count("read") == 2 and "protection_check" in log
        raise FirstControl

    bot.open = opening
    with pytest.raises(FirstControl):
        solve_v5(bot, BASE + " without moving the wine bottle", lambda *_: PLACE)


def test_sender_never_reaches_control_on_wrong_plate():
    log = []
    assert not solve_v5(
        synthetic_bot(log),
        BASE + " next to the wine bottle",
        lambda *_: 'place("bowl","plate@next_to(ramekin)")',
    )
    assert "program" not in log


def test_platform_parameters_and_replay_identity(tmp_path):
    data = {
        "insertion": {
            "cases": ["Panda_socket", "Panda_socket_offset"],
            "cube": [0, -0.1, 0.025],
            "target": [0, 0, 0.025],
            "center_offsets_m": [[0.001, 0], [-0.012, 0]],
        }
    }
    k = "Panda_socket_offset"
    plan = dict(
        version=tmp_path.name,
        stage="5-platform-panel",
        kinds=[k],
        official=0,
        rule_only=True,
        platforms=data,
    )
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    p = tmp_path / k
    p.mkdir()
    cfg = assignment(p, k, False)
    assert cfg["offset"] == [-0.012, 0]
    (p / "native.json").write_text(json.dumps(dict(assignment=cfg)))
    assert assignment(p, k, True) == cfg
    data["insertion"]["center_offsets_m"][1][0] = 0.012
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="differ"):
        assignment(p, k, True)
    with pytest.raises(ValueError, match="missing"):
        parameters(data, "IIWA")
    with pytest.raises(ValueError, match="differs"):
        check_xyz([1, 2, 3], [1, 2, 3.1])
