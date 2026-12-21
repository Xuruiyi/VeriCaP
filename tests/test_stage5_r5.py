import pytest

from cap_harness.validation.evaluators.support_impulse import assess


def sample(load=1.0):
    return dict(
        load=load,
        other=0.0,
        trapped=False,
        z=0.0,
        axis=[0, 0, 1],
        speed=0.0,
        dv=0.0,
        total=load,
        contacts=[],
    )


def test_impulse_window():
    trace = [[sample() for _ in range(25)] for _ in range(11)]
    assert assess(trace, 0.5)["supported"] is True
    assert assess(trace[:-1], 0.5)["supported"] is None
    assert assess(trace, 1.1)["supported"] is False
    for t in (0, 1):
        trace[t][-3:] = [sample(0.0) for _ in range(3)]
    trace[1][:3] = [sample(0.0) for _ in range(3)]
    assert assess(trace, 0.5)["max_gap_ms"] == 12
    assert assess(trace, 0.5)["supported"] is False


@pytest.mark.parametrize("key,value", [("trapped", True), ("speed", 0.1), ("z", 0.004)])
def test_single_bad_substep(key, value):
    trace = [[sample() for _ in range(25)] for _ in range(11)]
    trace[10][-1][key] = value
    assert assess(trace, 0.5)["supported"] is False


def test_no_reselection_or_unknown_restart(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from cap_harness.vericap.programs.semantics import compile_program
    from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5

    plan = compile_program(
        'put_on("bowl[leftmost]", "plate")', "put the leftmost bowl on the plate"
    )
    bot = SimpleNamespace(
        steps=0, p=np.zeros(3), R=np.eye(3), event=lambda *a, **kw: None, grip=1.0
    )
    solver = SolverV5(bot, plan, object())
    goal = plan.goals[0]
    left, right = [SimpleNamespace(center=np.array([0.5, y, 0.05])) for y in (-0.1, 0.1)]
    visible = [left, right]
    monkeypatch.setattr(solver, "_detect_bowls_with_plate", lambda ref: (None, visible))
    solver.bind_bowl_for_goal(goal)
    solver.invalidate_role("bowl")
    visible.pop(0)
    with pytest.raises(SolverBlocked):
        solver.bind_bowl_for_goal(goal)
    assert solver.instance_bindings[goal.subject.label]["initial_xyz"] == left.center.tolist()
    bot.grip = 0.0
    assert solver.recovery_barrier() == "payload_unresolved"
    bot.grip = 1.0
    solver.protection_losses["bowl"] = 4
    assert solver.recovery_barrier() == "protection_lost"


def test_v3_control_and_author_identity(tmp_path):
    from cap_harness.vericap.programs.recovery_audit import native_evidence_digest

    for name in ("issued.jsonl", "native.jsonl", "events.jsonl", "request.json"):
        (tmp_path / name).write_text("{}")
    for name in ("issued.jsonl", "native.jsonl", "events.jsonl", "request.json"):
        previous = native_evidence_digest(tmp_path)
        (tmp_path / name).write_text('{"changed":true}')
        assert native_evidence_digest(tmp_path) != previous


def test_transfer_mobile_standoff_and_jaw():
    import numpy as np

    from cap_harness.vericap.programs.calibration import transfer_route

    pos = np.array([2.1, -0.45, 0.95])
    dest = pos + [0.25, 0.0, 0.0]
    route = transfer_route(pos, dest, 0.05, jaw_span=0.08, base_offset=[0.02, 0.50])
    assert np.allclose(route["pick_base"], pos[:2] - [0.02, 0.5])
    assert np.allclose(route["drop_base"], dest[:2] - [0.02, 0.5])
    assert route["steps"][3].xyz[2] > pos[2] + 0.1
    with pytest.raises(ValueError):
        transfer_route(pos, dest, 0.09, jaw_span=0.08)


def test_depth_outage_preserves_fact_and_identity():
    from types import SimpleNamespace

    import numpy as np

    from cap_harness.vericap.programs.semantics import compile_program
    from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5

    plan = compile_program('place("butter", "basket")', "put the butter in the basket")
    blank = SimpleNamespace(depth=np.zeros((20, 20)))
    valid = SimpleNamespace(depth=np.ones((20, 20)))
    calls = []
    stream = iter([blank, valid, blank, blank])
    bot = SimpleNamespace(
        steps=40,
        p=np.zeros(3),
        R=np.eye(3),
        grip=1.0,
        event=lambda name, **kw: calls.append(name),
        observe=lambda: next(stream),
    )
    solver = SolverV5(bot, plan, valid)
    solver.verify_goal(plan.goals[0], True)
    solver.refresh("skill transition")
    assert "depth_reacquired" in calls and solver.frame is valid
    with pytest.raises(SolverBlocked):
        solver.refresh("persistent dropout")
    assert solver.completed == {plan.goals[0].key: 40}


def test_closure_envelope_needs_sweep_and_headroom():
    import numpy as np

    from cap_harness.vericap.programs.insertion import closure_envelope

    assert closure_envelope(0.11, 0.046, 0.14, 0.016) == ()
    assert closure_envelope(0.11, 0.046, 0.14, 0.003) == (9.0,)
    assert closure_envelope(0.15, 0.046, 0.14, 0.016) is None
    assert closure_envelope(0.11, 0.046, 0.14, np.nan) is None


def test_dev_mug_family_protected():
    from pathlib import Path

    from cap_harness.validation.evaluators.bddl_declarations import generate_declaration_from_bddl

    root = Path("third_party/LIBERO-PRO/libero/libero/bddl_files/libero_10")
    path = next(root.glob("KITCHEN_SCENE6*microwave*.bddl"))
    decl = generate_declaration_from_bddl("dev-variant:test", path).declaration
    assert "preserve_porcelain_mug_1" in decl["protect"]


def test_swing_clearance_uses_only_swept_sector():
    import numpy as np

    from cap_harness.vericap.programs.insertion import swing_margin

    assert swing_margin(np.array([0.20, -0.20]), 0.05, 0.23, -2.0) < 0
    assert swing_margin(np.array([0.20, -0.27]), 0.05, 0.23, -2.0) > 0
    assert swing_margin(np.array([-0.21, 0.13]), 0.05, 0.23, -2.0) > 0


def test_stove_top_rejects_oversize_base_and_thin_sliver():
    import numpy as np

    from cap_harness.vericap.libero40 import bowls_vision as vision

    rng = np.random.default_rng(5)
    top = np.c_[rng.uniform(-0.06, 0.06, (1500, 2)), np.full(1500, 0.019)]
    bottom = np.c_[rng.uniform(-0.08, 0.08, (1500, 2)), np.full(1500, 0.014)]
    points = np.concatenate((top, bottom))
    assert np.allclose(vision.level_support(points), [0, 0, 0.019], atol=0.002)
    points[:1500, 1] *= 0.3
    assert vision.level_support(points) is None


def test_relational_gate_after_settle():
    from vericap_round5 import spatial_precondition

    positions = {"item": [-0.345, 0.538], "plate_1": [0.08, 0.165]}
    assert not spatial_precondition("next to the plate", positions, "item")["valid"]
    positions["item"] = [0.02, 0.31]
    assert spatial_precondition("next to the plate", positions, "item")["valid"]
    positions["ramekin_1"] = [-0.20, 0.165]
    assert not spatial_precondition("between the plate and the ramekin", positions, "item")["valid"]


def test_release_before_failed_withdrawal_is_not_a_fresh_pick(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from cap_harness.vericap.programs.semantics import compile_program
    from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5

    plan = compile_program('place("butter", "basket")', "put the butter in the basket")
    bot = SimpleNamespace(
        steps=40,
        limit=2200,
        p=np.zeros(3),
        R=np.eye(3),
        grip=1.0,
        event=lambda *a, **kw: None,
    )
    solver = SolverV5(bot, plan, object())
    monkeypatch.setattr(solver, "_compute_scene_hints", lambda goals: {})

    def interrupted(cand):
        bot.steps = 75
        bot.last_open_step = 70
        raise SolverBlocked("withdrawal stalled", alternatives=("rescan",))

    monkeypatch.setattr(solver, "_dispatch_skill", interrupted)
    with pytest.raises(SolverBlocked):
        solver.execute()
    assert solver.recovery_barrier() == "release_unconfirmed"


def test_conditional_prerequisite_cannot_be_invented():
    from cap_harness.vericap.programs.capabilities import libero_panda_capability
    from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5
    from cap_harness.vericap.programs.skills import default_skill_registry

    text = "open the top drawer and put the bowl inside"
    plan = compile_program(rule_baseline_v5(text), text)
    assert plan.causal_edges
    decision = default_skill_registry().select_candidates(
        [plan.goals[-1]], set(), plan, libero_panda_capability()
    )
    assert decision is None
