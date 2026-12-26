"""Stage 5A-A2 and A3 unit tests: part/constraint skill selection, embodiment decoupling, and recovery."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.arm_spec import ArmSpec
from cap_harness.vericap.programs.capabilities import (
    capability_from_arm_spec,
    libero_panda_capability,
    resolve_bot_capability,
)
from cap_harness.vericap.programs.geometry import Route, general_footprints
from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5
from cap_harness.vericap.programs.skills import default_skill_registry
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5, solve_v5


def test_successor_constraint_backpropagation_and_ranking():
    reg = default_skill_registry()
    cap = libero_panda_capability()

    # Task 3: even if program writes place(moka_pot, stove) before turn_on(stove),
    # backward clearance constraint ranks rotary_dial_activate BEFORE pot_handle_transfer!
    t3 = "turn on the stove and put the moka pot on it"
    plan3 = compile_program('place("moka_pot", "stove")\nturn_on("stove")', t3)
    dec3 = reg.select_candidates(list(plan3.goals), set(), plan3, cap)
    assert dec3 is not None
    assert dec3.chosen.skill.name == "rotary_dial_activate"
    assert dec3.chosen.successor_constraints["clear_corridor_for_dial"] is True
    assert any(r["category"] == "lower_rank" for r in dec3.rejected)

    # Task 1: low adjacent chocolate_pudding ranked BEFORE tall white_mug on plate!
    t1 = "put the white mug on the plate and put the chocolate pudding to the right of the plate"
    plan1 = compile_program(rule_baseline_v5(t1), t1)
    dec1 = reg.select_candidates(list(plan1.goals), set(), plan1, cap)
    assert dec1 is not None
    assert dec1.chosen.primary_goal.subject.role == "chocolate_pudding"
    assert dec1.chosen.successor_constraints["protect_low_adjacent_clearance"] is True

    # Task 8: close(bottom_drawer) back-propagates reserve_closure=True and temporary access to place!
    t8 = "put the black bowl in the bottom drawer of the cabinet and close it"
    plan8 = compile_program(rule_baseline_v5(t8), t8)
    dec8 = reg.select_candidates(list(plan8.goals), set(), plan8, cap)
    assert dec8 is not None
    assert dec8.chosen.skill.name == "rim_transfer"
    assert dec8.chosen.successor_constraints["reserve_closure"] is True
    assert dec8.chosen.successor_constraints["closure_reserve_ticks"] == 240
    assert dec8.chosen.successor_constraints["access_lifetime"] == "temporary"
    assert any(r["category"] == "prerequisite_unmet" for r in dec8.rejected)

    # Task 12: open_drawer causal prerequisite blocks place until open is completed
    t12 = "Open the top layer of the drawer and put the bowl inside"
    plan12 = compile_program(rule_baseline_v5(t12), t12)
    dec12 = reg.select_candidates(list(plan12.goals), set(), plan12, cap)
    assert dec12 is not None and dec12.chosen.skill.name == "prismatic_drawer_open"
    assert dec12.chosen.successor_constraints["access_lifetime"] == "maintain"


def test_same_receiver_different_objects_and_novel_combination():
    reg = default_skill_registry()
    cap = libero_panda_capability()

    # Same receiver (basket), mixed package shapes (can + box -> coordinated package_transfer)
    t4 = "put both the alphabet soup and the cream cheese box in the basket"
    p4 = compile_program(rule_baseline_v5(t4), t4)
    d4 = reg.select_candidates(list(p4.goals), set(), p4, cap)
    assert d4 is not None
    assert d4.chosen.skill.name == "package_transfer"
    assert len(d4.chosen.goals) == 2

    # Same object (cream_cheese), different receivers: basket vs bowl vs novel unscripted plate!
    for text, target in (
        ("Pick the cream cheese and place it in the basket", "basket"),
        ("Put the cream cheese on the bowl", "bowl"),
        ("Put the cream cheese on the plate", "plate"),
    ):
        plan = compile_program(rule_baseline_v5(text), text)
        dec = reg.select_candidates(list(plan.goals), set(), plan, cap)
        assert dec is not None
        assert dec.chosen.skill.name == "package_transfer"
        assert dec.chosen.primary_goal.target.role == target


def test_general_footprints_support_mixed_can_box_and_box_box():
    bin_ = SimpleNamespace(span=np.array([0.160, 0.168]), top=np.array([0.5, 0.25, 0.14]))
    can = SimpleNamespace(name="alphabet_soup", kind="can", span=np.array([0.064, 0.068]), top=np.array([0.3, 0.0, 0.09]))
    box1 = SimpleNamespace(name="cream_cheese", kind="box", span=np.array([0.074, 0.044]), top=np.array([0.35, -0.1, 0.04]))
    box2 = SimpleNamespace(name="butter", kind="box", span=np.array([0.072, 0.042]), top=np.array([0.32, 0.1, 0.04]))

    # Mixed can + box
    mixed = list(general_footprints(bin_, [can, box1], []))
    assert mixed and len(mixed[0][0]) == 2
    # Two boxes
    boxes = list(general_footprints(bin_, [box1, box2], []))
    assert boxes and len(boxes[0][0]) == 2
    # Second box after first box measured
    second = list(general_footprints(bin_, [box2], [(np.array([0.0, 0.034]), np.array([0.037, 0.022]))]))
    assert second and second[0][0][0][1] < 0


def test_embodiment_capability_decouples_route_from_panda():
    """Route uses adapter-provided 6-DOF kinematics and step rate, not fixed LIBERO_ARM."""
    calls = []

    def fake_6dof_path(p0, R0, q0, p, R):
        calls.append((len(q0), p0.tolist(), p.tolist()))
        return np.vstack([q0, q0 + 0.10])

    ur5e_spec = ArmSpec(
        tuple(f"ur5e_j{i + 1}" for i in range(6)),
        ((-3.14, 3.14),) * 6,
        "parallel_jaw",
        "table",
        0.05,
        (6,),
        hold="current_joint_position",
    )
    cap = capability_from_arm_spec(
        ur5e_spec, max_joint_step_rad=0.02, path_planner=fake_6dof_path
    )
    bot = SimpleNamespace(
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(6),
        capability=cap,
        limit=1000,
        steps=0,
    )
    route = Route.start(bot).extend([np.array([0.1, 0.0, 0.0])], np.eye(3))
    assert route is not None
    assert len(route.joints) == 6
    assert route.ticks == 5  # 0.10 / 0.02 = 5 (NOT Panda's 0.0075 -> 14!)
    assert calls[0][0] == 6


def test_solver_backtracks_when_top_candidate_blocked_pre_motion(monkeypatch):
    events = []
    bot = SimpleNamespace(
        limit=2200,
        steps=0,
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: None,
        event=lambda name, **kw: events.append((name, kw)),
    )
    t0 = "put the white mug on the left plate and put the yellow and white mug on the right plate"
    plan = compile_program(rule_baseline_v5(t0), t0)
    solver = SolverV5(bot, plan, None)
    tried = []

    def fake_dispatch(self, cand):
        tried.append(cand.primary_goal.subject.role)
        if len(tried) == 1:
            raise SolverBlocked("first mug occluded", category="geometric_conflict")
        self.completed[cand.primary_goal.key] = self.bot.steps

    monkeypatch.setattr(SolverV5, "_dispatch_skill", fake_dispatch)
    solver.advance(list(plan.goals))
    assert len(tried) == 2 and tried[0] != tried[1]
    assert any(name == "backtrack" for name, _ in events)


def test_a3_recovery_beyond_rescan_and_repeat_stop(monkeypatch):
    """Pure rescan fails & stops on unchanged geometric conflict; park() recovery succeeds."""
    t12 = "Open the top layer of the drawer and put the bowl inside"

    def make_bot():
        events = []
        bot = SimpleNamespace(
            limit=2200,
            steps=0,
            p=np.zeros(3),
            R=np.eye(3),
            q=np.zeros(7),
            events=events,
        )
        bot.observe = lambda *_a: "frame"
        bot.open = lambda n=5: setattr(bot, "steps", bot.steps + n)
        bot.hold = lambda n=5: setattr(bot, "steps", bot.steps + n)
        bot.event = lambda name, **kw: events.append((name, kw))
        return bot

    def fake_execute(self):
        if "bowl" not in self.goal.park_roles:
            raise SolverBlocked(
                "swept drawer corridor obstructed by bowl",
                category="geometric_conflict",
                alternatives=("park", "clearance"),
                evidence={"margin_m": -0.05},
            )
        for g in self.goal.goals:
            self.completed[g.key] = self.bot.steps

    monkeypatch.setattr(SolverV5, "execute", fake_execute)

    # Case 1: rescan-only responder gets identical evidence digest and stops cleanly on turn 1
    bot_rescan = make_bot()
    rescan_turns = []

    def rescan_author(req, _frame):
        rescan_turns.append(req["turn"])
        if req["turn"] == 0:
            return 'open_drawer("top_drawer")\nplace("bowl", "top_drawer")'
        return 'rescan("base", "5")'

    assert not solve_v5(bot_rescan, t12, rescan_author, require_explicit_park=True)
    assert rescan_turns == [0, 1]  # halted after unchanged evidence repeat (no infinite loop!)
    assert any(e == "stop_repeat_or_terminal" for e, _ in bot_rescan.events)

    # Case 2: model recovery synthesizes park("bowl") + remaining goals -> succeeds!
    bot_recover = make_bot()
    recover_turns = []

    def recovery_author(req, _frame):
        recover_turns.append(req)
        if req["turn"] == 0:
            return 'open_drawer("top_drawer")\nplace("bowl", "top_drawer")'
        assert req["failure_category"] == "geometric_conflict"
        assert "park" in req["alternatives"]
        return 'park("bowl")\nopen_drawer("top_drawer")\nplace("bowl", "top_drawer")'

    assert solve_v5(bot_recover, t12, recovery_author, require_explicit_park=True)
    assert len(recover_turns) == 2
    assert any(e == "recovery_plan_applied" for e, _ in bot_recover.events)

    # Case 3: recovery omitting a remaining goal is rejected before execution!
    bot_bad = make_bot()

    def bad_recovery_author(req, _frame):
        if req["turn"] == 0:
            return 'open_drawer("top_drawer")\nplace("bowl", "top_drawer")'
        return 'park("bowl")\nopen_drawer("top_drawer")'  # dropped place!

    assert not solve_v5(bot_bad, t12, bad_recovery_author, require_explicit_park=True)
    assert any(
        e == "blocked" and kw.get("category") == "invalid_recovery"
        for e, kw in bot_bad.events
    )


def test_same_goal_two_methods_selection_and_backtracking(monkeypatch):
    """Same goal place:on(white_mug, plate) matches BOTH mug_rim_transfer and mug_handle_transfer."""
    reg = default_skill_registry()
    cap = libero_panda_capability()
    instr = "Put the white mug on the plate"
    plan = compile_program(rule_baseline_v5(instr), instr)

    matched, _ = reg.matching_skills(plan.goals[0], cap)
    assert [s.name for s in matched] == ["mug_rim_transfer", "mug_handle_transfer"]

    # 1. Clear scene selects mug_rim_transfer, with mug_handle_transfer as same-goal alternative
    dec_clear = reg.select_candidates(
        list(plan.goals), set(), plan, cap, scene_hints={"white_mug": {"rim_obstructed": False, "handle_visible": True}}
    )
    assert dec_clear is not None
    assert dec_clear.chosen.skill.name == "mug_rim_transfer"
    ev_clear = dec_clear.to_event()
    assert len(ev_clear["alternatives"]) == 1
    assert ev_clear["alternatives"][0]["skill"] == "mug_handle_transfer"
    assert ev_clear["alternatives"][0]["goals"] == ev_clear["chosen"]["goals"]

    # 2. Rim-obstructed scene flips selection to mug_handle_transfer for the EXACT SAME goal!
    dec_blocked = reg.select_candidates(
        list(plan.goals), set(), plan, cap, scene_hints={"white_mug": {"rim_obstructed": True, "handle_visible": True}}
    )
    assert dec_blocked is not None
    assert dec_blocked.chosen.skill.name == "mug_handle_transfer"
    assert dec_blocked.chosen.successor_constraints["selection_cause"] == "rim_corridor_obstructed"

    # 3. Pre-motion rejection in mug_rim_transfer backtracks to mug_handle_transfer on same goal
    events = []
    bot = SimpleNamespace(
        limit=2200,
        steps=0,
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: None,
        event=lambda name, **kw: events.append((name, kw)),
    )
    solver = SolverV5(bot, plan, None, defer_rim_clearance_to_backtrack=True)
    dispatched = []

    def fake_dispatch(self, cand):
        dispatched.append(cand.skill.name)
        if cand.skill.name == "mug_rim_transfer":
            raise SolverBlocked("mug rim grasp corridor obstructed", category="geometric_conflict")
        self.completed[cand.primary_goal.key] = self.bot.steps

    monkeypatch.setattr(SolverV5, "_dispatch_skill", fake_dispatch)
    solver.advance(list(plan.goals))
    assert dispatched == ["mug_rim_transfer", "mug_handle_transfer"]
    bt = [kw for name, kw in events if name == "backtrack"]
    assert len(bt) == 1 and bt[0]["same_goal"] is True
    assert bt[0]["failed_skill"] == "mug_rim_transfer" and bt[0]["next_skill"] == "mug_handle_transfer"


def test_dependency_invalidation_and_completed_goal_preservation_in_recovery(monkeypatch):
    """Verifies (1) dependency invalidation revokes stale completed marks, (2) recovery preserves unrelated completed goals."""
    events = []
    bot = SimpleNamespace(
        limit=2200,
        steps=10,
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: SimpleNamespace(xyz=np.ones((8, 8, 3))),
        open=lambda n=5: setattr(bot, "steps", bot.steps + n),
        hold=lambda n=5: setattr(bot, "steps", bot.steps + n),
        event=lambda name, **kw: events.append((name, kw)),
    )
    instr = "turn on the stove and put the moka pot on it"
    plan = compile_program('turn_on("stove")\nplace("moka_pot", "stove")', instr)
    solver = SolverV5(bot, plan, None)
    solver.verify_goal(plan.goals[0], True, evidence_source="agentview")
    assert plan.goals[0].key in solver.completed
    # Invalidating 'stove' revokes completed turn_on(stove)!
    revoked = solver.invalidate_dependents("stove", reason="stove_disturbed")
    assert revoked == ["turn_on(stove)"]
    assert plan.goals[0].key not in solver.completed
    assert any(n == "invalidate_completed" for n, _ in events)

    # Recovery with completed prerequisite preserved + allow_model_recovery=False ablation
    call_log = []

    def fake_exec_preserve(self):
        # Goal 0 succeeds on turn 0, Goal 1 blocks unless avoid_side directive is supplied!
        if self.goal.goals[0].key not in self.completed:
            self.completed[self.goal.goals[0].key] = 50
            self.goal_deps[self.goal.goals[0].key] = ("stove",)
        if "moka_pot" not in self.goal.avoid_sides:
            raise SolverBlocked(
                "moka pot side obstructed",
                category="geometric_conflict",
                alternatives=("avoid_side",),
                evidence={"item": "moka_pot"},
            )
        self.completed[self.goal.goals[1].key] = 120

    monkeypatch.setattr(SolverV5, "execute", fake_exec_preserve)

    def author_recover(req, _frame):
        call_log.append(req)
        if req["turn"] == 0:
            return 'turn_on("stove")\nplace("moka_pot", "stove")'
        assert "turn_on(stove)" in req["completed"]
        assert req["remaining_goals"] == ["place:on(moka_pot,stove)"]
        return 'observe("agentview")\navoid_side("moka_pot", "+x")\nplace("moka_pot", "stove")'

    # With recovery disabled -> fails cleanly after turn 0
    events.clear()
    assert not solve_v5(bot, instr, author_recover, allow_model_recovery=False)
    assert len(call_log) == 1

    # A budget-limited episode ends without inventing a failed service request.
    call_log.clear()
    events.clear()
    author_recover.max_attempts = 1
    assert not solve_v5(bot, instr, author_recover, allow_model_recovery=True)
    assert len(call_log) == 1 and not any(n == "author_error" for n, _ in events)
    author_recover.recovery_only = True

    # With recovery enabled -> preserves turn_on(stove), updates observe frame, completes Goal 1!
    call_log.clear()
    events.clear()
    assert solve_v5(bot, instr, author_recover, allow_model_recovery=True)
    assert len(call_log) == 2
    assert any(n == "recovery_observe_updated" for n, _ in events)
    applied = [kw for n, kw in events if n == "recovery_plan_applied"]
    assert applied and "turn_on(stove)" in applied[0]["preserved_completed"]


def test_honest_bin_presence_rejects_empty_bin_and_blank_frame():
    """bin_presence_offset never fabricates expected as measured on empty bins or black frames."""
    from cap_harness.vericap.programs.geometry import bin_presence_offset

    basket = SimpleNamespace(top=np.array([0.5, 0.25, 0.14]), span=np.array([0.16, 0.16]))
    # Blank / occluded frame -> None
    blank = SimpleNamespace(xyz=np.zeros((64, 64, 3)))
    assert bin_presence_offset(blank, basket, np.zeros(2), np.array([0.03, 0.02]), "box") is None

    # Empty basket floor only (all interior points at z = basket.top[2] - 0.105) -> None!
    gx, gy = np.meshgrid(np.linspace(0.43, 0.57, 25), np.linspace(0.18, 0.32, 25))
    gz = np.full_like(gx, 0.14 - 0.105)
    empty_frame = SimpleNamespace(xyz=np.stack([gx, gy, gz], axis=-1))
    assert bin_presence_offset(empty_frame, basket, np.zeros(2), np.array([0.03, 0.02]), "box") is None

    # Real box protruding 40 mm above basket floor -> returns measured center!
    gz_box = gz.copy()
    mask = (np.abs(gx - 0.505) < 0.030) & (np.abs(gy - 0.245) < 0.025)
    gz_box[mask] = 0.14 - 0.055
    box_frame = SimpleNamespace(xyz=np.stack([gx, gy, gz_box], axis=-1))
    measured = bin_presence_offset(box_frame, basket, np.zeros(2), np.array([0.03, 0.02]), "box")
    assert measured is not None
    assert np.linalg.norm(measured - np.array([0.005, -0.005])) < 0.010


def test_r3_semantic_conflict_within_budget_revision_and_terminal_block(monkeypatch):
    """5A-A1: semantic conflict gets bounded revision within 3 turns; missing_skill/binding stops immediately."""
    events = []
    bot = SimpleNamespace(
        limit=2200,
        steps=0,
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: SimpleNamespace(xyz=np.ones((8, 8, 3))),
        open=lambda n=5: setattr(bot, "steps", bot.steps + n),
        hold=lambda n=5: setattr(bot, "steps", bot.steps + n),
        event=lambda name, **kw: events.append((name, kw)),
    )
    monkeypatch.setattr(SolverV5, "execute", lambda self: self.completed.update({g.key: 10 for g in self.goal.goals}))

    # Case 1: Recoverable semantic conflict (turn 0 omits butter -> receives conflict_report -> turn 1 fixes it)
    requests = []

    def author_revises(req, _frame):
        requests.append(req)
        if req["turn"] == 0:
            return 'put_in("milk", "basket")'
        assert req["failure_category"] == "semantic_conflict"
        assert "conflict_report" in req
        return 'put_in("butter", "basket")\nput_in("milk", "basket")'

    assert solve_v5(
        bot,
        "pick up the butter and the milk and place them in the basket",
        author_revises,
        allow_model_recovery=True,
    )
    assert len(requests) == 2

    # Case 2: Non-recoverable missing skill/binding stops on turn 0 without wasting turns
    calls_terminal = []

    def author_blue_mug(req, _frame):
        calls_terminal.append(req)
        return 'put_on("mug", "plate", qualifier="blue")'

    assert not solve_v5(
        bot,
        "put the blue mug on the plate",
        author_blue_mug,
        allow_model_recovery=True,
    )
    assert len(calls_terminal) == 1


def test_r3_standalone_drawer_and_microwave_close_no_keyerror(monkeypatch):
    """5A-A2: standalone drawer/microwave close observes from RGB-D instead of KeyError."""
    from cap_harness.vericap.programs import solver_v5 as sv5

    events = []
    bot = SimpleNamespace(
        limit=2200,
        steps=0,
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: SimpleNamespace(xyz=np.ones((8, 8, 3))),
        event=lambda name, **kw: events.append((name, kw)),
    )
    plan_drawer = compile_program('close("bottom_drawer")', "close the bottom drawer")
    cand = default_skill_registry().select_candidates(
        list(plan_drawer.goals), set(), plan_drawer, resolve_bot_capability(bot)
    ).chosen

    # 1a. Open bottom drawer (facing=-1): observes rails, calls _close_drawer with require_bowl_inside=False
    solver = SolverV5(bot, plan_drawer, bot.observe())
    close_calls = []
    monkeypatch.setattr(
        SolverV5,
        "_rails",
        lambda self, role: (np.array([0.4, 0.25, 0.2]), np.array([0.4, 0.08, 0.04]), np.array([0.4, 0.22, 0.04]), -1),
    )
    monkeypatch.setattr(
        sv5.bowls,
        "_close_drawer",
        lambda b, r, bar, cl, **kw: (close_calls.append(kw) or True),
    )
    monkeypatch.setattr(sv5.vision, "rail", lambda frame, roof, level: np.array([0.4, 0.219, 0.04]))
    solver._execute_prismatic_drawer_close(cand)
    assert close_calls and close_calls[0]["require_bowl_inside"] is False
    assert close_calls[0]["at_approach"] is False
    assert close_calls[0]["level"] == "bottom"
    assert plan_drawer.goals[0].key in solver.completed

    # 1b. Already-closed drawer verifies immediately without pushing
    solver_closed = SolverV5(bot, plan_drawer, bot.observe())
    close_calls.clear()
    monkeypatch.setattr(
        SolverV5,
        "_rails",
        lambda self, role: (np.array([0.4, 0.25, 0.2]), np.array([0.4, 0.218, 0.04]), np.array([0.4, 0.22, 0.04]), -1),
    )
    solver_closed._execute_prismatic_drawer_close(cand)
    assert not close_calls
    assert plan_drawer.goals[0].key in solver_closed.completed

    # 1c. Unsupported facing=+1 refuses with capability_missing (no KeyError)
    solver_wrong_dir = SolverV5(bot, plan_drawer, bot.observe())
    monkeypatch.setattr(
        SolverV5,
        "_rails",
        lambda self, role: (np.array([0.4, -0.25, 0.2]), np.array([0.4, -0.08, 0.04]), np.array([0.4, -0.22, 0.04]), 1),
    )
    with pytest.raises(SolverBlocked) as exc_info:
        solver_wrong_dir._execute_prismatic_drawer_close(cand)
    assert exc_info.value.category == "capability_missing"

    # 2. Standalone microwave close (open vs already_closed vs occluded)
    plan_mw = compile_program('close("microwave")', "close the microwave")
    cand_mw = default_skill_registry().select_candidates(
        list(plan_mw.goals), set(), plan_mw, resolve_bot_capability(bot)
    ).chosen
    solver_mw = SolverV5(bot, plan_mw, bot.observe())
    fake_oven = SimpleNamespace(hinge=np.array([0.3, 0.25]), door=np.array([0.1, 0.1]), top=0.21, shelf=np.array([0.4, 0.3, 0.04]))
    monkeypatch.setattr(sv5, "Scene", lambda frame: SimpleNamespace(x=np.zeros((2, 2)), y=np.zeros((2, 2)), h=np.zeros((2, 2)), red=np.zeros((2, 2)), room=np.zeros((2, 2), dtype=bool), z=np.zeros((2, 2)), xyz=np.zeros((2, 2, 3))))
    monkeypatch.setattr(sv5.door, "measure_oven", lambda sc: fake_oven)
    monkeypatch.setattr(sv5.door, "door_angle", lambda sc, ov: -1.8)
    closed_called = []
    monkeypatch.setattr(sv5.door, "close_door", lambda b, ov: closed_called.append(ov))
    monkeypatch.setattr(SolverV5, "_measure_microwave_closed_edge", lambda self, sc, h: 120)
    solver_mw._execute_hinged_door_close(cand_mw)
    assert len(closed_called) == 1
    assert plan_mw.goals[0].key in solver_mw.completed


def test_r3_numpy_plate_surface_fallback_and_relative_placement_binding(monkeypatch):
    """5A-A2: NumPy array from plate_surface never raises ValueError; adjacent placement honors bound receiver."""
    from cap_harness.vericap.libero40.kitchen_vision import Circle
    from cap_harness.vericap.programs import solver_v5 as sv5

    events = []
    bot = SimpleNamespace(
        limit=2200,
        steps=0,
        p=np.array([0.2, 0.0, 0.25]),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: SimpleNamespace(xyz=np.ones((16, 16, 3))),
        event=lambda name, **kw: events.append((name, kw)),
    )

    # 1. NumPy array from reacquire.plate_surface does not crash on truthiness
    plan_p = compile_program('put_on("bowl", "plate")', "put the bowl on the plate")
    solver_p = SolverV5(bot, plan_p, bot.observe())
    empty_sc = SimpleNamespace(plates=list)
    monkeypatch.setattr(sv5.reacquire, "plate_surface", lambda frame: np.array([0.45, 0.02, 0.015]))
    xyz, rad = solver_p._resolve_flat_receiver("plate", scene=empty_sc)
    assert np.allclose(xyz, [0.45, 0.02, 0.015]) and rad > 0

    # 2. Adjacent placement binds right_plate (plates[1]), NOT plates[0], and stove when requested
    p_left = Circle(np.array([0.45, -0.18]), 0.01, 0.062)
    p_right = Circle(np.array([0.45, 0.18]), 0.01, 0.062)
    fake_stove = SimpleNamespace(burner=np.array([0.55, -0.12, 0.04]))
    gx, gy = np.meshgrid(np.linspace(0.35, 0.65, 50), np.linspace(-0.40, 0.40, 50))
    pts = np.stack([gx, gy, np.full_like(gx, 0.04)], axis=-1)

    class FakeScene:
        table = 0.0
        xyz = pts

        def __init__(self, _frame):
            pass

        def plates(self):
            return [p_left, p_right]

        def stove(self):
            return fake_stove

    monkeypatch.setattr(sv5, "Scene", FakeScene)
    butter_part = SimpleNamespace(name="butter", kind="box", top=np.array([0.35, 0.0, 0.04]), span=np.array([0.08, 0.04]))
    monkeypatch.setattr(SolverV5, "_detect_packages_with_retry", lambda self, names, **kw: {"butter": butter_part})
    monkeypatch.setattr(sv5.Route, "extend", lambda self, pts, R: self)
    transfers = []
    monkeypatch.setattr(sv5, "kitchen_transfer", lambda b, start, end, R, high, **kw: transfers.append((start.copy(), end.copy())))
    # Simulate real post-placement package detection at the transferred destination
    monkeypatch.setattr(
        sv5.groceries,
        "detect",
        lambda f: (
            {"butter": SimpleNamespace(name="butter", kind="box", top=transfers[-1][1].copy())}
            if transfers
            else {"butter": butter_part}
        ),
    )

    plan_rp = compile_program('place("butter", "right_plate", relation="left_of")', "put the butter to the left of the right plate")
    solver_rp = SolverV5(bot, plan_rp, bot.observe())
    solver_rp._execute_adjacent_package(plan_rp.goals[0])
    assert len(transfers) == 1
    # Target must be to the LEFT (-y) of right_plate (y=0.18 -> ~0.043), NOT relative to left_plate (-0.18)!
    assert abs(transfers[0][1][1] - (0.18 - 0.137)) < 0.01

    plan_st = compile_program('place("butter", "stove", relation="left_of")', "put the butter to the left of the stove")
    solver_st = SolverV5(bot, plan_st, bot.observe())
    transfers.clear()
    solver_st._execute_adjacent_package(plan_st.goals[0])
    assert len(transfers) == 1
    assert transfers[0][1][1] < fake_stove.burner[1] - 0.10


def test_r3_unified_invalidation_stale_bindings_and_leftmost_rightmost_bowl(monkeypatch):
    """5A-A2: invalidate_role marks instance_bindings stale & revokes dependents; leftmost/rightmost bind cleanly."""
    events = []
    bot = SimpleNamespace(
        limit=2200,
        steps=20,
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: SimpleNamespace(xyz=np.ones((8, 8, 3))),
        hold=lambda n=1: None,
        event=lambda name, **kw: events.append((name, kw)),
    )
    plan = compile_program('put_on("bowl[leftmost]", "plate")', "put the leftmost bowl on the plate")
    solver = SolverV5(bot, plan, bot.observe())
    rim_left = SimpleNamespace(center=np.array([0.45, -0.15, 0.05]), radius=0.055, normal=np.array([0.0, 0.0, 1.0]))
    rim_right = SimpleNamespace(center=np.array([0.45, 0.15, 0.05]), radius=0.055, normal=np.array([0.0, 0.0, 1.0]))
    monkeypatch.setattr(SolverV5, "_detect_bowls_with_plate", lambda self, ref: (np.array([0.5, 0.0, 0.01]), [rim_right, rim_left]))

    chosen, _ = solver.bind_bowl_for_goal(plan.goals[0])
    assert np.allclose(chosen.center, rim_left.center)
    assert not solver.instance_bindings[plan.goals[0].subject.label].get("stale", False)

    # Mark completed, then invalidate_role("bowl") -> revokes completion AND marks binding stale!
    solver.verify_goal(plan.goals[0], True)
    assert plan.goals[0].key in solver.completed
    revoked = solver.invalidate_role("bowl", reason="moved_or_lost")
    assert revoked == [plan.goals[0].key]
    assert plan.goals[0].key not in solver.completed
    assert solver.instance_bindings[plan.goals[0].subject.label]["stale"] is True

    # Unknown verdict (None) never marks completed
    with pytest.raises(SolverBlocked) as exc_u:
        solver.verify_goal(plan.goals[0], None, diagnosis="occluded")
    assert exc_u.value.category == "insufficient_evidence"
    assert plan.goals[0].key not in solver.completed


def test_r3_second_class_package_multimethod_switch_vs_param_vs_order(monkeypatch):
    """5A-A3: Second object class (packages) separates same-goal method switch, param tuning, and goal ordering."""
    from cap_harness.vericap.programs.geometry import constrained_package_grasp

    reg = default_skill_registry()
    cap = resolve_bot_capability(None)
    instr = "put the butter on the plate"
    plan = compile_program('put_on("butter", "plate")', instr)

    matched, _ = reg.matching_skills(plan.goals[0], cap)
    assert [s.name for s in matched] == ["package_transfer", "package_tilted_transfer"]

    # 1a. Clear vertical corridor -> selects package_transfer with package_tilted_transfer as same-goal alt
    dec_clear = reg.select_candidates(
        list(plan.goals), set(), plan, cap,
        scene_hints={"butter": {"top_obstructed": False, "tilted_better": False}},
    )
    assert dec_clear is not None and dec_clear.chosen.skill.name == "package_transfer"
    assert dec_clear.to_event()["alternatives"][0]["skill"] == "package_tilted_transfer"

    # 1b. Obstructed vertical corridor -> switches same-goal method to package_tilted_transfer
    dec_obs = reg.select_candidates(
        list(plan.goals), set(), plan, cap,
        scene_hints={"butter": {"top_obstructed": True, "tilted_better": True}},
    )
    assert dec_obs is not None and dec_obs.chosen.skill.name == "package_tilted_transfer"
    assert dec_obs.chosen.successor_constraints["selection_cause"] == "top_corridor_obstructed"

    # 1c. Pre-motion backtracking from package_transfer -> package_tilted_transfer on same goal
    events = []
    bot = SimpleNamespace(
        limit=2200, steps=0, p=np.zeros(3), R=np.eye(3), q=np.zeros(7),
        observe=lambda *_a: None, event=lambda name, **kw: events.append((name, kw)),
    )
    solver = SolverV5(bot, plan, None, defer_package_clearance_to_backtrack=True)
    dispatched = []

    def fake_dispatch(self, cand):
        dispatched.append(cand.skill.name)
        if cand.skill.name == "package_transfer":
            raise SolverBlocked("vertical corridor obstructed", category="geometric_conflict")
        self.completed[cand.primary_goal.key] = self.bot.steps

    monkeypatch.setattr(SolverV5, "_dispatch_skill", fake_dispatch)
    solver.advance(list(plan.goals))
    assert dispatched == ["package_transfer", "package_tilted_transfer"]
    bt = [kw for n, kw in events if n == "backtrack"]
    assert len(bt) == 1 and bt[0]["same_goal"] is True

    # 2. Same-method parameter tuning: top_only stays upright (R[2,2] == -1), tilted uses angled palm (|R[2,2]| < 0.96)
    part = SimpleNamespace(name="butter", kind="box", top=np.array([0.45, 0.0, 0.045]), span=np.array([0.09, 0.04]))
    # Tall vertical wall crowding +y side above box
    obs_y = np.column_stack([
        np.full(60, 0.45),
        np.linspace(0.045, 0.075, 60),
        np.linspace(0.06, 0.18, 60),
    ])
    g_top = constrained_package_grasp(part, obs_y, approach="top_only")
    g_tilt = constrained_package_grasp(part, obs_y, approach="tilted")
    assert g_top is not None and g_tilt is not None
    assert abs(float(g_top[1][2, 2]) + 1.0) < 1e-6  # strictly vertical top-down
    assert abs(float(g_tilt[1][2, 2])) < 0.96  # genuinely tilted end-grasp
    assert g_tilt[2] <= g_top[2]  # tilted reduces or matches obstacle risk

    # 3. Multi-goal ordering: turn_on(stove) strictly outranks place(butter, stove)
    plan_ord = compile_program('put_on("butter", "stove")\nturn_on("stove")', "put the butter on the stove and turn on the stove")
    dec_ord = reg.select_candidates(list(plan_ord.goals), set(), plan_ord, cap)
    assert dec_ord is not None and dec_ord.chosen.primary_goal.verb == "turn_on"


def test_r3_grasp_locked_landing_mode_keeps_pregrasp_identical(monkeypatch):
    """5D attribution: lock_source / lock_fixed90 / lock_cond lock identical grasp prefix before landing choice."""
    from cap_harness.vericap.programs import solver_v5 as sv5

    part = SimpleNamespace(name="butter", kind="box", top=np.array([0.42, -0.10, 0.04]), span=np.array([0.09, 0.04]))
    # Tall obstacle at +y side of target plate (0.50, 0.05) -> penalizes hand housing along Y (down(pi/2)),
    # clear along X (down(0.0))!
    gx, gy, gz = np.meshgrid(
        np.linspace(0.49, 0.51, 5),
        np.linspace(0.11, 0.14, 5),
        np.linspace(0.06, 0.16, 6),
    )
    obs_cloud = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    target_pts = np.column_stack([np.full(40, 0.50), np.full(40, 0.05), np.full(40, 0.04)])
    frame = SimpleNamespace(xyz=target_pts.reshape(8, 5, 3))

    monkeypatch.setattr(SolverV5, "_detect_packages_with_retry", lambda self, names, **kw: {"butter": part})
    monkeypatch.setattr(SolverV5, "_resolve_flat_receiver", lambda self, role, **kw: (np.array([0.50, 0.05, 0.01]), 0.062))
    monkeypatch.setattr(sv5, "Scene", lambda f: SimpleNamespace(table=0.0))
    monkeypatch.setattr(sv5.groceries, "_obstacle_cloud", lambda f, p, objs: obs_cloud)
    monkeypatch.setattr(
        sv5.groceries,
        "detect",
        lambda f: {"butter": SimpleNamespace(name="butter", kind="box", top=np.array([0.50, 0.05, 0.04]))},
    )
    monkeypatch.setattr(sv5.Route, "extend", lambda self, pts, R: self)

    recorded = {}
    for mode in ("lock_source", "lock_fixed90", "lock_cond"):
        events = []
        bot = SimpleNamespace(
            limit=2200, steps=0, p=np.zeros(3), R=np.eye(3), q=np.zeros(7),
            observe=lambda *_a: frame,
            move=lambda *a, **kw: True,
            event=lambda name, **kw: events.append((name, kw)),
        )
        captured = {}

        def fake_transport(b, p, tgt, land, cld, *, grasp_plan=None, place_orientation=None, **kw):
            captured["grasp_xy"] = grasp_plan[0].copy()
            captured["grasp_R"] = grasp_plan[1].copy()
            captured["place_R"] = None if place_orientation is None else place_orientation.copy()
            return True

        monkeypatch.setattr(sv5.groceries, "_transport", fake_transport)
        plan = compile_program('put_on("butter", "plate")', "put the butter on the plate")
        solver = SolverV5(bot, plan, frame, landing_mode=mode)
        cand = default_skill_registry().select_candidates(list(plan.goals), set(), plan, resolve_bot_capability(bot)).chosen
        solver._execute_surface_or_cavity_package(cand.primary_goal, ("flat_surface",), grasp_method="top")
        ld = next(kw for n, kw in events if n == "landing_decision")
        recorded[mode] = (captured, ld)

    # All three locked modes MUST share the exact same grasp position and rotation!
    assert np.allclose(recorded["lock_source"][0]["grasp_xy"], recorded["lock_fixed90"][0]["grasp_xy"])
    assert np.allclose(recorded["lock_source"][0]["grasp_R"], recorded["lock_fixed90"][0]["grasp_R"])
    assert np.allclose(recorded["lock_source"][0]["grasp_xy"], recorded["lock_cond"][0]["grasp_xy"])
    assert np.allclose(recorded["lock_source"][0]["grasp_R"], recorded["lock_cond"][0]["grasp_R"])
    # lock_source does not rotate; lock_cond detects obstacle risk (base_risk > 0) and triggers rotation to lower risk!
    assert recorded["lock_source"][1]["triggered"] is False
    assert recorded["lock_cond"][1]["base_risk"] > 0
    assert recorded["lock_cond"][1]["triggered"] is True
    assert recorded["lock_cond"][1]["chosen_risk"] < recorded["lock_cond"][1]["base_risk"]


def test_r4_a2_rightmost_plate_ties_occlusion_movement_and_stale_cache(monkeypatch):
    """R4 A2: plate[rightmost] resolves +0.14m plate (not -0.14m), rejects ties/occlusion/stale cache, tracks movement."""
    from cap_harness.vericap.libero40.kitchen_vision import Circle
    from cap_harness.vericap.programs import solver_v5 as sv5

    events = []
    bot = SimpleNamespace(
        limit=2200,
        steps=10,
        p=np.array([0.2, 0.0, 0.25]),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: SimpleNamespace(xyz=np.ones((20, 20, 3))),
        move=lambda *a, **kw: True,
        hold=lambda n=1: None,
        event=lambda name, **kw: events.append((name, kw)),
    )
    plan = compile_program('p = select("plate", "rightmost")\nplace("butter", p)', "put the butter on the rightmost plate")
    solver = SolverV5(bot, plan, bot.observe())

    # 1. Dual plates Y = -0.14 and Y = +0.14 -> plate[rightmost] MUST return +0.14m (NOT plates[0] = -0.14m)!
    p_left = Circle(np.array([0.45, -0.14]), 0.01, 0.062)
    p_right = Circle(np.array([0.45, 0.14]), 0.01, 0.062)
    sc_two = SimpleNamespace(plates=lambda: [p_left, p_right])
    xyz_r, rad_r = solver._resolve_flat_receiver(plan.goals[0].target, scene=sc_two)
    assert np.allclose(xyz_r, [0.45, 0.14, 0.01]) and rad_r == pytest.approx(0.062)

    # Also verify plate[leftmost] selects -0.14m
    plan_l = compile_program('p = select("plate", "leftmost")\nplace("butter", p)', "put the butter on the leftmost plate")
    xyz_l, _ = solver._resolve_flat_receiver(plan_l.goals[0].target, scene=sc_two)
    assert np.allclose(xyz_l, [0.45, -0.14, 0.01])

    # 2. Tie (two plates separated by only 0.01m in Y) -> MUST block with insufficient_evidence (never pick plates[0])!
    p_t1 = Circle(np.array([0.45, 0.00]), 0.01, 0.062)
    p_t2 = Circle(np.array([0.45, 0.01]), 0.01, 0.062)
    with pytest.raises(SolverBlocked) as exc_tie:
        solver._resolve_flat_receiver(plan.goals[0].target, scene=SimpleNamespace(plates=lambda: [p_t1, p_t2]))
    assert exc_tie.value.category == "insufficient_evidence"

    # 3. Initial occlusion (only 1 plate visible, no prior multi-plate binding) -> MUST block, never assume rightmost!
    fresh_solver = SolverV5(bot, plan, bot.observe())
    with pytest.raises(SolverBlocked) as exc_occ:
        fresh_solver._resolve_flat_receiver(plan.goals[0].target, scene=SimpleNamespace(plates=lambda: [p_left]))
    assert exc_occ.value.category == "insufficient_evidence"

    # 4. Plate moved > 30mm between observations -> logs instance_moved & revokes dependent completion, preserving unrelated!
    solver.completed["turn_on(stove)"] = 5
    solver.goal_deps["turn_on(stove)"] = ("stove",)
    solver.completed[plan.goals[0].key] = 8
    solver.goal_deps[plan.goals[0].key] = ("butter", "plate[rightmost]")
    p_right_moved = Circle(np.array([0.45, 0.22]), 0.01, 0.062)
    xyz_moved, _ = solver._resolve_flat_receiver(
        plan.goals[0].target, scene=SimpleNamespace(plates=lambda: [p_left, p_right_moved])
    )
    assert np.allclose(xyz_moved, [0.45, 0.22, 0.01])
    assert any(n == "instance_moved" for n, _ in events)
    assert plan.goals[0].key not in solver.completed  # dependent revoked!
    assert "turn_on(stove)" in solver.completed       # unrelated preserved!

    # 5. Stale cache expiration: after invalidate_role("plate"), single-plate view MUST NOT silently reuse stale cache!
    solver.invalidate_role("plate", reason="cache_expired")
    with pytest.raises(SolverBlocked) as exc_stale:
        solver._resolve_flat_receiver(plan.goals[0].target, scene=SimpleNamespace(plates=lambda: [p_left]))
    assert exc_stale.value.category == "insufficient_evidence"
    # Fresh re-measurement with both plates visible succeeds cleanly!
    xyz_fresh, _ = solver._resolve_flat_receiver(
        plan.goals[0].target, scene=SimpleNamespace(plates=lambda: [p_left, p_right_moved])
    )
    assert np.allclose(xyz_fresh, [0.45, 0.22, 0.01])

    # 6. End-to-end executor passes full goal.target (NOT goal.target.role) into _resolve_flat_receiver!
    passed_targets = []
    orig_resolve = SolverV5._resolve_flat_receiver

    def spy_resolve(self, target, **kw):
        passed_targets.append(target)
        return orig_resolve(self, target, scene=sc_two)

    monkeypatch.setattr(SolverV5, "_resolve_flat_receiver", spy_resolve)
    monkeypatch.setattr(sv5, "Scene", lambda f: SimpleNamespace(table=0.0, plates=lambda: [p_left, p_right]))
    butter_part = SimpleNamespace(name="butter", kind="box", top=np.array([0.35, 0.0, 0.04]), span=np.array([0.08, 0.04]))
    monkeypatch.setattr(SolverV5, "_detect_packages_with_retry", lambda self, names, **kw: {"butter": butter_part})
    monkeypatch.setattr(sv5.groceries, "_obstacle_cloud", lambda f, p, objs: np.zeros((0, 3)))
    monkeypatch.setattr(sv5.Route, "extend", lambda self, pts, R: self)
    placed_xy = []
    monkeypatch.setattr(sv5.groceries, "_transport", lambda b, p, tgt, *a, **kw: (placed_xy.append(tgt.copy()) or True))
    monkeypatch.setattr(sv5.groceries, "detect", lambda f: {"butter": SimpleNamespace(name="butter", kind="box", top=np.array([0.45, 0.14, 0.04]))})
    solver._execute_surface_or_cavity_package(plan.goals[0], ("flat_surface",), grasp_method="top")
    assert passed_targets and getattr(passed_targets[0], "label", None) == "plate[rightmost]"
    assert np.allclose(placed_xy[0][:2], [0.45, 0.14])


def test_r4_a3_adjacent_rejects_unrelated_cloud_source_unvacated_and_handles_occlusion(monkeypatch):
    """R4 A3: unrelated point cloud at target, target still at source, or occluded view NEVER counts as completion."""
    from cap_harness.vericap.libero40.kitchen_vision import Circle
    from cap_harness.vericap.programs import solver_v5 as sv5

    p_plate = Circle(np.array([0.45, 0.0]), 0.01, 0.062)
    gx, gy = np.meshgrid(np.linspace(0.35, 0.55, 30), np.linspace(-0.25, 0.25, 30))
    # Pre-existing unrelated elevated clutter at target (y=+0.134) ALREADY present before transfer!
    clutter_pts = np.stack([gx, gy, np.full_like(gx, 0.04)], axis=-1)
    blank_pts = np.zeros((30, 30, 3))
    butter_src = SimpleNamespace(name="butter", kind="box", top=np.array([0.35, -0.15, 0.04]), span=np.array([0.08, 0.04]))
    foreign_at_tgt = SimpleNamespace(name="alphabet_soup", kind="can", top=np.array([0.441, 0.134, 0.04]))

    plan = compile_program('place_right_of("butter", "plate")', "put the butter to the right of the plate")

    def run_case(after_frame, after_det):
        events = []
        frame_state = {"f": SimpleNamespace(xyz=clutter_pts)}
        bot = SimpleNamespace(
            limit=2200,
            steps=0,
            width=0.8,
            p=np.array([0.2, 0.0, 0.25]),
            R=np.eye(3),
            q=np.zeros(7),
            observe=lambda *_a: frame_state["f"],
            hold=lambda n=1: None,
            event=lambda name, **kw: events.append((name, kw)),
        )

        class MockScene:
            table = 0.0

            def __init__(self, f):
                self.xyz = f.xyz

            def plates(self):
                return [p_plate]

        monkeypatch.setattr(sv5, "Scene", MockScene)
        monkeypatch.setattr(SolverV5, "_detect_packages_with_retry", lambda self, names, **kw: {"butter": butter_src})
        monkeypatch.setattr(sv5.Route, "extend", lambda self, pts, R: self)
        monkeypatch.setattr(sv5, "kitchen_transfer", lambda *a, **kw: frame_state.update(f=after_frame))
        monkeypatch.setattr(sv5.groceries, "detect", lambda f: after_det)

        solver = SolverV5(bot, plan, frame_state["f"])
        solver.completed["turn_on(stove)"] = 2
        solver.goal_deps["turn_on(stove)"] = ("stove",)
        return solver, events

    # Case 1: Pre-existing unrelated point cloud occupies target AND butter is NOT detected there -> FAILS!
    s1, _ = run_case(SimpleNamespace(xyz=clutter_pts), {})
    with pytest.raises(SolverBlocked) as e1:
        s1._execute_adjacent_package(plan.goals[0])
    assert e1.value.category == "verification_failed"
    assert "unrelated_cloud" in str(e1.value)

    # Case 2: Foreign object occupies target while butter still at source -> FAILS!
    s2, _ = run_case(SimpleNamespace(xyz=clutter_pts), {"butter": butter_src, "alphabet_soup": foreign_at_tgt})
    with pytest.raises(SolverBlocked) as e2:
        s2._execute_adjacent_package(plan.goals[0])
    assert e2.value.category == "verification_failed"
    assert "still_at_source" in str(e2.value)

    # Case 3: Foreign object occupies target (butter vanished) -> FAILS as unrelated_object_at_target!
    s3, _ = run_case(SimpleNamespace(xyz=clutter_pts), {"alphabet_soup": foreign_at_tgt})
    with pytest.raises(SolverBlocked) as e3:
        s3._execute_adjacent_package(plan.goals[0])
    assert e3.value.category == "verification_failed"
    assert "unrelated_object_at_target" in str(e3.value)

    # Case 4: Occluded post-action frame -> unknown (insufficient_evidence), unrelated completion preserved!
    s4, _ = run_case(SimpleNamespace(xyz=blank_pts), {})
    with pytest.raises(SolverBlocked) as e4:
        s4._execute_adjacent_package(plan.goals[0])
    assert e4.value.category == "insufficient_evidence"
    assert "occluded" in str(e4.value)
    assert "turn_on(stove)" in s4.completed


def test_r4_policy_explicit_protection_monitoring_and_conditional_eval(monkeypatch):
    """R4: Policy monitors explicit preserve:wine_bottle via public RGB-D and evaluates grounded goal conditions."""
    events = []
    bot = SimpleNamespace(
        limit=2200,
        steps=10,
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: SimpleNamespace(xyz=np.ones((20, 20, 3))),
        hold=lambda n=1: None,
        event=lambda name, **kw: events.append((name, kw)),
    )
    instr = "put the bowl on top of the cabinet without moving the wine bottle"
    plan = compile_program('protect("wine_bottle")\nplace("bowl", "cabinet_top")', instr)
    assert "preserve:wine_bottle" in plan.protect

    bottle_pos = {"xyz": np.array([0.45, -0.22, 0.16])}
    monkeypatch.setattr(
        SolverV5,
        "_observe_protected_role_xyz",
        lambda self, frame, role: None if bottle_pos["xyz"] is None else bottle_pos["xyz"].copy(),
    )
    solver = SolverV5(bot, plan, bot.observe())
    assert any(n == "protection_baseline" and kw["role"] == "wine_bottle" and kw["observed"] for n, kw in events)

    # 1. Within tolerance -> check passes cleanly
    bottle_pos["xyz"] = np.array([0.452, -0.219, 0.160])
    solver._check_explicit_protections(stage="test_ok")
    assert any(n == "protection_check" and kw["status"] == "ok" for n, kw in events)

    # 2. Moved > 18mm -> protection_violated blocks immediately!
    bottle_pos["xyz"] = np.array([0.495, -0.220, 0.160])
    with pytest.raises(SolverBlocked) as exc_v:
        solver._check_explicit_protections(stage="test_moved")
    assert exc_v.value.category == "protection_violated"

    # 3. Missing/occluded observation -> insufficient_evidence (NEVER marked ok!)
    bottle_pos["xyz"] = None
    with pytest.raises(SolverBlocked) as exc_m:
        solver._check_explicit_protections(stage="test_missing")
    assert exc_m.value.category == "insufficient_evidence"

    # 4. Conditional goal evaluation: only if top_drawer is open
    cond_instr = "put the bowl on the plate only if the top drawer is open"
    cond_plan = compile_program('if is_open("top_drawer"):\n    place("bowl", "plate")', cond_instr)
    dispatched = []
    monkeypatch.setattr(SolverV5, "_dispatch_skill", lambda self, c: dispatched.append(c.skill.name))

    # Closed drawer -> skips action safely without executing placement!
    c_solver = SolverV5(bot, cond_plan, bot.observe())
    monkeypatch.setattr(
        SolverV5,
        "_rails",
        lambda self, role: (np.array([0.4, -0.2, 0.2]), np.array([0.4, -0.20, 0.04]), np.array([0.4, -0.20, 0.04]), 1),
    )
    c_solver.execute()
    assert dispatched == [] and cond_plan.goals[0].key in c_solver.skipped
    assert cond_plan.goals[0].key not in c_solver.completed

    # Open drawer -> dispatches placement!
    c_solver_open = SolverV5(bot, cond_plan, bot.observe())
    monkeypatch.setattr(
        SolverV5,
        "_rails",
        lambda self, role: (np.array([0.4, -0.2, 0.2]), np.array([0.4, -0.05, 0.04]), np.array([0.4, -0.20, 0.04]), 1),
    )
    monkeypatch.setattr(SolverV5, "_dispatch_skill", lambda self, c: (dispatched.append(c.skill.name) or self.completed.update({c.primary_goal.key: 20})))
    c_solver_open.execute()
    assert dispatched == ["rim_transfer"]


def test_r4_5d_successor_lookahead_toggle_changes_candidate_scoring_and_packing():
    """R4 5D: Toggle ONLY successor_lookahead while fixing instruction, plan, generator, constraints, and budget."""
    reg = default_skill_registry()
    cap = resolve_bot_capability(None)

    # Caller 1 (SkillRegistry): mug on plate + pudding right of plate (landmark stability + clearance lookahead)
    instr = "put the white mug on the plate and put the chocolate pudding to the right of the plate"
    plan = compile_program(
        'place("white_mug", "plate"); place("chocolate_pudding", "plate", relation="right_of")',
        instr,
    )
    dec_on = reg.select_candidates(list(plan.goals), set(), plan, cap, successor_lookahead=True)
    dec_off = reg.select_candidates(list(plan.goals), set(), plan, cap, successor_lookahead=False)
    assert dec_on is not None and dec_off is not None
    assert dec_on.chosen.successor_constraints["successor_lookahead"] is True
    assert dec_off.chosen.successor_constraints["successor_lookahead"] is False
    # Lookahead ON boosts pudding-before-tall-mug or landmark-dependent ordering differently from OFF
    assert dec_on.chosen.score != dec_off.chosen.score

    # Caller 2 (SkillRegistry): bowl in bottom drawer + close drawer (reserve_closure lookahead vs off)
    instr2 = "put the black bowl in the bottom drawer of the cabinet and close it"
    plan2 = compile_program(
        'place("bowl", "bottom_drawer", relation="in"); close("bottom_drawer")',
        instr2,
    )
    dec2_on = reg.select_candidates(list(plan2.goals), set(), plan2, cap, successor_lookahead=True)
    dec2_off = reg.select_candidates(list(plan2.goals), set(), plan2, cap, successor_lookahead=False)
    assert dec2_on is not None and dec2_off is not None
    assert dec2_on.chosen.successor_constraints["reserve_closure"] is True
    assert dec2_off.chosen.successor_constraints["reserve_closure"] is True
    assert dec2_off.chosen.successor_constraints["closure_reserve_ticks"] == 240


def test_r4_regressions_close_preserves_containment_and_dual_plate_sibling_binding():
    """R4 regressions: closing drawer/microwave preserves place:in; binding left_plate seeds right_plate."""
    events = []
    bot = SimpleNamespace(
        limit=2200,
        steps=100,
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: SimpleNamespace(xyz=np.ones((8, 8, 3))),
        hold=lambda n=1: None,
        event=lambda name, **kw: events.append((name, kw)),
    )

    # 1. Closing bottom_drawer preserves already-completed place:in(bowl, bottom_drawer)
    plan_lc = compile_program(
        'put_in("bowl", "bottom_drawer")\nclose_drawer("bottom_drawer")',
        "put the black bowl in the bottom drawer of the cabinet and close it",
    )
    solver = SolverV5(bot, plan_lc, bot.observe())
    solver.verify_goal(plan_lc.goals[0], True)
    assert plan_lc.goals[0].key in solver.completed
    revoked = solver.invalidate_role(
        "bottom_drawer", reason="prismatic_drawer_close", clear_binding=False, preserve_containment=True
    )
    assert revoked == []
    assert plan_lc.goals[0].key in solver.completed

    # Normal invalidation (preserve_containment=False) STILL revokes dependents!
    revoked2 = solver.invalidate_role("bottom_drawer", reason="drawer_disturbed")
    assert plan_lc.goals[0].key in revoked2
    assert plan_lc.goals[0].key not in solver.completed

    # 2. Binding left_plate when 2 plates visible also binds right_plate so covering left_plate preserves right_plate!
    plan_mp = compile_program(
        'put_on("white_mug", "left_plate")\nput_on("yellow_white_mug", "right_plate")',
        "put the white mug on the left plate and put the yellow and white mug on the right plate",
    )
    solver_mp = SolverV5(bot, plan_mp, bot.observe())
    p_left = SimpleNamespace(xy=np.array([0.55, -0.18]), z=0.015, radius=0.095)
    p_right = SimpleNamespace(xy=np.array([0.55, 0.18]), z=0.015, radius=0.095)
    scene_both = SimpleNamespace(plates=lambda: [p_left, p_right])
    xyz_l, _ = solver_mp._resolve_flat_receiver(plan_mp.goals[0].target, scene=scene_both)
    assert np.allclose(xyz_l[:2], p_left.xy)
    assert "right_plate" in solver_mp.instance_bindings
    assert not solver_mp.instance_bindings["right_plate"]["stale"]

    # After white_mug covers left_plate, only right_plate is visible -> resolves cleanly to right_plate!
    scene_only_right = SimpleNamespace(plates=lambda: [p_right])
    xyz_r, _ = solver_mp._resolve_flat_receiver(plan_mp.goals[1].target, scene=scene_only_right)
    assert np.allclose(xyz_r[:2], p_right.xy)
