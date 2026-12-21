"""Regression checks for boundary monitoring, retained facts and loaded moves."""

from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.libero40.motion import Robot, check_open_for_retreat
from cap_harness.vericap.programs.geometry import transfer_route
from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5, solve_v5
from cap_harness.vericap.programs.transfer_evidence import transfer_sweep

PICK = "put the bowl in the top drawer on the plate"


def robot():
    log = []
    state = SimpleNamespace(
        joint_positions={"primary": np.zeros(7)},
        joint_velocities={"primary": np.zeros(7)},
        gripper_positions={"primary": 1.0},
        end_effector_poses={"primary": SimpleNamespace(as_matrix=lambda: np.eye(4))},
    )
    return Robot(
        state,
        lambda q, g: state,
        lambda camera: SimpleNamespace(xyz=np.zeros((2, 2, 3))),
        log.append,
    ), log


def setup(monkeypatch):
    bot, log = robot()
    reading = np.array([0.7, 0.04, 0.18])
    monkeypatch.setattr(SolverV5, "_observe_protected_role_xyz", lambda *_: reading.copy())
    s = SolverV5(bot, compile_program(rule_baseline_v5(PICK), PICK), bot.observe())
    s.check_opening_protection()
    bot.after_control = s.monitor_control
    return s, reading, log


def test_boundary_guard_detects_one_tick_excursion_and_never_rebaselines(monkeypatch):
    s, xyz, log = setup(monkeypatch)
    s.bot.hold(3)
    xyz[1] += 0.009
    with pytest.raises(SolverBlocked, match="protection violated"):
        s.bot.hold(7)
    xyz[1] -= 0.009
    assert s.bot.steps == 4 and s.protection_losses == {"top_drawer": 4}
    assert s.recovery_barrier() == "protection_lost"
    assert [e["step"] for e in log if e.get("stage") == "control"] == [1, 2, 3, 4]
    with pytest.raises(SolverBlocked, match="prior protection loss"):
        s.execute()


@pytest.mark.parametrize("bad", [None, np.array([0.7, 0.04, np.nan]), np.zeros(2)])
def test_control_gap_stops_without_recursive_hold_or_forgiveness(monkeypatch, bad):
    s, _, log = setup(monkeypatch)
    monkeypatch.setattr(s, "_observe_protected_role_xyz", lambda *_: bad)
    with pytest.raises(SolverBlocked):
        s.bot.close()
    assert s.bot.steps == 1 and s.protection_gap == ("top_drawer", 1)
    assert s.recovery_barrier() == "protection_unverified" and not s.protection_losses
    assert log[-1]["status"] == "unknown"
    with pytest.raises(SolverBlocked):
        s.execute()


def test_one_missing_read_recovered_same_boundary(monkeypatch):
    s, xyz, log = setup(monkeypatch)
    observations = iter([None, xyz])
    monkeypatch.setattr(s, "_observe_protected_role_xyz", lambda *_: next(observations))
    s.bot.step(s.bot.q)
    assert s.bot.steps == 1 and s.protection_gap is None
    assert log[-1]["status"] == "ok" and log[-1]["observed_at"] == 1


def test_session_installs_monitor_before_open_and_restores_prior_callback(monkeypatch):
    bot, log = robot()
    seen = []
    previous = lambda: seen.append(bot.steps)
    bot.after_control = previous
    monkeypatch.setattr(
        SolverV5,
        "_observe_protected_role_xyz",
        lambda *_: np.array([0.7, 0.04 + 0.009 * (bot.steps == 2), 0.18]),
    )
    assert not solve_v5(bot, PICK, lambda *_: rule_baseline_v5(PICK))
    assert bot.steps == 2 and bot.after_control is previous
    assert log[-1]["event"] == "stop_recovery_barrier" and log[-1]["reason"] == "protection_lost"


def test_retained_mug_is_revoked_on_displacement(monkeypatch):
    bot, log = robot()
    text = "put the white mug on the left plate and put the yellow and white mug on the right plate"
    plan = compile_program(rule_baseline_v5(text), text)
    s = SolverV5(bot, plan, bot.observe())
    s.verify_goal(plan.goals[0], True, observed=np.array([0.52, 0.16]))
    monkeypatch.setattr(s, "_observe_protected_role_xyz", lambda *_: np.array([0.52, 0.19, 0.10]))
    with pytest.raises(SolverBlocked, match="displaced"):
        s._check_retained_mugs("before_successor")
    assert not s.completed and s.recovery_barrier() == "protection_lost"
    assert any(e.get("status") == "violated" for e in log)


@pytest.mark.parametrize(
    ("width", "ok"), [(0.0, False), (0.55, False), (0.96, True), (np.nan, False)]
)
def test_ambiguous_open_blocks_withdrawal(width, ok):
    bot, log = robot()
    bot.width = width
    assert check_open_for_retreat(bot, empty=1., loaded=.81) is ok
    assert log[-1]["open_verified"] is ok and bot.steps == 0


@pytest.mark.parametrize(
    ("reason", "budget", "hits", "ik"),
    [("sweep", 99, 1, True), ("budget", 11, 0, True), ("ik", 12, 0, False), (None, 12, 0, True)],
)
def test_transfer_route_counts_exit_and_successor(reason, budget, hits, ik):
    route = SimpleNamespace(ticks=0)

    def extend(points, rotation):
        route.ticks += 2 * len(points)
        if not ik and route.ticks > 6:
            return None
        return route

    route.extend = extend
    _, cause = transfer_route(
        route,
        np.zeros((3, 3)),
        np.eye(3),
        sweep=[dict(load=hits)],
        suffix=[(np.zeros(3), np.eye(3))],
        remaining=budget,
        overhead=4,
    )
    assert cause == reason
    if hits:
        assert route.ticks == 0


def test_free_leg_sweep_tracks_offset_while_ignoring_intended_seat():
    cloud = np.array([[0.5, 0, 0], [0.25, 0.1, 0.25]])

    def sweep(y):
        return transfer_sweep(
            cloud,
            np.array([0.0, 0.0, 0.3]),
            np.array([0.5, 0, 0.3]),
            np.array([0.5, 0, 0.1]),
            np.eye(3),
            np.array([0.01, 0.01, 0.01]),
            payload=np.array([0.02, 0.01, 0.1]),
            offset=np.array([0.0, y, 0.0]),
            error_m=0.001,
            transit_only=True,
        )

    assert sweep(0)[0]["load"] == 0
    assert sweep(0.1)[0]["load"] == 1


@pytest.mark.parametrize(
    "cloud", [None, np.zeros(1), np.zeros((3, 2)), np.empty((0, 3)), np.full((2, 3), np.nan)]
)
def test_missing_obstacle_cloud_cannot_be_treated_as_clear(cloud):
    assert (
        transfer_sweep(
            cloud,
            np.ones(3),
            np.ones(3),
            np.ones(3),
            np.eye(3),
            np.ones(3),
            payload=np.ones(3),
            offset=np.zeros(3),
            error_m=0.001,
        )
        is None
    )


def test_visible_handle_and_a_second_contour_during_lift():
    from pathlib import Path
    from types import SimpleNamespace

    from PIL import Image

    from cap_harness.vericap.libero40.bowls_vision import source_rail
    from cap_harness.vericap.libero40.vision import Frame

    def read(step):
        p = (
            Path(
                "validation-artifacts/vericap-programs/r8a_counterexamples/bowl_in_drawer_exposed/0000/views"
            )
            / f"{step:04d}-agentview"
        )
        if not p.with_suffix(".npz").exists():
            pytest.skip("requires recorded public lift frames")
        with Image.open(p.with_suffix(".png")) as img, np.load(p.with_suffix(".npz")) as data:
            return Frame.project(
                SimpleNamespace(
                    rgb=np.asarray(img),
                    depth_m=data["depth"],
                    intrinsics=data["K"],
                    camera_pose=SimpleNamespace(as_matrix=lambda: data["T"]),
                )
            )

    start = source_rail(read(0), "top")
    frame = read(236)
    assert source_rail(frame, "top") is None
    assert np.linalg.norm(source_rail(frame, "top", baseline=start) - start) < 0.001
    assert source_rail(frame, "top", baseline=start + np.array([0.0, 0.10, 0.0])) is None


def test_ambiguous_nearby_pulls_remain_unknown(monkeypatch):
    from cap_harness.vericap.libero40 import bowls_vision as bv

    baseline = np.array([0.71, 0.055, 0.179])
    f = SimpleNamespace(rgb=np.zeros((2, 2, 3), np.uint8), xyz=np.ones((2, 2, 3)))
    points = baseline + np.linspace(-0.5, 0.5, 140)[:, None] * np.array([0.09, 0.0, 0.012])
    monkeypatch.setattr(bv, "_groups", lambda *_: [points, points + [0.0, 0.03, 0.0]])
    assert bv.source_rail(f, "top", baseline=baseline) is None


@pytest.mark.parametrize("purpose", ["recovery", "episode"])
@pytest.mark.parametrize("field", ["request", "view"])
def test_interrupted_delivery_denied_before_login(monkeypatch, field, purpose):
    import vericap_codex_author as c

    from cap_harness.vericap.programs.author_backend import AuthorAttemptError

    digests = [
        c.INTERRUPTED_REQUEST if field == "request" else "other",
        c.INTERRUPTED_VIEW if field == "view" else "other",
    ]
    monkeypatch.setattr(c, "sha256_bytes", lambda _: digests.pop(0))
    monkeypatch.setattr(c, "sandbox", lambda *_: pytest.fail("must not enter the channel"))
    client = c.CodexAuthor(recovery_only=purpose == "recovery")
    with pytest.raises(AuthorAttemptError, match="retired"):
        client.generate(dict(turn=1), np.zeros((4, 4, 3), np.uint8))
    assert client.sent == 0


def test_changed_retirement_or_late_receipt_blocks_new_ledger(tmp_path, monkeypatch):
    import json

    import vericap_codex_author as c

    from cap_harness.vericap.programs.author_backend import AuthorAttemptError

    prior = tmp_path / "sealed"
    archived = dict(
        attempt_id=c.INTERRUPTED_ID,
        phase="started",
        purpose="recovery",
        request_sha256=c.INTERRUPTED_REQUEST,
        view_sha256=c.INTERRUPTED_VIEW,
    )
    prior.write_text(json.dumps(archived) + "\n")
    receipt = tmp_path / (c.INTERRUPTED_ID + ".jsonl")
    receipt.write_bytes(b"")
    monkeypatch.setattr(c, "CLOSED_LEDGER", prior)
    monkeypatch.setattr(c, "CLOSED_DIGEST", c.sha256_bytes(prior.read_bytes()))
    assert c.closed_recovery() == [archived]
    with pytest.raises(AuthorAttemptError, match="read-only"):
        c.book(prior, archived)
    receipt.write_bytes(b"late")
    with pytest.raises(AuthorAttemptError, match="late"):
        c.closed_recovery()
    prior.write_bytes(prior.read_bytes() + b"\n")
    with pytest.raises(AuthorAttemptError, match="changed"):
        c.closed_recovery()


def test_active_ledger_cannot_bypass_archived_charges(tmp_path, monkeypatch):
    import json

    import vericap_codex_author as c

    from cap_harness.vericap.programs.author_backend import AuthorAttemptError

    prior = tmp_path / "older"
    if not c.PREVIOUS.is_file():
        prev = tmp_path / "previous-attempts.jsonl"
        retired = list(c.RETIRED_INPUTS.items())
        rows = []
        for aid, req, view, status, uncertain in (
            ("2b096ac75c5243e8b46d9999c376c3c4", retired[0][0], retired[0][1], "failed", True),
            ("prior-1", retired[1][0], retired[1][1], "interrupted", True),
            ("prior-2", "req-2", "view-2", "failed", False),
            ("prior-3", "req-3", "view-3", "succeeded", False),
            ("prior-4", "req-4", "view-4", "succeeded", False),
            ("prior-5", "req-5", "view-5", "succeeded", False),
        ):
            base = dict(attempt_id=aid, request_sha256=req, view_sha256=view, turn=1, attempt_number=1)
            rows.append(dict(base, phase="started", status="started"))
            rows.append(dict(base, phase="finished", status=status, delivery_uncertain=uncertain))
        prev.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
        monkeypatch.setattr(c, "PREVIOUS", prev)
    item = dict(
        attempt_id=c.INTERRUPTED_ID,
        phase="started",
        purpose="recovery",
        request_sha256=c.INTERRUPTED_REQUEST,
        view_sha256=c.INTERRUPTED_VIEW,
    )
    prior.write_text(json.dumps(item) + "\n")
    (tmp_path / (c.INTERRUPTED_ID + ".jsonl")).write_bytes(b"")
    monkeypatch.setattr(c, "CLOSED_LEDGER", prior)
    monkeypatch.setattr(c, "CLOSED_DIGEST", c.sha256_bytes(prior.read_bytes()))
    path = tmp_path / c.ACTIVE_NAME
    attempt = dict(item, attempt_id="new", request_sha256="other", view_sha256="other")
    with pytest.raises(AuthorAttemptError, match="stopped"):
        c.book(path, attempt, previous=c.PREVIOUS, recovery_limit=7)
    with pytest.raises(AuthorAttemptError, match="duplicate"):
        c.book(
            path,
            dict(attempt, attempt_id=item["attempt_id"]),
            previous=c.PREVIOUS,
            recovery_limit=None,
        )


def test_bottle_body_witness_survives_occluded_cap_but_not_movement():
    from dataclasses import replace
    from pathlib import Path

    from PIL import Image

    from cap_harness.vericap.libero40.kitchen_vision import BottleProfile, Scene, Unresolved
    from cap_harness.vericap.libero40.vision import Frame

    def frame(t):
        p = (
            Path(
                "validation-artifacts/vericap-programs/r8b_mixed/r5_reg_a_lower_close__Task/0000/views"
            )
            / f"{t:04d}-agentview"
        )
        if not p.with_suffix(".npz").exists():
            pytest.skip("requires recorded public occlusion")
        with Image.open(p.with_suffix(".png")) as img, np.load(p.with_suffix(".npz")) as data:
            return Frame.project(
                SimpleNamespace(
                    rgb=np.array(img),
                    depth_m=data["depth"],
                    intrinsics=data["K"],
                    camera_pose=SimpleNamespace(as_matrix=lambda: data["T"]),
                )
            )

    start, hidden = frame(0), frame(176)
    profile = BottleProfile.bind(start, Scene(start).bottle())
    assert profile is not None
    with pytest.raises(Unresolved):
        Scene(hidden).bottle()
    assert np.linalg.norm(profile.displacement(hidden)) < 0.001
    assert profile.displacement(replace(hidden, xyz=hidden.xyz + [0.022, 0, 0])) is None
    assert profile.displacement(replace(hidden, xyz=np.zeros_like(hidden.xyz))) is None
    empty = hidden.xyz.copy()
    empty[profile.samples[0][0]] = np.nan
    assert profile.displacement(replace(hidden, xyz=empty)) is None


@pytest.mark.parametrize(
    "ordered,lookahead,first",
    [(False, True, "yellow_white_mug"), (True, True, "white_mug"), (False, False, "white_mug")],
)
def test_choose_clear_independent_rim_first_without_changing_order(ordered, lookahead, first):
    from dataclasses import replace

    from cap_harness.vericap.programs.capabilities import libero_panda_capability
    from cap_harness.vericap.programs.skills import default_skill_registry

    text = "put the white mug on the left plate and put the yellow and white mug on the right plate"
    p = replace(compile_program(rule_baseline_v5(text), text), ordered=ordered)
    reg = default_skill_registry()
    hints = {"white_mug": {"rim_obstructed": True}, "yellow_white_mug": {"rim_obstructed": False}}
    ranked = reg.select_candidates(
        list(p.goals),
        set(),
        p,
        libero_panda_capability(),
        scene_hints=hints,
        successor_lookahead=lookahead,
    )
    assert ranked.chosen.primary_goal.subject.role == first
    again = reg.select_candidates(
        [p.goals[0]], set(), p, libero_panda_capability(), scene_hints=hints
    )
    assert again.chosen.skill.name == "mug_handle_transfer"


@pytest.mark.parametrize(
    "xyz,expected",
    [
        ([0.5, 0.09, 0.09], 0),
        ([0.5, 0.09, 0.0], 1),
        ([-0.09, 0.0, 0.0], 1),
        ([1.1, 0.0, 0.0], 1),
        ([1.2, 0.0, 0.0], 0),
    ],
)
def test_pinch_bound_tests_distance_to_closed_segment(xyz, expected):
    result = transfer_sweep(
        np.array([xyz]),
        np.zeros(3),
        np.array([1.0, 0, 0]),
        np.ones(3),
        np.eye(3),
        [0.01, 0.02, 0.03],
        payload=np.ones(3) * 0.2,
        offset=np.zeros(3),
        error_m=0.003,
        transit_only=True,
        pinch_radius_m=0.1,
    )
    assert result[0]["load"] == expected


def test_cup_bystander_is_bound_before_motion_and_loss_cannot_be_cleared(monkeypatch):
    import cap_harness.vericap.programs.solver_v5 as sv

    bot, log = robot()
    text = "put the white mug on the left plate and put the yellow and white mug on the right plate"
    plan = compile_program(rule_baseline_v5(text), text)
    cups = {
        k: SimpleNamespace(xy=np.array([x, 0.14]), z=0.1)
        for k, x in zip(["white", "yellow", "red"], [0.3, 0.4, 0.5], strict=True)
    }
    monkeypatch.setattr(sv, "Scene", lambda *_: None)
    monkeypatch.setattr(SolverV5, "_detect_mugs_all_colors", lambda *_: cups)
    session = SolverV5(bot, plan, bot.observe())
    session.check_opening_protection()
    assert session._explicit_protected_roles() == ["red_mug"]
    bot.after_control = session.monitor_control
    cups["red"].xy[0] += 0.03
    with pytest.raises(SolverBlocked, match="violated"):
        bot.hold(4)
    assert bot.steps == 1 and session.recovery_barrier() == "protection_lost"
    assert log[0]["source"] == "non_target_cup"


@pytest.mark.parametrize(
    ("name", "step", "expected"),
    [
        ("r8e_mugs_controls/pair_local", 124, True),
        ("r8e_plate_history/mug_pudding", 29, True),
        ("r8e_plate_variants/r5_reg_a_mug_pudding", 58, True),
        ("r8c_mugs_controls/pair_deterministic", 986, False),
    ],
)
def test_partial_rim_and_actual_displaced_cup_are_distinct(name, step, expected):
    from pathlib import Path

    from PIL import Image

    from cap_harness.vericap.libero40.kitchen_vision import CupProfile, Scene
    from cap_harness.vericap.libero40.vision import Frame

    def frame(t):
        p = (
            Path("validation-artifacts/vericap-programs")
            / name
            / "0000/views"
            / f"{t:04d}-agentview"
        )
        if not p.with_suffix(".npz").exists():
            pytest.skip("requires exposed cup observations")
        with Image.open(p.with_suffix(".png")) as img, np.load(p.with_suffix(".npz")) as data:
            return Frame.project(
                SimpleNamespace(
                    rgb=np.array(img),
                    depth_m=data["depth"],
                    intrinsics=data["K"],
                    camera_pose=SimpleNamespace(as_matrix=lambda: data["T"]),
                )
            )

    first = frame(0)
    solver = SolverV5(robot()[0], compile_program(rule_baseline_v5(PICK), PICK), first)
    cup = solver._detect_mugs_all_colors(Scene(first))["red"]
    anchor = CupProfile.bind(first, cup)
    assert anchor is not None and (anchor.displacement(frame(step)) is not None) == expected


def test_hidden_incidental_cup_requires_foreground_clearance_and_reobservation(monkeypatch):
    from dataclasses import replace

    from cap_harness.vericap.libero40.kitchen_vision import CupProfile
    from cap_harness.vericap.libero40.motion import down
    from cap_harness.vericap.libero40.vision import Frame

    bot, log = robot()
    text = "put the white mug on the plate"
    p = compile_program(rule_baseline_v5(text), text)
    f = Frame(np.zeros((12, 12, 3)), np.ones((12, 12, 3)), np.ones((12, 12)) * 0.5)
    state = SolverV5(bot, p, f)
    role = "red_mug"
    origin = np.array([0.28, 0.05, 0.15])
    ix = np.nonzero(np.ones((12, 12)))
    profile = CupProfile(
        f.xyz.shape, ((ix, f.xyz[ix].copy(), f.rgb[ix].copy()),), (np.ones(144),), 0.04
    )
    state.stationary_mugs = (role,)
    state.cup_profiles[role] = profile
    state.protected_baselines[role] = origin
    assert profile.foreground(f)
    for z in [0.0, np.nan, 1.0, 1.1]:
        assert not profile.foreground(replace(f, depth=np.full((12, 12), z)))
    monkeypatch.setattr(state, "_observe_protected_role_xyz", lambda *_: None)
    bot.observe = lambda *_: f
    bot.p = np.array([0.70, 0.14, 0.2])
    bot.R = down()
    state.capability = replace(state.capability, forearm_overlap=lambda *_: 0)
    state._check_explicit_protections(stage="control")
    assert state.masked_neighbors == {role} and state.recovery_barrier() == "protection_unverified"
    with pytest.raises(SolverBlocked, match="unobserved"):
        state._check_explicit_protections(stage="after:transfer")
    state.goal = replace(p, protect=("preserve:red_mug",))
    assert not state._separated_hidden_cup(role, origin, f)
    state.goal = p
    bot.grip = 0.0
    assert not state._separated_hidden_cup(role, origin, f)
    bot.grip = 1.0
    bot.p = origin.copy()
    assert not state._separated_hidden_cup(role, origin, f)
    bot.p = np.array([0.70, 0.14, 0.2])
    state.capability = replace(state.capability, forearm_overlap=lambda *_: 1)
    assert not state._separated_hidden_cup(role, origin, f)
    monkeypatch.setattr(state, "_observe_protected_role_xyz", lambda *_: origin.copy())
    state._check_explicit_protections(stage="control")
    assert not state.masked_neighbors and state.recovery_barrier() is None
    assert any(r["event"] == "neighbor_reobserved" for r in log)


def test_angled_rim_preserves_both_finger_clearance_and_target_offset():
    from pathlib import Path

    from PIL import Image

    from cap_harness.vericap.libero40.kitchen_vision import Scene
    from cap_harness.vericap.libero40.vision import Frame

    p = Path(
        "validation-artifacts/vericap-programs/r8f_mugs_controls/pair_deterministic/0000/views/0437-agentview"
    )
    if not p.with_suffix(".npz").exists():
        pytest.skip("requires exposed controlled placement")
    with Image.open(p.with_suffix(".png")) as img, np.load(p.with_suffix(".npz")) as data:
        f = Frame.project(
            SimpleNamespace(
                rgb=np.array(img),
                depth_m=data["depth"],
                intrinsics=data["K"],
                camera_pose=SimpleNamespace(as_matrix=lambda: data["T"]),
            )
        )
    text = "put the white mug on the left plate and put the yellow and white mug on the right plate"
    p = compile_program(rule_baseline_v5(text), text)
    s = SolverV5(robot()[0], p, f)
    scene = Scene(f)
    cup = s._detect_mugs_all_colors(scene)["white"]
    assert s._mug_rim_corridor_obstacles(scene, cup, -1) >= 35
    s.stationary_mugs = ("red_mug",)
    angle, hits = s._rim_heading(scene, cup, -1, p.goals[0])
    assert hits < 35 and 0 < abs(angle) <= np.pi / 3
    assert s._mug_rim_corridor_obstacles(scene, cup, -1, angle) == hits


def test_carried_patch_never_rebinds_occluded_neighbor(monkeypatch):
    from types import SimpleNamespace

    from cap_harness.vericap.libero40.motion import down
    import cap_harness.vericap.programs.solver_v5 as sv

    bot, _ = robot()
    text = "put the white mug on the plate"
    p = compile_program(rule_baseline_v5(text), text)
    f = bot.observe()
    s = SolverV5(bot, p, f)
    role = "red_mug"
    base = np.array([0.287, 0.04, 0.154])
    s.protected_baselines[role] = base.copy()
    s.stationary_mugs = (role,)
    profile = SimpleNamespace(
        radius=0.044,
        displacement=lambda _: None,
        foreground=lambda _: True,
        visible_upper_wall=lambda _: None,
    )
    s.cup_profiles[role] = profile
    bot.p = np.array([0.469, 0.084, 0.184])
    bot.R = down(np.pi / 2)
    bot.grip = 0.0
    s._payload_radius = 0.09
    c = SimpleNamespace(xy=np.array([0.478, 0.084]), z=0.195)
    monkeypatch.setattr(sv, "Scene", lambda *_: None)
    monkeypatch.setattr(s, "_detect_mugs_all_colors", lambda *_: {"red": c})
    assert s._observe_protected_role_xyz(f, role) is None
    s._check_explicit_protections(stage="control")
    assert s.masked_neighbors == {role} and s.recovery_barrier() == "protection_unverified"
    profile.foreground = lambda _: False
    with pytest.raises(SolverBlocked, match="violated"):
        s._check_explicit_protections(stage="control")
    assert s.recovery_barrier() == "protection_lost"


@pytest.mark.parametrize("grip,width", [(0.0, 1.0), (1.0, 0.0), (1.0, np.nan)])
def test_viewing_retreat_requires_verified_open_hand(grip, width):
    from cap_harness.vericap.libero40.motion import down

    bot, _ = robot()
    bot.grip, bot.width, bot.R = grip, width, down()
    s = SolverV5(bot, compile_program(rule_baseline_v5(PICK), PICK), bot.observe())
    s.masked_neighbors.add("white_mug")
    with pytest.raises(SolverBlocked, match="unresolved payload"):
        s._clear_obstructed_view()
    assert bot.steps == 0 and s.masked_neighbors


def test_upper_wall_requires_both_sides_and_occlusion():
    from dataclasses import replace
    from pathlib import Path

    from PIL import Image

    from cap_harness.vericap.libero40.kitchen_vision import CupProfile, Scene
    from cap_harness.vericap.libero40.vision import Frame

    def take(t):
        p = (
            Path("validation-artifacts/vericap-programs/r8g_plate_history/mugs_plates/0000/views")
            / f"{t:04d}-agentview"
        )
        if not p.with_suffix(".npz").exists():
            pytest.skip("requires exposed foreground recording")
        with Image.open(p.with_suffix(".png")) as img, np.load(p.with_suffix(".npz")) as data:
            return Frame.project(
                SimpleNamespace(
                    rgb=np.array(img),
                    depth_m=data["depth"],
                    intrinsics=data["K"],
                    camera_pose=SimpleNamespace(as_matrix=lambda: data["T"]),
                )
            )

    first, second = take(0), take(694)
    s = SolverV5(robot()[0], compile_program(rule_baseline_v5(PICK), PICK), first)
    profile = CupProfile.bind(first, s._detect_mugs_all_colors(Scene(first))["red"])
    assert profile.displacement(second) is None
    assert np.linalg.norm(profile.visible_upper_wall(second)) < 0.001
    assert profile.visible_upper_wall(replace(second, depth=second.depth + 0.08)) is None
    gone = second.xyz.copy()
    gone[profile.rim[1][0]] = np.nan
    assert profile.visible_upper_wall(replace(second, xyz=gone)) is None
