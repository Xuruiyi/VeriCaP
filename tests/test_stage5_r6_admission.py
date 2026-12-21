"""Independent development-only admission and execution invariants."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import vericap_codex_author as author

from cap_harness.validation.evaluators.development import fixture_role, review_fixtures
from cap_harness.vericap.libero40.motion import link_transforms
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.geometry import Route
from cap_harness.vericap.programs.recovery_audit import (
    RegistrationMismatchError,
    _verify_public_delivery,
)
from cap_harness.vericap.programs.relations import Fact
from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5
from cap_harness.vericap.programs.skills import default_skill_registry
from cap_harness.vericap.programs.transfer_evidence import link5_overlap


@pytest.mark.parametrize(
    ("joint", "goal", "expected"),
    [
        ("a_bottom_level", ["close", "a_bottom_region"], "task"),
        ("a_top_level", ["in", "b", "a_bottom_region"], "preserve"),
        ("a_bottom_level", ["in", "b", "a_bottom_region"], "task"),
        ("x_microjoint", ["in", "m", "x_heating_region"], "task"),
        ("x_microjoint", ["close", "y"], "preserve"),
        ("x_button", ["turnon", "x"], "task"),
        ("x_button", ["on", "pot", "x_cook_region"], "preserve"),
    ],
)
def test_fixture_duties_follow_actual_receiver(joint, goal, expected):
    role = fixture_role(joint, [goal])
    assert role["role"] == expected
    assert (role["limit"] is None) == (expected == "task")


def test_unassigned_axis_or_missing_tail_cannot_pass():
    with pytest.raises(ValueError, match="unclassified"):
        fixture_role("mystery", [])
    joint = "inactive_top_level"
    roles = [fixture_role(joint, [])]
    axis = dict(joint=joint, samples=[0.11] * 12, complete=True)
    receipt = dict(fixture_audit=[axis], declaration=dict(native_goal=[]), strategy_steps=1)
    assert review_fixtures(receipt, roles)[0]["first_lost"] is None
    axis["samples"][9] += 0.009
    assert review_fixtures(receipt, roles)[0]["first_lost"] == 9
    with pytest.raises(ValueError, match="inventory"):
        review_fixtures(receipt, [])
    axis["samples"].pop()
    with pytest.raises(ValueError, match="missing"):
        review_fixtures(receipt, roles)


def test_panda_forearm_encloses_public_mesh_in_two_poses():
    mesh = Path("third_party/robosuite/robosuite/models/assets/robots/panda/meshes/link5.stl")
    dt = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attributes", "<u2")])
    points = np.fromfile(mesh, dtype=dt, offset=84)["vertices"].reshape(-1, 3)
    assert len(points) > 0
    for q in (np.zeros(7), np.array([0.3, -0.7, 0.1, -1.8, -0.3, 0.8, 0.4])):
        origins, bases = link_transforms(q)
        cloud = points @ bases[4].T + origins[4]
        assert link5_overlap(cloud, q) == len(points)
        assert link5_overlap(cloud + [1, 0, 0], q) == 0


def test_descent_checks_intermediate_postures_and_missing_information():
    cap = replace(
        libero_panda_capability(),
        path_planner=lambda *_: np.array([[0.0] * 7, [0.1] * 7, [0.2] * 7]),
        forearm_overlap=lambda _, q: int(q[3] == 0.1),
    )
    route = Route(np.ones(3), np.eye(3), np.zeros(7), capability=cap)
    target = np.array([1.0, 1.0, 0.5])
    cloud = np.ones((2, 3))
    assert route.descend(target, cloud) == (None, 1)
    assert route.descend(target, np.full((1, 3), np.nan)) == (None, "missing_cloud")
    unsupported = replace(route, capability=replace(cap, forearm_overlap=None))
    assert unsupported.descend(target, cloud) == (None, "unsupported")
    clear = replace(route, capability=replace(cap, forearm_overlap=lambda *_: 0))
    success, hits = clear.descend(target, cloud)
    assert hits == 0 and success.ticks > 0 and np.array_equal(success.p, target)


def test_candidate_must_witness_current_accepted_effect():
    cap = libero_panda_capability()
    text = "put the bowl on the plate"
    plan = compile_program(rule_baseline_v5(text), text)
    c = default_skill_registry().select_candidates(list(plan.goals), set(), plan, cap).chosen
    k = c.primary_goal.key
    assert c.execution_contract(cap)["payloads"] == ["bowl"]
    for tick, state in ((4, True), (6, False), (6, None), (11, True)):
        assert not c.fresh_effects({k: Fact(state, (), tick)}, {k: 9}, start=4, stop=10)
    assert c.fresh_effects({k: Fact(True, (), 7)}, {k: 9}, start=4, stop=10) == {k: 7}


def write_lines(p, rows):
    p.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("bad", ["thread", "view", "masked", "request", "program", "journal"])
def test_public_packet_is_rebuilt_from_the_actual_slot(tmp_path, bad):
    image = np.zeros((20, 24, 3), dtype=np.uint8)
    path = tmp_path / "views/0004-agentview.png"
    path.parent.mkdir()
    Image.fromarray(image).save(path)
    identity = "c" * 32
    thread = "c63c81c1-9b01-41cf-8cef-31271982d701"
    stream = [
        dict(type="thread.started", thread_id=thread),
        dict(type="turn.started"),
        dict(type="turn.completed", usage={"input_tokens": 1, "output_tokens": 4}),
    ]
    receipt = tmp_path / (identity + ".jsonl")
    write_lines(receipt, stream)
    frame = dict(event="public_frame", camera="agentview", depth_pixels=40, step=4, masked=False)
    queued = dict(event="author_attempt", attempt_id=identity, phase="queued")
    write_lines(tmp_path / "events.jsonl", [frame, queued])
    packet = dict(
        step=4,
        event="proposal",
        turn=1,
        time_s=0.2,
        remaining=2196,
        code='rescan("base", "5")',
        author_meta={},
    )
    raw = {k: packet[k] for k in ("turn", "time_s", "remaining")}
    start = dict(
        attempt_id=identity,
        turn=1,
        phase="started",
        view_sha256=author.sha256_bytes(author.frame_png_bytes(image)),
        request_sha256=author.sha256_bytes(author.canonical_request_bytes(raw)),
    )
    end = dict(start, phase="finished", events=stream, raw_messages=[packet["code"]])
    reply = dict(end, event="author_attempt", step=4)
    ledger = tmp_path / "attempts.jsonl"
    write_lines(ledger, [start, end])
    _verify_public_delivery(tmp_path, reply, packet, ledger)
    if bad == "thread":
        write_lines(receipt, stream[1:])
    elif bad == "view":
        Image.fromarray(image + 1).save(path)
    elif bad == "masked":
        write_lines(tmp_path / "events.jsonl", [frame, dict(frame, masked=True), queued])
    elif bad == "request":
        packet["instruction"] = "unexpected"
    elif bad == "program":
        packet["code"] = "unsupported()"
    else:
        write_lines(ledger, [start])
    with pytest.raises(RegistrationMismatchError):
        _verify_public_delivery(tmp_path, reply, packet, ledger)


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_centered_pinch_can_use_one_exposed_end_without_a_lid(side):
    from types import SimpleNamespace

    from cap_harness.vericap.programs.transfer_evidence import fit_box

    part = SimpleNamespace(span=np.array([0.08, 0.04]))
    y, z = np.mgrid[-0.020:0.020:48j, -0.022:-0.002:32j]
    surface = np.stack((np.full_like(y, side * 0.04 + 0.001), y, z), axis=2)
    fit = fit_box(SimpleNamespace(xyz=surface), part, np.zeros(3), np.zeros(3), "base")
    assert fit.offset == pytest.approx([0.001, 0.0, 0.0])
    surface[:, :, 2] = 0
    assert fit_box(SimpleNamespace(xyz=surface), part, np.zeros(3), np.zeros(3), "base") is None


def test_angled_pinch_requires_plane_and_geometry_not_just_aperture():
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from cap_harness.vericap.libero40.motion import down
    from cap_harness.vericap.programs.transfer_evidence import fit_jaw_end

    box = SimpleNamespace(span=np.array([0.08, 0.04]))
    center, grip = np.zeros(3), np.array([0.024, 0.0, -0.011])
    yaw = Rotation.from_rotvec([0.0, 0.0, 0.25]).as_matrix()
    r = yaw @ down(np.pi / 2)
    y, z = np.mgrid[-0.020:0.020:40j, -0.020:0.0:20j]
    edge = np.stack((np.full_like(y, 0.04), y, z), axis=2)
    view = SimpleNamespace(xyz=(edge - grip) @ yaw.T + grip)
    fit = fit_jaw_end(view, box, center, grip, "wrist", r, 0.040)
    assert fit.offset == pytest.approx(grip - yaw @ grip, abs=0.0002)
    assert fit_jaw_end(view, box, center, grip, "wrist", r, 0.061) is None
    assert fit_jaw_end(view, box, center, grip, "wrist", down(np.pi / 2), 0.040) is None
    view.xyz[:, :, 2] = 0.0
    assert fit_jaw_end(view, box, center, grip, "wrist", r, 0.040) is None


@pytest.mark.parametrize("empty", [0, np.nan, np.inf, -1, None])
def test_missing_opening_depth_stops_before_motion_or_author(empty):
    from types import SimpleNamespace

    from cap_harness.vericap.programs.solver_v5 import solve_v5

    events = []
    frames = iter(
        [SimpleNamespace(depth=np.full((4, 4), empty)) if empty is not None else None] * 2
    )
    bot = SimpleNamespace(
        steps=0,
        limit=2200,
        observe=lambda: next(frames),
        open=lambda *_: pytest.fail("acted on missing evidence"),
        event=lambda key, **info: events.append((key, info)),
    )
    assert not solve_v5(bot, "Put the bowl on the plate", lambda *_: pytest.fail("author invoked"))
    assert [e[0] for e in events] == ["depth_missing", "stop_before_author"]
    assert bot.steps == 0 and list(frames) == []


def test_reread_supplies_the_new_frame_to_the_author_before_any_motion():
    from types import SimpleNamespace

    from cap_harness.vericap.programs.solver_v5 import solve_v5

    good = SimpleNamespace(depth=np.ones((4, 4)))
    views = iter([SimpleNamespace(depth=np.zeros((4, 4))), good])
    bot = SimpleNamespace(
        steps=0,
        limit=2200,
        observe=lambda: next(views),
        event=lambda *_a, **_kw: None,
        open=lambda *_: pytest.fail("motion with a rejected program"),
    )
    seen = []

    def actor(req, frame):
        seen.append(frame)
        assert req["remaining"] == 2200
        return "unsupported()"

    assert not solve_v5(bot, "Open the middle drawer", actor, allow_model_recovery=False)
    assert len(seen) == 1 and seen[0] is good
