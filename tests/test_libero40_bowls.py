"""Geometry and ambiguity regression tests independent of any simulator state."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("cv2")

from cap_harness.vericap.libero40.bowls import PROGRAMS, _drawer_target, _hand_risk
from cap_harness.vericap.libero40.bowls_vision import Rim, choose_bowl, find_bowls, fit_rim, rail
from cap_harness.vericap.libero40.motion import down
from cap_harness.vericap.libero40.vision import Frame


def frame_from(points, color):
    rgb = np.broadcast_to(np.array(color, dtype=np.uint8), points.shape).copy()
    return Frame(rgb, points, np.ones(points.shape[:2]))


def test_lower_face_tracks_the_panel_not_the_handle_or_foreground():
    from cap_harness.vericap.libero40.bowls import lower_face

    x, z = np.mgrid[.54:.74:.002, .02:.058:.002]
    y = np.full_like(x, -.164)
    roof, bar = np.array([.64, -.26, .215]), np.array([.64, -.14, .037])
    frame = frame_from(np.stack([x, y, z], axis=-1), [60, 50, 45])
    initial = lower_face(frame, roof, bar)
    assert initial == pytest.approx(-.164)
    frame.xyz[:, :, 1] += .004
    assert lower_face(frame, roof, bar) - initial == pytest.approx(.004)
    frame.depth[:] = 0
    assert lower_face(frame, roof, bar) is None


def test_tilted_rim_rejects_background_and_recovers_depth_at_grasp():
    phase = np.linspace(0.2, 5.6, 170)
    local = 0.055 * np.column_stack((np.cos(phase), np.sin(phase), np.zeros(len(phase))))
    rot = Rotation.from_euler("y", 0.28).as_matrix()
    center = np.array([0.44, 0.226, 0.071])
    points = local @ rot.T + center
    points[::39, 2] = -0.013
    rim = fit_rim(points)
    assert rim.radius == pytest.approx(0.055)
    np.testing.assert_allclose(rim.center, center, atol=1e-6)
    np.testing.assert_allclose(rim.normal, rot[:, 2], atol=1e-6)
    assert rim.height_at(points[45, :2]) == pytest.approx(points[45, 2])
    assert fit_rim(0.5 * points) is None
    assert fit_rim(points[:14]) is None


def test_two_lips_separated_by_depth_and_colour():
    angles = np.linspace(0.0, 2 * np.pi, 110)
    circle = 0.055 * np.column_stack((np.cos(angles), np.sin(angles), np.zeros(110)))
    centers = np.array([[0.57, -0.16, 0.069], [0.69, -0.21, 0.266]])
    points = np.zeros((12, 110, 3))
    points[2], points[9] = circle + centers[0], circle + centers[1]
    np.testing.assert_allclose(find_bowls(frame_from(points, [205, 205, 160])), centers, atol=1e-6)
    assert not find_bowls(frame_from(points, [160, 205, 205]))


def test_binding_is_permutation_invariant_and_abstains_on_ties():
    normal = np.array([0.0, 0.0, 1.0])
    shelf = Rim(np.array([0.65, -0.26, 0.266]), normal, 0.055)
    stove = Rim(np.array([0.43, -0.14, 0.069]), normal, 0.055)
    plate = np.array([0.7, 0.2, 0.001])
    for candidates in ([shelf, stove], [stove, shelf]):
        assert choose_bowl(None, candidates, "only", plate) is None
        assert choose_bowl(None, candidates, "cabinet", plate) is shelf
        assert choose_bowl(None, candidates, "stove", plate) is stove
    near = Rim(np.array([0.7, 0.34, 0.038]), normal, 0.055)
    far = Rim(np.array([0.46, 0.34, 0.038]), normal, 0.055)
    assert choose_bowl(None, [far, near], "plate", plate) is near
    assert choose_bowl(None, [far, near], "plate", [0.58, 0.2, 0.001]) is None


def test_rail_uses_depth_not_the_connected_cabinet_face():
    roof = np.array([0.65, -0.26, 0.215])
    z, x = np.meshgrid(np.linspace(0.172, 0.185, 10), np.linspace(0.61, 0.69, 30))
    points = np.stack((x, np.full_like(x, -0.132), z), -1)
    panel = points.copy()
    panel[:, :, 1] = -0.157
    panel[:, :, 0] = 0.65 + 1.6 * (x - 0.65)
    frame = frame_from(np.concatenate((points, panel), axis=1), [80, 80, 80])
    observed = rail(frame, roof, "top")
    np.testing.assert_allclose(observed, [0.65, -0.14, 0.1785], atol=0.001)
    assert rail(frame, roof, "middle") is None
    pulled = observed + [0, 0.16, 0]
    target = _drawer_target(pulled, observed, roof, 1)
    assert observed[1] + 0.05 < target[1] < pulled[1] - 0.06
    assert target[2] > observed[2]


def test_open_finger_sweep_uses_right_hand_local_y_axis():
    p = np.array([0.6, 0.07, 0.04])
    obstacle = p + np.array([[0.0, 0.045, 0.018]])
    assert _hand_risk(obstacle, p, down(np.pi / 2)) == 1
    assert _hand_risk(obstacle, p, down(0.0)) == 0
    assert set(PROGRAMS) == {8, 10, 12, 17, 18, 19, *range(30, 40)}


def test_bottom_push_skips_an_unconfirmed_placement(monkeypatch):
    from cap_harness.vericap.libero40 import bowls

    class Bot:
        def __init__(self):
            self.targets = []
            self.events = []

        def move(self, p, R, **kwargs):
            self.targets.append((p, R))
            return True

        def observe(self):
            return object()

        def event(self, name, **fields):
            self.events.append((name, fields))

        def close(self):
            pytest.fail("cannot push a drawer without locating the placed bowl")

    bot = Bot()
    monkeypatch.setattr(bowls, "rims", lambda frame: [])
    assert not bowls._close_drawer(
        bot,
        np.array([0.64, 0.33, 0.215]),
        np.array([0.64, 0.05, 0.037]),
        np.array([0.64, 0.21, 0.106]),
    )
    assert len(bot.targets) == 1
    _, R = bot.targets[0]
    assert 0.45 < R[1, 2] < 0.65 and abs(R[2, 1]) < 0.01
    assert bot.events[-1] == ("drawer_before_push", {"rims": [], "inside": False})


@pytest.mark.parametrize(
    "residual,allowed",
    [([0.001, -0.002, 0.004], True), ([0.009, 0.0, 0.003], False), ([0.002, 0.002, 0.034], False)],
)
def test_release_gate_respects_lateral_and_drop_bounds(monkeypatch, residual, allowed):
    from cap_harness.vericap.libero40 import bowls

    class Bot:
        def __init__(self):
            self.opened = False
            self.width = 1.0
            self.events = []

        def move(self, p, R, **kwargs):
            blocked = np.array_equal(p, plan.release)
            self.p = p + residual if blocked else p
            return not blocked

        def event(self, name, **fields):
            self.events.append(name)

        def close(self):
            self.width = 0.075

        def open(self):
            self.opened = True
            self.width = 1.0

        def hold(self):
            pass

    bot = Bot()
    rim = Rim(np.array([0.62, 0.12, 0.038]), np.array([0.0, 0.0, 1.0]), 0.055)
    plan = bowls.Transfer(
        down(np.pi / 2), np.array([0.62, 0.165, 0.029]), np.array([0.71, 0.225, 0.062]), 0.22, 0
    )
    monkeypatch.setattr(bowls, "_plan", lambda *args, **kwargs: plan)
    assert bowls.transfer(bot, None, rim, plan.release) is allowed
    assert bot.opened is allowed
    assert ("rim_contact_release" in bot.events) is allowed


def test_touching_red_package_is_not_part_of_the_plate_circle():
    from cap_harness.vericap.libero40.bowls_reacquire import red_bands

    center = np.array([0.69, 0.13, 0.006])
    a = np.linspace(0.0, 2 * np.pi, 950, endpoint=False)
    ring = center + np.column_stack((0.058 * np.cos(a), 0.058 * np.sin(a), np.zeros(len(a))))
    blob = np.tile(center + [0.02, -0.082, 0.0], (50, 1))
    pixels = np.vstack([ring, blob]).reshape(20, 50, 3)
    plate = red_bands(frame_from(pixels, [191, 87, 79]))
    np.testing.assert_allclose(plate, center, atol=0.001)
    assert red_bands(frame_from(np.tile(blob, (20, 1, 1)), [191, 87, 79])) is None


def test_split_touching_projected_rims_and_recover_steep_orientation():
    from cap_harness.vericap.libero40.bowls_reacquire import between, split_rims

    a = np.linspace(0.2, 4.8, 160)
    lip = np.column_stack((np.cos(a), np.sin(a), np.zeros(len(a)))) * 0.055
    rotation = Rotation.from_euler("x", -1.22).as_matrix()
    first = lip + [0.45, 0.34, 0.039]
    second = lip @ rotation.T + [0.58, 0.2, 0.071]
    frame = frame_from(np.stack([first, second]), [210, 210, 162])
    candidates = split_rims(frame)
    assert len(candidates) == 2
    chosen = between(candidates, np.array([0.71, 0.18, 0.001]), np.array([0.45, 0.2, 0.031]))
    assert chosen is not None
    np.testing.assert_allclose(chosen.center, [0.58, 0.2, 0.071], atol=1e-6)
    np.testing.assert_allclose(chosen.normal, rotation[:, 2], atol=1e-6)


def test_tangent_rotation_brings_lip_normal_to_vertical(monkeypatch):
    from types import SimpleNamespace

    from cap_harness.vericap.libero40 import bowls_reacquire

    normal = np.array([0.66, 0.70, 0.25])
    normal /= np.linalg.norm(normal)
    rim = Rim(np.array([0.55, 0.26, 0.042]), normal, 0.055)
    plate = np.array([0.74, 0.12, 0.006])
    bot = SimpleNamespace(p=np.array([0.45, 0.0, 0.26]), R=down(np.pi / 2), q=np.zeros(7))
    monkeypatch.setattr(bowls_reacquire, "cartesian_path", lambda *args: np.zeros((2, 7)))
    plan = bowls_reacquire._side_route(bot, rim, plate, np.empty((0, 3)))
    grip, grasp = plan[2]
    release, placed = plan[5]
    transport = placed @ grasp.T
    np.testing.assert_allclose(transport @ normal, [0.0, 0.0, 1.0], atol=1e-8)
    assert grip[2] > rim.center[2] + 0.025
    np.testing.assert_allclose((release - transport @ (grip - rim.center))[:2], plate[:2])
    assert release[2] > plate[2]


def test_grounding_preserves_stationary_partner_after_collision(monkeypatch):
    from cap_harness.vericap.libero40 import bowls_reacquire as recover

    monkeypatch.setattr(recover, "_small_dish", lambda frame: np.array([0.46, 0.19]))
    z = np.array([0.0, 0.0, 1.0])
    plate = np.array([0.71, 0.19, 0.0])
    partner = Rim(np.array([0.49, 0.314, 0.038]), z, 0.055)
    raised = Rim(np.array([0.42, -0.01, 0.115]), z, 0.055)
    moved = Rim(np.array([0.40, -0.008, 0.052]), z, 0.055)
    old = [raised, partner]
    initial, _ = recover.bind_pair(None, "between", "by_ramekin", plate, old, old, settled=False)
    assert initial is None
    for order in ([moved, partner], [partner, moved]):
        picked, reason = recover.bind_pair(
            None, "between", "by_ramekin", plate, order, old, settled=True
        )
        assert picked is moved and reason == "tracked_displacement"
    picked, _ = recover.bind_pair(
        None, "between", "by_ramekin", plate, [partner], old, settled=True
    )
    assert picked is None
    unstable = Rim(partner.center + [0.01, 0.0, 0.0], z, 0.055)
    picked, _ = recover.bind_pair(
        None, "between", "by_ramekin", plate, [unstable, moved], old, settled=True
    )
    assert picked is None


def test_plate_and_ramekin_require_two_anchors(monkeypatch):
    from cap_harness.vericap.libero40 import bowls_reacquire as recover

    monkeypatch.setattr(recover, "_small_dish", lambda frame: np.array([0.46, 0.20]))
    z = np.array([0.0, 0.0, 1.0])
    plate = np.array([0.72, 0.2, 0.0])
    near = Rim(np.array([0.66, 0.31, 0.038]), z, 0.055)
    safe = Rim(np.array([0.47, 0.32, 0.038]), z, 0.055)
    found, report = recover.bind_pair(
        None, "plate", "by_ramekin", plate, [near, safe], [safe, near], settled=False
    )
    assert found is near and report == "two_anchors"
    missing, _ = recover.bind_pair(None, "plate", "by_ramekin", plate, [near], [near], settled=True)
    assert missing is None


def test_tight_lips_are_distinct_even_when_the_first_graph_connects_them():
    from cap_harness.vericap.libero40.bowls_reacquire import split_rims

    angle = np.linspace(0.0, 2 * np.pi, 128, endpoint=False)
    lip = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(len(angle)))) * 0.055
    centers = np.array([[0.56, 0.2, 0.038], [0.677, 0.2, 0.038]])
    points = np.stack([lip + center for center in centers])
    result = split_rims(frame_from(points, [210, 210, 162]))
    assert len(result) == 2
    np.testing.assert_allclose(sorted([r.center for r in result], key=lambda p: p[0]), centers)


def test_propped_plate_is_fitted_in_its_plane():
    from cap_harness.vericap.libero40.bowls_reacquire import plate_surface

    angle = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    ring = 0.058 * np.column_stack((np.cos(angle), np.sin(angle), np.zeros(720)))
    center = np.array([0.62, 0.16, 0.055])
    points = ring @ Rotation.from_euler("y", 0.76).as_matrix().T + center
    plate = plate_surface(frame_from(points.reshape(20, 36, 3), [195, 73, 64]))
    np.testing.assert_allclose(plate, center, atol=1e-5)


def test_steep_lip_sign_follows_visible_shell():
    from cap_harness.vericap.libero40.bowls_reacquire import orient_lip

    n = np.array([0.96, 0.0, 0.28])
    c = np.array([0.55, 0.05, 0.09])
    t = np.linspace(0.0, 2 * np.pi, 256)
    shell = np.column_stack((-n[2] * np.sin(t), np.cos(t), n[0] * np.sin(t))) * 0.044
    for sign in (-1, 1):
        frame = frame_from((c + shell - sign * n * 0.023).reshape(16, 16, 3), [96, 95, 94])
        np.testing.assert_allclose(orient_lip(frame, Rim(c, n, 0.055)).normal, sign * n)


def test_far_visible_guard_does_not_authorize_a_single_bowl():
    from cap_harness.vericap.libero40.bowls_reacquire import bind_pair, peripheral_lips

    theta = np.linspace(0.25, 4.2, 180)
    lip = np.array([0.63, 0.52, 0.038]) + 0.055 * np.column_stack(
        (np.cos(theta), np.sin(theta), np.zeros(180))
    )
    xyz = np.zeros((9, 180, 3))
    xyz[0] = lip
    for i in range(1, 9):
        xyz[i] = [0.63, 0.52, -0.012] + 0.075 * np.column_stack(
            (np.cos(theta), np.sin(theta), np.zeros(180))
        )
    frame = frame_from(xyz, [210, 210, 162])
    peripheral = list(peripheral_lips(frame))
    assert len(peripheral) == 1
    picked, reason = bind_pair(
        frame,
        "center",
        "by_plate",
        np.array([0.62, 0.16, 0.001]),
        peripheral,
        peripheral,
        settled=True,
    )
    assert picked is None and reason == "incomplete_pair"


def test_far_bowl_must_be_stable_and_outward_from_plate(monkeypatch):
    from cap_harness.vericap.libero40 import bowls_reacquire as recovery
    import cap_harness.vericap.libero40.bowls_vision as old

    center = np.array([0.54, 0.02])
    monkeypatch.setattr(recovery, "_table_center", lambda frame: center)
    monkeypatch.setattr(old, "_table_center", lambda frame: center)
    axis = np.array([0.0, 0.0, 1.0])
    plate = np.array([0.64, 0.15, 0.001])
    item = Rim(np.array([0.565, 0.01, 0.038]), axis, 0.055)
    guard = Rim(np.array([0.62, 0.49, 0.038]), axis, 0.055)
    candidates = [item, guard]
    for observation, expected in [
        (guard, item),
        (Rim(guard.center + [0, 0.016, 0], axis, 0.055), None),
        (Rim(np.array([0.62, -0.49, 0.038]), axis, 0.055), None),
    ]:
        current = [item, observation]
        initial = current if observation.center[1] < 0 else candidates
        selected, _ = recovery.bind_pair(
            None, "center", "by_plate", plate, current, initial, settled=True
        )
        assert selected is expected


def test_lifted_support_is_observed_before_replanning(monkeypatch):
    from types import SimpleNamespace

    from cap_harness.vericap.libero40 import bowls_reacquire as recovery
    from cap_harness.vericap.libero40.vision import Frame

    first = np.array([0.67, 0.14, 0.049])
    final = np.array([0.70, 0.16, 0.001])
    lip = Rim(np.array([0.6, 0.172, 0.052]), np.array([-0.96, 0.0, -0.28]), 0.055)
    camera = Frame(np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1, 3)), np.ones((1, 1)))
    orientation = down()
    moves = []

    def move(pose, rotation, **kwargs):
        moves.append(pose)
        return True

    bot = SimpleNamespace(
        p=np.array([0.53, 0.12, 0.25]),
        q=np.zeros(7),
        R=orientation,
        width=1.0,
        event=lambda *a, **kw: None,
        move=move,
        close=lambda: setattr(bot, "width", .08),
        open=lambda: setattr(bot, "width", 1.0),
        hold=lambda: None,
        observe=lambda: camera,
    )
    monkeypatch.setattr(recovery, "_side_route", lambda *args: [(first, orientation)] * 7)
    monkeypatch.setattr(recovery, "plate_surface", lambda frame: final)
    monkeypatch.setattr(
        recovery, "_level_route", lambda start, grip, rim, plate, points: [(plate, orientation)] * 3
    )
    assert recovery.right_and_place(bot, camera, lip, first) is True
    np.testing.assert_allclose(moves[:4], np.tile(first, (4, 1)))
    np.testing.assert_allclose(moves[4:], np.tile(final, (3, 1)))


@pytest.mark.parametrize("opening", [0.135, 0.14, 0.151, 0.158, 0.162])
def test_low_drawer_clears_overhang_before_approaching_front(opening):
    from cap_harness.vericap.libero40.bowls import Transfer, _bottom_entry

    roof = np.array([0.625, 0.285, 0.214])
    closed = np.array([0.627, 0.178, 0.106])
    handle = np.array([0.627, 0.178 - opening, 0.037])
    radius = 0.055
    target, offset = _bottom_entry(handle, closed, roof, radius)
    release = target + [0.044, 0.0, 0.055]
    plan = Transfer(down(), np.array([0.70, -0.05, 0.03]), release, 0.225, 0, offset)
    entering, final = plan.descent
    assert closed[1] - entering[1] >= radius + 0.014 - 1e-10
    assert final[1] - handle[1] >= radius + 0.026 + 0.004 - 1e-10
    assert 0.0 < final[1] - entering[1] <= 0.021
    np.testing.assert_array_equal(plan.transit[:2], entering[:2])
    np.testing.assert_array_equal(final, release)
    ordinary = Transfer(down(), plan.grip, release, 0.225, 0)
    assert len(ordinary.descent) == 1
    np.testing.assert_array_equal(ordinary.transit, np.r_[release[:2], 0.225])


def test_diagonal_guard_requires_a_settled_pair_and_a_central_target(monkeypatch):
    from cap_harness.vericap.libero40 import bowls_reacquire as reacquire
    from cap_harness.vericap.libero40 import bowls_vision

    for module in (reacquire, bowls_vision):
        monkeypatch.setattr(module, "_table_center", lambda frame: np.array([0.55, 0.0]))
    vertical = np.array([0.0, 0.0, 1.0])
    plate = np.array([0.731, 0.17, 0.001])
    target = Rim(np.array([0.57, 0.012, 0.038]), vertical, 0.055)
    other = Rim(np.array([0.558, 0.43, 0.038]), vertical, 0.055)

    def choose(current, previous, settled=True):
        return reacquire.bind_pair(
            None, "center", "by_plate", plate, current, previous, settled=settled
        )[0]

    pair = [target, other]
    assert choose(pair, pair) is target
    assert choose(pair, pair, False) is None
    assert choose(pair, [target]) is None
    assert choose([target], pair) is None
    moved = Rim(other.center + [0.0035, 0.0, 0.0], vertical, 0.055)
    assert choose([target, moved], pair) is None
    inward = Rim(np.array([0.57, -0.43, 0.038]), vertical, 0.055)
    assert choose([target, inward], [target, inward]) is None
    edge = Rim(np.array([0.39, 0.52, 0.038]), vertical, 0.055)
    assert choose([edge, target], [target, edge]) is target
    assert choose([edge, target], [target, edge], False) is None
    near_edge = Rim(np.array([0.17, 0.31, 0.038]), vertical, 0.055)
    assert choose([target, near_edge], [target, near_edge]) is None


def test_plate_recovery_requires_separated_target_and_original_guard():
    from cap_harness.vericap.libero40.bowls_reacquire import displaced_receiver

    up = np.array([0.0, 0.0, 1.0])
    plate = np.array([0.71, 0.17, 0.001])
    moved = plate + [0.0, 0.18, 0.0]
    partner = Rim(np.array([0.48, 0.33, 0.038]), up, 0.055)
    old = Rim(np.array([0.65, 0.18, 0.049]), np.array([0.5, 0, 0.866]), 0.055)
    dropped = Rim(plate + [0.002, 0.004, 0.037], up, 0.055)
    before = [old, partner]
    after = [partner, dropped]
    assert displaced_receiver(before, after, old, plate, moved) is dropped
    assert displaced_receiver(before, after, old, plate, plate) is None
    assert displaced_receiver(before, after, old, plate, None) is None
    assert displaced_receiver(before, [dropped], old, plate, moved) is None
    shifted = Rim(partner.center + [0.017, 0, 0], up, 0.055)
    assert displaced_receiver(before, [shifted, dropped], old, plate, moved) is None
    nested = Rim(moved + [0, 0, 0.046], up, 0.055)
    assert displaced_receiver(before, [partner, nested], old, plate, moved) is None


@pytest.mark.parametrize(
    ("relation", "initial", "now", "reason"),
    [
        ("between", [0.39, 0.014, 0.038], [0.39, 0.014, 0.038], "opposite_sides"),
        ("between", [0.46, 0.088, 0.042], [0.46, 0.1, 0.038], "settled_upright"),
        ("plate", [0.60, 0.38, 0.038], [0.60, 0.38, 0.038], "relative_landmarks"),
        ("plate", [0.37, 0.49, 0.038], [0.37, 0.49, 0.038], "isolated_landmark"),
    ],
)
def test_stable_partner_recovery_requires_two_confirmed_identities(
    monkeypatch, relation, initial, now, reason
):
    from cap_harness.vericap.libero40 import bowls_reacquire as recovery

    monkeypatch.setattr(recovery, "_small_dish", lambda frame: np.array([0.465, 0.20]))
    monkeypatch.setattr(recovery, "_table_center", lambda frame: np.array([0.56, 0.0]))
    plate = np.array([0.75, 0.2, 0.001])
    up = np.array([0.0, 0.0, 1.0])
    partner = Rim(np.array([0.475, 0.315, 0.038]), up, 0.055)
    angle = Rotation.from_euler("x", 14.0, degrees=True) if initial != now else Rotation.identity()
    before = Rim(np.array(initial), angle.apply(up), 0.055)
    current = Rim(np.array(now), up, 0.055)

    def bind(latest, settled=True):
        return recovery.bind_pair(
            None, relation, "by_ramekin", plate, latest, [before, partner], settled=settled
        )

    assert bind([partner, current], False)[0] is None
    obj, result = bind([partner, current])
    assert obj is current and result == reason
    assert bind([current, partner])[0] is current
    assert bind([current])[0] is None
    shifted = Rim(partner.center + [0.0, 0.025, 0.0], up, 0.055)
    assert bind([current, shifted])[0] is None


def test_rolling_guard_stays_visible_beyond_action_crop():
    from cap_harness.vericap.libero40.bowls_reacquire import _guard_rolled, _outer_rim

    angle = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    ring = 0.055 * np.column_stack([np.cos(angle), np.sin(angle), np.zeros(len(angle))])

    def rim(degrees):
        points = Rotation.from_euler("x", degrees, degrees=True).apply(ring)
        points += [0.67, 0.52, 0.046]
        return _outer_rim(frame_from(points.reshape(16, 16, 3), [210, 210, 162]))

    still = rim(0)
    tilted = rim(28)
    assert _guard_rolled(tilted, still)
    assert not _guard_rolled(still, rim(2))
    assert not _guard_rolled(None, still)


def test_far_upright_rim_preflights_near_edge_inclined_grasp():
    from types import SimpleNamespace

    from cap_harness.vericap.libero40.bowls_reacquire import _side_route
    from cap_harness.vericap.libero40.motion import kinematics

    q = np.array([0.0, -0.16, 0.0, -2.44, 0.0, 2.22, 0.785])
    p, rotation, _ = kinematics(q)
    bot = SimpleNamespace(q=q, p=p, R=rotation)
    rim = Rim(np.array([0.68, 0.55, 0.038]), np.array([0.0, 0.0, 1.0]), 0.055)
    plate = np.array([0.72, 0.15, 0.001])
    plan = _side_route(bot, rim, plate, np.empty((0, 3)), extend=True)
    assert plan is not None
    grip, grasp = plan[2]
    release, placed = plan[5]
    assert np.linalg.norm(grip[:2]) < np.linalg.norm(rim.center[:2]) - 0.04
    assert grasp[:, 2] @ np.r_[rim.center[:2], 0] > 0.25
    transform = placed @ grasp.T
    np.testing.assert_allclose(transform @ rim.normal, rim.normal, atol=1e-8)
    np.testing.assert_allclose((release - transform @ (grip - rim.center))[:2], plate[:2])


def test_guard_crossing_crop_is_compared_with_first_view(monkeypatch):
    from types import SimpleNamespace

    from cap_harness.vericap.libero40 import bowls_reacquire as recovery

    plate = np.array([0.72, 0.15, 0.001])
    up = np.array([0.0, 0.0, 1.0])
    central = Rim(np.array([0.57, 0.01, 0.038]), up, 0.055)
    at_edge = Rim(
        np.array([0.62, 0.412, 0.045]), Rotation.from_euler("x", 23, degrees=True).apply(up), 0.055
    )
    now = Rim(np.array([0.64, 0.39, 0.038]), up, 0.055)
    frames = {"old": [at_edge, central], "new": [central, now]}
    monkeypatch.setattr(recovery, "detections", lambda frame, guard: (plate, frames[frame]))
    events = []
    bot = SimpleNamespace(observe=lambda: "new", event=lambda name, **kwargs: events.append(name))
    _, _, item = recovery.acquire_pair(bot, "old", "center", "by_plate")
    assert item is None and events == ["partner_rolled"]


def test_post_release_displacement_requests_only_one_fresh_transfer(monkeypatch):
    from types import SimpleNamespace

    from cap_harness.vericap.libero40 import bowls

    first, second = object(), object()
    up = np.array([0.0, 0.0, 1.0])
    plate = np.array([0.68, 0.16, 0.001])
    moved = plate + [0.01, 0.19, 0.0]
    old = Rim(np.array([0.62, 0.16, 0.047]), np.array([0.5, 0, 0.866]), 0.055)
    other = Rim(np.array([0.475, 0.32, 0.038]), up, 0.055)
    released = Rim(plate + [0.0, 0.01, 0.037], up, 0.055)
    history = []
    frames = {first: (plate, [old, other]), second: (moved, [other, released])}
    bot = SimpleNamespace(
        p=np.array([0.45, 0.0, 0.25]),
        R=down(),
        steps=650,
        move=lambda *args, **kw: True,
        observe=lambda: second,
        event=lambda *args, **kw: None,
    )
    monkeypatch.setattr(bowls, "detections", lambda frame, guard: frames[frame])
    monkeypatch.setattr(bowls, "right_and_place", lambda *args: True)

    def transfer(bot, frame, item, target, **kw):
        history.append((frame, item, target))
        return True

    monkeypatch.setattr(bowls, "transfer", transfer)
    bowls._place_on_plate(bot, first, old, plate, "by_ramekin")
    assert len(history) == 1
    frame, item, target = history[0]
    assert frame is second and item is released
    np.testing.assert_allclose(target, moved + [0, 0, 0.006])


def test_turned_plate_requires_level_exposed_surface_and_full_outline():
    from cap_harness.vericap.libero40.bowls_reacquire import plate_surface

    def dish(radius, pitch, edge_drop):
        x, y = np.meshgrid(np.linspace(-radius, radius, 70), np.linspace(-radius, radius, 64))
        r = np.hypot(x, y) / radius
        z = 0.007 + pitch * x - np.clip((r - 0.56) / 0.44, 0, 1) * edge_drop
        xyz = np.stack([x + 0.71, y + 0.18, z], axis=2)
        xyz[r > 1] = 0.0
        return frame_from(xyz, [180, 178, 167])

    plate = plate_surface(dish(0.068, 0, 0.012))
    np.testing.assert_allclose(plate, [0.71, 0.18, 0.007], atol=0.001)
    assert plate_surface(dish(0.044, 0, 0.012)) is None
    assert plate_surface(dish(0.068, 0, 0)) is None
    assert plate_surface(dish(0.068, 0.31, 0.012)) is None


def test_tangent_lips_need_two_well_covered_circles():
    from cap_harness.vericap.libero40.bowls_reacquire import _tangent_pair

    angles = np.linspace(0.0, 2 * np.pi, 180, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)]) * 0.055
    origins = np.array([[0.45, 0.25, 0.038], [0.558, 0.267, 0.038]])
    points = np.concatenate([ring + c for c in origins])
    pair = _tangent_pair(points)
    assert len(pair) == 2
    np.testing.assert_allclose(
        sorted([r.center for r in pair], key=lambda x: x[0]), origins, atol=0.001
    )
    assert not _tangent_pair(ring + origins[0])
    assert not _tangent_pair(np.concatenate([ring + origins[0], ring[:28] + origins[1]]))


def test_partial_steep_lip_requires_planarity_and_curvature():
    from cap_harness.vericap.libero40.bowls_reacquire import fit_side

    a = np.linspace(0.2, 1.8, 39)
    arc = np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)]) * 0.055
    arc = Rotation.from_euler("y", 79, degrees=True).apply(arc) + [0.31, 0.02, 0.074]
    assert fit_side(arc) is not None
    assert fit_side(arc[:26]) is None
    arc[::2] += np.array([0.0035, 0.0, 0.0007])
    assert fit_side(arc) is None


def test_side_grip_moves_off_the_top_if_elbow_is_at_the_stop():
    from types import SimpleNamespace

    from cap_harness.vericap.libero40 import bowls_reacquire as recovery
    from cap_harness.vericap.libero40.motion import kinematics

    q = np.array([0.0, -0.161, 0.0, -2.4446, 0.0, 2.22675, 0.7854])
    p, orient, _ = kinematics(q)
    bot = SimpleNamespace(p=p, R=orient, q=q)
    n = np.array([-0.79, -0.58, 0.185])
    n /= np.linalg.norm(n)
    bowl = Rim(np.array([0.27, 0.0, 0.041]), n, 0.055)
    plate = np.array([0.77, 0.20, 0.001])
    route = recovery._side_route(bot, bowl, plate, np.zeros((0, 3)))
    assert route
    margins = []
    assert recovery._preflight((p, orient, q), route[:4], margins=margins)
    assert min(margins) >= 0.08
    assert route[2][0][2] > bowl.center[2] + 0.020


@pytest.mark.parametrize(
    "width,guard_shift,accept", [(0.01, 0.0, True), (0.09, 0.0, False), (0.01, 0.012, False)]
)
def test_failed_side_grip_needs_empty_hand_and_same_partner(
    monkeypatch, width, guard_shift, accept
):
    from types import SimpleNamespace

    from cap_harness.vericap.libero40 import bowls

    first, second = object(), object()
    up = np.array([0.0, 0.0, 1.0])
    old = Rim(np.array([0.36, 0.11, 0.05]), np.array([0.9, 0.0, 0.436]), 0.055)
    righted = Rim(np.array([0.39, 0.14, 0.038]), up, 0.055)
    guard = Rim(np.array([0.47, 0.3, 0.038]), up, 0.055)
    present = Rim(guard.center + [0.0, guard_shift, 0.0], up, 0.055)
    plate = np.array([0.72, 0.12, 0.001])
    scenes = {first: [old, guard], second: [present, righted]}
    monkeypatch.setattr(bowls, "detections", lambda frame, role: (plate, scenes[frame]))
    arms = []

    def take(bot, frame, rim, target, **kwargs):
        assert frame is second
        arms.append(rim)
        return True

    monkeypatch.setattr(bowls, "transfer", take)
    clear = (np.array([0.45, 0.0, 0.24]), down())
    bot = SimpleNamespace(
        steps=360,
        p=clear[0],
        width=width,
        open=lambda: None,
        move=lambda *args, **kwargs: True,
        observe=lambda: second,
        event=lambda *args, **kwargs: None,
    )
    assert bowls._after_empty_lift(bot, first, old, plate, "by_ramekin", clear) == accept
    assert len(arms) == int(accept)
    if accept:
        assert arms[0] is righted
