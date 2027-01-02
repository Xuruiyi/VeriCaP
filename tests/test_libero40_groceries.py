"""Synthetic camera-space regressions for shared grocery skills."""

from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.libero40.groceries import (
    TASKS,
    Package,
    _check_withdrawal,
    _grasp,
    _landing,
    _obstacle_cloud,
    _pair_offset,
    _raised_carton,
    _transport,
    detect,
)


def _face(xy, z, dims, color):
    a, b = [np.linspace(-size / 2, size / 2, 51) for size in dims]
    x, y = np.meshgrid(a + xy[0], b + xy[1])
    xyz = np.stack((x, y, np.full_like(x, z)), axis=2)
    return xyz, np.broadcast_to(np.array(color, dtype=np.uint8), xyz.shape)


def _frame(*parts):
    table = _face((0.5, 0), 0.0, (0.6, 0.72), [92, 92, 92])
    xyz, rgb = zip(table, table, *parts, strict=True)
    return SimpleNamespace(xyz=np.concatenate(xyz), rgb=np.concatenate(rgb))


def test_all_fourteen_instructions_reuse_package_categories():
    assert set(TASKS) == {4, 5, 7, 13, *range(20, 30)}
    assert len({n for names in TASKS.values() for n in names}) == 10


@pytest.mark.parametrize("translation", [[0.015, -0.025], [-0.035, 0.015]])
def test_relabeling_and_translation_do_not_change_grasp_selection(translation):
    top = np.array([0.5, 0.0]) + translation
    package = _face(top, 0.018, (0.08, 0.04), [40, 54, 96])
    other = _face((0.26, 0.08), 0.018, (0.075, 0.04), [128, 46, 15])
    basket = _face((0.55, 0.24), 0.14, (0.153, 0.166), [172, 185, 193])
    for frame in (_frame(package, other, basket), _frame(basket, package, other)):
        roles = detect(frame)
        assert set(roles) == {"cream_cheese", "butter", "basket"}
        np.testing.assert_allclose(roles["cream_cheese"].top, [*top, 0.018], atol=0.001)
        p, rotation, risk = _grasp(roles["cream_cheese"], frame.xyz.reshape(-1, 3))
        assert risk == 0
        np.testing.assert_allclose(p[:2], top, atol=0.001)
        np.testing.assert_allclose(abs(rotation[:, 1]), [0.0, 1.0, 0.0], atol=1e-6)


def test_duplicated_visual_label_has_no_arbitrary_tie_break():
    blue = [40, 54, 96]
    frame = _frame(
        _face((0.4, 0.18), 0.018, (0.08, 0.04), blue),
        _face((0.3, -0.15), 0.018, (0.08, 0.04), blue),
    )
    assert "cream_cheese" not in detect(frame)


def test_occluded_can_labels_use_lid_evidence_or_stay_unresolved():
    a = _face((0.4, -0.1), 0.079, (0.064, 0.064), [55, 53, 58])
    b = _face((0.6, 0.18), 0.079, (0.064, 0.064), [50, 55, 64])
    unknown = _face((0.4, 0.23), 0.079, (0.064, 0.064), [52, 52, 58])
    for frame in (_frame(a, b, unknown), _frame(unknown, b, a)):
        roles = detect(frame)
        assert set(roles) == {"alphabet_soup", "tomato_sauce"}
        np.testing.assert_allclose(roles["alphabet_soup"].top, [0.4, -0.1, 0.079])
        np.testing.assert_allclose(roles["tomato_sauce"].top, [0.6, 0.18, 0.079])


def test_narrow_visible_gap_between_carton_side_and_flat_box():
    # The 8 mm gap must survive clustering, even at the edge nearest the camera.
    carton_side = _face((0.55, -0.25), 0.14, (0.002, 0.052), [174, 132, 19])
    cheese = _face((0.599, -0.22), 0.018, (0.08, 0.04), [40, 54, 96])
    frame = _frame(carton_side, cheese)
    roles = detect(frame)
    assert set(roles) == {"orange_juice", "cream_cheese"}
    np.testing.assert_allclose(roles["cream_cheese"].top, [0.599, -0.22, 0.018], atol=0.001)


def test_incompatible_merged_contour_is_reexamined_without_dilation():
    cap = _face((0.52, -0.25), 0.14, (0.002, 0.052), [174, 132, 19])
    carton = _face((0.52, -0.25), 0.08, (0.052, 0.052), [174, 132, 19])
    box = _face((0.591, -0.22), 0.018, (0.08, 0.04), [40, 54, 96])
    roles = detect(_frame(cap, carton, box))
    assert set(roles) == {"cream_cheese", "orange_juice"}
    np.testing.assert_allclose(roles["cream_cheese"].top, [0.591, -0.22, 0.018], atol=0.001)


def test_palm_moves_away_from_tall_neighbour():
    package = Package("cream_cheese", "box", np.array([0.61, -0.18, 0.035]), np.array([0.08, 0.04]))
    x, y, z = np.mgrid[-0.026:0.026:7j, -0.026:0.026:7j, 0.02:0.12:10j]
    obstacle = np.stack([x - 0.02, y + 0.082, z], axis=-1).reshape((-1, 3)) + package.top
    p, rotation, risk = _grasp(package, obstacle)
    assert risk == 0
    assert p[0] > package.top[0]
    assert rotation[0, 2] < 0


def test_curved_rim_avoidance_keeps_both_fingers_level():
    package = Package("cream_cheese", "box", np.array([0.6, 0.12, 0.008]), np.array([0.08, 0.041]))
    t = np.linspace(-np.pi, np.pi, 200)
    rim = np.stack([0.055 * np.cos(t) - 0.02, 0.055 * np.sin(t) - 0.125, 0 * t + 0.032], axis=-1)
    p, rotation, risk = _grasp(package, rim + package.top)
    assert risk == 0
    assert 0 < p[0] - package.top[0] < package.span[0] / 2
    assert rotation[0, 1] > 0.1
    assert rotation[2, 1] == pytest.approx(0.0)


def test_self_pixels_are_excluded_and_carton_shoulder_is_completed():
    tcp = np.array([0.45, 0.0, 0.26])
    wall = np.array([0.56, -0.1, 0.16])
    carton = Package("milk", "carton", wall, np.array([0.002, 0.052]))
    frame = SimpleNamespace(xyz=np.array([[tcp, wall, [0.45, 0.02, 0.12]]]))
    cloud = _obstacle_cloud(frame, tcp, {"milk": carton})
    assert np.all(cloud[:, 2] < 0.2)
    assert np.any(np.all(np.isclose(cloud, [0.45, 0.02, 0.12]), axis=1))
    assert np.any(np.all(np.isclose(cloud, wall - [0.026, 0.0, 0.022]), axis=1))


def test_observed_opening_and_lateral_offset_bound_release_height():
    broad = Package("basket", "bin", np.zeros(3), np.array([0.154, 0.166]))
    narrow = Package("basket", "bin", np.zeros(3), np.array([0.101, 0.12]))
    assert _landing("can", broad, np.zeros(2)) < 0
    assert _landing("can", narrow, np.zeros(2)) >= 0.015
    assert _landing("carton", broad, np.zeros(2)) == -0.013
    assert _landing("carton", narrow, np.zeros(2)) >= 0.015
    for sign in (-1.0, 1.0):
        assert _landing("can", broad, np.array([0.0, sign * 0.034])) >= 0.015


def test_measured_diagonal_separates_two_round_packages():
    basket = Package("basket", "bin", np.zeros(3), np.array([0.154, 0.166]))
    small = Package("basket", "bin", np.zeros(3), np.array([0.116, 0.116]))
    cans = [Package(n, "can", np.zeros(3), np.array([0.064, 0.068])) for n in ("soup", "sauce")]
    offset = _pair_offset(cans, basket)
    assert np.all(abs(offset) > 0.02)
    assert 2 * np.linalg.norm(offset) == pytest.approx(0.074)
    assert np.all(abs(offset) + 0.032 + 0.018 <= basket.span / 2)
    assert _pair_offset(cans, small) is None
    box = Package("butter", "box", np.zeros(3), np.array([0.075, 0.04]))
    np.testing.assert_allclose(_pair_offset([box, cans[0]], basket), [0.0, 0.034])


def test_carton_withdrawal_distinguishes_supported_from_suspended():
    wrist = np.array([0.6, 0.25, 0.32])
    y, z = np.mgrid[-0.026:0.026:25j, -0.11:-0.02:32j]
    side = np.stack([np.full_like(y, 0.026), y + 0.012, z], axis=2)
    R = np.diag([1.0, -1.0, -1.0])
    assert _raised_carton(SimpleNamespace(xyz=wrist + side), wrist, R) == pytest.approx(-0.012)
    assert _raised_carton(SimpleNamespace(xyz=wrist + side - [0, 0, 0.18]), wrist, R) is None


def test_recovery_stops_above_a_box_that_detaches_during_lowering():
    high = np.array([0.6, 0.25, 0.327])
    aim = np.array([0.6, 0.25, 0.129])
    R = np.diag([1.0, -1.0, -1.0])
    y, z = np.mgrid[-0.026:0.026:25j, -0.11:-0.02:32j]
    raised = high + np.stack([np.full_like(y, 0.026), y + 0.012, z], axis=2)
    seated = raised - [0.0, 0.0, 0.196]
    frames = iter([raised, seated, seated])
    moves = []

    def move(p, _orientation, **kwargs):
        bot.p = p.copy()
        moves.append(p)
        return True

    bot = SimpleNamespace(
        p=high.copy(),
        R=R,
        width=0.98,
        move=move,
        hold=lambda n: None,
        observe=lambda: SimpleNamespace(xyz=next(frames)),
        event=lambda *args, **kwargs: None,
    )
    assert _check_withdrawal(bot, aim, high, R)
    assert len(moves) == 2
    assert high[2] > moves[0][2] > aim[2] + 0.09
    np.testing.assert_allclose(moves[-1], high)


def test_recovery_issues_no_motion_for_an_empty_open_hand():
    high = np.array([0.6, 0.25, 0.327])
    R = np.diag([1.0, -1.0, -1.0])
    field = SimpleNamespace(xyz=np.zeros((8, 8, 3)))
    bot = SimpleNamespace(
        p=high, R=R, width=0.99, observe=lambda: field, event=lambda *args, **kwargs: None
    )
    assert _check_withdrawal(bot, np.array([0.6, 0.25, 0.129]), high, R)


def test_collapsing_jaw_stops_before_carry_or_release():
    events, moves = [], []

    def move(p, _orientation, **kwargs):
        moves.append(p)
        return True

    bot = SimpleNamespace(
        move=move,
        close=lambda n: 0.5,
        width=0.02,
        event=lambda name, **kwargs: events.append(name),
    )
    package = Package("milk", "carton", np.array([0.4, -0.2, 0.142]), np.array([0.002, 0.05]))
    assert not _transport(bot, package, np.array([0.6, 0.25, 0.14]), 0.005, np.empty((0, 3)))
    assert events[-1] == "lost_grasp"
    assert all(p[1] < 0 for p in moves)


@pytest.mark.parametrize("yaw", [0.0, 0.44, 1.5, 2.2])
def test_contacting_lids_need_two_independent_labels(yaw):
    from cap_harness.vericap.libero40.groceries import _touching_cans

    axis = np.array([np.cos(yaw), np.sin(yaw)])
    centers = [[0.5, 0.12] + side * 0.032 * axis for side in (-1, 1)]
    bundle = []
    for xy in centers:
        points, _ = _face(xy, 0.09, (0.064, 0.064), [0, 0, 0])
        bundle.append(points[np.linalg.norm(points[:, :, :2] - xy, axis=2) <= 0.0321])
    points = np.concatenate(bundle)
    colors = np.concatenate(
        [
            np.tile(rgb, (len(part), 1))
            for rgb, part in zip(([30, 45, 114], [38, 85, 33]), bundle, strict=True)
        ]
    )
    cans = _touching_cans(points, colors, 0.0)
    assert len(cans) == 2
    by_label = {c.name: c for c in cans}
    for name, xy in zip(("alphabet_soup", "tomato_sauce"), centers, strict=True):
        np.testing.assert_allclose(by_label[name].top[:2], xy, atol=0.002)
    assert _touching_cans(points, np.full_like(colors, (34, 58, 141)), 0.0) == ()


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_flat_package_touching_carton_base_with_no_grid_gap(sign):
    center = 0.52 + sign * 0.066
    cap = _face((0.52, -0.25), 0.14, (0.002, 0.052), [174, 132, 19])
    carton = _face((0.52, -0.25), 0.08, (0.052, 0.052), [174, 132, 19])
    box = _face((center, -0.225), 0.018, (0.08, 0.04), [40, 54, 96])
    roles = detect(_frame(carton, box, cap))
    assert set(roles) == {"cream_cheese", "orange_juice"}
    np.testing.assert_allclose(roles["cream_cheese"].top, [center, -0.225, 0.018], atol=0.003)


def test_face_on_carton_needs_grasp_width_and_vertical_extent():
    from cap_harness.vericap.programs.transfer_evidence import fit_tall_body
    y,z = np.mgrid[-.026:.026:32j,-.104:-.061:24j]
    part = Package("milk","carton",np.zeros(3),np.array([.002,.052]))
    face = SimpleNamespace(xyz=np.stack((0*y+.027,y,z),axis=2))
    assert fit_tall_body(face,part,np.zeros(3),"main",aperture=.053) is not None
    for width in (.0, .02, .07, None):
        assert fit_tall_body(face,part,np.zeros(3),"main",aperture=width) is None
    face.xyz[:,:,2] = -.08
    assert fit_tall_body(face,part,np.zeros(3),"main",aperture=.053) is None


def test_dark_full_surface_is_not_an_open_basket():
    top = _face((.6,.22),.14,(.153,.166),[146,51,66])
    assert "basket" not in detect(_frame(top))
