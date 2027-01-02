"""Public sensing tests. All arrays are procedural, with no held-out examples."""

import numpy as np
import pytest

from cap_harness.vericap.libero40 import groceries
from cap_harness.vericap.libero40.kitchen import cup_to_plate
from cap_harness.vericap.libero40.kitchen_book import caddy
from cap_harness.vericap.libero40.kitchen_common import pinch
from cap_harness.vericap.libero40.kitchen_oven import measure_oven
from cap_harness.vericap.libero40.kitchen_slide import carton_extent
from cap_harness.vericap.libero40.kitchen_vision import Circle, Scene, Unresolved, circle, plane
from cap_harness.vericap.libero40.motion import down
from cap_harness.vericap.libero40.vision import Frame


def plain_table():
    x, y = np.mgrid[0.2:0.8:0.001, -0.35:0.35:0.001]
    z = np.zeros_like(x) - 0.011
    rgb = np.full((*x.shape, 3), [130, 100, 70], dtype=np.uint8)
    return Frame(rgb, np.stack((x, y, z), axis=-1), np.ones_like(z))


def test_plane_ignores_clutter_and_circle_tracks_translated_rim():
    heights = np.r_[np.full(100, 0.035), np.linspace(-0.05, 0.28, 95)]
    assert plane(heights) == pytest.approx(0.035)
    t = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    centre, radius = circle(
        np.c_[0.09 * np.cos(t) + 0.31, 0.09 * np.sin(t) - 0.24, np.zeros_like(t)]
    )
    assert centre == pytest.approx([0.31, -0.24])
    assert radius == pytest.approx(0.09)


def test_cup_and_plate_are_not_selected_from_an_empty_surface():
    scene = Scene(plain_table())
    assert not scene.plates()
    assert not scene.mugs()
    for measure in (measure_oven, caddy, carton_extent):
        with pytest.raises(Unresolved):
            measure(scene)
    for getter in (scene.pudding, scene.stove, scene.rack, scene.bottle):
        with pytest.raises(Unresolved):
            getter()


def test_plate_order_and_floor_are_measured():
    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    for cx, cy in ((0.48, -0.21), (0.40, 0.18)):
        radius = np.hypot(x - cx, y - cy)
        interior = radius < 0.057
        ring = (radius < 0.065) & ~interior
        frame.rgb[ring] = [180, 120, 115]
        frame.rgb[interior] = [170, 170, 170]
        z[ring] += 0.015
        z[interior] += 0.008
    plates = Scene(frame).plates()
    assert len(plates) == 2
    assert plates[0].xy == pytest.approx([0.48, -0.21], abs=0.002)
    assert plates[1].xy == pytest.approx([0.40, 0.18], abs=0.002)
    assert plates[0].z == pytest.approx(-0.003)


def test_transferred_cup_preserves_rim_offset(monkeypatch):
    events = []

    def capture(bot, start, end, R, height):
        events.append((start, end, R, height))

    monkeypatch.setattr("cap_harness.vericap.libero40.kitchen.transfer", capture)
    mug = Circle(np.array([0.41, -0.13]), 0.117, 0.045)
    plate = Circle(np.array([0.48, -0.23]), 0.018, 0.063)
    cup_to_plate(None, mug, plate, 0.004, -1)
    start, end, R, height = events[0]
    assert end[:2] - start[:2] == pytest.approx(plate.xy - mug.xy)
    assert end[2] > start[2] + 0.013
    assert height > end[2]
    assert abs(R[1, 1]) == pytest.approx(1.0)


def test_empty_pinch_reopens_and_retreats():
    class Miss:
        width = 0.0

        def move(self, p, R, **kwargs):
            self.p = p
            return True

        def hold(self, _n):
            pass

        def close(self, _n):
            self.width = 0.027

        def event(self, *args, **kwargs):
            pass

        def open(self):
            self.width = 1.0

    bot = Miss()
    grip = np.array([0.43, -0.11, 0.09])
    with pytest.raises(Unresolved, match="empty grasp"):
        pinch(bot, grip, down())
    assert bot.width == 1.0
    assert bot.p[2] > grip[2] + 0.08


def test_coloured_lips_remain_distinct_from_tall_red_mug():
    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    for cy, colour in ((-0.21, [125, 126, 129]), (0.18, [179, 165, 67]), (0.0, [175, 50, 48])):
        ring = abs(np.hypot(x - 0.41, y - cy) - 0.048) < 0.003
        frame.rgb[ring] = colour
        z[ring] += 0.112
    cups = Scene(frame).mugs()
    assert set(cups) == {"white", "yellow"}
    assert cups["yellow"].xy == pytest.approx([0.41, 0.18], abs=0.002)
    assert cups["white"].xy == pytest.approx([0.41, -0.21], abs=0.002)


def test_rejects_ambiguous_same_colour_cups():
    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    for cy in (-0.21, 0.18):
        ring = abs(np.hypot(x - 0.41, y - cy) - 0.048) < 0.003
        frame.rgb[ring] = [125, 126, 129]
        z[ring] += 0.112
    with pytest.raises(Unresolved, match="ambiguous"):
        Scene(frame).mugs()


def test_knob_and_burner_frame_follow_a_visible_dial():
    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    dx, dy = x - 0.322, y + 0.172
    yaw = 0.33
    disk = np.hypot(dx, dy) < 0.044
    coil = np.hypot(dx - 0.152, dy) < 0.061
    bar = (abs(np.cos(yaw) * dx + np.sin(yaw) * dy) < 0.036) & (
        abs(-np.sin(yaw) * dx + np.cos(yaw) * dy) < 0.011
    )
    frame.rgb[disk | bar] = [22, 22, 22]
    frame.rgb[coil] = [246, 35, 40]
    z[disk] += 0.021
    z[bar] += 0.034
    z[coil] += 0.028
    scene = Scene(frame)
    stove = scene.stove()
    assert stove.dial[:2] == pytest.approx([0.322, -0.172], abs=0.002)
    assert stove.yaw == pytest.approx(yaw, abs=0.01)
    assert stove.burner == pytest.approx([0.474, -0.172, 0.017], abs=0.002)
    assert scene.lit(stove.burner)
    assert scene.turned_bar_yaw(stove) % np.pi == pytest.approx(yaw, abs=.01)
    opening = Frame(frame.rgb.copy(), frame.xyz.copy(), frame.depth.copy())
    z[coil & (x < .486)] += .12
    with pytest.raises(Unresolved):
        Scene(frame).stove()
    assert Scene(frame).stove(before_pull=opening).burner == pytest.approx(stove.burner)
    z[coil & (x >= .486)] += .12
    with pytest.raises(Unresolved):
        Scene(frame).stove(before_pull=opening)
    z[coil] -= .12
    frame.rgb[coil] = 115
    with pytest.raises(Unresolved, match="unlit"):
        Scene(frame).turned_bar_yaw(stove)
    assert not Scene(frame).lit(stove.burner)


def test_plate_interferes_only_with_a_low_drawer_crossing_its_rim():
    from cap_harness.vericap.programs.geometry import drawer_plate_clearance

    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    edge = abs(np.hypot(x - .51, y - .02) - .065) < .003
    frame.rgb[edge] = [180, 120, 115]
    z[edge] = .008
    panel = (abs(y + .114) < .0015) & (abs(x - .51) < .1)
    z[panel] = .004
    handle = np.array([.51, -.09, .038])
    roof = np.array([.51, -.2, .21])
    assert drawer_plate_clearance(Scene(frame), roof, handle, 1, .17) < 0
    assert drawer_plate_clearance(Scene(frame), roof, handle, 1, .05) is None
    z[panel] += .017
    assert drawer_plate_clearance(Scene(frame), roof, handle, 1, .17) > .01


def test_recover_slope_without_using_the_high_stop_block():
    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    wood = (abs(x - 0.4) < 0.129) & (abs(y + 0.225) < 0.06)
    stop = (abs(x - 0.4) < 0.01) & (abs(y + 0.28) < 0.01)
    z[wood] = 0.26 - 0.562 * (y[wood] + 0.225)
    z[stop] = 0.344
    frame.rgb[wood] = [140, 95, 75]
    rack = Scene(frame).rack()
    assert rack.slope == pytest.approx(-0.562, abs=0.004)
    assert rack.center == pytest.approx([0.4, -0.225, 0.26], abs=0.002)


def test_duplicate_bottle_requires_both_prior_contact_and_separate_bin(monkeypatch):
    base = np.array([.31, .12, .14])
    basket = groceries.Package("basket", "bin", np.array([.64, .21, .13]), np.array([.15, .15]))
    bottle = groceries.Package("ketchup", "bottle", base.copy(), np.array([.03, .03]))
    other = groceries.Package("ketchup", "bottle", basket.top.copy(), bottle.span)
    monkeypatch.setattr(groceries, "_classified", lambda _: {"ketchup": [other, bottle]})
    assert groceries.detect(None) == {}
    assert groceries.stationary_bottle(None, "ketchup", base, basket) is bottle
    assert groceries.stationary_bottle(None, "ketchup", base + [.01, 0., 0.], basket) is None
    other.top[:] = base
    assert groceries.stationary_bottle(None, "ketchup", base, basket) is None


def test_book_and_inner_walls_determine_rear_bay_pose():
    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    # Synthetic planar top of an upright narrow book.
    angle = np.deg2rad(32.0)
    dx, dy = x - 0.56, y - 0.14
    book = (abs(dx * np.cos(angle) + dy * np.sin(angle)) < 0.015) & (
        abs(-dx * np.sin(angle) + dy * np.cos(angle)) < 0.056
    )
    z[book] += 0.14
    # Caddy has a tall rim and two interior partitions around its central third.
    rear = (abs(x - 0.286) < 0.004) & (abs(y + 0.14) < 0.205)
    sides = (abs(abs(y + 0.14) - 0.068) < 0.004) & (abs(x - 0.35) < 0.066)
    sides |= (abs(abs(y + 0.14) - 0.202) < 0.004) & (abs(x - 0.35) < 0.066)
    front = (abs(x - 0.354) < 0.004) & (abs(y + 0.14) < 0.064)
    frame.rgb[rear | sides | front] = [44, 34, 30]
    z[rear | sides] += 0.173
    z[front] += 0.108
    measured = caddy(Scene(frame))
    assert measured.bay[:2] == pytest.approx([0.32, -0.14], abs=0.002)
    assert measured.book[:2] == pytest.approx([0.56, 0.14], abs=0.002)
    assert measured.jaw == pytest.approx(angle, abs=0.01)
    assert measured.divider == pytest.approx(0.097)
    assert 0.012 < measured.clearance < 0.022


def test_plate_clearance_uses_visible_carton_far_edge():
    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    package = (abs(x - 0.6) < 0.04) & (abs(y - 0.1) < 0.02)
    frame.rgb[package] = [20, 35, 94]
    z[package] += 0.018
    assert carton_extent(Scene(frame)) == pytest.approx([0.64, 0.12], abs=0.002)


def test_closure_reacquires_the_moved_door_edge():
    from cap_harness.vericap.libero40.kitchen_oven import Oven, close_door

    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    hinge = np.array([0.50, 0.23])
    top = 0.193
    # The panel swung farther open during insertion. The goal is formed
    # from its updated RGB-D edge, independent of the original opening.
    actual = -2.07
    dx, dy = x - hinge[0], y - hinge[1]
    along = np.cos(actual) * dx + np.sin(actual) * dy
    normal = -np.sin(actual) * dx + np.cos(actual) * dy
    arc = (along > 0.0) & (along < 0.216) & (abs(normal) < 0.01)
    frame.rgb[arc] = [38, 38, 38]
    z[arc] = top
    oven = Oven(np.array([0.6, 0.35, 0.03]), hinge, hinge + [0.0, -0.22], top)

    class Arm:
        def __init__(self):
            self.trajectory = []

        def observe(self):
            return frame

        def close(self):
            pass

        def open(self):
            pass

        def hold(self, ticks):
            pass

        def move(self, p, _rotation, **kwargs):
            self.trajectory.append(p)
            self.p = p
            return True

        def event(self, name, **values):
            self.angle = values["angle"]

    bot = Arm()
    close_door(bot, oven)
    assert bot.angle == pytest.approx(actual, abs=0.01)
    rotations = [np.arctan2(*(v[:2] - hinge)[::-1]) for v in bot.trajectory[1:-2]]
    assert np.all(np.diff(rotations) > 0)
    assert rotations[0] < actual
    assert abs(rotations[-1]) < 0.05


def test_approach_adapts_to_cabinet_clearance_without_leaving_dish():
    from cap_harness.vericap.libero40.kitchen_slide import clear_near_edge

    frame = plain_table()
    plate = Circle(np.array([0.7, -0.035]), -0.004, 0.064)
    with pytest.raises(Unresolved, match="approach clearance"):
        clear_near_edge(Scene(frame), plate)
    frame.xyz[450:600, 80:225, 2] = 0.15
    y, front = clear_near_edge(Scene(frame), plate)
    assert y > plate.xy[1] and y - front == pytest.approx(0.103)
    frame.xyz[450:600, 80:236, 2] = 0.15
    y, _ = clear_near_edge(Scene(frame), plate)
    assert y <= plate.xy[1] + plate.radius - 0.046


@pytest.mark.parametrize("shift", [(0.0, 0.0), (0.012, -0.006)])
def test_open_oven_tracks_translation_and_a_partially_hidden_door(shift):
    from cap_harness.vericap.libero40.kitchen_oven import door_angle

    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    dx = x - (0.466 + shift[0])
    dy = y - (0.246 + shift[1])
    roof = (dx > 0) & (dx < 0.306) & (dy > 0)
    frame.rgb[roof] = [66, 66, 66]
    z[roof] = 0.195
    shelf = (dx > 0.065) & (dx < 0.202) & (dy > 0.024) & (dy < 0.064)
    frame.rgb[shelf] = [90, 90, 90]
    z[shelf] = 0.032
    angle = -1.82
    door = np.abs(-dx * np.sin(angle) + dy * np.cos(angle)) < 0.006
    door &= (dy < -0.018) & (dy > -0.218)
    frame.rgb[door] = [25, 25, 25]
    z[door] = 0.195
    oven = measure_oven(Scene(frame))
    assert oven.shelf[:2] == pytest.approx(np.array([0.590, 0.353]) + shift, abs=0.003)
    assert oven.shelf[2] == pytest.approx(0.032)
    # After transfer the camera only sees a lower strip of the dark panel.
    z[door] = 0.082
    assert door_angle(Scene(frame), oven) == pytest.approx(angle, abs=0.02)


def test_rolling_reference_keeps_the_same_pivot_on_translated_surfaces():
    from cap_harness.vericap.libero40.kitchen_oven import handle_arc

    start = np.array([0.612, 0.260, 0.043])
    depth, rise = 0.094, 0.014
    angles = [0.0, 9.0, 18.0, 27.0, 36.0, 44.0]
    path = handle_arc(start, depth, rise, angles)
    pivot = start + [0.0, depth, -rise]
    distance = np.linalg.norm(path - pivot, axis=1)
    np.testing.assert_allclose(distance, np.hypot(depth, rise))
    assert path[0] == pytest.approx(start)
    assert (np.diff(path[:, 1:3], axis=0) > 0).all()
    shift = np.array([0.013, -0.012, 0.008])
    np.testing.assert_allclose(handle_arc(start + shift, depth, rise, angles), path + shift)


def test_under_handle_lift_requires_a_visible_exposed_bar():
    from cap_harness.vericap.libero40.kitchen_oven import exposed_handle

    frame = plain_table()
    x, y, z = frame.xyz.transpose(2, 0, 1)
    base = np.array([0.616, 0.269, 0.104])
    floor = 0.032
    band = (abs(x - base[0]) < 0.007) & (abs(y - base[1]) < 0.020)
    frame.rgb[band] = [174, 145, 52]
    z[band] = 0.09 + (y[band] - base[1]) * 1.6
    lo, hi = exposed_handle(Scene(frame), base, floor)
    np.testing.assert_allclose((lo[:2] + hi[:2]) / 2, base[:2], atol=0.001)
    z[band] -= 0.014
    with pytest.raises(Unresolved, match="not clear"):
        exposed_handle(Scene(frame), base, floor)
    frame.rgb[band] = [85, 85, 85]
    with pytest.raises(Unresolved, match="obscured"):
        exposed_handle(Scene(frame), base, floor)


def test_contact_stops_assistance_and_retracts_with_fingers_together():
    from cap_harness.vericap.libero40.kitchen_oven import Oven, raise_handle

    class Arm:
        def __init__(self):
            self.moves = []
            self.closed = False
            self.at_contact = False

        def move(self, target, R, speed=0.012, **kwargs):
            self.moves.append((target, self.closed))
            if speed < 0.002:
                self.at_contact = True
                return False
            self.p = np.array(target)
            return True

        def close(self, ticks):
            self.closed = True

        def open(self):
            self.closed = False

        def hold(self, ticks):
            pass

        def event(self, name, **fields):
            pass

    arm = Arm()
    oven = Oven(
        np.array([0.61, 0.35, 0.032]), np.array([0.46, 0.25]), np.array([0.42, 0.023]), 0.195
    )
    raise_handle(arm, oven, np.array([0.61, 0.28, 0.101]), down())
    assert arm.at_contact and not arm.closed
    assert len(arm.moves) == 6
    assert all(closed for _, closed in arm.moves)
    assert arm.moves[-2][0][1] < arm.moves[-3][0][1]
    assert arm.moves[-1][0][2] > oven.top
