from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.programs.calibration import follow_transfer, pick_place_plan
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.insertion import Insertion
from cap_harness.vericap.programs.semantics import rule_baseline_v5, verify_program
from cap_harness.vericap.programs.skills import default_skill_registry
from cap_harness.vericap.programs.solver_v5 import _upright_box_end


def test_socket_instruction_requires_guide_and_not_flat_surface():
    task = "Put the red block in the square socket"
    code = rule_baseline_v5(task)
    assert code == 'place("red_block", "square_socket")'
    cap = libero_panda_capability()
    registry = default_skill_registry()
    assert not verify_program(code, task, capability=cap, skill_checker=registry).ok_to_execute
    cap = replace(cap, supported_primitives=cap.supported_primitives + ("axial_guide",))
    assert verify_program(code, task, capability=cap, skill_checker=registry).ok_to_execute
    assert not verify_program(code.replace("square_socket", "target_zone"), task).ok_to_execute


def test_lost_load_blocks_entry_and_release():
    holds = []
    bot = SimpleNamespace(
        drive=lambda *a, **kw: None,
        hold_arm=lambda **kw: holds.append(kw["grip0"]),
        aperture=lambda i: 0.0,
        tcp=lambda i: np.array([0.0, 0.0, 0.145]),
        event=lambda *a, **kw: None,
    )
    assert not follow_transfer(bot, pick_place_plan([0, 0, 0.025], [0, 0.2, 0.025]))
    assert holds == [0.0]


def test_cavity_withdrawal_keeps_fingers_parallel_to_handle_until_clear():
    eye = np.eye(3)
    move = Insertion(
        "handle",
        np.zeros(3),
        eye,
        np.zeros(3),
        np.array([-0.06, -0.15, 0.025]),
        np.zeros(3),
        eye,
        0.09,
        0.01,
        0.003,
        None,
    )
    assert np.allclose(move._escape()[0], [0.0, -0.06, 0.0])
    assert np.array_equal(move._escape()[-1], move.entry)
    assert np.allclose(move._cavity_points()[-2], [0.0, 0.0, 0.025])


@pytest.mark.parametrize(
    "height,color,width,expected",
    [
        (0.083, 60, 0.02, True),
        (0.06, 60, 0.02, False),
        (0.083, 180, 0.02, False),
        (0.083, 60, 0.04, False),
    ],
)
def test_box_witness_demands_height_end_shape_and_color(height, color, width, expected):
    def patch(z, xspan, yspan, red):
        x, y = np.mgrid[-0.5:0.5:24j, -0.5:0.5:16j]
        xyz = np.stack((x * xspan, y * yspan, np.full_like(x, z)), axis=2)
        return SimpleNamespace(xyz=xyz, rgb=np.full_like(xyz, [red, 70, 80]))

    part = SimpleNamespace(top=np.array([0.0, 0.0, 0.02]), span=np.array([0.088, 0.044]))
    assert (
        _upright_box_end(
            patch(0.02, 0.088, 0.044, 60),
            patch(height, width, 0.044, color),
            part,
            np.zeros(3),
            -0.005,
            0.02,
        )
        is expected
    )


def test_guide_requires_four_independent_edges():
    from cap_harness.vericap.programs.calibration import measure_guide

    v, u = np.mgrid[-50:51, -50:51]
    edge = np.maximum(abs(v), abs(u))
    rgb = np.zeros((*v.shape, 3), dtype=np.uint8)
    rgb[(edge >= 33) & (edge <= 38)] = [10, 20, 240]
    frame = SimpleNamespace(
        rgb=rgb,
        depth=np.ones(v.shape),
        K=np.array([[1000, 0, 50.5], [0, 1000, 50.5], [0, 0, 1.0]]),
        T=np.eye(4),
    )
    frame.T[:3, 3] = [0.013, 0.0, -0.986]
    result = measure_guide(frame, np.zeros(3))
    assert np.allclose(result["center"], [0.013, 0.0]) and result["half"] == pytest.approx(0.0325)
    frame.rgb[:, 83:] = 0
    assert measure_guide(frame, np.zeros(3)) is None


def test_ambiguous_handle_does_not_default_to_negative_side():
    from cap_harness.vericap.libero40.kitchen_vision import Unresolved
    from cap_harness.vericap.programs.insertion import _measure_handle_y_sign

    frame = SimpleNamespace(xyz=np.zeros((40, 40, 3)), z=np.zeros((40, 40)), table=0.0)
    with pytest.raises(Unresolved):
        _measure_handle_y_sign(frame, SimpleNamespace(xy=np.zeros(2), radius=0.04, z=0.10))
