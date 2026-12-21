from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.validation.evaluators.development import _inventory, _order, _support
from cap_harness.vericap.libero40.groceries import Package
from cap_harness.vericap.programs.insertion import Insertion
from cap_harness.vericap.programs.semantics import verify_program
from cap_harness.vericap.programs.transfer_evidence import (
    fit_box,
    fit_tall_body,
    rim_at_capture,
    separate_observations,
    transfer_sweep,
)


def test_no_support_requires_explicit_nonapplicability():
    record = dict(support_audit={}, contact_paths=[])
    assert _support(record, dict(support=[], not_applicable=[])) is None
    decl = dict(support=[], not_applicable=["support"])
    assert _support(record, decl) == "not_applicable"
    assert _support({}, decl) is None
    assert _support(dict(record, support_audit={"x": {}}), decl) is None


def test_order_is_not_implied_by_terminal_success():
    predicates = [["in", item, "bin"] for item in ("a", "b")]
    decl = dict(
        window_ticks=10,
        native_goal=predicates,
        released=["a", "b"],
        protect={
            k: dict(predicate=p, stage=dict(released=p[1], supported=True))
            for k, p in zip(("first", "second"), predicates, strict=True)
        },
    )
    obligations = dict(
        window=10, count=2, release=["a", "b"], order=["first", "second"], native_goal=predicates
    )
    for t, ok in ((1, False), (2, False), (None, None), (3, True)):
        proof = _order(obligations, decl, dict(first=dict(start=2), second=dict(start=t)))
        assert proof["satisfied"] is ok
    with pytest.raises(ValueError, match="registration"):
        _order(dict(obligations, count=1), decl, {})


def test_missing_bystander_and_short_joint_trace_cannot_pass():
    decl = dict(released=[], support=[], protect={})
    bindings = dict(
        free_objects=[dict(instance="cookies_1", qpos_start=0)],
        joints={"cookies_1_joint0": "[REDACTED]", "door": 7},
    )
    receipt = dict(
        bystander_audit=dict(samples=2, expected=2, intact=True, objects=[]),
        fixture_audit=[dict(joint="door", index=7, complete=True, samples=[0.0])],
    )
    assert _inventory(receipt, bindings, decl, 2) == (None, False)
    receipt["fixture_audit"][0]["samples"].append(0.0)
    receipt["bystander_audit"]["objects"].append(
        dict(
            instance="cookies_1",
            declared=False,
            max_m=0.021,
            max_rad=0.0,
            first_lost=1,
            first_missing=None,
        )
    )
    with pytest.raises(ValueError, match="conflicts"):
        _inventory(receipt, bindings, decl, 2)


def test_fit_box_uses_measured_both_ends_or_vertical_end_face():
    part = SimpleNamespace(span=np.array([0.08, 0.04]))
    x, y = np.mgrid[-0.04:0.04:64j, -0.02:0.02:32j]
    pts = np.stack((x + 0.004, y, x * 0), axis=2)
    fit = fit_box(SimpleNamespace(xyz=pts), part, np.zeros(3), np.zeros(3), "base")
    assert fit.offset[0] == pytest.approx(0.004, abs=0.0005)
    assert fit.correction()[0] < -0.003
    end = np.stack((x * 0 + 0.041, y, x / 4 - 0.011), axis=2)
    fit = fit_box(SimpleNamespace(xyz=end), part, np.zeros(3), np.array([0.024, 0, 0]), "wrist")
    assert fit.offset[0] == pytest.approx(0.001)
    end[:, :, 2] = 0.0
    assert (
        fit_box(SimpleNamespace(xyz=end), part, np.zeros(3), np.array([0.024, 0, 0]), "wrist")
        is None
    )


def test_carton_body_is_wider_than_its_seam():
    y, z = np.mgrid[-0.025:0.025:32j, -0.10:-0.061:20j]
    face = np.stack((0 * y + 0.026, y, z), axis=2)
    side = np.stack((y, 0.025 + y * 0, z), axis=2)
    p = SimpleNamespace(kind="carton", span=np.array([0.001, 0.050]))
    a = fit_tall_body(SimpleNamespace(xyz=np.vstack((face, side))), p, np.zeros(3), "base")
    assert a is not None and abs(a.offset[0]) < 0.005
    assert fit_tall_body(SimpleNamespace(xyz=side), p, np.zeros(3), "base") is None


def test_rim_rebinding_and_distinct_occupancy():
    old = Package("basket", "bin", np.zeros(3), np.array([0.16, 0.16]))
    x, y = np.mgrid[-0.08:0.08:100j, -0.08:0.08:100j]
    ring = np.stack((x + 0.003, y - 0.002, x * 0), axis=2)[np.maximum(abs(x), abs(y)) > 0.078]
    got = rim_at_capture(SimpleNamespace(xyz=ring), old)
    assert np.allclose(got.top, [0.003, -0.002, 0.0], atol=0.001)
    assert rim_at_capture(SimpleNamespace(xyz=ring[2:13]), old) is None
    ext = np.array([0.03, 0.02])
    assert not separate_observations(np.array([0.01, 0.005]), ext, [(np.zeros(2), ext)])
    assert separate_observations(np.array([0.0, 0.058]), ext, [(np.zeros(2), ext)])


def test_loaded_sweep_includes_transit_and_open_finger_clearance():
    start, high, aim = np.array([[0.0, 0.0, 0.25], [0.5, 0.0, 0.25], [0.5, 0.0, 0.12]])
    pts = np.array([[0.25, 0, 0.21], [0.5, 0.05, 0.125]])
    result = transfer_sweep(
        pts,
        start,
        high,
        aim,
        np.diag([1.0, -1.0, -1.0]),
        [0.036, 0.108, 0.09],
        payload=[0.02, 0.02, 0.07],
        offset=np.zeros(3),
        error_m=0.001,
    )
    assert result[0]["load"] == 1 and result[-1]["fingers"] == 1
    assert (
        transfer_sweep(
            [],
            start,
            high,
            aim,
            np.eye(3),
            [0.036, 0.108, 0.09],
            payload=[0.02, 0.02, 0.07],
            offset=np.zeros(3),
            error_m=0.001,
        )
        is None
    )


def test_measured_offset_reaches_handle_entry_and_exit(monkeypatch):
    from cap_harness.vericap.programs import insertion

    eye = np.eye(3)
    move = Insertion(
        "handle",
        np.zeros(3),
        eye,
        np.zeros(3),
        np.array([0.0, 0.1, 0.1]),
        np.array([0.0, 0.25, 0.08]),
        eye,
        0.1,
        0.01,
        0.01,
        None,
    )
    path = SimpleNamespace(ticks=20)
    path.extend = lambda *a: path
    monkeypatch.setattr(insertion.Route, "start", lambda _: SimpleNamespace(extend=lambda *a: path))
    bot = SimpleNamespace(limit=200, steps=1, event=lambda *a, **kw: None)
    updated = move.refit(bot, np.array([0.004, -0.003, 0.0]))
    assert np.allclose(updated._escape()[0] - move._escape()[0], [-0.004, 0.003, 0.0])
    assert np.allclose(updated.entry - move.entry, updated.release - move.release)
    with pytest.raises(insertion.Unresolved):
        move.refit(bot, np.array([np.nan, 0.0, 0.0]))


@pytest.mark.parametrize(
    "code,instruction",
    [
        (
            'close("microwave")\nput_in("white_mug","microwave")',
            "put the white mug in the microwave and close it",
        ),
        (
            'put_in("bowl","top_drawer")\nopen("top_drawer")',
            "open the top drawer and put the bowl in it",
        ),
    ],
)
def test_implicit_causal_order_is_checked_without_then(code, instruction):
    result = verify_program(code, instruction)
    assert not result.ok_to_execute and result.order_errors
