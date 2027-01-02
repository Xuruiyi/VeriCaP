"""Same-frame drawer monitoring when a passing payload nearly touches the pull in RGB."""

from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5


def drawer_view(*, shift=0.0, neighbor=None, hidden=False):
    rgb = np.zeros((21, 100, 3), dtype=np.uint8)
    xyz = np.zeros_like(rgb, dtype=float)

    def surface(row, column, width, y, x=0.55):
        patch = np.s_[row:row + 10, column:column + width]
        rgb[patch] = 80
        xyz[patch][..., 0] = x + np.arange(width) * 0.0015
        xyz[patch][..., 1] = y
        xyz[patch][..., 2] = np.linspace(0.173, 0.185, 10)[:, None]

    if not hidden:
        surface(0, 0, 60, shift)
    if neighbor == "load":
        surface(0, 61, 35, 0.01, x=0.64)
    if neighbor == "pull":
        surface(11, 0, 60, 0.01, x=0.585)
    return Frame(rgb, xyz, np.ones(rgb.shape[:2]))


@pytest.mark.parametrize(
    ("change", "status"),
    [
        (dict(neighbor="load", shift=0.003), "ok"),
        (dict(neighbor="load", shift=0.009), "violated"),
        (dict(neighbor="load", hidden=True), "unknown"),
        (dict(neighbor="pull"), "unknown"),
    ],
)
def test_protection_uses_current_pull_and_rejects_loss_or_ambiguity(change, status):
    events = []
    current = drawer_view(**change)
    bot = SimpleNamespace(
        steps=0, p=np.zeros(3), R=np.eye(3), observe=lambda: current,
        event=lambda name, **kw: events.append((name, kw)),
    )
    text = "put the bowl in the top drawer on the plate"
    solver = SolverV5(bot, compile_program(rule_baseline_v5(text), text), drawer_view())
    baseline = solver.protected_baselines["top_drawer"].copy()
    bot.steps = 1
    if status == "ok":
        solver.monitor_control()
    else:
        with pytest.raises(SolverBlocked):
            solver.monitor_control()
        assert solver.recovery_barrier() == (
            "protection_lost" if status == "violated" else "protection_unverified"
        )
    check, = [fields for name, fields in events if name == "protection_check"]
    assert check["status"] == status and check["observed_at"] == bot.steps
    if status != "unknown":
        assert check["displacement_3d_m"] == pytest.approx(change["shift"])
    np.testing.assert_array_equal(solver.protected_baselines["top_drawer"], baseline)
