"""Offline rim planning checks using synthetic visible obstacles."""

from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.libero40 import bowls, motion
from cap_harness.vericap.libero40.bowls_vision import Rim
from cap_harness.vericap.programs.semantics import compile_program
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5
from cap_harness.vericap.programs.transfer_evidence import transfer_sweep


def _solver(points):
    q = np.array([0., -.16, 0., -2.44, 0., 2.22, .785])
    p, rotation, _ = motion.kinematics(q)
    log = []
    bot = SimpleNamespace(p=p, R=rotation, q=q, steps=5, limit=2200,
                          event=lambda name, **kw: log.append((name, kw)))
    frame = SimpleNamespace(xyz=np.asarray(points).reshape(-1, 1, 3))
    plan = compile_program('place("bowl", "plate")', "put the bowl on the plate")
    return SolverV5(bot, plan, frame), log


def test_crossing_keeps_slip_clearance_and_respects_budget():
    points = np.array([[.54, .01, .207]])
    solver, log = _solver(points)
    rim = Rim(np.array([.54, -.17, .04]), np.array([0., 0., 1.]), .055)
    plate = np.array([.54, .17, .001])
    target = plate + [0., 0., .006]

    class Planned(Exception):
        pass

    def stop_at_approach(*args, **kwargs):
        raise Planned

    solver.bot.move = stop_at_approach
    with pytest.raises(Planned):
        solver._rim_transfer_v5(rim, target, plate=plate)
    plan = next(kw for name, kw in log if name == "rim_plan")
    grip, release = plan["grip"], plan["release"]
    shift = np.array([.006, 0., -.013])
    yaw = np.arctan2(*(grip[:2] - rim.center[:2])[::-1])

    def hits(height):
        return transfer_sweep(
            points, np.r_[grip[:2], height - .002], np.r_[release[:2] - shift[:2], height],
            release, motion.down(yaw % np.pi), solver.capability.tool_envelope_m,
            payload=np.array([rim.radius, rim.radius, .051]), offset=rim.center - grip + shift,
            error_m=.003, transit_only=True,
        )[0]["load"]

    assert hits(.225) > 0 and hits(plan["high"]) == 0
    solver.bot.limit = solver.bot.steps + 1
    with pytest.raises(SolverBlocked):
        solver._rim_transfer_v5(rim, target, plate=plate)
    assert any(name == "rim_preflight" and kw["rejection"] == "budget" for name, kw in log)


@pytest.mark.parametrize("gap", [True, False])
def test_drawer_extraction_requires_an_open_finger_corridor(gap):
    rim = Rim(np.array([.56, -.16, .20]), np.array([0., 0., 1.]), .055)
    target = np.array([.56, .15, .007])
    angles = np.arange(-180, 180)
    if gap:
        angles = angles[abs(angles - 65) > 14]
    arc = np.deg2rad(angles)
    wall = rim.center + np.column_stack((.09 * np.cos(arc), .09 * np.sin(arc),
                                         np.full_like(arc, .014)))
    solver, _ = _solver(wall)
    plan = bowls._plan(solver.bot, solver.frame, rim, target, transit_floor=.344,
                       drawer_exit=np.array([0., .016, 0.]))
    if not gap:
        assert plan is None
        return
    assert plan is not None and plan.risk == 0
    assert bowls._rail_clear(wall, plan.grip, plan.approach, plan.R)
    np.testing.assert_allclose(plan.release[:2] - plan.grip[:2], target[:2] - rim.center[:2])
