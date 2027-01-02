"""Synthetic public RGB-D checks for the control-time protection gate."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cap_harness.vericap.programs.semantics import EntityRef, GoalSpec, ProgramPlan
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5

ROLE = "white_mug"
WRIST = "robot0_eye_in_hand"


def frame(*, hidden=False, shift=0.0, wrist=False):
    """Table and three cup wall rings. Occlusion shortens each ray by 25%."""
    origin = np.array([0.5, -0.5, 1.0]) if not wrist else np.array([0.65, 0.0, 0.3])
    xyz = np.zeros((8, 128, 3))
    xyz[..., 0] = 0.5
    rgb = np.zeros_like(xyz, dtype=np.uint8)
    if not wrist:
        angle = np.linspace(0, 2 * np.pi, xyz.shape[1], endpoint=False)
        xyz[:3, :, 0] += 0.045 * np.cos(angle) + shift
        xyz[:3, :, 1] = 0.045 * np.sin(angle)
        xyz[:3, :, 2] = np.array([0.04, 0.08, 0.12])[:, None]
        if hidden:
            xyz[:3] = origin + 0.75 * (xyz[:3] - origin)
        else:
            rgb[:3] = 200
    return SimpleNamespace(xyz=xyz, rgb=rgb, camera_origin=origin, depth=origin[2] - xyz[..., 2])


@pytest.mark.parametrize("change", ["close", "tilt"])
@pytest.mark.parametrize("reread", ["hidden", "matched", "displaced"])
def test_occluded_neighbor_at_transition(change, reread):
    opening = frame()
    hidden = frame(hidden=True)
    second = {"hidden": hidden, "matched": opening, "displaced": frame(shift=0.03)}[reread]
    events, reads = [], []

    def observe(camera="agentview"):
        reads.append((bot.steps, camera))
        if camera == WRIST:
            return frame(wrist=True)
        return second if reads.count((2, "agentview")) == 2 else hidden

    bot = SimpleNamespace(
        p=np.array([0.65, 0.0, 0.12]), R=np.diag([1.0, -1.0, -1.0]),
        q=np.array([0, -0.5, 0, -2, 0, 1.5, 0.8]), grip=1.0, steps=0, observe=observe,
        event=lambda name, **kw: events.append((name, kw)),
    )
    goal = GoalSpec("close", EntityRef("microwave"))
    solver = SolverV5(bot, ProgramPlan("fixture", (goal,), False), opening)
    solver._bind_stationary_mugs()
    solver._payload_radius = 0.09
    assert solver.stationary_mugs == (ROLE,)
    assert solver.cup_profiles[ROLE].foreground(hidden)
    gap = np.linalg.norm(bot.p[:2] - solver.protected_baselines[ROLE][:2])
    assert gap < solver.cup_profiles[ROLE].radius + 0.042 + solver._payload_radius

    bot.steps = 1
    solver.monitor_control()
    assert solver.masked_neighbors == {ROLE}
    assert next(e["body_margin_m"] for name, e in events if name == "occlusion_clearance") > 0
    assert reads == [(1, "agentview"), (1, "agentview"), (1, WRIST)]

    bot.steps = 2
    if change == "close":
        bot.grip = 0.0
    else:
        bot.R = Rotation.from_euler("x", 15, degrees=True).as_matrix() @ bot.R
    if reread == "matched":
        solver.monitor_control()
        assert not solver.masked_neighbors and not solver.protection_gap and not solver.protection_losses
        status = "ok"
    else:
        with pytest.raises(SolverBlocked) as exc:
            solver.monitor_control()
        if reread == "hidden":
            assert exc.value.category == "insufficient_evidence"
            assert solver.protection_gap == (ROLE, 2)
            assert solver.recovery_barrier() == "protection_unverified"
            status = "unknown"
        else:
            assert exc.value.category == "protection_violated"
            assert solver.protection_losses == {ROLE: 2}
            assert solver.recovery_barrier() == "protection_lost"
            status = "violated"
        with pytest.raises(SolverBlocked, match="unresolved protection history"):
            solver.monitor_control()

    assert reads[3:] == [(2, "agentview")] * 2 + ([(2, WRIST)] if reread == "hidden" else [])
    checks = [(e["observed_at"], e["status"]) for name, e in events if name == "protection_check"]
    assert checks == [(1, "occluded"), (2, status)]
