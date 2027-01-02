"""Only the protected low-box side route is unqualified."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cap_harness.vericap.programs import solver_v5 as solver
from cap_harness.vericap.programs.recovery_policy import RecoveryLayer, select_recovery_decision


class Continued(Exception):
    """Next ordinary planner, without a robot channel."""


def evaluate(monkeypatch, target="plate", *, method="tilted", mode="cond", kind="box",
             intersects=True, low=True, recovery=False):
    part = NS(top=np.array([.4, .2, .024]), span=np.array([.08, .04]), kind=kind)
    aim = np.array([.48, .0, .006])
    goal = NS(subject=NS(role="parcel"), target=NS(role=target, label=target))
    subject = NS(bot=NS(p=np.zeros(3), event=lambda *_a, **_kw: None),
                 _detect_packages_with_retry=lambda *_: {"parcel": part},
                 _resolve_flat_receiver=lambda *_: (aim,.09), frame=object(), capability=object(),
                 bottle_profile=NS(origin=np.array([1., 0., .8])), landing_mode=mode, measure=lambda *_: None,
                 goal=NS(is_recovery=recovery))
    monkeypatch.setattr(solver, "Scene", lambda frame: NS(table=0.))
    monkeypatch.setattr(solver.BoxPinch, "bind", lambda *args: object() if low else None)
    monkeypatch.setattr(solver, "sightline_side", lambda *_: np.array([0., 1.]) if intersects else None)
    monkeypatch.setattr(solver, "side_landing", lambda *args: aim)
    def next_step(*_):
        raise Continued
    monkeypatch.setattr(solver.groceries, "_obstacle_cloud", next_step)
    solver.SolverV5._execute_surface_or_cavity_package(subject, goal, ("flat_surface",), grasp_method=method)


@pytest.mark.parametrize("target", ["left_plate","plate","right_plate"])
@pytest.mark.parametrize("mode", ["cond","fixed90","source"])
def test_no_unqualified_source_motion_or_fallback(monkeypatch, target, mode):
    with pytest.raises(solver.SolverBlocked, match="qualified end grasp") as caught:
        evaluate(monkeypatch,target,mode=mode,recovery=mode!="cond")
    exc = caught.value
    assert exc.category=="capability_missing" and exc.evidence["recoverable"] is False
    decision=select_recovery_decision(
        reason=str(exc),category=exc.category,barrier=None,recoverable=exc.evidence["recoverable"],
        digest=exc.digest,seen_digests=set(),steps_before=5,steps_now=5,remaining_ticks=2195,
        has_alternative_candidate=True,allow_model_recovery=True,author_channel_available=True)
    assert decision.layer is RecoveryLayer.SAFE_STOP


@pytest.mark.parametrize("shift",[dict(method="top"),dict(kind="can"),dict(target="cabinet_top"),
                                  dict(intersects=False),dict(low=False)])
def test_adjacent_supported_inputs_continue_to_planning(monkeypatch,shift):
    with pytest.raises(Continued):
        evaluate(monkeypatch,**shift)
