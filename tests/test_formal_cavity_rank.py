"""Public, synthetic arm-identity checks with no motion or access to the ranking panel."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from cap_harness.vericap.programs import carried_planner as planner
from cap_harness.vericap.programs import insertion, solver_v5


@pytest.mark.parametrize("mode", planner.RANKING_MODES)
def test_solver_forwards_registered_mode_before_cavity_grasp(monkeypatch, mode):
    cup = NS(z=0.1)
    frame = NS(xyz=np.zeros((2, 3)), room=slice(None), table=0.0)
    goal = NS(subject=NS(role="mug"))
    robot = NS()
    solver = NS(bot=robot, frame=frame, ranking_mode=mode, capability=object(),
                _bind_mug_by_role=lambda *_: ("yellow", cup),
                _detect_mugs_all_colors=lambda *_: {"yellow": cup})
    candidate = NS(primary_goal=goal, successor_constraints={"reserve_closure": True})
    monkeypatch.setattr(solver_v5, "Scene", lambda x: x)
    monkeypatch.setattr(solver_v5.door, "measure_oven", lambda *_: object())
    monkeypatch.setattr(solver_v5.door, "door_angle", lambda *_: -2.1)
    monkeypatch.setattr(solver_v5, "handle_insertion", lambda *_, **kw: object())

    def check(*args, **kw):
        assert args[0] is robot and args[-1] == 600
        assert kw == {"capability": solver.capability, "ranking_mode": mode}
        raise StopIteration

    monkeypatch.setattr(solver_v5, "fit_cavity", check)
    with pytest.raises(StopIteration):
        solver_v5.SolverV5._execute_handle_cavity_insertion(solver, candidate)


def test_missing_live_mode_rejected_before_geometry():
    bot = NS(p=None, R=None, q=None, limit=100)
    for options in ({}, {"ranking_mode": "wrong"}):
        with pytest.raises(ValueError, match="explicit ranking mode"):
            insertion.fit_cavity(bot, None, None, None, 0, [], 0, **options)


def test_rank_changes_actually_selected_candidate_without_rescreening_by_mode(monkeypatch):
    def screen(candidate, *args, remaining_ticks, **kwargs):
        margin = candidate.nominal_margin_m
        return planner.CandidateEvaluation(candidate, True, "none", "", "none", margin, 0,
                                           margin, 10, remaining_ticks)

    monkeypatch.setattr(planner, "evaluate_candidate", screen)
    options = [
        planner.CandidateSpec(name, "cavity_insertion", ("mug",), ("handle",), "cavity",
                              (), nominal_margin_m=margin, successor_margin_m=after)
        for name, margin, after in (("first", .003, .003), ("now", .010, .005), ("next", .007, .009))
    ]
    for mode, identifier in (("fixed_baseline", "first"), ("current_only", "now"), ("successor_aware", "next")):
        records = []
        result = planner.select_candidate(options, None, None, caller="cavity_insertion",
                                          remaining_ticks=100, ranking_mode=mode,
                                          emit=lambda _, **fields: records.append(fields))
        assert result.chosen.candidate.candidate_id == records[0]["chosen_id"] == identifier
        assert records[0]["ranking_mode"] == mode and result.feasible_count == 3
