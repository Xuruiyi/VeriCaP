"""A missing conditional verdict is explainable only from the whole observation window."""
import pytest
from vericap_r12_host import inactive_stages


@pytest.mark.parametrize("fault", [
    "none", "triggered", "active", "observed_true", "missing_trace", "missing_stage",
    "unknown", "short", "bad_replay", "independent_unknown", "lost", "false_accept",
])
def test_inactive_stage_on_verified_failure(fault):
    score = dict(
        strategy_steps=5, replay_steps=5, scoring_steps=10, replay_status="complete",
        technical_missing=False, independent_success=False,
        declaration={"protect": {"keep": {"object": "guard"}, "dial": {
            "predicate": ["on", "stove"], "stage": "after", "establish_ticks": 2}}},
        protection_trace=[dict(keep=True, dial=False) for _ in range(16)],
        protection_stage_trace=[dict(dial=False) for _ in range(6)],
        protection_stage_anchors={},
        protection={"keep": dict(start=0, first_lost=None, satisfied=True),
                    "dial": dict(start=None, first_lost=None, satisfied=None)},
    )
    dev = dict(strict=False, program_ok=False, loss=False, disagreement=False, bystanders=True,
               fixtures_complete=True, impulse="not_applicable", unverified_protection=["dial"])
    if fault == "triggered":
        score["protection_stage_trace"][-1]["dial"] = True
    elif fault == "active":
        score["protection"]["dial"]["start"] = 0
    elif fault == "observed_true":
        score["protection_trace"][-1]["dial"] = True
    elif fault == "missing_trace":
        score["protection_trace"][2].pop("keep")
    elif fault == "missing_stage":
        score["protection_stage_trace"][2].pop("dial")
    elif fault == "unknown":
        score["protection_trace"][0]["dial"] = None
    elif fault == "short":
        score["protection_trace"].pop()
    elif fault == "bad_replay":
        score["replay_steps"] = 4
    elif fault == "independent_unknown":
        score["independent_success"] = None
    elif fault == "lost":
        score["protection"]["keep"]["first_lost"] = 3
    elif fault == "false_accept":
        dev["program_ok"] = True
    assert inactive_stages(score, dev) == (("dial",) if fault == "none" else ())
