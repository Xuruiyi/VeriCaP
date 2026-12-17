"""The fixed-budget report scores each registered layout from its independent receipt."""

import json

from scripts.vericap_feedback_results import main


def write_receipt(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def audit(verdict, seed):
    return {
        "layout": [seed],
        "strategy_steps": 20,
        "settlement_steps": 10,
        "native_success": verdict,
        "stable": verdict,
        "protocol_success": verdict,
        "released_at_settlement_and_final": {"object": True},
        "protection_required": False,
        "missing_observation_steps": [],
        "settlement": {
            "status": "complete",
            "budget": 10,
            "native_at_policy_stop": verdict,
            "native_goal_trace": [{"step": step, "goal": verdict} for step in range(21, 31)],
            "released_at_policy_stop": {"object": True},
        },
    }


def test_fixed_budget_recomputes_scores_and_counts_missing_states(tmp_path):
    write_receipt(tmp_path / "registration.json", {
        "cases": [{"name": "soup"}, {"name": "book"}], "evaluation_seeds": [495, 496],
    })
    for task in ("soup", "book-compat"):
        write_receipt(tmp_path / "sources" / task / "audit.json", {
            "required": {"released": ["object"], "preserve_position": []},
        })
    missing_window = audit(True, 496)
    del missing_window["settlement"]["native_goal_trace"]
    variants = (
        ("A", 495, True, audit(True, 495)),
        ("A", 496, True, audit(True, 496)),
        ("C", 495, True, audit(False, 495)),
        ("C", 496, True, missing_window),
        ("B", 495, False, {**audit(True, 495), "termination": "provider_error"}),
        ("B", 496, False, None),
    )
    for arm, seed, cached, evidence in variants:
        slot = tmp_path / "revisions/soup/block-1" / arm / f"seed-{seed}"
        write_receipt(slot / "result.json", {
            "task": "soup", "block": 1, "arm": arm, "seed": seed, "native_started": True,
            "independent": cached, "scorer_receipt": str(tmp_path / "moved-away" / "independent.json"),
        })
        if evidence is not None:
            write_receipt(slot / "independent.json", evidence)

    report = main(tmp_path)
    combined = report["combined_using_original_unused_book_slots"]
    by_arm = combined["by_arm"]
    assert by_arm["A"]["confirmed_successes"] == 2
    assert by_arm["B"]["score_counts"]["technical_missing"] == 2
    assert by_arm["C"]["score_counts"] == {
        "true": 0, "false": 1, "unknown": 1, "technical_missing": 0, "not_started": 6,
    }
    assert by_arm["C"]["independent_cache_conflicts"] == 2
    assert combined["C_minus_A"] == -0.25
    assert report["layout_pair_verification"] == {"soup": {495: 3, 496: 2}}

    c_layouts = combined["revisions"][2]["layouts"]
    assert c_layouts[0]["independent"] is True
    assert c_layouts[0]["independent_success"] is False
    assert c_layouts[0]["independent_cache_conflict"] is True
    assert c_layouts[1]["independent_success"] is None
    assert c_layouts[1]["score_status"] == "unknown"
    assert "stable" in c_layouts[1]["score_issue"]
