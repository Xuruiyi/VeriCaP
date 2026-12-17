import json
from pathlib import Path

import numpy as np
import pytest

from cap_harness.vericap.continuation import choose_load_route, coupled_progress, phase_response
from cap_harness.vericap.learning import Proposal
from cap_harness.vericap.release import Manifest


def test_load_route_and_observation():
    cloud = np.zeros((10, 3))
    wall = cloud + np.array([0.05, 0.0, 0.0])
    paths = [(0.10, [np.array([0.10, 0.0, 0.0])]), (0.18, [np.array([0.0, 0.1, 0.0])])]
    route = choose_load_route(cloud, wall, paths, 300, uncertainty=0.004)
    assert route.index == 1 and route.margin_m > 0
    assert choose_load_route(cloud, wall, paths, 25, uncertainty=0.004) is None
    assert coupled_progress(0.02, 0.018)
    assert not coupled_progress(0.02, 0.0001)
    assert coupled_progress(0.02, None) is None
    ctx = dict(
        terminated=False,
        preserved=True,
        relation=None,
        observed=True,
        progressed=False,
        remaining=120,
        reserve=40,
        tried=False,
    )
    assert phase_response(**ctx) == "change_contact"
    assert phase_response(**(ctx | dict(observed=False))) == "observe"
    assert phase_response(**(ctx | dict(terminated=True, relation=True))) == "stop"
    assert phase_response(**(ctx | dict(tried=True))) == "unresolved"
    with pytest.raises(ValueError):
        Manifest(
            "c", "libero-pro:libero_90:28", execution_profile="coupled", permission="deployment"
        )


def test_profile_and_video_policy(tmp_path):
    from vericap_next import Panel, tool_profile, video_evidence

    plan = dict(
        tasks={"new": {"panel": "unfamiliar"}, "old": {"panel": "familiar"}},
        runtime={"record_video": True, "confirmation_capture": "full"},
    )
    assert tool_profile(plan, "old", "parent") == "legacy"
    assert tool_profile(plan, "new", "draft1") == "calibrated"
    with pytest.raises(ValueError):
        tool_profile(plan, "new", "alternate")
    p = Panel.__new__(Panel)
    p.plan = plan
    assert "--video" in p.native_arguments("vericap", [])
    plan["runtime"]["confirmation_capture"] = "slim_eval"
    with pytest.raises(ValueError):
        p.native_arguments("vericap", [])
    media = tmp_path / "media"
    (media / "videos").mkdir(parents=True)
    (tmp_path / "episode").mkdir()
    (tmp_path / "episode/reset.json").write_text(
        json.dumps({"observation": {"cameras": {"agentview": {}, "wrist": {}}}})
    )
    (tmp_path / "run.json").write_text(json.dumps({"capture": {"videos": True}}))
    (media / "video-index.json").write_text(json.dumps(dict(fps=20, frames=dict(agentview=2))))
    with pytest.raises(ValueError):
        video_evidence(tmp_path, 1)
    (media / "videos" / "agentview.mp4").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="every reset camera"):
        video_evidence(tmp_path, 1)
    (media / "videos" / "wrist.mp4").write_bytes(b"fixture")
    (media / "video-index.json").write_text(
        json.dumps(dict(fps=10, frames=dict(agentview=2, wrist=2)))
    )
    with pytest.raises(ValueError, match="20 Hz"):
        video_evidence(tmp_path, 1)
    (media / "video-index.json").write_text(
        json.dumps(dict(fps=20, frames=dict(agentview=2, wrist=2)))
    )
    assert len(video_evidence(tmp_path, 1)["cameras"]) == 2
    with pytest.raises(ValueError):
        video_evidence(tmp_path, 2)


def test_feedback_refuses_wrong_partition(tmp_path):
    from vericap_course import write_feedback

    with pytest.raises(ValueError, match="development parent"):
        write_feedback(
            tmp_path / "public",
            Proposal("parent", "base", "pass", ""),
            [{}],
            [Path("parent/validation/1/row.json")],
            [1],
            "task",
        )
    assert not (tmp_path / "public").exists()


def test_reviewed_roster_cannot_drop_challengers(tmp_path):
    from types import SimpleNamespace

    from vericap_release_panel import check_campaign_entries

    panel = SimpleNamespace(
        dev=tmp_path, tasks={"demo": {"panel": "familiar", "validation": [3, 4]}}
    )
    roster = {"demo": ["parent", "challenge"]}
    with pytest.raises(ValueError, match="challengers"):
        check_campaign_entries(panel, roster)
    folder = tmp_path / "demo"
    folder.mkdir()
    (folder / "screen.json").write_text(json.dumps({"versions": roster["demo"]}))
    (folder / "finalists.json").write_text('["parent"]')
    check_campaign_entries(panel, roster)
    extra = folder / "other/validation/3"
    extra.mkdir(parents=True)
    (extra / "row.json").write_text("{}")
    with pytest.raises(ValueError, match="validation"):
        check_campaign_entries(panel, roster)


def test_no_native_run_allowed_with_cold_draft(tmp_path):
    from types import SimpleNamespace

    from vericap_release_panel import select

    panel = SimpleNamespace(
        dev=tmp_path, tasks={"new": {"panel": "unfamiliar", "development": [], "validation": []}}
    )
    folder = tmp_path / "new/draft1/development/42"
    folder.mkdir(parents=True)
    (folder / "row.json").write_text("{}")
    with pytest.raises(ValueError, match="already executed"):
        select(panel, "new")
