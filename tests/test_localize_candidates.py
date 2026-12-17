"""Distinct RGB-D hypotheses, public contracts and ambiguity handling."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness import runtime
from cap_harness.api import CapApi
from cap_harness.contracts import (
    CameraObservation,
    Observation,
    Pose,
    RobotState,
    Segmentation,
    SegmentationSet,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.registry import ToolRegistry
from cap_harness.vericap.open_evidence import OpenEvidence


def _scene(*, reverse=False, tied=False, missing=False, failure=False):
    rows, cols = np.indices((12, 40))
    depth = .5 + .001 * (rows * cols % 5)
    pose = Pose([.40, 0., 0.], [1., 0., 0., 0.], "base")
    state = RobotState(np.zeros(7), np.zeros(7), pose, .5, "base")
    target, other = (3, 29) if not reverse else (29, 3)
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    rgb[:, target:target+8, 0] = 200
    camera = CameraObservation(
        rgb, depth, [[100., 0., 20.], [0., 100., 6.], [0., 0., 1.]], "eye", pose, 1.
    )
    scene = SimpleNamespace(camera=camera, calls=[])

    def mask(start, score, name):
        pixels = (cols >= start) & (cols < start+8)
        return Segmentation(pixels, name, score, "agentview", "eye")

    def segment(frame, name):
        scene.calls.append(name)
        if name == "can":
            out = [mask(target, .75, name), mask(target, .71, name)]
            if not missing:
                out.append(mask(other, .95, name))
        elif failure or missing:
            error = ErrorCode.TIMEOUT if failure else ErrorCode.NOT_FOUND
            return SegmentationSet(False, error=ApiError(error, "no result"))
        else:
            out = [mask(other, .4 if tied else .93, name), mask(target, .2, name)]
        return SegmentationSet(True, out)

    adapter = SimpleNamespace(
        get_observation=lambda: Observation({"agentview": scene.camera}, state),
        get_robot_state=lambda: state,
    )
    scene.api = CapApi(adapter, segmentation_provider=SimpleNamespace(segment_text=segment))
    return scene


@pytest.mark.parametrize("reverse", [False, True])
def test_contrast_and_independent_rgb_anchor_follow_target_after_swap(reverse):
    scene = _scene(reverse=reverse)
    api = scene.api
    old = api.localize_object("can")
    assert old.segmentation.score == .95
    ranked = api.localize_candidates("can", negative_query="distractor", workspace=True)
    assert ranked["instance_count"] == 2
    assert ranked["reason"] == "contrastive_margin"
    item = ranked["selected"]
    assert item["positive_score"] == .75
    assert item["negative_score"] == .2
    assert item["margin"] == pytest.approx(.55)
    assert len(item["sources"]) == 3
    assert item["localization"].point_cloud.frame == ranked["frame"] == "base"
    assert not item["center"].flags.writeable
    label = scene.camera.rgb[:, :, 0] > 120
    anchor = np.median(api.mask_to_point_cloud(label, "agentview", "base").points, axis=0)
    anchored = api.localize_candidates("can", appearance_anchor=anchor, max_candidates=1)
    assert anchored["reason"] == "unique_appearance_anchor"
    np.testing.assert_allclose(anchored["selected"]["center"], item["center"])
    assert anchored["selected"]["anchor_distance_m"] == pytest.approx(0.)


def test_limit_cannot_resolve_ambiguous_or_missing_evidence():
    api = _scene(tied=True).api
    assert api.localize_candidates("can", max_candidates=1)["selected"] is None
    tied = api.localize_candidates("can", negative_query="distractor", max_candidates=1)
    assert len(tied["candidates"]) == 1
    assert tied["instance_count"] == 2
    assert tied["selected"] is None
    for anchor, reason in [([.4, 0., .5], "ambiguous_anchor"), ([.4, 0., .1], "no_target_at_anchor")]:
        result = api.localize_candidates("can", appearance_anchor=anchor, anchor_radius_m=.1)
        assert result["reason"] == reason
        assert result["selected"] is None


def test_failed_negative_query_differs_from_absent_distractor():
    missing = _scene(missing=True).api.localize_candidates("can", negative_query="distractor")
    assert missing["reason"] == "unique_target"
    assert missing["selected"]["negative_score"] is None
    failed = _scene(missing=True, failure=True).api.localize_candidates("can", negative_query="distractor")
    assert failed["reason"] == "distractor_unavailable"
    assert failed["selected"] is None


def test_check_reuses_same_frame_projections_but_new_depth_or_tick_invalidates(monkeypatch):
    import cap_harness.api as implementation

    calls = []
    project = implementation.project_mask_to_point_cloud

    def counted(camera, mask, *, target_frame):
        calls.append((camera.timestamp_s, mask.label))
        return project(camera, mask, target_frame=target_frame)

    monkeypatch.setattr(implementation, "project_mask_to_point_cloud", counted)
    scene = _scene()
    api = scene.api
    choice = api.localize_candidates("can", negative_query="distractor")["selected"]
    event = OpenEvidence(api.register_tools(ToolRegistry()).public_namespace(), lambda: 0).check(
        "anchor", "can", near=choice["center"]
    )
    assert event["verdict"] is True
    assert scene.calls == ["can", "distractor"]
    assert len(calls) == 2
    scene.camera = replace(scene.camera, depth_m=np.zeros_like(scene.camera.depth_m))
    unavailable = api.localize_candidates("can")
    assert unavailable["reason"] == "no_target_geometry"
    assert len(unavailable["excluded"]) == 3
    scene.camera = replace(scene.camera, timestamp_s=2.)
    api.localize_candidates("can")
    assert scene.calls == ["can", "distractor", "can", "can"]


@pytest.mark.parametrize("kwargs", [
    {"appearance_anchor": [1., 2.]}, {"appearance_anchor": [0., 0., float("nan")]},
    {"negative_query": "CAN"}, {"min_margin": 0.}, {"max_candidates": True},
    {"anchor_radius_m": -.1},
])
def test_invalid_arguments_never_issue_prompts(kwargs):
    scene = _scene()
    with pytest.raises(ValueError):
        scene.api.localize_candidates("can", **kwargs)
    assert not scene.calls


def test_static_and_runtime_surface(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from vericap_aspire_worker import Binding, StaticRejection, signatures, static_check

    program = """m = localize_candidates("can", negative_query="distractor")
result = m["selected"]["localization"].segmentation.score"""
    for benchmark in ("libero-pro", "robosuite"):
        names = signatures(benchmark, "host", Binding(), host="vericap")
        static_check(program, runtime, names, common=False)
        with pytest.raises(StaticRejection, match="localize_candidates"):
            static_check('localize_candidates("can", unknown=1)', runtime, names, common=False)
        assert "localize_candidates" not in signatures(benchmark, "common", Binding(), host="vericap")
    executor = runtime.ProgramExecutor(_scene().api.register_tools(ToolRegistry()), check_public_names=True)
    result = executor.execute_program(program)
    assert result.ok and result.result == .75
