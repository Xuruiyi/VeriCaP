"""C15 public position certificates. Pure RGB-D arrays, without an environment."""

from copy import deepcopy
import json

import numpy as np
import pytest
from test_formal_platform_release import synthetic
from vericap_formal_marker import marker, pregrasp_reference, release_evidence
from vericap_formal_platform_policy import RemoteArm

from cap_harness.external.ipc import public_frame


def test_unknown_boundary_is_excluded_from_localization():
    first, clear = synthetic(355.0, 24, 0.004, 0, "clear")
    _, post = synthetic(355.0, 24, 0.004, 0, "quarter")
    a, b = (release_evidence(frame, marker(first), detailed=True) for frame in (clear, post))
    assert a["confirmed"] and b["confirmed"]
    assert a["direct"] == b["direct"] + 1
    assert b["counts"]["uncertain_boundary"] == 1
    assert b["points"][0]["layer"] == "uncertain_boundary"
    for key in ("edge_runs", "target", "target_radius", "end", "end_radius", "placement_upper"):
        assert a[key] == b[key]
    assert 0 < a["end_radius"] < 0.010 and 0 < a["target_radius"] < 0.010
    assert a["placement_upper"] < 0.035
    json.dumps(b, allow_nan=False)


@pytest.mark.parametrize(("pixels", "inside"), ((13, True), (15, False)))
def test_endpoint_requires_the_full_error_interval_inside_goal(pixels, inside):
    first, post = synthetic(355.0, 24, 0.004, 0, "clear")
    r = post.rgb
    top = (r[..., 0] > 220) & (r[..., 1] < 60)
    shifted = np.roll(top, pixels, axis=1)
    post.rgb[shifted] = post.rgb[top]
    post.depth[shifted] = post.depth[top]
    post.rgb[top & ~shifted] = first.rgb[top & ~shifted]
    post.depth[top & ~shifted] = first.depth[top & ~shifted]
    result = release_evidence(post, marker(first))
    assert result["confirmed"] is inside
    assert np.linalg.norm(np.subtract(result["end"], result["target"])) < 0.035
    assert (result["placement_upper"] < 0.035) is inside


def test_public_arm_refuses_grasp_before_matching_empty_hand_view():
    source, _ = synthetic(355.0, 24, 0.004, 0, "clear")
    arm = RemoteArm.__new__(RemoteArm)
    arm.steps = 4
    arm.limit = 2000
    arm.public_measurements = {}
    arm.pending_reference = marker(source)
    with pytest.raises(ValueError, match="missing empty-hand"):
        arm.move(np.zeros(7), 0.0)
    frame = deepcopy(source)
    arm.call = lambda *_: public_frame((frame.rgb, frame.depth, frame.K, frame.T))
    frame.depth[53, 91] = 0.0
    with pytest.raises(ValueError):
        arm.observe()
    assert arm.pending_reference is not None
    frame = source
    arm.observe()
    assert arm.pending_reference is None
    assert arm.public_measurements["pregrasp"]["step"] == 4


def test_single_pixel_source_hole_blocks_approach():
    original, _ = synthetic(355.0, 24, 0.004, 0, "clear")
    frame = deepcopy(original)
    frame.rgb[76, 31] = 100
    frame.depth[76, 31] = 0.75
    with pytest.raises(ValueError, match="hole"):
        pregrasp_reference(frame, marker(original))
