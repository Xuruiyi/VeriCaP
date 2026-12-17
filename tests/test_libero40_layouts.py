"""Conservative comparisons for prefixes from historical evaluation protocols."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from vericap_libero40_layouts import same_placement


def test_archived_qpos_excludes_matches_even_without_static_geometry():
    old = {"qpos": [1.] * 9 + [.2, .7], "qpos_only": True}
    proposal = {
        "qpos": [0.] * 9 + [.2, .7],
        "layout_state": {"body_pos": [[0., .1, .5]], "body_quat": [[1., 0., 0., 0.]]},
    }
    assert same_placement(old, proposal)
    assert same_placement(proposal, old)
    proposal["qpos"][9] += .01
    assert not same_placement(old, proposal)
    with pytest.raises(ValueError, match="missing physical layout evidence"):
        same_placement({"qpos": old["qpos"]}, proposal)
    with pytest.raises(ValueError, match="missing physical layout evidence"):
        same_placement({"qpos": [0.] * 9, "qpos_only": True}, proposal)
