from itertools import product

import numpy as np
import pytest

from cap_harness.vericap.site_support import SiteFrame, footprint, interior_test

CORNERS = np.asarray(list(product((-1, 1), repeat=3)))


def box(rotation, half=(0.05, 0.05, 0.05)):
    bounds = CORNERS * half @ rotation.T
    return {
        "center": [0.0, 0.0, 0.0],
        "low": bounds.min(axis=0).tolist(),
        "high": bounds.max(axis=0).tolist(),
        "rotation_base_from_site": rotation.tolist(),
        "half_lengths_m": half,
    }


@pytest.mark.parametrize(("local_x", "expected"), [(0.052, True), (0.056, False), (0.055, None)])
def test_yaw_uses_local_bounds_and_floor_point_with_allowance(local_x, expected):
    cosine = np.sqrt(2) / 2
    rotation = np.array([[cosine, -cosine, 0], [cosine, cosine, 0], [0, 0, 1]])
    site = SiteFrame.from_archive(box(rotation), None)
    sample = {"low_site": [0.030, -0.010, -0.050], "high_site": [local_x, 0.010, -0.030]}
    frame = {"item": {"low": [0.014, 0.014, -0.050], "high": [0.050, 0.050, 0.070]}, "lower_sample": sample}
    position = np.asarray([local_x, 0.0, -0.050]) @ rotation.T
    assert footprint(frame, site, 0.005)["lower_inside"] is expected
    assert interior_test(site.floor_point_margin(position) + 0.005) is expected
    assert site.floor_point_margin([0.060, 0.040, -0.050]) == pytest.approx(-0.020710678)


def test_rotated_base_envelope_only_certifies_measured_footprint_when_decisive():
    cosine = np.sqrt(2) / 2
    rotation = np.array([[cosine, -cosine, 0], [cosine, cosine, 0], [0, 0, 1]])
    receiver = box(rotation)
    site = SiteFrame.from_archive(receiver, None)
    frame = {"item": {"low": [-0.050, -0.050, -0.050], "high": [0.050, 0.050, 0.070]}}
    assert footprint(frame, site, 0.005)["lower_inside"] is None
    missing_rotation = SiteFrame.from_archive({**receiver, "rotation_base_from_site": None}, None)
    assert missing_rotation is None
    assert footprint(frame, missing_rotation, 0.005)["lower_inside"] is None


def test_drawer_permuted_axes_keep_world_up_and_old_axis_aligned_archive():
    rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    receiver = box(rotation, half=(0.03, 0.075, 0.10))
    site = SiteFrame.from_archive(receiver, None)
    assert site.opening_axes() == ([1, 2], 0, -1.0)
    frame = {"item": {"low": [-0.02, -0.03, -0.03], "high": [0.04, 0.03, 0.08]}}
    archived_site = SiteFrame.from_archive({**receiver, "rotation_base_from_site": None}, None)
    for station in (site, archived_site):
        shape = footprint(frame, station, 0.005)
        assert shape["lower_inside"] is True
        assert shape["upper_protrusion_bound_m"] == pytest.approx(0.05)
        assert station.floor_point_margin([0.09, 0.0, -0.03]) == pytest.approx(0.01)
