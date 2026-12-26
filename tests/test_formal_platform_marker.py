"""Counterexamples for cross-frame evidence in the public marker binder."""

import numpy as np
import pytest
from vericap_formal_marker import Marker, compare_views


def _mask(blue, front):
    return Marker(blue, front, np.zeros((32, 2)), {}, np.eye(3), np.eye(4))


def test_hidden_extension_requires_foreground_not_just_a_larger_box():
    prior = np.zeros((100, 100), dtype=bool)
    prior[50:80, 30:70] = True
    later = prior.copy()
    later[20:50, 30:70] = True
    unknown = np.zeros_like(later)
    hidden = later & ~prior
    compare_views(_mask(prior, hidden), _mask(later, unknown))
    compare_views(_mask(later, unknown), _mask(prior, hidden))
    with pytest.raises(ValueError, match="inconsistent"):
        compare_views(_mask(prior, unknown), _mask(later, unknown))
    with pytest.raises(ValueError, match="inconsistent"):
        compare_views(_mask(later, unknown), _mask(prior, unknown))


def test_camera_changed_inside_episode_rejected():
    data = np.zeros((8, 8), dtype=bool)
    previous = _mask(data, data)
    current = _mask(data, data)
    current.T[0, 3] = .03
    with pytest.raises(ValueError, match="calibration"):
        compare_views(previous, current)
