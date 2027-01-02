"""Public RGB-D geometry only. No benchmark state, policy calls or replay."""
import numpy as np
import pytest

from cap_harness.vericap.libero40.bowls_vision import find_plate, rims
from cap_harness.vericap.libero40.vision import Frame


def scene(aperture=True):
    y, x = np.mgrid[-90:90, -90:90] * .001
    radius = np.hypot(x,y)
    inside = radius < .055
    z = np.where(inside, .049 - (.04 if aperture else 0) * np.minimum(1., (.055-radius)/.024), -.012)
    rgb = np.full((*x.shape,3), [170,141,111], np.uint8)
    tex = (np.indices(x.shape).sum(axis=0)%2)*150+20
    rgb[inside] = tex[inside,None]
    return Frame(rgb, np.stack((x+.55, y-.12, z), axis=-1), np.ones_like(x))


def test_patterned_lip_needs_a_recess_not_just_a_pattern():
    frame = scene()
    (bowl,) = rims(frame)
    assert bowl.center == pytest.approx([.55,-.12,.049],abs=.002)
    assert bowl.radius == pytest.approx(.055,abs=.001)
    assert rims(scene(False)) == []


def test_plate_shape_and_support_required():
    frame = scene()
    r = np.hypot(frame.xyz[:,:,0]-.55,frame.xyz[:,:,1]+.12)
    frame.rgb[:] = 150
    frame.rgb[abs(r-.058)<.004] = [192,164,25]
    frame.xyz[:,:,2] = .002
    assert find_plate(frame) == pytest.approx([.55,-.12,.002],abs=.001)
    frame.xyz[:,:,2] = .08
    assert find_plate(frame) is None
    frame.xyz[:,:,2] = .002
    frame.rgb[:,70:] = 150
    assert find_plate(frame) is None
