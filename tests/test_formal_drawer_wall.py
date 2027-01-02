"""The same center predicate can accept both a loose payload and a jammed one."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cap_harness.vericap.libero40.bowls import DrawerLip, _drawer_target


def fixture(facing):
    rail=np.array([.62,.02*facing,.18])
    closed=rail-[0,.16*facing,0]
    nominal=_drawer_target(rail,closed,rail,facing)
    x,y=np.meshgrid(np.linspace(-.065,.065,36),np.linspace(.024,.036,8))
    xyz=np.stack((rail[0]+x,rail[1]-facing*y,rail[2]+.027+0*x),axis=2)
    return NS(xyz=xyz),rail,closed,nominal,NS(radius=.055)


@pytest.mark.parametrize("facing",[1,-1])
def test_release_clearance_needs_empty_reference_and_actual_post_release_rim(facing):
    frame,rail,closed,nominal,rim=fixture(facing)
    lip=DrawerLip.measure(frame,rail,facing,rim,nominal)
    shifted=lip.landing(nominal,closed)
    assert lip.clearance(rail,shifted,.055)==pytest.approx(.014)
    assert np.array_equal(shifted[[0,2]],nominal[[0,2]])
    assert lip.clearance(rail,nominal,.055)==pytest.approx(.008)
    slide=np.r_[0.,facing*.0095,0.]
    assert np.linalg.norm(slide)<.052
    # Never estimate the original wall from the loaded view.
    frame.xyz[:,:,1]=rail[1]-facing*.051
    for goal,expected in [(nominal,-.0015),(shifted,.0045)]:
        actual=NS(center=goal+slide,radius=.055)
        assert lip.released_clearance(rail,actual)==pytest.approx(expected)
    assert lip.released_clearance(rail+slide,actual) is None
    assert lip.released_clearance(None,actual) is None
    assert lip.released_clearance(rail,NS(center=nominal,radius=.047)) is None


@pytest.mark.parametrize("failure",["missing","narrow","wrong_side","wrong_height","partial"])
def test_unknown_wall_is_not_clearance(failure):
    frame,rail,_,nominal,rim=fixture(-1)
    if failure=="missing":
        frame.xyz[:]=np.nan
    elif failure=="narrow":
        frame.xyz[:,:,0]=.62
    elif failure=="wrong_side":
        frame.xyz[:,:,1]-=.09
    elif failure=="wrong_height":
        frame.xyz[:,:,2]+=.2
    else:
        frame.xyz=frame.xyz[:1]
    assert DrawerLip.measure(frame,rail,-1,rim,nominal) is None


def test_no_inward_shift_past_rear_limit():
    frame,rail,closed,nominal,rim=fixture(1)
    lip=DrawerLip.measure(frame,rail,1,rim,nominal)
    closed[1]=nominal[1]-.048
    adjusted=lip.landing(nominal,closed)
    assert adjusted[1]==pytest.approx(nominal[1]-.001)


def test_lift_correction_preserves_drawer_clearance_and_cross_axis():
    frame,rail,closed,nominal,rim=fixture(1)
    lip=DrawerLip.measure(frame,rail,1,rim,nominal)
    target=lip.landing(nominal,closed)
    np.testing.assert_allclose(lip.bounded_shift(target,closed,np.r_[.001,.005,0.]),
                               [.001,0.,0.],atol=1e-12)
    bounded=lip.bounded_shift(target,closed,np.r_[.002,-.008,0.])
    assert target[1]+bounded[1]-closed[1]+.012-rim.radius >= .004-1e-12
    assert bounded[0] == .002


def test_floor_must_be_visible_level_and_wide_before_lowering():
    frame,rail,closed,nominal,rim=fixture(1)
    lip=DrawerLip.measure(frame,rail,1,rim,nominal)
    target=lip.landing(nominal,closed)
    x,y=np.meshgrid(np.linspace(-.025,.025,24),np.linspace(-.023,.023,18))
    plane=NS(xyz=np.stack((target[0]+x,target[1]+y,rail[2]-.026+0*x),axis=2))
    result=lip.lower_over_visible_floor(plane,target)
    assert result[2]==rail[2] and target[2]>result[2]
    np.testing.assert_array_equal(result[:2],target[:2])
    plane.xyz[0:3,:,2]+=.004
    np.testing.assert_array_equal(lip.lower_over_visible_floor(plane,target),target)
    plane.xyz[:,:,2]=-.012
    np.testing.assert_array_equal(lip.lower_over_visible_floor(plane,target),target)
