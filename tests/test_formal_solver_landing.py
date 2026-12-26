"""Rotated bin entry must retain calibrated swept clearance and same-ray evidence."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cap_harness.vericap.libero40.groceries import Package
from cap_harness.vericap.libero40.motion import down, link_transforms
from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs.geometry import (
    _clear_aperture,
    _upper_walls,
    measured_arm_background,
)


@pytest.mark.parametrize("sign",[-1.,1.])
def test_diagonal_allows_a_lower_fully_open_stroke(sign):
    nominal = down(np.pi/2)
    turn = Rotation.from_rotvec([0.,0.,sign*np.pi/4]).as_matrix() @ nominal
    inside = np.array([.058,.064])
    assert not _clear_aperture(nominal,-.016,inside,.039)
    assert _clear_aperture(turn,-.016,inside,.039)
    assert not _clear_aperture(turn,-.022,inside,.039)
    assert not _clear_aperture(turn,-.016,inside-.007,.039)
    assert not _clear_aperture(turn,-.016,inside,np.nan)


def test_opening_and_each_upper_wall_band_are_required():
    box = Package("container","bin",np.array([.5,.2,.13]),np.array([.16,.16]))
    u,z=np.meshgrid(np.linspace(-.055,.055,20),np.arange(0.,-.041,-.008))
    sides=[]
    for k in (0,1):
        for sign in (-1,1):
            side=np.zeros((u.size,3))
            side[:,k]=.075*sign
            side[:,1-k]=u.ravel()
            side[:,2]=z.ravel()
            sides.append(side+box.top)
    assert _upper_walls(box,np.vstack(sides))
    assert not _upper_walls(box,np.vstack(sides[1:]))
    assert not _upper_walls(box,np.vstack(sides)[np.vstack(sides)[:,2]>.10])
    assert not _upper_walls(box,np.empty((0,3)))


def test_nonself_points_and_unconfirmed_depth_never_disappear():
    q=np.array([0.,-.15,0.,-2.4,0.,2.2,.785])
    base,_=link_transforms(q)
    arm=base[4]
    obstacle=arm+[0.,.3,0.]
    opening=np.array([[arm,obstacle]])
    frame=Frame(np.zeros_like(opening),opening,np.ones((1,2)),np.zeros(3))
    cloud=opening[0]
    later=replace(frame,xyz=opening*1.1,depth=np.ones((1,2))*1.1)
    result=measured_arm_background(cloud,frame,later,q)
    np.testing.assert_allclose(result[0],arm*1.1)
    np.testing.assert_allclose(result[1],obstacle)
    for invalid in (frame,replace(later,depth=frame.depth),replace(later,camera_origin=np.ones(3)),
                    replace(later,xyz=opening),replace(later,depth=np.zeros_like(frame.depth))):
        np.testing.assert_allclose(measured_arm_background(cloud,frame,invalid,q),cloud)
