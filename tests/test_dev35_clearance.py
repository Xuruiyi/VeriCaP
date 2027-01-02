from dataclasses import replace

import numpy as np

from cap_harness.vericap.libero40.bowls import Transfer
from cap_harness.vericap.libero40.bowls_vision import stove_entry
from cap_harness.vericap.libero40.motion import down, link_transforms
from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs.geometry import measured_arm_background


def test_no_side_entry_when_blocked_or_unnecessary():
    target=np.array([.5,.1,.03])
    rack=np.tile(target+[-.010,0.,.22],(120,1))
    assert stove_entry(rack[:0],target,.055) is None
    assert stove_entry(np.vstack([rack, target+[.07,0.,.040]]),target,.055) is None
    assert stove_entry(np.vstack([rack, target+[.025,0.,.20]]),target,.055) is None
    seat, offset, high=stove_entry(rack,target,.055)
    assert np.linalg.norm(seat-target) < .055 and high > .25
    plan=Transfer(down(),target,seat,high,0,side_entry=offset)
    approach, end=plan.descent
    np.testing.assert_allclose(approach[:2],plan.transit[:2])
    np.testing.assert_allclose(end,seat)
    assert approach[2] == end[2] and approach[0] > end[0]


def test_verified_background_survives_a_second_occlusion():
    q=np.array([0.,-.15,0.,-2.4,0.,2.2,.785])
    origins,_=link_transforms(q)
    xyz=np.array([[origins[4],origins[4]+[0.,.35,0.]]])
    first=Frame(np.zeros_like(xyz),xyz,np.ones((1,2)),np.zeros(3))
    pinch=replace(first,xyz=xyz*1.2,depth=first.depth*1.2)
    lifted=replace(first,xyz=xyz*1.04,depth=first.depth*1.04)
    verified=measured_arm_background(xyz[0],first,pinch,q)
    result=measured_arm_background(verified,first,lifted,q)
    np.testing.assert_allclose(result,[xyz[0,0]*1.2,xyz[0,1]])
