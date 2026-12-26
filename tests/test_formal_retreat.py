"""No true scene or acquired policy actions are required for these checks."""
from types import SimpleNamespace

import numpy as np
import pytest
from vericap_formal_marker import _inverted_depth

from cap_harness.external.public_transfer import verify_retreat
from cap_harness.external.retreat import _inputs, arm_path
from cap_harness.vericap.programs.calibration import _choose_clear_view


def test_cartesian_reach_with_zero_iterations_and_no_state_write():
    mj = pytest.importorskip("mujoco")
    joints = [f"j{i}" for i in range(6)]
    children = "".join(
        f'<body pos="0 0 .1"><joint type="hinge" name="{n}" range="-1 1"/>'
        '<geom type="sphere" size=".01"/>' for n in joints)
    model = mj.MjModel.from_xml_string('<mujoco><compiler angle="radian"/><worldbody>'+children+
                                       '<site name="tip"/>'+"</body>"*6+"</worldbody></mujoco>")
    q = np.zeros(6)
    pose = np.array([0.,0.,.6])
    limits = [[-1.,1.]]*6
    before = model.qpos0.copy()
    assert arm_path(model,joints,"tip",q,pose,limits,pose)["iterations"] == 0
    assert not arm_path(model,joints,"tip",q,pose,limits,pose+[0.,0.,.4])["reachable"]
    assert np.array_equal(model.qpos0,before) and np.array_equal(q,before)
    with pytest.raises(ValueError):
        arm_path(model,joints[:-1]+["j0"],"tip",q,pose,limits,pose)
    with pytest.raises(ValueError):
        arm_path(model,joints,"tip",q,pose,[[-2.,2.]]*6,pose)
    for wrong in ([0]*5, [0]*7, [np.nan]*6, [2.]*6):
        with pytest.raises(ValueError):
            _inputs(wrong,pose,limits,pose)


def test_reachability_is_bound_to_candidate_and_current_observation():
    p = [0.,0.,.17]
    q = [.1,.08,.17]
    rows = [dict(xyz=p,reachable=False,label="first"),
            dict(xyz=q,reachable=True,label="other",sightline_clearance_m=.25,xy_distance_m=.2)]
    pub = dict(candidates_checked=rows,clear_view_label="other",clear_view_xyz=q,transfer_solver_ok=True)
    queries = [(3,p,False),(3,q,True)]
    verify_retreat(pub,queries)
    for bad in (queries[:-1],queries[::-1],[(3,p,0),(3,q,True)],[(3,p,False),(4,q,True)]):
        with pytest.raises(ValueError):
            verify_retreat(pub,bad)
    with pytest.raises(ValueError):
        verify_retreat(dict(pub,clear_view_label="first",clear_view_xyz=p),queries)
    rows[1]["reachable"]=False
    with pytest.raises(ValueError):
        verify_retreat(pub,[(3,p,False),(3,q,False)])


def test_all_blocked_never_become_a_valid_retreat():
    transform=np.eye(4)
    transform[:3,3]=[0.,-.17,.76]
    bot=SimpleNamespace(is_reachable=lambda xyz:False)
    _, choice=_choose_clear_view(np.array([0.,0.,0.]),.05,SimpleNamespace(T=transform),
                               SimpleNamespace(base_xy=(-.5,0.)),bot)
    assert choice["clear_view_label"]=="fallback_unverified"
    assert choice["candidates_checked"] and all(not c["reachable"] for c in choice["candidates_checked"])


def test_slope_requires_two_direct_samples_on_the_same_projected_face():
    direct, red, side = np.zeros((3, 5, 5), dtype=bool)
    direct[2, 1] = True
    red[2, 3:] = True
    side[2, 2:] = True
    faces = np.stack([side.copy(), np.zeros_like(side)])
    depth = np.full((5, 5), 0.80)
    depth[2, 2:] = 1.0 / np.array([1.40, 1.39, 1.38])

    def rejected():
        return _inverted_depth(2, 2, direct, red, side, faces, depth, 0.80 - depth)

    assert not rejected()
    depth[2, 2] -= 0.015
    assert rejected()
    depth[2, 2] += 0.015
    faces[:, 2, 4] = (False, True)
    assert rejected()
    faces[:, 2, 4] = (True, False)
    red[2, 4] = False
    assert rejected()
    red[2, 4] = True
    depth[2, 4] = np.nan
    assert rejected()
