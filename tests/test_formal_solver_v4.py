"""Minimum usable contact area before choosing a shallower box pinch."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cap_harness.vericap.libero40.groceries import Package
from cap_harness.vericap.libero40.motion import down
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.geometry import pad_coverage
from cap_harness.vericap.programs.semantics import compile_program
from cap_harness.vericap.programs.solver_v5 import SolverV5


@pytest.mark.parametrize("sign", (-1., 1.))
def test_pad_projection_bounds_face_engagement(sign):
    cap = libero_panda_capability()
    item = Package("food", "box", np.array([.6, .15, .035]), np.array([.078, .041]))
    rotation = Rotation.from_rotvec([0., sign*.35, 0.]).as_matrix() @ down(np.pi/2)

    def cover(inset, dx=.023, thickness=.018):
        grip = item.top + [sign*dx, 0., -inset]
        return pad_coverage(item, thickness, grip, rotation, cap)

    assert cover(.003) < .5 < cover(.005) < cover(.011)
    assert cover(.005, dx=.045) < .5
    assert cover(.005, thickness=.006) < .5
    assert cover(.024) < .5
    assert cover(np.nan) == 0.


@pytest.mark.parametrize("drop", [0., .012])
def test_vertical_end_required_instead_of_a_lower_lid_for_a_shallow_grip(drop):
    p = np.array([.5, 0., .22])
    item = Package("food", "box", np.array([.3, 0., .03]), np.array([.078, .040]))
    grip = item.top + [.023, 0., -.005]
    expected = p + item.top - grip
    y, z = np.mgrid[-.018:.018:24j, -.020:-.004:16j]
    xyz = np.stack([np.full_like(y, .039), y, z-drop], axis=2) + expected
    frame = SimpleNamespace(xyz=xyz, depth=np.ones_like(y))
    bot = SimpleNamespace(p=p, R=down(np.pi/2), steps=0, width=.51, grip=0.,
                          observe=lambda *_: frame, event=lambda *_a, **_k: None)
    plan = compile_program('place("cream_cheese","plate")', "put the cream cheese box on the plate")
    solver = SolverV5(bot, plan, frame)
    fit = solver._check_package_load(item, grip, None, None, bot.R, require_end_plane=True)
    assert (fit is not None) == (drop == 0.)
    if drop:
        assert solver.recovery_barrier() == "payload_unresolved"
