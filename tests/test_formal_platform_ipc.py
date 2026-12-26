"""C9/C10 public transport controls and C11 drawing limits. No engine reset."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.external.contact_motion import co_motion
from cap_harness.external.hold import settlement_action
from cap_harness.external.ipc import _parse, _vector
from cap_harness.external.runtime import ExternalSlot
from cap_harness.external.worker import CONFIG


def test_direction_needs_continuous_contact_and_common_motion():
    assert co_motion([True, True], [0., .002], [0., .003]) == 1
    for touch, data, tcp in (([False, True], [0., .002], [0., .003]),
                             ([True, True], [.002, .001], [0., .003]),
                             ([True, True], [0., .002], [.003, .002])):
        assert co_motion(touch, data, tcp) is None


def test_reject_unknown_or_stale_payload():
    for bad in (b'{}\n', b'{"id":1,"op":"robot","value":null,"seed":1}\n',
                b'{"id":2,"op":"robot","value":null}\n'):
        with pytest.raises(ValueError):
            _parse(bad, 1)
    for bad in ([np.nan, 1], [True, 0], [1, 2, 3]):
        with pytest.raises(ValueError):
            _vector(bad, 2)


def test_settlement_keeps_both_grippers():
    robot = SimpleNamespace(controller_config={"type": "JOINT_POSITION"}, action_dim=8,
                            _ref_joint_pos_indexes=list(range(7)))
    sim = SimpleNamespace(action=np.asarray, engine="robosuite", env=SimpleNamespace(robots=[robot, robot]))
    result = settlement_action(sim, [1.] * 8 + [-1.] * 8)
    np.testing.assert_allclose(result, [0.] * 7 + [1.] + [0.] * 7 + [-1.])


@pytest.mark.parametrize("name,limit", [("DrawTriangle-v1", 290), ("DrawSVG-v1", 490)])
def test_drawing_settlement_reserved(name, limit):
    config = json.loads(CONFIG.read_text())
    for budget in (limit, limit + 1):
        slot = ExternalSlot("cross_engine", "maniskill3", name, 0, 1, 320, 320, 20, budget)
        if budget == limit:
            assert slot.validate(config)
        else:
            with pytest.raises(ValueError, match="settlement"):
                slot.validate(config)
