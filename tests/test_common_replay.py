import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.validation.common_replay import (
    capture_replay_state,
    common_declaration,
    read_native_actions,
    score_common_receipt,
    score_native_replay,
)
from cap_harness.validation.paired_scores import compare_registered_scores


class Model:
    _model = None
    geom_names = ("item", "receiver")
    body_names = ("world", "item", "receiver", "protected")
    body_parentid = (0, 0, 0, 0)
    geom_bodyid = (1, 2)
    body_subtreemass = (0, 1, 1, 1)
    opt = SimpleNamespace(gravity=np.array([0, 0, -10]))

    geom_name2id = geom_names.index
    body_name2id = body_names.index


class Physics:
    def __init__(self, *, reached, held, drift):
        self.reached, self.held, self.drift = reached, held, drift
        self.actions = []
        self.robots = [SimpleNamespace(gripper=object(), action_dim=8)]
        self.objects = [SimpleNamespace(name=name, root_body=name, contact_geoms=[name])
                        for name in ("item", "receiver", "protected")]
        self.sim = SimpleNamespace(
            model=Model(),
            data=SimpleNamespace(
                _data=None,
                qpos=np.array([0.0]),
                qvel=np.array([0.0]),
                body_xpos=np.zeros((4, 3)),
                body_xmat=np.tile(np.eye(3), (4, 1, 1)),
                ncon=1,
                contact=[SimpleNamespace(geom1=0, geom2=1, frame=np.diag((1, 1, -1)).ravel())],
            ),
        )

    def step(self, action):
        self.actions.append(action.copy())
        self.sim.data.qpos[0] += action[0]
        self.sim.data.qvel[0] = action[0]
        self.sim.data.body_xpos[3, 0] = .075 if len(self.actions) == 1 and self.drift else 0

    def check_contact(self, item, gripper):
        assert item.name == "item"
        assert any(robot.gripper is gripper for robot in self.robots)
        return self.held

    def _eval_predicate(self, relation):
        assert relation == ("open", "drawer")
        return len(self.actions) not in (2, 3)


class Adapter:
    def __init__(self, benchmark, *, reached, held, drift):
        self.physics = Physics(reached=reached, held=held, drift=drift)
        self.native_env = self.physics
        if benchmark == "libero-pro":
            # LIBERO forwards sim and robots; task objects are inside env.
            self.native_env = SimpleNamespace(env=self.physics, sim=self.physics.sim,
                                              robots=self.physics.robots, step=self.physics.step)
        else:
            self.physics.robots.append(SimpleNamespace(gripper=object(), action_dim=8))
        dimension = 8 if benchmark == "libero-pro" else 16
        self.action_bounds = -np.ones(dimension), np.ones(dimension)

    def check_success(self):
        return bool(self.physics.reached and self.physics.actions)


def _force(model, data, index, wrench):
    assert model is data is None
    assert index == 0
    wrench[2] = 10.0


def _run(monkeypatch, benchmark, *, reached=True, held=False, drift=False, stop=.25, protection=None):
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(mj_contactForce=_force))
    adapter = Adapter(benchmark, reached=reached, held=held, drift=drift)
    declaration = {
        "scope": f"{benchmark}:fixture:0", "window_ticks": 10, "goal": "native", "released": ["item"],
        "support": [{"item": "item", "body": "receiver", "geoms": [], "minimum_weight_fraction": .5}],
        "protect": protection or {},
    }
    native = [.25, *([0.0] * 6), .54]
    if benchmark == "robosuite":
        native.extend([0.] * 7 + [-.35])
    state = capture_replay_state(adapter)
    score = score_native_replay(
        adapter, declaration, [native], initial_state=state, stop_state={"qpos": [stop], "qvel": [.25]},
        native_at_stop=reached, native_first_step=1 if reached else None,
    )
    return score, adapter.physics.actions


@pytest.mark.parametrize("benchmark", ["libero-pro", "robosuite"])
def test_replay_keeps_each_last_native_gripper_and_scores_exactly_ten(monkeypatch, benchmark):
    score, actions = _run(monkeypatch, benchmark)
    neutral = [0.0] * 7 + [.54]
    if benchmark == "robosuite":
        neutral.extend([0.0] * 7 + [-.35])
    assert [action.tolist() for action in actions[1:]] == [neutral] * 10
    assert score["strategy_native_first_success_step"] == 1
    assert score["scoring_native_first_success_step"] == 2
    assert score["native_stable_at_stop_and_ten_ticks"] is True
    assert score["independent_success"] is True
    assert score["replay_steps"] == 1
    assert score["scoring_steps"] == 10
    assert score_common_receipt(json.loads(json.dumps(score)))["independent_success"] is True


def test_native_success_while_held_and_support_without_native_success(monkeypatch):
    held, _ = _run(monkeypatch, "libero-pro", held=True)
    assert held["native_stable_at_stop_and_ten_ticks"] is True
    assert held["released"] == {"item": False}
    assert held["independent_success"] is False

    supported, _ = _run(monkeypatch, "libero-pro", reached=False)
    assert supported["allowed_support"] == {"item": True}
    assert supported["strategy_native_at_stop"] is False
    assert supported["independent_success"] is False


def test_scoring_window_first_hit_is_separate_from_strategy_success(monkeypatch):
    score, _ = _run(monkeypatch, "libero-pro", reached=False)
    for sample in score["endpoints"][1:]:
        sample["native_goal"] = True
    result = score_common_receipt(score)
    assert result["strategy_native_first_success_step"] is None
    assert result["strategy_native_at_stop"] is False
    assert result["scoring_native_first_success_step"] == 2
    assert result["scoring_native_ten_ticks"] is True
    assert result["native_stable_at_stop_and_ten_ticks"] is False
    assert result["independent_success"] is False


def test_transient_protection_loss_survives_recovery(monkeypatch):
    protection = {"distractor": {"object": "protected", "translation_m": .02, "tilt_rad": .25},
                  "established_drawer": {"predicate": ["open", "drawer"], "establish_ticks": 2}}
    score, _ = _run(monkeypatch, "libero-pro", drift=True, protection=protection)
    assert score["protection_trace"][-1] == {"distractor": True, "established_drawer": True}
    assert score["protection"] == {
        "distractor": {"start": 0, "first_lost": 1, "satisfied": False},
        "established_drawer": {"start": 1, "first_lost": 2, "satisfied": False},
    }
    assert score["independent_success"] is False


def test_bad_stop_never_opens_score_window(monkeypatch):
    score, actions = _run(monkeypatch, "robosuite", stop=.5)
    assert len(actions) == 1
    assert score["score_status"] == "technical_missing"
    assert score["independent_success"] is None
    assert score["scoring_steps"] == 0


def test_rejects_truncated_window_and_conflicting_force(monkeypatch):
    score, _ = _run(monkeypatch, "libero-pro")
    full = score["endpoints"]
    score["endpoints"] = full[:-1]
    with pytest.raises(ValueError, match="ten consecutive"):
        score_common_receipt(score)
    score["endpoints"] = full
    full[-1]["support"]["item"]["weight_fraction"] = .0
    with pytest.raises(ValueError, match="disagrees with measured"):
        score_common_receipt(score)


def test_journal_filters_scoring_control_and_requires_return_confirmation(tmp_path):
    path = tmp_path / "actions.jsonl"
    rows = [{"step": 1, "phase": phase, "action": [0.0, 1.0]}
            for phase in ("issued", "returned", "observation_ready")]
    rows.append({"step": 2, "phase": "issued", "action": [0.0, 0.0], "scoring_only": True})
    path.write_text("\n".join(map(json.dumps, rows)))
    assert read_native_actions(path, 1) == [[0, 1]]
    del rows[1]
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="inconsistent controls"):
        read_native_actions(path, 1)


def test_registered_denominator_retains_bad_and_missing_cells():
    old = {1: {"score_status": "true", "independent_success": True, "strategy_native_at_stop": True}}
    new = {
        1: {"score_status": "false", "independent_success": False, "strategy_native_at_stop": True},
        2: {"score_status": "technical_missing", "independent_success": None},
        3: {"score_status": "unknown", "independent_success": None, "program_status": "compile_rejected",
            "zero_actions": True},
    }
    result = compare_registered_scores([1, 2, 3, 4], old, new)
    assert result["registered"] == 4
    assert result["score_counts"]["candidate"] == {"false": 1, "technical_missing": 1, "unknown": 1, "not_started": 1}
    assert result["zero_actions"]["candidate"] == 1
    assert result["delta"]["independent"] == {"loss": 1, "unresolved": 3}
    assert result["delta"]["native_stop"] == {"double_success": 1, "unresolved": 3}


def test_hinge_only_task_declares_inapplicable_manipulation_obligations():
    declaration = common_declaration("libero-pro:libero_90:28")
    assert {key: declaration[key] for key in ("released", "support", "protect")} == {
        "released": [], "support": [], "protect": {},
    }
