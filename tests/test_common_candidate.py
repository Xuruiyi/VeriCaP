import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.validation.common_replay import (
    LAYOUT_FIELDS,
    PROTOCOL,
    _score_handover,
    _score_wipe,
    capture_replay_state,
    common_declaration,
    read_native_actions,
    score_common_receipt,
    score_native_replay,
    score_protection_sensitivity,
)
from cap_harness.validation.evaluators.common_physics import PhysicsSamples, score_protection


@pytest.mark.parametrize("benchmark, suite, tasks", [
    ("libero-pro", "libero_90", (5, 8, 28, 31, 40, 57, 63, 74, 87)),
    ("libero-pro", "libero_goal", (2,)),
    ("robosuite", "pick_place_single", (0,)),
    *[("robosuite", task, (0,))
      for task in ("cube_restack", "nut_assembly", "spill_wipe", "two_arm_handover")],
])
def test_candidate_scopes_have_a_versioned_native_and_physical_contract(benchmark, suite, tasks):
    for task in tasks:
        scope = f"{benchmark}:{suite}:{task}"
        declaration = common_declaration(scope)
        assert declaration["declaration_version"] == 2
        assert declaration["window_ticks"] == 10
        assert declaration["roles"]
        assert declaration["native_goal"]
        assert {field for field in ("released", "support", "protect", "physical") if not declaration[field]} == set(
            declaration["not_applicable"]
        )
        declaration["roles"].clear()
        assert common_declaration(scope)["roles"]


class ReplayEnv:
    def __init__(self):
        self.actions = []
        self.robots = [SimpleNamespace(gripper=object(), action_dim=8)]
        model = SimpleNamespace(**{field: np.ones((2, 3)) for field in LAYOUT_FIELDS})
        self.sim = SimpleNamespace(model=model, data=SimpleNamespace(qpos=np.zeros(1), qvel=np.zeros(1)))
        self.native_env = self
        self.action_bounds = -np.ones(8), np.ones(8)

    def step(self, action):
        self.actions.append(action.tolist())
        self.sim.data.qpos[0] += action[0]

    def check_success(self):
        return self.sim.data.qpos[0] > 0


def _replay(*, change_initial=False, change_source_vector=False):
    env = ReplayEnv()
    state = capture_replay_state(env)
    if change_initial:
        state["layout_state"]["body_pos"][0][0] += .001
    action = [.25, *[0.] * 6, -.25]
    source_action = [0.] * 8 if change_source_vector else list(action)
    stop = {"qpos": [.25], "qvel": [0.]}
    receipt = score_native_replay(
        env, common_declaration("libero-pro:libero_90:28"), [action],
        initial_state=state, stop_state=stop, native_at_stop=True, native_first_step=1,
        expected_ticks=[{**stop, "goal": True, "action": source_action}],
    )
    return receipt, env.actions


def test_v2_replay_rejects_static_scene_mismatch_even_when_qpos_and_qvel_match():
    receipt, actions = _replay(change_initial=True)
    assert receipt["scoring_protocol"] == PROTOCOL
    assert receipt["initial_state_max_error"] == {"qpos": 0., "qvel": 0.}
    assert receipt["independent_success"] is None
    assert "model layout differs" in receipt["issue"]
    assert actions == []


def test_v2_replay_rejects_a_different_source_action_before_stepping():
    receipt, actions = _replay(change_source_vector=True)
    assert receipt["score_status"] == "technical_missing"
    assert "issued vector differs" in receipt["issue"]
    assert actions == []


def test_v2_recomputes_terminal_only_after_consistent_controls_and_endpoints():
    receipt, actions = _replay()
    assert receipt["initial_layout_matches"] is True
    assert len(actions) == 11
    assert actions[1:] == [[0.] * 7 + [-.25]] * 10
    assert score_common_receipt(json.loads(json.dumps(receipt)))["independent_success"] is True
    receipt["declaration"]["roles"] = {}
    with pytest.raises(ValueError, match="differs from the registered"):
        score_common_receipt(receipt)


def test_journal_rejects_observation_before_issued_action(tmp_path):
    path = tmp_path / "journal"
    path.write_text("\n".join(json.dumps({"phase": phase, "step": 1, "action": [0.]})
                              for phase in ("observation_ready", "issued", "returned")))
    with pytest.raises(ValueError, match="inconsistent controls"):
        read_native_actions(path, 1)


def test_protection_starts_at_independently_observed_stage_and_records_later_loss():
    obligations = common_declaration("libero-pro:libero_90:8")["protect"]
    name = "opened_top_drawer"
    relation = [{name: value} for value in (True, True, True, False, True, True, True, True, False, True)]
    ready = [{name: step == 7} for step in range(9)]
    score = score_protection(relation, obligations, 8, stages=ready)
    assert score[name] == {"start": 7, "first_lost": 8, "satisfied": False}
    no_anchor = score_protection(relation, obligations, 8, stages=ready, anchors={name: None})
    assert no_anchor[name] == {"start": None, "first_lost": None, "satisfied": None}


def test_historical_score_and_frozen_stage_sensitivity_are_separate():
    declaration = common_declaration("libero-pro:libero_90:64", version=1)
    name = "established_nesting"
    samples = [
        {"step": step, "native_goal": True, "released": dict.fromkeys(declaration["released"], True),
         "support": {spec["item"]: {"supported": True, "weight_fraction": 1.}
                     for spec in declaration["support"]}}
        for step in range(7, 18)
    ]
    score = {"scoring_protocol": "vericap-common-ten-v1", "replay_status": "complete", "strategy_steps": 7,
             "declaration": declaration, "strategy_native_trace": [False] * 7 + [True], "endpoints": samples,
             "protection_trace": [{name: value} for value in [True] * 3 + [False] + [True] * 14]}
    audit = {"window_ticks": 3, "protection_start": {"stack": 7},
             "boundaries": [{"boundary": "stage_end:nest", "step": 7, "native_relations": {"stack": True}}]}
    result = score_protection_sensitivity(score, audit)
    assert result["historical"]["independent_success"] is False
    assert result["historical"]["protection"][name]["first_lost"] == 3
    assert result["stage_window"]["independent_success"] is True
    assert result["stage_window"]["protection"][name]["start"] == 7
    audit["boundaries"][0]["native_relations"]["stack"] = False
    with pytest.raises(ValueError, match="boundary conflicts"):
        score_protection_sensitivity(score, audit)


def test_wipe_requires_each_clearing_event_to_have_tool_contact_during_strategy():
    def sample(names, contact):
        return {"cleared_regions": names, "tool_surface_contact": contact}

    trace = [sample([], False), sample(["a"], True), sample(["a", "b"], True), sample(["a", "b"], False)]
    assert _score_wipe(trace, 2, ["a", "b"]) is True
    assert _score_wipe(trace, 1, ["a", "b"]) is False
    trace[2]["tool_surface_contact"] = False
    assert _score_wipe(trace, 2, ["a", "b"]) is False
    trace[2]["tool_surface_contact"] = None
    assert _score_wipe(trace, 2, ["a", "b"]) is None


def test_handover_requires_actual_primary_lift_then_overlap_and_elevated_receiver_hold():
    def sample(primary, secondary, clearance):
        return {"primary_grasp": primary, "secondary_handle_grasp": secondary, "clearance_m": clearance}

    held = sample(False, True, .12)
    trace = [sample(False, False, 0.), sample(True, False, .12), sample(True, True, .12), held, held]
    assert _score_handover(trace, 3, .10) is True
    assert _score_handover([trace[0], held, held, held, held], 3, .10) is False
    assert _score_handover([*trace[:-1], sample(False, True, .05)], 3, .10) is False
    trace[2] = None
    assert _score_handover(trace, 3, .10) is None


def test_nut_aperture_checks_the_real_cross_section_and_vertical_overlap():
    nut = SimpleNamespace(name="SquareNut", root_body="nut", contact_geoms=("nut_geom",))
    model = SimpleNamespace(
        body_names=("world", "nut", "peg1"), body_name2id=("world", "nut", "peg1").index,
        body_parentid=(0, 0, 0), geom_bodyid=(1, 2, 2, 0), geom_contype=(1, 1, 0, 1),
        geom_names=("nut_geom", "peg_geom", "peg_visual", "table_collision"),
        geom_name2id=("nut_geom", "peg_geom", "peg_visual", "table_collision").index,
        geom_size=np.array([[0., 0., 0.], [.016, .016, .10], [.016, .016, .10], [0., 0., 0.]]),
    )
    data = SimpleNamespace(
        body_xmat=np.tile(np.eye(3), (3, 1, 1)), geom_xmat=np.tile(np.eye(3), (4, 1, 1)),
        body_xpos=np.zeros((3, 3)), geom_xpos=np.zeros((4, 3)),
    )
    env = SimpleNamespace(nuts=[nut], model=SimpleNamespace(mujoco_objects=[nut]),
                          sim=SimpleNamespace(model=model, data=data))
    physics = PhysicsSamples(env, common_declaration("robosuite:nut_assembly:0"))
    assert physics.physical(endpoint=True)["seated_square_nut"] is True
    data.geom_xpos[1, 0] = .01
    assert physics.physical(endpoint=True)["seated_square_nut"] is False
    data.geom_xpos[1] = [0., 0., -.11]
    assert physics.physical(endpoint=True)["seated_square_nut"] is False


@pytest.mark.parametrize("duplicate_in_environment", (False, True))
def test_restack_binds_cubes_from_the_manipulation_model_and_measures_both_supports(
    monkeypatch, duplicate_in_environment,
):
    cube_a = SimpleNamespace(name="cubeA", root_body="a", contact_geoms=("a_geom",))
    cube_b = SimpleNamespace(name="cubeB", root_body="b", contact_geoms=("b_geom",))
    names = ("table_collision", "a_geom", "b_geom")
    bodies = ("world", "a", "b")
    model = SimpleNamespace(
        _model=None, geom_names=names, geom_name2id=names.index, body_names=bodies, body_name2id=bodies.index,
        body_parentid=(0, 0, 0), geom_bodyid=(0, 1, 2), body_subtreemass=(0., 1., 1.),
        opt=SimpleNamespace(gravity=np.array([0., 0., -10.])),
    )
    upward_contact_frame = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]).ravel()
    data = SimpleNamespace(_data=None, ncon=2, contact=[
        SimpleNamespace(geom1=0, geom2=1, frame=upward_contact_frame),
        SimpleNamespace(geom1=1, geom2=2, frame=upward_contact_frame),
    ])
    gripper = object()

    def check_contact(item, hand):
        assert any(item is cube for cube in (cube_a, cube_b))
        assert hand is gripper
        return False

    def contact_force(_model, _data, index, wrench):
        wrench[0] = (20., 10.)[index]

    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(mj_contactForce=contact_force))
    env = SimpleNamespace(
        model=SimpleNamespace(mujoco_objects=[cube_a, cube_b]),
        sim=SimpleNamespace(model=model, data=data),
        robots=[SimpleNamespace(gripper=gripper)],
        check_contact=check_contact,
    )
    if duplicate_in_environment:
        env.objects_dict = {"cubeA": cube_a}
        env.objects = [cube_a, cube_b]
    physics = PhysicsSamples(env, common_declaration("robosuite:cube_restack:0"))
    endpoints = physics.sample_endpoint(5, True)
    assert endpoints["released"] == {"cubeA": True, "cubeB": True}
    assert endpoints["support"] == {
        "cubeA": {"supported": True, "weight_fraction": 2.},
        "cubeB": {"supported": True, "weight_fraction": 1.},
    }
    env.objects_dict = {"cubeA": cube_b}
    with pytest.raises(ValueError, match="ambiguous physical object binding for cubeA"):
        PhysicsSamples(env, common_declaration("robosuite:cube_restack:0"))


def test_wipe_markers_are_a_separate_arena_registry_and_sample_wiper_contact():
    marker_a = SimpleNamespace(name="contact0")
    marker_b = SimpleNamespace(name="contact1")
    gripper = SimpleNamespace(contact_geoms=["wiper_geom"])
    env = SimpleNamespace(
        num_markers=2, wiped_markers=[marker_b],
        sim=SimpleNamespace(model=SimpleNamespace(geom_names=["table_collision"]), data=object()),
        model=SimpleNamespace(mujoco_objects=[], mujoco_arena=SimpleNamespace(markers=[marker_a, marker_b])),
        robots=[SimpleNamespace(gripper=gripper)],
        check_contact=lambda tool, surface: tool is gripper and surface == "table_collision",
    )
    physics = PhysicsSamples(env, common_declaration("robosuite:spill_wipe:0"))
    assert physics.markers == ["contact0", "contact1"]
    assert physics.physical(endpoint=False)["wiped_by_tool"] == {
        "cleared_regions": ["contact1"], "tool_surface_contact": True,
    }
