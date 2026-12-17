from dataclasses import asdict, replace
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.artifacts import RunRecorder
from cap_harness.contracts import CameraObservation, PointCloud, Pose, StepResult
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor
from cap_harness.validation.evaluators.vericap import (
    ContractAuditOracle,
    SubgoalAuditOracle,
    audit_declaration,
)
from cap_harness.vericap.calibration import calibrate, calibrated_for, calibration_support, deployment_risk
from cap_harness.vericap.contract_session import ContractSession
from cap_harness.vericap.evidence import (
    AttachmentHandoff,
    Requirement,
    choose_mode,
    depth_patch_offset,
    observed_cylinder_handoff,
    paired_statistics,
)
from cap_harness.vericap.release import (
    Manifest,
    ReleaseStore,
    load_receipt,
    matching_pairs,
    validate_confirmation,
)
from cap_harness.vericap.session import (
    PUBLIC_NAMES,
    GeometryWitness,
    ManagedSession,
    basket_placement,
    changed_from,
    geometry_witness,
    verified_wrist_containment,
)
from cap_harness.vericap.task import StageGraph, task_declaration


def handoff(offset, *, relative=None):
    return AttachmentHandoff(
        "object", "primary", "old", "base", 10, 40, "trace:10", (1, 0, 0, 0),
        offset, 0.01, (0.0, 0.0), object_in_eef=relative, angular_error_rad=0.01,
    )


def test_frozen_placement_consumes_both_measured_offsets_and_requires_rotation_evidence():
    for offset, expected in ((0.04, 0.165), (0.09, 0.215)):
        payload = handoff(offset)
        assert payload.usable("object", "primary", "base", 20, 0.02)
        assert not payload.usable("object", "primary", "base", 41, 0.02)
        assert payload.placement_pose((0, 0, 0.12), 0.005).position[2] == pytest.approx(expected)
    goal = Pose((1, 2, 3), (1, 0, 0, 0), "base")
    payload = handoff(0.04)
    assert payload.placement_pose((0, 0, 0), 0, object_goal=goal) is None
    payload = replace(payload, object_in_eef=Pose((0, 0, 0.1), (1, 0, 0, 0), "eef"))
    assert payload.placement_pose(
        (0, 0, 0), 0, object_goal=goal, angular_tolerance_rad=0.02,
    ).position.tolist() == pytest.approx([1, 2, 2.9])


def test_missing_and_invalidated_attachment_prevent_dependent_motion():
    manifest = Manifest("anchor", "robosuite:cube_stack:0", strategy="reference")
    calls = []
    registry = ToolRegistry(shared_public_names=PUBLIC_NAMES)
    registry.add("open_gripper", lambda: calls.append("open"), layer="action", capability="test", public=True)
    session = ManagedSession(manifest, None, max_steps=100, clock=lambda: 20)
    executor = session.executor(registry)
    assert not executor.execute_program('result = vericap_place("support")').result["ok"]
    assert calls == []
    session.caller, session.handoff = "support", handoff(0.04)
    session.flow.commit("grasp")
    session.flow.relations[session.attachment] = True
    result = executor.execute_program('open_gripper()\nresult = vericap_place("support")')
    assert calls == ["open"]
    assert result.result["reason"] == "missing_current_attachment"


def test_contradicted_attachment_and_displaced_protection_block_place(monkeypatch):
    manifest = Manifest("anchor", "robosuite:cube_stack:0", strategy="reference")
    session = ManagedSession(manifest, None, max_steps=100, clock=lambda: 20)
    actions = []
    monkeypatch.setattr(session, "_wrist", lambda: Pose((0, 0, 1), (1, 0, 0, 0), "base"))
    monkeypatch.setattr(session, "_verify_attachment", lambda _wrist: actions.append("contradiction") or False)
    session.caller = "table"
    session.flow.commit("grasp")
    session.flow.relations[session.attachment] = True
    session.handoff = replace(handoff(0.04), role=session.scene.target)
    assert session.place("table")["reason"] == "attachment_lost_before_transport"
    assert session.handoff is None
    assert actions == ["contradiction"]

    session.handoff = replace(handoff(0.04), role=session.scene.target)
    session.flow.relations[session.attachment] = True
    session.keeper = GeometryWitness((0, 0, 0), (0, 0, 0.02), (0, 0, 0.04), "base", 900, "base")
    moved = replace(session.keeper, center=(0.04, 0, 0.02))
    monkeypatch.setattr(session, "_verify_attachment", lambda _wrist: True)
    monkeypatch.setattr(session, "_find", lambda _role: moved)
    monkeypatch.setattr(session, "_transport", lambda _path: pytest.fail("transport was dispatched"))
    assert session.place("table")["reason"] == "protected_relation_broken"
    assert session.receipt["episode_protected"] is False


def test_transport_exception_and_free_gripper_commands_invalidate_handoff(monkeypatch):
    session = ManagedSession(
        Manifest("anchor", "robosuite:cube_stack:0", strategy="reference"),
        None, max_steps=100, clock=lambda: 20,
    )
    session.handoff = handoff(.04)
    session.flow.commit("grasp")
    session.flow.commit("transport")
    session.flow.relations[session.attachment] = True

    def fail(_path):
        raise RuntimeError("simulated partial execution")

    monkeypatch.setattr(session, "transit", fail, raising=False)
    with pytest.raises(RuntimeError, match="partial execution"):
        session._transport(())
    assert session.handoff is None and not session.controlled
    assert "transport" not in session.flow.completed

    session.handoff = handoff(.04)
    session.flow.relations[session.attachment] = True
    session.controlled = True
    session.before_motion("set_gripper")
    assert session.handoff is None


def test_trace_keeps_nested_indices_and_geometry_is_lightweight(tmp_path):
    recorder = RunRecorder(
        output_root=tmp_path, benchmark="robosuite", suite="cube_stack", task_id=0,
        task_name="cube_stack", seed=1, max_steps=100, slim_eval=True,
    )
    registry = ToolRegistry(shared_public_names=PUBLIC_NAMES)
    executor = ProgramExecutor(registry, recorder=recorder)
    cloud = PointCloud(np.ones((100, 3)), "base")
    registry.add("vericap_point_bounds", geometry_witness, layer="vericap_geometry",
                 capability="test", public=True)
    lookup = executor.public_namespace()["vericap_point_bounds"]
    registry.add("vericap_place", lambda: lookup(cloud, "test:point-cloud"),
                 layer="vericap_stage", capability="test", public=True)
    result = executor.execute_program("result = vericap_place()")
    assert result.ok
    assert [(entry.index, entry.parent_index) for entry in result.calls] == [(0, None), (1, 0)]
    assert not list(recorder.root.rglob("*.npy"))
    recorder.finalize(program_ok=True, task_success=True, termination_reason="task_succeeded",
                      program_result=result)
    assert "test:point-cloud" in (recorder.root / "trace/events.jsonl").read_text()


def test_statistics_retains_unknown_side_and_gate_preserves_anchor_on_rejection(tmp_path):
    requirements = Requirement(0.02, True, 100, 10)
    unknown = {"holding": None, "stage_protected": True, "protection_window": "boundary",
               "ticks": 50, "handoff": {"error_m": 0.01}}
    positive = {**unknown, "holding": True, "evaluation_terminal": True}
    assert paired_statistics([(unknown, positive)], requirements)["acceptability_bounds"] == [0, 1]
    store = ReleaseStore(tmp_path / "release.json")
    old = Manifest("anchor", "robosuite:cube_stack:0", strategy="reference")
    store.update("initialize", manifest=old)
    with pytest.raises(ValueError, match="unavailable"):
        store.update("activate", version="missing")
    assert store.active() == old


def test_layout_reuse_counts_once_and_forelook_tie_uses_reference():
    shared = {"scope": "scope", "features": {"contact": "vertical"}, "layout": [1, 2, 3]}
    a = {**shared, "caller": "support"}
    b = {**shared, "caller": "table"}
    pool = {"pairs": [(a, a), (b, b)]}
    assert matching_pairs(pool, "scope", shared["features"], "table", direct=False) == [(b, b)]
    assert choose_mode(
        "forelook", Requirement(0.02, True, 100, 10), {"new": 5, "old": 5}, [], min_support=2,
    ) == ("old", "reference_tie")


def test_public_basket_check_handles_clear_exterior_and_occlusion():
    basket = GeometryWitness((0.52, 0.18, 0.014), (0.66, 0.25, 0.09), (0.67, 0.33, 0.14),
                             "base", 10000, "basket")
    inside = GeometryWitness((0.56, 0.23, 0.025), (0.59, 0.25, 0.07), (0.62, 0.28, 0.11),
                             "base", 2500, "can")
    outside = GeometryWitness((0.71, 0.22, 0.006), (0.77, 0.25, 0.05), (0.78, 0.28, 0.065),
                              "base", 2554, "outside")
    occluded = replace(inside, point_count=339)
    assert basket_placement(inside, basket, inside) is True
    assert basket_placement(outside, basket, inside) is False
    assert basket_placement(occluded, basket, inside) is None
    assert basket_placement(replace(inside, frame="camera"), basket, inside) is None
    assert changed_from(outside, inside) is True


def test_audit_starts_after_settling_and_reports_abort_damage():

    state = SimpleNamespace(
        body_xpos=np.array([[0, 0, .80], [.1, 0, .835]], dtype=float),
        body_xquat=np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=float),
        qpos=np.array([.80, .835]),
    )
    cube_a, cube_b = SimpleNamespace(root_body="A"), SimpleNamespace(root_body="B")
    env = SimpleNamespace(
        cubeA=cube_a, cubeB=cube_b, robots=[SimpleNamespace(gripper=None)],
        sim=SimpleNamespace(
            data=state, model=SimpleNamespace(body_name2id={"A": 0, "B": 1}.__getitem__),
        ),
        _check_grasp=lambda *_: False, check_contact=lambda *_: False,
    )
    oracle = SubgoalAuditOracle(env, audit_declaration("robosuite:cube_stack:0"))
    oracle.mark("initial:support", 0)
    state.body_xpos[1, 2] -= .013
    oracle.after_step(1)
    oracle.mark("decision", 2)
    for step in (3, 4, 5):
        oracle.after_step(step)
    oracle.mark("grasp", 5)
    state.body_xpos[1, 0] += .03
    oracle.after_step(6)
    result = oracle.report()
    assert result["stage_protected"] is True
    assert result["episode_protected"] is False
    assert result["max_protected_translation_m"] == pytest.approx(.03)
    assert result["placed"] is False
    assert result["protocol_success"] is False


def test_outcome_reuse_uses_stage_and_unknown_bounds_and_requires_compatible_protection():
    requirement = Requirement(.02, True, 100, 10, protected_role="green")
    old = {
        "holding": False, "stage_protected": True, "episode_protected": True,
        "protection_window": "boundary", "protected_role": "green", "ticks": 20,
        "handoff": None, "evaluation_terminal": None,
    }
    new = {**old, "holding": True, "episode_protected": False,
           "handoff": {"error_m": .01}, "evaluation_terminal": True}
    summary = paired_statistics([(old, new)], requirement)
    assert summary["acceptability_bounds"] == [1, 1]
    assert summary["tau_bounds"] == [0, 1]
    assert requirement.acceptable({**new, "protected_role": "blue"}) is None
    assert replace(requirement, protection_window="full_stage").acceptable(new) is None
    for strategy in ("forelook", "direct_tau", "outcome_reuse"):
        assert choose_mode(strategy, requirement, {"old": None, "new": 20}, [], min_support=2)[0] == "new"


def test_calibration_can_enable_reuse_on_disjoint_compatible_layouts():
    requirement = Requirement(.02, True, 100, 10, protected_role="green")
    row = {
        "scope": "scope", "caller": "support", "protocol": "pick-place-v3", "layout_id": "one",
        "features": {"width_m": .05, "grasp_contract": "same"},
        "requirement": asdict(requirement), "holding": True, "stage_protected": True,
        "protection_window": "boundary", "protected_role": "green", "ticks": 20,
        "handoff": {"error_m": .01}, "evaluation_terminal": True,
    }
    old = {**row, "holding": False}
    training = {"layouts": [[1]], "pairs": [(old, row)]}
    validation = {"layouts": [[2]], "pairs": [(old, row)]}
    with pytest.raises(ValueError, match="independent"):
        calibrate(training, training, min_layouts=1, max_false_acceptance=0)
    pool = calibrate(training, validation, min_layouts=1, max_false_acceptance=0)
    assert calibrated_for(pool, "scope", "support", row["features"], requirement)
    relaxed = replace(requirement, remaining_ticks=86, suffix_ticks=18, handoff_error_m=.03)
    assert calibrated_for(pool, "scope", "unseen_caller", row["features"], relaxed)
    assert calibration_support(pool, "scope", "unseen_caller", row["features"], relaxed)["held_out_caller"] == {
        "accepted_layouts": 1, "failed_continuations": 0,
    }
    for incompatible in (
        replace(requirement, remaining_ticks=29),
        replace(requirement, handoff_error_m=.009),
        replace(requirement, target_relation="different"),
        replace(requirement, protection_window="full_stage"),
        replace(requirement, handoff_kind="se3"),
    ):
        assert not calibrated_for(pool, "scope", "unseen_caller", row["features"], incompatible)
    newly_accepted_failure = {
        **row, "handoff": {"error_m": .025}, "evaluation_terminal": False,
    }
    expanded = {**validation, "pairs": [(newly_accepted_failure, row)]}
    expanded_pool = calibrate(training, expanded, min_layouts=1, max_false_acceptance=0)
    assert calibrated_for(expanded_pool, "scope", "support", row["features"], requirement)
    assert not calibrated_for(expanded_pool, "scope", "unseen_caller", row["features"], relaxed)
    assert not calibrated_for(
        pool, "scope", "support", {"width_m": .05, "grasp_contract": "different"}, requirement,
    )
    assert choose_mode(
        "outcome_reuse", requirement, {"old": 20, "new": 30}, [(old, row)],
        min_support=1, calibrated=True,
    ) == ("new", "estimated_gain")


def test_cli_calibration_distinguishes_caller_identity_from_suffix_class(tmp_path):
    requirement = Requirement(.025, True, 120, 15, protected_role="green", target_relation="table_surface")
    features = {"grasp_contract": "cubes", "width_m": .048}

    def row(caller, layout):
        return {
            "scope": "robo", "caller": caller, "layout_id": layout, "protocol": "pick-place-v3",
            "features": features, "requirement": asdict(requirement), "holding": True,
            "stage_protected": True, "protected_role": "green", "protection_window": "boundary",
            "handoff": {"error_m": .012}, "ticks": 30, "evaluation_terminal": True,
        }

    def pool(name, layouts, rows):
        path = tmp_path / name
        path.write_text(json.dumps({
            "registered": len(rows), "layouts": layouts,
            "pairs": [[{**item, "holding": False}, item] for item in rows],
        }))
        return path

    def cli(*args):
        output = subprocess.check_output([sys.executable, "-m", "cap_harness.vericap", *map(str, args)])
        return json.loads(output)

    trained = pool("training.json", [[1]], [row("table-a", "train")])
    held_out = pool("validation.json", [[2], [3]], [row("table-a", "v1"), row("table-b", "v2")])
    fitted = tmp_path / "calibrated.json"
    cli("calibrate", "--training", trained, "--validation", held_out, "--min-layouts", 1,
        "--max-false-acceptance", 0, "--output", fitted)
    (tmp_path / "source").mkdir()
    (tmp_path / "outcome.json").write_text(json.dumps({
        "task_success": True, "program_ok": True, "termination_reason": "task_succeeded",
    }))
    for suffix, eligible in (("table_surface", True), ("small_support_stack", False)):
        query = row("table-b", "query")
        query.update(
            requirement=asdict(replace(requirement, target_relation=suffix, remaining_ticks=110)),
            preflight={"old": 30, "new": 30}, manifest={"min_support": 1},
        )
        (tmp_path / "source/vericap.json").write_text(json.dumps(query))
        result = cli("compare", fitted, tmp_path)["calibration"]
        assert result["eligible"] is eligible
        assert result["same_caller"]["accepted_layouts"] == int(eligible)
        assert result["held_out_caller"]["accepted_layouts"] == int(eligible)


def test_dependency_graph_reopens_descendants_only():
    graph = StageGraph({"place": ["open", "grasp"], "retreat": ["place"], "open": [], "grasp": []})
    assert graph.order == ("open", "grasp", "place", "retreat")
    for name in graph.order:
        assert graph.ready(name)
        graph.commit(name)
    graph.reopen("grasp")
    assert graph.completed == {"open"}
    with pytest.raises(ValueError, match="cycle"):
        StageGraph({"place": ["grasp"], "grasp": ["place"]})


def test_cylinder_handoff_accounts_for_cross_view_error_and_depth_floor():
    theta = np.linspace(-.8, .8, 21)
    height = np.linspace(-.09, .09, 21)
    points = np.array([[.48+.024*np.cos(a), .03+.024*np.sin(a), .20+z] for a in theta for z in height])
    external = PointCloud(points=points + (.018, 0, 0), frame="base")
    closeup = PointCloud(points=points, frame="base")
    label = PointCloud(points=points[np.abs(points[:, 2] - .20) < .041], frame="base")
    pose = Pose((.52, .0, .25), (1, 0, 0, 0), "base")
    camera = Pose((.69, .03, .22), (1, 0, 0, 0), "base")
    handoff, metrics = observed_cylinder_handoff(
        "bottle", pose, external, closeup, label, camera, step=20, valid_until=60, depth_floor_m=.008,
    )
    assert handoff.object_in_eef is not None
    assert metrics["cross_view_center_delta_m"] == pytest.approx(.018, abs=.002)
    assert handoff.error_m == pytest.approx(.008 + metrics["cross_view_center_delta_m"])
    assert handoff.angular_error_rad > .04
    assert not handoff.usable("bottle", "primary", "base", 30, .02)


def test_cylinder_partial_axial_overlap_and_outliers():
    theta = np.linspace(-.85, .85, 30)
    heights = np.linspace(.12, .30, 40)
    points = np.array([[.48+.026*np.cos(a), .03+.026*np.sin(a), z] for a in theta for z in heights])
    close = points[points[:, 2] < .215]
    exterior = points[points[:, 2] > .195]
    noise = np.repeat([[.16, .58, .02]], 12, axis=0)
    pose = Pose((.52, .0, .25), (1, 0, 0, 0), "base")
    camera = Pose((.69, .03, .22), (1, 0, 0, 0), "base")
    result, metrics = observed_cylinder_handoff(
        "bottle", pose, PointCloud(np.vstack((exterior, noise)), "base"),
        PointCloud(np.vstack((close, noise)), "base"), PointCloud(close, "base"), camera,
        step=20, valid_until=60, depth_floor_m=.008,
    )
    assert result is not None
    np.testing.assert_allclose(metrics["fitted_bottom_m"], [.48, .03, .12], atol=.006)
    assert metrics["radius_m"] == pytest.approx(.026, abs=.003)
    assert result.error_m < .02


def test_depth_patch_tracks_rail_motion_without_accepting_an_occluded_or_moved_camera():
    pose = Pose((0, 0, 0), (1, 0, 0, 0), "base")
    intrinsics = np.array([[400., 0., 40.], [0., 400., 40.], [0., 0., 1.]])
    color = np.zeros((80, 80, 3), dtype=np.uint8)
    depth = np.full((80, 80), 1.2)
    ys, xs = np.mgrid[20:29, 15:57]
    points = np.stack(((xs - 40) * .002, (ys - 40) * .002, np.full(xs.shape, .8)), axis=-1)
    pixels = np.broadcast_to(np.array([170, 150, 130], dtype=np.uint8), (*xs.shape, 3))
    cloud = PointCloud(points.reshape(-1, 3), "base", pixels.reshape(-1, 3))
    color[ys, xs], depth[ys, xs] = pixels, .8
    reference = CameraObservation(color, depth, intrinsics, "camera", pose)
    axis = np.array([0., 1., 0.])
    assert depth_patch_offset(cloud, reference, reference, axis) == 0.
    moved = replace(reference, rgb=np.roll(color, 9, axis=0), depth_m=np.roll(depth, 9, axis=0))
    assert depth_patch_offset(cloud, reference, moved, axis) == pytest.approx(.018, abs=.003)
    aimed_elsewhere = replace(moved, camera_pose=Pose((.02, 0, 0), (1, 0, 0, 0), "base"))
    assert depth_patch_offset(cloud, reference, aimed_elsewhere, axis) is None
    occluded = replace(reference, rgb=np.zeros_like(color), depth_m=np.full_like(depth, .4))
    assert depth_patch_offset(cloud, reference, occluded, axis) is None


def test_attachment_audit_confirms_carried_assembly_and_rejects_member_left_behind():
    oracle = ContractAuditOracle.__new__(ContractAuditOracle)
    wrist = np.array([.4, .2, .2])
    initial = np.array([[.41, .21, .02], [.41, .21, .04]])
    previous = initial + (0., 0., .10)
    arrived = previous + (0., 0., .04)
    moved_wrist = wrist + (0., 0., .04)
    oracle.attachment_start = (wrist, initial, initial - wrist)
    oracle.attachment_history = [
        (wrist, previous, previous - wrist),
        (moved_wrist, arrived, arrived - moved_wrist),
    ]
    assert oracle._attachment_verdict(contacts=False) is True
    arrived = np.array([initial[0], arrived[1]])
    oracle.attachment_history[-1] = (moved_wrist, arrived, arrived - moved_wrist)
    assert oracle._attachment_verdict(contacts=False) is False


@pytest.mark.parametrize("verdict", (True, False, None))
def test_dag_terminal_composes_observed_physical_verdict(monkeypatch, verdict):
    scope = "libero-pro:libero_90:28"
    recorder = SimpleNamespace(step_count=0, retain_diagnostics=False)
    session = ContractSession(Manifest("reference", scope), task_declaration(scope), recorder, 30, lambda *_: None)
    monkeypatch.setattr(session, "wrist", lambda: Pose((0, 0, 0), (1, 0, 0, 0), "base"))

    def articulate(_stage):
        session.stage_verdicts[session.node] = verdict
        return verdict is True or session.fail("articulation", "test_rejection")

    monkeypatch.setattr(session, "articulate", articulate)
    assert session.run()["ok"] is (verdict is True)
    assert session.receipt["terminal"] is verdict
    assert "audit" not in task_declaration(scope)
    assert "audit" in audit_declaration(scope)


def test_dag_discards_preservation_confirmed_before_aborted_motion(monkeypatch):
    scope = "libero-pro:libero_90:28"
    recorder = SimpleNamespace(step_count=15, retain_diagnostics=False)
    session = ContractSession(Manifest("reference", scope), task_declaration(scope), recorder, 16, lambda *_: None)
    monkeypatch.setattr(session, "wrist", lambda: Pose((0, 0, 0), (1, 0, 0, 0), "base"))

    def articulate(_stage):
        session.relations[session.node] = {"verdict": True, "static": True, "watch_step": 15}
        recorder.step_count = 16
        return session.fail("motion", "step_limit")

    monkeypatch.setattr(session, "articulate", articulate)
    assert session.run()["ok"] is False
    assert session.receipt["terminal"] is None
    assert session.receipt["relations"]["close_drawer"]["verdict"] is None


def test_wrist_containment_needs_distinct_target_and_external_agreement():
    can = GeometryWitness((.46,.17,.05),(.49,.20,.09),(.52,.23,.13),"base",1000,"can")
    basket = GeometryWitness((.38,.10,.03),(.49,.20,.10),(.60,.30,.16),"base",3500,"basket")
    outside = replace(can, low=(.68,.16,.05), center=(.71,.20,.09), high=(.74,.23,.13))
    assert verified_wrist_containment(can, basket, can, can, basket) is True
    assert verified_wrist_containment(can, basket, can, outside, basket) is None
    assert verified_wrist_containment(outside, basket, can, can, basket) is False
    assert verified_wrist_containment(basket, basket, can, can, basket) is None


def test_release_accepts_complete_routes_and_checker_revocation(tmp_path):
    import json

    scope = "robosuite:cube_stack:0"
    anchor = Manifest("old", scope, strategy="reference")
    candidate = Manifest("candidate", scope, strategy="direct_tau", pairs_file=str(tmp_path / "source-pool.json"))
    evidence = {"scope": scope, "layout_id": "layout-1", "protocol": "pick-place-v3"}
    development = {"layouts": [[1]], "pairs": [
        [dict(evidence, mode=mode, run_dir=str(tmp_path / mode)) for mode in ("old", "new")],
    ]}
    pool = tmp_path / "source-pool.json"
    pool.write_text(json.dumps(development))
    shared = {
        "scope": scope, "layout": [2], "decision_layout": [3], "caller": "table",
        "protocol": "pick-place-v3", "native_prefix": [[0.0]], "holding": True, "placed": True,
        "stage_protected": True, "episode_protected": True, "handoff": {},
        "terminal": True, "mode": "old", "evaluation_terminal": True, "program_ok": True,
        "audit": {"lifted": True, "placed": True, "episode_protected": True},
    }
    confirmations = [{**shared, "manifest": asdict(version)} for version in (anchor, candidate)]
    with pytest.raises(ValueError, match="different dispatched"):
        validate_confirmation(candidate, development, confirmations, reference=anchor)
    confirmations[1]["mode"] = "new"
    with pytest.raises(ValueError, match="complete registered"):
        validate_confirmation(candidate, development | {"pairs": [[{}, {}]]}, confirmations, reference=anchor)
    validate_confirmation(candidate, development, confirmations, reference=anchor)
    confirmations[1]["manifest"]["requested_mode"] = "old"
    with pytest.raises(ValueError, match="forced"):
        validate_confirmation(candidate, development, confirmations, reference=anchor)
    store = ReleaseStore(tmp_path / "release.json")
    store.update("initialize", manifest=anchor)
    state = store.update("revoke-by-checker", checker=anchor.checker)
    assert state["active"] is None
    with pytest.raises(ValueError, match="no eligible"):
        store.active()


def test_load_receipt_preserves_online_verdict_and_scores_constructed_protection(tmp_path):
    from cap_harness.artifacts import atomic_json

    atomic_json(tmp_path / "source/vericap.json", {"caller": "table", "terminal": None})
    atomic_json(tmp_path / "evaluation/vericap.json", {"placed": True, "episode_protected": False})
    atomic_json(tmp_path / "outcome.json", {
        "program_ok": True, "task_success": False, "termination_reason": "program_completed",
    })
    receipt = load_receipt(tmp_path)
    assert receipt["terminal"] is None
    assert receipt["evaluation_terminal"] is False


@pytest.mark.parametrize("protocol", (
    "stage-dag-v1", "vericap-open-v2", "vericap-open-v3",
))
@pytest.mark.parametrize(("label", "expected"), ((False, False), (None, None), ("true", None), (1, None)))
def test_independent_receipt_never_substitutes_native_success(protocol, label, expected):
    from cap_harness.vericap.release import evaluate_receipt

    assert evaluate_receipt(
        {"protocol": protocol}, {"protocol_success": label}, {"task_success": True},
    ) is expected


@pytest.mark.parametrize("protocol", ("pick-place-v1", "pick-place-v2", "pick-place-v3"))
def test_legacy_pick_place_retains_native_and_table_definitions(protocol):
    from cap_harness.vericap.release import evaluate_receipt

    outcome = {"task_success": True}
    audit = {"placed": True, "protected": False}
    assert evaluate_receipt({"protocol": protocol}, audit, outcome) is True
    assert evaluate_receipt({"protocol": protocol, "caller": "table"}, audit, outcome) is False
    assert evaluate_receipt({"protocol": "unknown"}, audit, outcome) is None


def test_slim_keeps_boundary_despite_recent_and_native_success_is_latched(tmp_path):
    from test_artifacts import _observation

    recorder = RunRecorder(
        output_root=tmp_path, benchmark="robosuite", suite="cube_stack", task_id=0,
        task_name="cube_stack", seed=1, max_steps=100, slim_eval=True,
    )
    recorder.last_observation = SimpleNamespace(cameras={})
    recorder.stage_frame("grasp")
    for step in range(10, 100, 10):
        recorder.step_count = step
        recorder.keyframe("recent")
    recorder.enable_native_trace(lambda: True)
    result = StepResult(ok=True, observation=_observation())
    recorder.record_native_result(result, 90, np.ones(2))
    recorder.record_native_result(result, 91, np.ones(2))
    assert not result.terminated
    assert recorder.native_success_step == 90
    recorder.finalize(program_ok=False, task_success=False, termination_reason="program_error", program_result=None)
    assert '"label": "grasp"' in (recorder.root / "media/retention.json").read_text()


def test_stage3_forelook_ranks_candidate_ticks_after_budget_check():
    options = {
        "old": {"grasp_ticks": 40, "suffix_ticks": 161},
        "new": {"grasp_ticks": 38, "suffix_ticks": 167},
    }
    enough = Requirement(.040, False, 265, 225)
    tight = Requirement(.040, False, 264, 225)
    assert choose_mode("forelook", enough, options, [], min_support=1, rank_candidate_cost=True)[0] == "old"
    assert choose_mode("forelook", tight, options, [], min_support=1, rank_candidate_cost=True)[0] == "new"


def test_deployment_calibration_counts_only_realized_accepted_suffixes():
    base = {"action": "rim", "implementation": "frozen", "suffix": "drawer", "accepted": True}
    rows = [
        dict(base, layout="a", terminal=True),
        dict(base, layout="b", terminal=None),
        dict(base, layout="c", accepted=False, terminal=False),
        {"layout": "d", "action": None},
    ]
    report = deployment_risk(rows)
    assert report["registered"] == 4
    assert report["unselected"] == 1
    assert report["selected_without_accepted_suffix"] == 1
    assert report["risk_bounds"] == [0., .5]
    with pytest.raises(ValueError, match="one selected outcome"):
        deployment_risk([*rows, rows[0]])
    with pytest.raises(ValueError, match="forced candidates"):
        deployment_risk([dict(rows[0], forced=True)])


def test_contact_protection_window_ends_before_the_next_primitive():
    from cap_harness.validation.evaluators.vericap_contact import ContactAudit

    layout = SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(3))))
    adapter = SimpleNamespace(
        native_env=SimpleNamespace(env=layout),
        _base_from_world=lambda: np.eye(4),
        check_success=lambda: False,
    )
    oracle = ContactAudit(adapter, {"bindings": {}})
    poses = {"first": np.eye(4), "second": np.eye(4)}
    oracle.pose = lambda role: poses[role].copy()
    oracle.mark("preserve_start:second", 0)
    oracle.after_step(1)
    oracle.mark("preserve_end:second", 1)
    oracle.mark("preserve_start:first", 1)
    poses["second"][0, 3] = .1
    oracle.after_step(2)
    assert oracle.report()["protected_relations"] == {"first": True, "second": True}
    poses["first"][0, 3] = .1
    oracle.after_step(3)
    oracle.mark("preserve_end:first", 3)
    assert oracle.report()["episode_protected"] is False
