"""Regressions for the R4 independent review, with no model or environment rollout."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from vericap_variants_v5 import _object_geoms, _scale_collision_bounds, build_r4_dev_comparison

from cap_harness.vericap.programs import geometry
from cap_harness.vericap.programs.recovery_audit import (
    RegistrationMismatchError,
    initial_state_digest,
    verified_variant_digest,
    verify_slot_identity,
)
from cap_harness.vericap.programs.semantics import ConditionExpr, compile_program, rule_baseline_v5
from cap_harness.vericap.programs.skills import default_skill_registry
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5, _matching_box_top


def test_pull_open_is_open_not_generic_pull():
    instruction = "Pull open the middle drawer of the cabinet"
    plan = compile_program(rule_baseline_v5(instruction), instruction)
    assert [g.key for g in plan.goals] == ["open(middle_drawer)"]


def test_reject_changed_scale_and_protection_parameters(tmp_path):
    plan = build_r4_dev_comparison(tmp_path, 69700000)
    variants = [r["variant_v5"] for r in plan["rows"] if "variant_v5" in r]
    for v in variants:
        assert verified_variant_digest(v) == v["variant_params_sha256"]
    for name, changed in (("scale_xyz", [1.0] * 3), ("design_obligations", {})):
        original = next(v for v in variants if name in v)
        with pytest.raises(RegistrationMismatchError, match="intervention"):
            verified_variant_digest({**original, name: changed})


def test_scaled_collision_bounds_match_compiled_model_with_unnamed_geoms():
    mujoco = pytest.importorskip("mujoco")

    def compile_box(size):
        return mujoco.MjModel.from_xml_string(f"""
        <mujoco><worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <geom type="box" size="0.01 0.01 0.01"/>
          <body name="box_main"><freejoint/>
            <geom name="box_g0" type="box" size="{size} 0.02 0.03"/>
          </body>
        </worldbody></mujoco>""")

    model = compile_box(0.01)
    wrapper = SimpleNamespace(
        geom_bodyid=model.geom_bodyid,
        body_name2id=lambda name: model.body(name).id,
    )
    ids = _object_geoms(wrapper, "box")
    assert ids == [2]
    before = model.geom_aabb.copy()
    old_radius = model.geom_rbound.copy()
    old_bvh = model.bvh_aabb.copy()
    _scale_collision_bounds(model, ids, 1.09)
    np.testing.assert_allclose(model.geom_aabb[2], before[2] * 1.09)
    np.testing.assert_allclose(model.geom_rbound[2], old_radius[2] * 1.09)
    np.testing.assert_allclose(model.geom_aabb[:2], before[:2])
    np.testing.assert_allclose(model.bvh_aabb[-1], old_bvh[-1] * 1.09)


def test_conditional_and_unconditional_goals_do_not_share_one_grasp_order():
    instruction = "put the butter and the milk in the basket"
    plan = compile_program(rule_baseline_v5(instruction), instruction)
    a, b = plan.goals
    b = replace(b, condition=ConditionExpr("is_open", ("top_drawer",)))
    decision = default_skill_registry().select_candidates(
        [a, b], set(), replace(plan, goals=(a, b)), geometry.resolve_bot_capability(None)
    )
    assert all(len(candidate.goals) == 1 for candidate in decision.ranked)


def test_recovery_rejects_substituted_initial_coordinates(tmp_path):
    header = dict(seed=1, qpos=[0.1], qvel=[0.0], layout_state={}, controller={}, internal_timestep=10)
    req = dict(index=1, episode={"seed": 1})
    meta = dict(steps=0, initial_state_sha256=initial_state_digest(header))
    (tmp_path / "request.json").write_text(json.dumps(req))
    (tmp_path / "native.json").write_text(json.dumps(meta))
    (tmp_path / "issued.jsonl").write_text("")
    (tmp_path / "native.jsonl").write_text(json.dumps({**header, "qpos": [0.3]}))
    with pytest.raises(RegistrationMismatchError, match="initial state"):
        verify_slot_identity(tmp_path, req)


def test_can_after_box_keeps_rectangular_occupancy():
    basket = SimpleNamespace(span=np.array([0.18, 0.18]))
    can = SimpleNamespace(kind="can", span=np.array([0.054, 0.054]))
    occupied = [(np.array([0, -0.035]), np.array([0.04, 0.022]))]
    candidates = list(geometry.general_footprints(basket, [can], occupied))
    assert candidates
    assert all(locations[0][1] > 0 for locations, _ in candidates)


def test_unobserved_baseline_blocks_dispatch(monkeypatch):
    instruction = "put the bowl on top of the cabinet without moving the wine bottle"
    plan = compile_program('place("bowl","cabinet_top")', instruction)
    bot = SimpleNamespace(steps=0, p=np.zeros(3), R=np.eye(3), event=lambda *_a, **_k: None)
    monkeypatch.setattr(SolverV5, "_observe_protected_role_xyz", lambda *_: None)
    solver = SolverV5(bot, plan, object())
    with pytest.raises(SolverBlocked, match="no initial observation"):
        solver.execute()


def test_color_and_location_are_required_for_merged_lid():
    def patch(x, rgb):
        grid = np.mgrid[-0.02:0.02:20j, -0.02:0.02:20j]
        xyz = np.stack((grid[0] + x, grid[1], np.zeros_like(grid[0])), axis=-1)
        return SimpleNamespace(xyz=xyz, rgb=np.full_like(xyz, rgb))

    item = SimpleNamespace(top=np.zeros(3), span=np.array([0.08, 0.04]), kind="box")
    dst = np.array([0.14, 0.0, 0.0])
    before = patch(0, [20, 40, 120])
    assert _matching_box_top(before, patch(0.14, [25, 50, 150]), item, dst)
    assert not _matching_box_top(before, patch(0.14, [150, 50, 25]), item, dst)
    assert not _matching_box_top(before, patch(0.18, [25, 50, 150]), item, dst)
