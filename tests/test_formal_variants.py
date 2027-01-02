"""Public development BDDL and asset tests only. No simulation or policy."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from vericap_expansion import registration
from vericap_formal_variants import (
    AXES,
    PAIRS,
    base_text,
    design,
    recipe,
    schedule,
    spec,
    transform,
)
from vericap_formal_variants_audit import check_geometry, check_goals, check_position
from vericap_variants_v5 import scale_geometry

from cap_harness.validation.evaluators.bddl_declarations import parse_bddl_text
from cap_harness.vericap.programs.recovery_audit import (
    RegistrationMismatchError,
    verified_variant_digest,
    verify_fixture_scale,
)


@pytest.fixture(scope="module", autouse=True)
def public_registry():
    pytest.importorskip("libero")


def test_dev30_supplement_preserves_nonselected_components():
    old = recipe(6, ["Semantic"], 1)
    new = recipe(6, ["Semantic"], 1, revision="v5")
    assert "move " in new["paraphrase"]
    assert new["paraphrase"] == old["paraphrase"].replace("place ", "move ")
    for axes in (["Position", "Task"], ["Position", "Environment"]):
        old = recipe(6, axes, 1)
        new = recipe(6, axes, 1, revision="v5")
        assert new == dict(old, revision="v5", shift_mm=[-old["shift_mm"][0], 0])
    axes = ["Semantic", "Task"]
    old, new = recipe(6, axes, 2), recipe(6, axes, 2, revision="v5")
    assert old["task_replacement"] == new["task_replacement"]
    assert old["paraphrase"] != new["paraphrase"]
    for axes, level in ((["Position"], 1), (["Semantic"], 2), (["Object", "Task"], 1)):
        with pytest.raises(ValueError, match="unsupported"):
            recipe(6, axes, level, revision="v5")


def _bundle(tmp_path, index, axes, level):
    from libero.envs.bddl_utils import robosuite_parse_problem

    item = design(index, axes, level)
    meta, decl = spec(item, base_text(index), tmp_path, tag="example")
    path = tmp_path / meta["bddl_relpath"]
    assert "seed" not in meta
    verified_variant_digest(meta)
    return parse_bddl_text(path.read_text()), robosuite_parse_problem(str(path)), meta, decl


def test_disjoint_5c_batches_and_qualification_repeats():
    rows = schedule("5C")
    registration(
        rows,
        version="test",
        accepted_version="test",
        candidate="pending",
        accepted_candidate="pending",
    )
    assert len(rows) == 240
    assert "seed" not in json.dumps(rows)
    models = [r for r in rows if r["arm"] == "model"]
    assert Counter(r["group"] for r in models) == {
        "Combination": 20,
        **dict.fromkeys(AXES, 40),
    }
    assert Counter(tuple(r["axes"]) for r in models if len(r["axes"]) == 2) == dict.fromkeys(
        PAIRS, 2
    )
    assert len({(r["index"], r["group"], r["level"]) for r in models}) == 220
    for index in range(40):
        for axis in AXES:
            assert recipe(index, [axis], 1) != recipe(index, [axis], 2)
    six = schedule("6")
    assert len({r["slot"] for r in six}) == len(six) == 400
    assert "seed" not in json.dumps(six)
    assert Counter((r["index"], r["group"], r["level"]) for r in six) == {
        (i, "Original", level): 3 if level == 1 + i % 2 else 2
        for i in range(40) for level in (1, 2)
    } | {(r["index"], r["group"], r["level"]): 1 for r in models if len(r["axes"]) == 1}
    for axis in AXES:
        assert Counter(r["level"] for r in models if r["group"] == axis) == {1: 20, 2: 20}
    assert Counter(r["suite"] for r in rows if r["arm"] == "rule") == dict.fromkeys(
        {r["suite"] for r in models}, 5
    )


@pytest.mark.parametrize(
    "index,axis,field,value",
    [
        (19, "Position", "shift_mm", [0, 0]),
        (16, "Object", "scale", 1.0),
        (17, "Object", "instance", "plate_1"),
        (10, "Environment", "camera_dx_mm", 0),
        (36, "Semantic", "paraphrase", "place the black bowl next to the ramekin on the plate"),
        (0, "Task", "task_replacement", ["put the mug on the plate", [], []]),
    ],
)
def test_substituted_or_empty_changes_fail(index, axis, field, value):
    item = design(index, [axis], 1)
    item["transform"][field] = value
    with pytest.raises(ValueError, match="intervention"):
        transform(base_text(index), item)


@pytest.mark.parametrize(
    "index,role", [(16, "bystander"), (19, "bystander"), (31, "receiver"), (23, "subject")]
)
def test_only_one_declared_region_can_change(tmp_path, index, role):
    _, prior, _, _ = _bundle(tmp_path, index, [], 1)
    _, moved, meta, _ = _bundle(tmp_path, index, ["Position"], 2)
    shift = meta["shift"]
    assert shift["role"] == role
    check_position(prior, moved, shift)
    with pytest.raises(ValueError):
        check_position(prior, prior, shift)
    other = next(
        v
        for k, v in moved["regions"].items()
        if v["ranges"] and not k.endswith("_" + shift["region"])
    )
    other["ranges"][0][1] += 0.01
    with pytest.raises(ValueError):
        check_position(prior, moved, shift)


@pytest.mark.parametrize(
    "index,expected", [(16, "flat_stove_1_button"), (19, "wooden_cabinet_1_cabinet_middle")]
)
def test_joint_geometry_must_match_task(tmp_path, index, expected):
    parsed, _, meta, _ = _bundle(tmp_path, index, ["Object", "Task"], 2)
    assert meta["scale_body"] == expected
    evidence = check_geometry(parsed, meta)
    assert evidence["collision_geoms"] > 0 and evidence["scaled_meshes"]
    assert all(g["body"] == expected for g in evidence["geoms"].values())
    verify_fixture_scale(meta, {"geometry_scale": evidence})
    with pytest.raises(RegistrationMismatchError):
        verified_variant_digest(dict(meta, scale_joint="other"))
    with pytest.raises(ValueError):
        check_geometry(parsed, dict(meta, scale_body=meta["scale_object"] + "_main"))
    with pytest.raises(ValueError):
        check_geometry(parsed, dict(meta, scale_joint="wooden_cabinet_1_bottom_level"))
    next(iter(evidence["geoms"].values()))["body"] = "wrong_part"
    with pytest.raises(RegistrationMismatchError):
        verify_fixture_scale(meta, {"geometry_scale": evidence})


def test_scaled_offset_box_moves_independently_of_its_inertial_frame():
    import mujoco

    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body name="part_main" pos=".1 .2 .3"><freejoint/>
      <geom type="box" size=".03 .04 .05" pos="0 0 -.01" quat=".5 -.5 .5 .5"/>
    </body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    assert model.geom_sameframe[0] == mujoco.mjtSameFrame.mjSAMEFRAME_INERTIA
    before = data.xipos.copy(), model.body_mass.copy(), model.body_inertia.copy()
    scale_geometry(model, dict(scale_object="part", scale_xyz=[1.5] * 3), [])
    mujoco.mj_fwdPosition(model, data)
    np.testing.assert_allclose(data.geom_xpos[0], [.1, .2, .285], atol=1e-12)
    for previous, current in zip(before, (data.xipos, model.body_mass, model.body_inertia), strict=True):
        np.testing.assert_array_equal(previous, current)


def test_free_body_ignores_unnamed_geometries_and_rejects_shared_mesh():
    import mujoco

    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <asset><mesh name="m" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/></asset>
      <worldbody>
        <geom type="box" size="1 1 1"/>
        <body name="cup_main"><geom name="cup_wall" type="mesh" mesh="m"/></body>
        <body name="other_main"><geom type="mesh" mesh="m"/></body>
      </worldbody>
    </mujoco>""")
    before = model.mesh_vert.copy()
    with pytest.raises(ValueError, match="shared"):
        scale_geometry(model, dict(scale_object="cup", scale_xyz=[0.9] * 3), [])
    assert np.array_equal(before, model.mesh_vert)


@pytest.mark.parametrize(
    "index,axes,level",
    [
        (6, ["Task"], 1),
        (6, ["Task", "Semantic"], 2),
        (9, ["Task"], 2),
        (12, ["Task", "Semantic"], 2),
        (19, ["Task"], 2),
        (34, ["Semantic"], 2),
        (0, ["Task"], 2),
        (2, ["Semantic"], 1),
        (15, ["Semantic"], 2),
    ],
)
def test_public_roles_match_native_goals_and_support(tmp_path, index, axes, level):
    parsed, native, meta, decl = _bundle(tmp_path, index, axes, level)
    goals, blocked = check_goals(parsed, native, meta, decl)
    assert goals and not blocked
    wrong = deepcopy(decl)
    wrong["support"][0]["body"] = "wrong_surface"
    with pytest.raises(ValueError, match="support"):
        check_goals(parsed, native, meta, wrong)
    if index == 6:
        left = native["regions"]["kitchen_table_moka_pot_left_init_region"]
        left["ranges"][0][3] = 0.3
        with pytest.raises(ValueError, match="overlapping"):
            check_goals(parsed, native, meta, decl)


@pytest.mark.parametrize(
    "index,axes,level,protection",
    [
        (6, ["Task"], 2, "stove_on"),
        (6, ["Task"], 1, "preserve_moka_pot_1"),
        (12, ["Semantic"], 1, "opened_top_drawer"),
        (34, ["Task"], 2, "preserve_akita_black_bowl_2"),
        (16, ["Task"], 1, "stove_on"),
        (9, ["Task"], 2, "placed_black_book_1"),
    ],
)
def test_inherited_protection_is_mandatory(tmp_path, index, axes, level, protection):
    parsed, native, meta, decl = _bundle(tmp_path, index, axes, level)
    del decl["protect"][protection]
    with pytest.raises(ValueError, match="protection"):
        check_goals(parsed, native, meta, decl)


def test_public_instruction_cannot_switch_sibling_or_drop_item(tmp_path):
    parsed, native, meta, decl = _bundle(tmp_path, 6, ["Task"], 1)
    with pytest.raises(ValueError, match="targets differ"):
        check_goals(
            parsed, native, dict(meta, instruction="put the right moka pot on the stove"), decl
        )
    parsed, native, meta, decl = _bundle(tmp_path, 0, ["Task"], 1)
    with pytest.raises(ValueError, match="targets differ"):
        check_goals(
            parsed, native, dict(meta, instruction="put the white mug on the right plate"), decl
        )


@pytest.mark.parametrize("factor", [.99, .98])
def test_sliding_drawer_scale_preserves_assembly_height(factor):
    from vericap_formal_variants_audit import _asset

    original = _asset("wooden_cabinet", ("wooden_cabinet_1",), True)
    model = deepcopy(original)
    joint = "wooden_cabinet_1_middle_level"
    name = "wooden_cabinet_1_cabinet_middle"
    target = model.body(name).id
    result = scale_geometry(model, dict(scale_object="wooden_cabinet_1", scale_joint=joint,
                                        scale_body=name, scale_xyz=[factor] * 3),
                            [("open", "wooden_cabinet_1_middle_region")])
    pivot = np.array(result["scale_center_body"])
    center = original.bvh_aabb[original.body_bvhadr[target], 2]
    assert pivot == pytest.approx([0., 0., center])
    owned = model.geom_bodyid == target
    np.testing.assert_allclose(model.geom_pos[owned], pivot + (original.geom_pos[owned] - pivot) * factor)
    for key in ("geom_pos", "geom_size", "geom_aabb"):
        np.testing.assert_array_equal(getattr(model, key)[~owned], getattr(original, key)[~owned])
    np.testing.assert_array_equal(model.body_mass, original.body_mass)
    np.testing.assert_array_equal(model.body_inertia, original.body_inertia)
    nodes = slice(model.body_bvhadr[target], model.body_bvhadr[target] + model.body_bvhnum[target])
    np.testing.assert_allclose(model.bvh_aabb[nodes, :3], pivot + (original.bvh_aabb[nodes, :3] - pivot) * factor)
    np.testing.assert_allclose(model.bvh_aabb[nodes, 3:], original.bvh_aabb[nodes, 3:] * factor)

    def limits(level):
        body = model.body("wooden_cabinet_1_cabinet_" + level).id
        z, h = model.bvh_aabb[model.body_bvhadr[body], [2, 5]]
        return z - h, z + h

    assert limits("bottom")[1] < limits("middle")[0]
    assert limits("middle")[1] < limits("top")[0]
