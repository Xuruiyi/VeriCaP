"""New development engine fixtures. No official task loaders or saved initial states."""

from types import SimpleNamespace

import numpy as np
import pytest
from vericap_program_pilot import development_backend
from vericap_stage5_preflight import reference_evidence

from cap_harness.libero.seeded_placement import (
    ENGINE,
    VERSION,
    SeededClearanceAdapter,
    clear_seeded_overlaps,
)
from cap_harness.vericap.programs.recovery_audit import initial_state_digest

mj = pytest.importorskip("mujoco")


def fixture(body, *, floor="table_collision"):
    if mj.mj_versionString() != ENGINE:
        pytest.skip("requires separate 3.4.0 development interpreter")
    xml = f"""<mujoco>
    <worldbody><geom name="{floor}" type="box" pos="0 0 -.02" size=".4 .4 .02"/>
    {body}
    </worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


def box(name, x, z):
    return f"""<body name="{name}" pos="{x} 0 {z}"><freejoint/>
    <geom type="box" size=".03 .025 .04" mass=".1"/></body>"""


@pytest.mark.parametrize("surface", ("floor", "table_collision"))
def test_only_preexisting_overlap_changes_and_only_in_z(surface):
    m, d = fixture(box("base", 0, 0.014) + box("neighbor", 0.12, 0.10), floor=surface)
    d.qvel[:3] = [0.01, -0.02, 0.03]
    q, v = d.qpos.copy(), d.qvel.copy()
    static = m.geom_size.copy(), m.geom_pos.copy()
    proof = clear_seeded_overlaps(m, d)
    assert len(proof["changes"]) == 1
    assert proof["changes"][0]["upper"] == "base"
    assert d.qpos[2] == pytest.approx(0.04, abs=1.0e-7)
    q[2] = d.qpos[2]
    assert np.array_equal(q, d.qpos) and np.array_equal(v, d.qvel) and d.time == 0
    assert np.array_equal(m.geom_size, static[0]) and np.array_equal(m.geom_pos, static[1])
    assert clear_seeded_overlaps(m, d)["changes"] == []


def test_declared_stack_is_lowered_in_order_without_any_extra_step():
    m, d = fixture(box("base", 0.05, 0.10) + box("top", 0.05, 0.23))
    result = clear_seeded_overlaps(m, d, stacks=[(1, 2)])
    assert [r["kind"] for r in result["changes"]] == ["declared_stack"] * 2
    assert d.time == 0 and np.allclose(d.qpos[[2, 9]], [0.04, 0.12], atol=3.0e-7)
    assert np.allclose(d.qpos[[0, 7]], 0.05)


def test_infeasible_free_pair_does_not_commit_an_earlier_table_fix():
    m, d = fixture(box("base", 0, 0.01) + box("a", 0.1, 0.09) + box("b", 0.155, 0.09))
    before = d.qpos.copy()
    with pytest.raises(ValueError, match="lateral overlap"):
        clear_seeded_overlaps(m, d)
    assert np.array_equal(before, d.qpos)


def test_displaced_stack_member_must_not_teleport_onto_unrelated_support():
    m, d = fixture(box("base", 0, 0.10) + box("top", 0.15, 0.21))
    q = d.qpos.copy()
    with pytest.raises(ValueError, match=r"obstacle|no supporting contact"):
        clear_seeded_overlaps(m, d, stacks=[(1, 2)])
    assert np.array_equal(d.qpos, q)
    m, d = fixture(box("base", 0, 0.02), floor="shelf")
    with pytest.raises(ValueError, match="unregistered static"):
        clear_seeded_overlaps(m, d)


def test_saved_and_unregistered_construction_never_admitted(tmp_path):
    with pytest.raises(ValueError, match="seeded"):
        SeededClearanceAdapter(init_mode="saved")
    for phase, mode, engine in [
        ("dev", "saved", ENGINE),
        ("evaluation", "seeded", ENGINE),
        ("dev", "seeded", "3.3.0"),
    ]:
        plan = dict(phase=phase, placement_version=VERSION, mujoco_version=engine)
        with pytest.raises(ValueError, match="unregistered"):
            development_backend(tmp_path, dict(episode=dict(init_mode=mode)), "native", plan)
    header = dict(qpos=[0], qvel=[0], layout_state={}, controller={})
    assert initial_state_digest(header) != initial_state_digest(
        dict(header, placement=dict(version=VERSION))
    )


def test_independent_source_predicate_checks_each_peer():
    positions = {"bowl_1": [0.0, 0.0], "bowl_2": [0.4, 0.1]}
    q = "Pick the bowl on the ramekin and place it on the plate"
    fact = ("on", "bowl_1", "ramekin_1")
    for k in (1, 2, None, "both"):
        env = SimpleNamespace(_eval_predicate=lambda p: k == "both" or p[1] == f"bowl_{k}")
        result = reference_evidence(env, positions, q, "bowl_1", [fact])
        assert result["valid"] is (k == 1)


def test_cookie_anchor_must_also_be_unique():
    p = {"bowl_1": [0.1, 0], "bowl_2": [0.4, 0.2], "cookies_1": [0, 0]}
    q = "Pick the bowl next to the cookies box and place it on the plate"
    assert reference_evidence(None, p, q, "bowl_1", [])["valid"]
    p["bowl_2"] = [0.12, 0.02]
    assert not reference_evidence(None, p, q, "bowl_1", [])["valid"]


def test_patch_requires_both_declarations_and_real_support_direction():
    from cap_harness.libero.seeded_placement import _support_patch

    model = SimpleNamespace(geom_bodyid=np.array([1, 2, 1, 2]), body_weldid=np.arange(3))

    def hit(i, j, z):
        return SimpleNamespace(geom=(i, j), geom1=i, geom2=j, dist=-0.001, frame=(0, 0, z))

    data = SimpleNamespace(contact=[hit(0, 1, -0.42), hit(3, 2, -0.95)])
    assert _support_patch(model, data, 1, 2, {1}) is None
    assert _support_patch(model, data, 1, 2, {1, 2}) == dict(
        normal_z=0.95, geom_pair=[2, 3], contacts=2
    )
    assert _support_patch(model, data, 2, 1, {1, 2}) is None
    data.contact = [hit(0, 1, 0.95), hit(3, 2, -0.55)]
    assert _support_patch(model, data, 1, 2, {1, 2}) is None


def test_pure_lateral_overlap_still_rejected_on_declared_table():
    model, data = fixture(box("a", 0, 0.09) + box("b", 0.055, 0.09))
    before = data.qpos.copy()
    with pytest.raises(ValueError, match="lateral overlap"):
        clear_seeded_overlaps(model, data, on_surface={1, 2})
    assert np.array_equal(before, data.qpos)
