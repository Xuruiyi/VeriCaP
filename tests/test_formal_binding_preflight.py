"""Evaluator-only counterexamples. No simulated episode is created."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import vericap_stage5_preflight as pre

LEFT = "put the left moka pot on the stove"
RIGHT = "set the right coffee pot on the cooktop"
STOVE = "flat_stove_1"
POTS = ["moka_pot_2", "moka_pot_1"]
BODIES = [f"{name}_main" for name in (*POTS, STOVE)]
POSITIONS = {POTS[0]: [.30, -.10, .9], POTS[1]: [.29, .17, .9]}


def declaration(chosen, other):
    return dict(roles=dict(receiver=STOVE), support=[dict(item=chosen, body=None)],
                released=[chosen, STOVE], protect={"peer": {"object": other}})


@pytest.mark.parametrize("text,selected", [(LEFT, 0), (RIGHT, 1)])
def test_selected_member_and_other_visibility(monkeypatch, text, selected):
    chosen, other = POTS[selected], POTS[1-selected]
    assert pre.reference_evidence(None, POSITIONS, text, chosen, [])["valid"]
    assert not pre.reference_evidence(None, POSITIONS, text, other, [])["valid"]
    d = declaration(chosen, other)
    env = SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(body_names=BODIES)))

    def visible(env, ep, data, camera):
        return [dict(instance=k, pixels=0 if k == other else 50) for k in data["released"]]

    monkeypatch.setattr(pre, "initial_visibility", visible)
    refs = pre.panel_references(env, POSITIONS, text, d, [], None, None)
    assert set(refs["required"]) == {*POTS, STOVE}
    assert not refs["valid"]
    with pytest.raises(ValueError, match="protection"):
        pre.panel_inventory(BODIES, text, {**d, "protect": {}})
    with pytest.raises(ValueError, match="two distinct"):
        pre.panel_inventory([BODIES[selected], BODIES[-1]], text, d)


@pytest.mark.parametrize("bad", [None, [.36, -.086, .9], [.36, np.nan, .9], [.36]])
def test_side_ambiguity_rejected(bad):
    poses = {POTS[0]: POSITIONS[POTS[0]]}
    if bad is not None:
        poses[POTS[1]] = bad
    assert not pre.reference_evidence(None, poses, LEFT, POTS[0], [])["valid"]


@pytest.mark.parametrize("table,physical", [("study_table", "study_table"), ("kitchen_table", "table")])
def test_worktop_requires_load_on_declared_surface(table, physical):
    d = dict(roles={"receiver": table}, released=["cup_1"], support=[dict(item="cup_1", body=table)])
    text = "place the mug to the right of the caddy"
    inv = pre.panel_inventory(["desk_caddy_1_main", "cup_1_main"], text, d)
    assert inv["support_surface_only"] == [table]
    assert inv["required"] == ["cup_1", "desk_caddy_1"]
    for value, valid in ((.5, True), (.4999, False), (np.nan, False), (np.inf, False)):
        records = [dict(instance="cup_1", table_loads={physical: value, "floor": 1.})]
        assert pre._panel_support_valid(text, d, inv["anchors"], records) is valid


def test_contact_normal_and_welded_identity(monkeypatch):
    mj = pytest.importorskip("mujoco")
    force = np.zeros(6)
    force[0] = 5.
    monkeypatch.setattr(mj, "mj_contactForce", lambda m, d, i, out: np.copyto(out, force))
    names = ["study_table", "mug_1_main"]
    model = SimpleNamespace(
        geom_bodyid=[0, 1], body_mass=[0., 1.], body_subtreemass=[0., 1.], body_weldid=[0, 1],
        body=lambda idx: SimpleNamespace(name=names[idx]), geom=lambda idx: SimpleNamespace(name=""),
        opt=SimpleNamespace(gravity=[0., 0., -10.]),
    )
    contact = SimpleNamespace(geom=[0, 1], geom1=0, geom2=1, frame=np.eye(3)[[2, 0, 1]].flatten())
    data = SimpleNamespace(contact=[contact])
    surfaces = {}
    assert pre._table_loads(model, data, surfaces=surfaces) == {"mug_1_main": .5}
    assert surfaces == {"mug_1_main": {"study_table": .5}}
    model.body_weldid[0] = 2
    assert not pre._table_loads(model, data)
    model.body_weldid[0] = 0
    contact.frame[2] = -1
    assert not pre._table_loads(model, data)


def test_reopen_recomputes_selection_and_support(monkeypatch):
    d = declaration(*POTS)
    inventory = pre.panel_inventory(BODIES, LEFT, d)
    points = [dict(instance=k, xyz=v.copy(), qpos_index=9 + i*7) for i, (k, v) in enumerate(POSITIONS.items())]
    qpos = [0.] * 23
    for point in points:
        qpos[point["qpos_index"]:point["qpos_index"] + 3] = point["xyz"]
    evidence = pre.reference_evidence(None, POSITIONS, LEFT, POTS[0], [])
    refs = dict(**inventory, bodies=BODIES, positions=points, subjects=[dict(instance=POTS[0], evidence=evidence)],
                visibility=[dict(instance=n, pixels=5) for n in inventory["required"]], valid=True)
    state = dict(qpos=qpos, selected_init_state_index=None, placement=dict(version=1), reset_ticks=10)
    checks = ("reference", "not_yet_solved", "instruction", "depth", "procedural", "finite", "bodies",
              "panel_references")
    bodies = [dict(instance=k, table_loads={"table": 1.}, valid=True) for k in POSITIONS]
    receipt = dict(state=state, panel_references=refs, free_bodies=bodies, valid=True, checks=dict.fromkeys(checks, True),
                   episode={}, case="test", digest="public", mujoco_version="3", instruction=LEFT)
    row = dict(expected_initial="public", reset_check="test", slot=0, episode={},
               variant_v5=dict(declaration_scope="example", instruction=LEFT))
    plan = dict(stage="5-initial", mujoco_version="3", placement_version=1)
    monkeypatch.setattr(pre, "initial_state_digest", lambda state: "public")
    monkeypatch.setattr(pre, "read", lambda path: receipt if path.name == "initial.json"
                        else dict(declarations={"example": d}))
    pre.verify_reset(Path(), plan, row)
    bodies[1]["table_loads"]["table"] = .1
    with pytest.raises(ValueError, match="missing panel reference"):
        pre.verify_reset(Path(), plan, row)
    bodies[1]["table_loads"]["table"] = 1.
    qpos[10] = points[0]["xyz"][1] = .25
    with pytest.raises(ValueError, match="inconsistent selected pot"):
        pre.verify_reset(Path(), plan, row)
