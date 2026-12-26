"""Explicit sequence tests without simulator or private data."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from vericap_stage5_preflight import _pot_sides, panel_inventory, reference_evidence

from cap_harness.validation.evaluators.development import _order
from cap_harness.vericap.programs import public_binding as binding
from cap_harness.vericap.programs.relations import SceneState
from cap_harness.vericap.programs.semantics import ordered_pots, rule_baseline_v5, verify_program
from cap_harness.vericap.programs.solver_v5 import SolverV5

L = "put the left moka pot on the stove"
R = "put the right moka pot on the stove"
NAMES = ["moka_pot_2","moka_pot_1"]
POSITIONS = {NAMES[0]:[.4,-.17,.16],NAMES[1]:[.4,.16,.16]}


def declaration():
    goals = [["on", n, "flat_stove_1_cook_region"] for n in NAMES]+[["turnon","flat_stove_1"]]
    protect = {"placed_"+n:dict(predicate=g,stage=dict(released=n,supported=True)) for n,g in zip(NAMES,goals)}
    protect["stove_on"]=dict(predicate=goals[-1],establish_ticks=1)
    decl = dict(native_goal=goals,support=[dict(item=k,body="flat_stove_1") for k in NAMES],
                released=NAMES,protect=protect,window_ticks=10,roles={})
    design = dict(count=2, independent_support=True, window=10, native_goal=goals,
                  required_order=goals[:2],release=NAMES,order=["placed_"+n for n in NAMES])
    return design, decl


@pytest.mark.parametrize("a,b",[(L,R),(R,L)])
def test_two_distinct_instances_are_bound_before_motion(a,b):
    text=a+" then "+b
    rev=b+" then "+a
    result=verify_program(rule_baseline_v5(text),text)
    assert result.ok_to_execute and ordered_pots(result.plan.goals, result.plan.ordered)
    assert not verify_program(rule_baseline_v5(rev),text).ok_to_execute
    assert not verify_program(rule_baseline_v5(a),text).ok_to_execute
    assert not verify_program(rule_baseline_v5(a+" then "+a),text).ok_to_execute
    assert not verify_program(rule_baseline_v5(a+" and "+b),a+" and "+b).ok_to_execute
    subjects = NAMES if a==L else NAMES[::-1]
    for name in subjects:
        assert reference_evidence(None,POSITIONS,text,name,[],subjects=subjects)["valid"]
        assert not reference_evidence(None,POSITIONS,text,name,[],subjects=subjects[::-1])["valid"]
    with pytest.raises(ValueError,match="ambiguous"):
        _pot_sides(a+" then "+a)


def test_order_is_grounded_in_two_supported_release_stages():
    design,decl=declaration()
    a,b=design["order"]
    states={a:dict(start=10),b:dict(start=11),"stove_on":dict(start=0)}
    assert _order(design,decl,states)["satisfied"] is True
    for at, expected in [(9,False),(10,False),(None,None)]:
        assert _order(design,decl,{**states,b:dict(start=at)})["satisfied"] is expected
    with pytest.raises(ValueError):
        _order(design,decl,dict(states,stove_on=dict(start=1)))
    with pytest.raises(ValueError):
        _order(dict(design,order=[b,a]),decl,states)
    with pytest.raises(ValueError):
        _order({k:v for k,v in design.items() if k!="order"},decl,states)
    broken=deepcopy(decl)
    broken["protect"][a]["stage"]["supported"]=False
    with pytest.raises(ValueError):
        _order(design,broken,states)
    bodies=[k+"_main" for k in (*NAMES,"flat_stove_1")]
    assert set(NAMES)<=set(panel_inventory(bodies,L+" then "+R,decl)["anchors"])
    with pytest.raises(ValueError):
        panel_inventory(bodies,L+" then "+R,dict(decl,support=decl["support"][::-1]))


def test_pair_keeps_opening_identity_when_first_crosses_another(monkeypatch):
    monkeypatch.setattr(binding,"_lid",lambda *_:True)
    pots=[(np.array(x),np.array(x)-[0.,.07,.03]) for x in POSITIONS.values()]
    burner=np.array([.7,0.,.03])
    scene=SimpleNamespace(pots=lambda:pots,lit=lambda _:True,stove=lambda:SimpleNamespace(burner=burner))
    text=R+" then "+L
    goals=verify_program(rule_baseline_v5(text),text).plan.goals
    group=binding.OrderedPots.bind(scene,goals)
    assert group.guarded=="moka_pot[left]"
    camera = np.array([1.,0.,.7])
    pose, first=group.approach(scene,"moka_pot[right]", camera)
    np.testing.assert_array_equal(pose[0], pots[1][0])
    assert first.burner[0] > burner[0]
    _, opposite = group.approach(scene,"moka_pot[right]",np.array([0.,0.,.7]))
    assert opposite.burner[0] < burner[0]
    with pytest.raises(binding.Unresolved):
        group.approach(scene,"moka_pot[right]",None)
    with pytest.raises(binding.Unresolved):
        group.approach(scene,"moka_pot[left]", camera)
    pots[1]=(pots[1][0]+[.03,0.,0.],pots[1][1])
    with pytest.raises(binding.Unresolved):
        group.approach(scene,"moka_pot[right]",camera)


@pytest.mark.parametrize("gap,change,keep",[(None, "right", True), (("left",5),"right",False),
                                              (None,"left",False)])
def test_independent_placed_identity_is_preserved_only_with_fresh_evidence(gap,change,keep):
    first, second = "moka_pot[left]", "moka_pot[right]"
    key = "place:on(moka_pot[left],stove)"
    group = binding.OrderedPots((first,second), {}, np.zeros(3), {first:np.zeros(3)})
    before = SceneState()
    deps = (first,"stove")
    before.record_fact(key,True,deps,4)
    session = SimpleNamespace(scene=before, completed={key:4},goal_deps={key:deps},protection_losses={},
                              protection_gap=gap,protected_baselines={first:np.zeros(3)},fixtures={"ordered_pots":group},
                              bot=SimpleNamespace(steps=5,event=lambda *a,**k:None))
    SolverV5.invalidate_dependents(session, f"moka_pot[{change}]", reason="ordered_pot_transfer")
    assert (key in session.completed) is keep and (session.scene.facts[key].value is True) is keep
