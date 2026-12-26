"""Source contact, feedback, and visual counterexamples for calibrated low box grips."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cap_harness.vericap.libero40 import groceries
from cap_harness.vericap.libero40.kitchen_vision import Unresolved
from cap_harness.vericap.libero40.motion import down
from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.geometry import BoxPinch, _jaw_floor
from cap_harness.vericap.programs.transfer_evidence import confirm_box_end


def plain():
    x,y=np.mgrid[-.14:.141:.002,-.14:.141:.002]
    z=np.zeros_like(x)
    z[(abs(x)<.040)&(abs(y)<.020)]=.0186
    xyz=np.stack([x,y,z],axis=-1)
    f=Frame(np.full_like(xyz,120),xyz,np.ones_like(x),np.array([1.,0.,.7]))
    part=groceries.Package("package","box",np.array([0.,0.,.0186]),np.array([.080,.040]))
    return f,part,libero_panda_capability()


def make(sign=1,tilt=False):
    f,part,cap=plain()
    guard=BoxPinch.bind(part,f,0.,cap)
    r=Rotation.from_rotvec([0.,.35*sign if tilt else 0.,0.]).as_matrix() @ down(np.pi/2)
    old=part.top+[.024*sign,0.,-.011]
    cloud=f.xyz.reshape(-1,3)
    pick=guard.adjust((old,r,0),cloud)
    assert pick is not None
    return guard,cloud,old,r,pick


@pytest.mark.parametrize("tilt",[False,True])
@pytest.mark.parametrize("sign",[-1,1])
def test_adjustment_preserves_requested_end(sign,tilt):
    g,_,old,prior,(p,r,_)=make(sign,tilt)
    assert old[2]+_jaw_floor(prior)<0.
    assert p[0]==old[0] and p[2]>old[2]
    assert p[2]+_jaw_floor(r,tolerance=.012)-.0009>g.ceiling
    assert (abs(r[2,0])>.08)==tilt
    assert g.check(p,r,p,r)["allowed"]
    assert not g.check(p+[.00031,0.,0.],r,p,r)["allowed"]
    assert not g.check(p,Rotation.from_rotvec([0.,.013,0.]).as_matrix()@r,p,r)["allowed"]
    assert not g.check(p+[0.,0.,.004],r,p+[0.,0.,.004],r)["allowed"]


def test_only_calibrated_risk_is_changed():
    f,part,cap=plain()
    assert BoxPinch.bind(replace(part,kind="can"),f,0.,cap) is None
    assert BoxPinch.bind(replace(part,top=np.array([0.,0.,.04])),f,0.,cap) is None
    assert BoxPinch.bind(part,f,0.,replace(cap,envelope_source="other")) is None
    with pytest.raises(Unresolved):
        BoxPinch.bind(part,replace(f,depth=f.depth*0.),0.,cap)
    with pytest.raises(Unresolved):
        BoxPinch.bind(part,replace(f,depth=np.where(f.xyz[:,:,0]<0.,0.,1.)),0.,cap)


def test_near_object_and_missing_contact_prevent_motion():
    guard,cloud,_,_,pick=make()
    x,r,_=pick
    obstacle=x+[.0,.045,.004]
    cloud=np.vstack([cloud,obstacle])
    assert not guard.source_clear(cloud,x,r)
    bot=SimpleNamespace(steps=0,limit=2200)
    assert not groceries._transport(bot,guard.part,np.ones(3),.01,cloud,grasp_plan=pick,box_pinch=guard)


def test_insufficient_budget_and_residual_refuse_before_close():
    guard,cloud,_,_,pick=make()
    p,r,_=pick
    bot=SimpleNamespace(steps=0,limit=19)
    assert not groceries._transport(bot,guard.part,np.ones(3),.01,cloud,grasp_plan=pick,box_pinch=guard)
    bot.q=np.zeros(7)
    bot.R=r
    bot.p=p+[.00091,0.,0.]
    with pytest.raises(Unresolved,match="alignment"):
        guard.correct(bot,p,r)


@pytest.mark.parametrize("fail",["none","stalled","alignment","monitor","slip"])
def test_monitor_all_steps_and_restore_even_if_stopped(monkeypatch,fail):
    guard,_,_,_,(p,r,_)=make()
    calls=[]
    jaws=[]
    def watch():
        calls.append(len(calls))
        if fail=="monitor":
            raise Unresolved("wine")
    bot=SimpleNamespace(p=p,R=r,width=1.,limit=2200,steps=0,after_control=watch,
                        move=lambda *args,**kw:fail!="stalled",event=lambda *args,**kw:None)
    def issue(q,grip):
        bot.steps+=1
        jaws.append(grip)
        bot.p=p+[.0004 if fail=="alignment" else 0.,0.,0.]
        bot.width=1. if grip else .04 if fail=="slip" else .50
        bot.after_control()
    bot.step=issue
    monkeypatch.setattr(BoxPinch,"correct",lambda *args:np.zeros(7))
    if fail=="none":
        assert guard.close(bot,p,r)==.5
        assert jaws==[1.]*2+[0.]*18
    else:
        with pytest.raises(Unresolved):
            guard.close(bot,p,r)
        if fail!="slip":
            assert not any(v==0. for v in jaws)
    assert bot.after_control is watch and len(calls)==len(jaws)


def test_end_cross_check_requires_independent_matching_cameras():
    _,part,_=plain()
    p=np.array([.45,0.,.21])
    top=p+[-.024,0.,.0065]
    y,z=np.mgrid[-.018:.018:24j,-.018:.0:20j]
    xyz=np.stack([np.full_like(y,.040),y,z],axis=2)+top
    main=Frame(np.full_like(xyz,90),xyz,np.ones_like(y),np.array([1.,0.,.7]))
    near=replace(main,camera_origin=np.array([.48,0.,.32]))
    def check(a,b):
        return confirm_box_end([("main",a),("wrist",b)],part,top,p,down(np.pi/2),.041)
    fit=check(main,near)
    assert fit and np.all(fit.correction()==0.)
    assert check(main,main) is None
    assert check(main,replace(near,xyz=near.xyz-[0.,0.,.012])) is None
    assert check(main,replace(near,depth=near.depth*0.)) is None
