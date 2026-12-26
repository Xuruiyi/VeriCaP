"""Read-only arm-kinematic preflight for a public Cartesian retreat target."""
from __future__ import annotations

import numpy as np


def _inputs(q, tcp, limits, target):
    q, tcp, limits, target = (np.asarray(x,dtype=float) for x in (q,tcp,limits,target))
    if (q.ndim!=1 or len(q) not in (6,7) or limits.shape!=(len(q),2) or tcp.shape!=(3,)
            or target.shape!=(3,) or not all(np.isfinite(a).all() for a in (q,tcp,limits,target))
            or np.any(limits[:,0]>=limits[:,1]-.02)
            or np.any(q<limits[:,0]) or np.any(q>limits[:,1])):
        raise ValueError("invalid arm state or Cartesian target")
    return q,tcp,limits,target


def arm_path(model, joints, site, q, tcp, limits, target):
    """Iterate the same damped differential IK on fresh scratch kinematics. Never advance dynamics."""
    import mujoco as mj

    q,tcp,bounds,xyz=_inputs(q,tcp,limits,target)
    ids = np.array([model.joint(n).id for n in joints],int)
    if (len(ids)!=len(q) or len(set(ids))!=len(q)
            or np.any(model.jnt_type[ids]!=mj.mjtJoint.mjJNT_HINGE)
            or not np.allclose(bounds,model.jnt_range[ids],atol=1e-7,rtol=0)):
        raise ValueError("joint identity or range mismatch")
    positions=model.jnt_qposadr[ids]
    velocity=model.jnt_dofadr[ids]
    sid=model.site(site).id
    data=mj.MjData(model)
    data.qpos[positions]=q
    jp=np.zeros((3,model.nv))
    jr=np.zeros_like(jp)
    initial=None
    for i in range(221):
        mj.mj_kinematics(model,data)
        mj.mj_comPos(model,data)
        if initial is None:
            initial=data.site_xpos[sid].copy()
        delta=xyz-tcp-(data.site_xpos[sid]-initial)
        gap=float(np.linalg.norm(delta))
        current=data.qpos[positions]
        if gap<.004 or i==220:
            return dict(reachable=gap<.004, residual=gap, iterations=i,
                        min_margin=float(np.minimum(current-bounds[:,0],bounds[:,1]-current).min()))
        mj.mj_jacSite(model,data,jp,jr,sid)
        axis=data.site_xmat[sid].reshape(3,3)[:,2]
        jac=np.vstack([jp[:,velocity],.18*jr[:2,velocity]])
        err=np.r_[delta,.18*np.cross(axis,[0.,0.,-1.])[:2]]
        dq=jac.T@np.linalg.solve(jac@jac.T+.0001*np.eye(5),err)
        updated=np.clip(current+dq*min(1.,.05/max(1e-8,np.max(abs(dq)))),bounds[:,0]+.01,bounds[:,1]-.01)
        if not np.isfinite(updated).all():
            raise ValueError("nonfinite arm solution")
        data.qpos[positions]=updated
    raise AssertionError("unreachable")


def reachable(bench, target):
    """Expose only feasibility from robot geometry and measured proprioception."""
    spec, = bench.specs
    q,tcp,limits,xyz=_inputs(bench.joints(),bench.tcp(),spec.limits,target)
    if bench.kind=="PhysX":
        import sapien

        start=bench.agent.robot.get_qpos()[0].numpy().copy()
        endpoint=sapien.Pose(xyz+bench.origin,bench.agent.tcp.pose.q[0].numpy())
        solution,ok,_=bench.ik.pmodel.compute_inverse_kinematics(
            bench.ik.end_link_idx,endpoint,initial_qpos=start,active_qmask=bench.ik.qmask,max_iterations=100)
        test=np.asarray(solution[:len(q)])
        return bool(ok and np.isfinite(test).all() and np.all(test>=limits[:,0]) and np.all(test<=limits[:,1]))
    site=bench.env.robots[0].gripper.important_sites["grip_site"]
    return arm_path(bench.sim.model._model,spec.joints,site,q,tcp,limits,xyz)["reachable"]
