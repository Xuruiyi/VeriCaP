"""Restricted exposed diagnostic for a protected side approach. Public geometry only."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.spatial import ConvexHull

from ..libero40.finger_sweep import HAND
from ..libero40.motion import down
from .geometry import _FINGER as FINGER
from .geometry import _PAD as PAD
from .geometry import low_box_entry_clear, plate_release_rise
from .plate_fit import Surface, rot, rotation


class LowerHull:
    def __init__(self, pts):
        self.points=pts
        self.lo=pts.min(axis=0)
        self.hi=pts.max(axis=0)
        planes=ConvexHull(pts).equations
        self.planes=planes[np.unique(np.round(planes,10),axis=0,return_index=True)[1]]

    def required(self, xyz, margin):
        mask=np.all((xyz[:,:2]>=self.lo[:2]-margin)&(xyz[:,:2]<=self.hi[:2]+margin),axis=1)
        cloud=xyz[mask]
        if not len(cloud):
            return -.10
        z=self.planes[:,2]
        num=margin-self.planes[:,3]-cloud[:,:2]@self.planes[:,:2].T
        valid=np.all(num[:,abs(z)<=1.e-10]>=0.,axis=1)
        neg=z < -1.e-10
        pos=z > 1.e-10
        lo=(num[:,neg]/z[neg]).max(axis=1)
        hi=(num[:,pos]/z[pos]).min(axis=1)
        valid &= lo<=hi
        return float((cloud[:,2]-lo)[valid].max(initial=-.10))


def tool(s):
    shift=s.grip+[0.,0.,s.size[2]]
    widths=(min(s.width,s.size[1])-.006,.082)
    body=dict(palm=LowerHull(HAND@s.rot.T+shift))
    for key,mesh in (("pad",PAD),("finger",FINGER)):
        for sign in (-1,1):
            sweep=np.vstack([mesh+[0.,w/2,0.] for w in widths])*[sign,sign,1.]
            body[f"{key}_{sign}"]=LowerHull(sweep@s.rot.T+shift)
    return body


def height(cloud,half,allow):
    keep=np.all(abs(cloud[:,:2])<=half+allow,axis=1)
    if not keep.any():
        return None
    return cloud[keep,2].max()+allow


@dataclass
class Proposal:
    grip: np.ndarray
    orientation: np.ndarray
    target: np.ndarray
    release: np.ndarray
    center: np.ndarray
    landing: float
    hover: float
    drop: float
    margin: float


def select(frame, pinch, plate, radius, side, cloud, *, avoid=()):
    part=pinch.part
    if "+x" in avoid or "left" in avoid or "right" in avoid:
        return None
    mapping=Surface.bind(frame,plate,radius)
    if mapping is None:
        return None
    depth=.006
    thickness=part.top[2]-pinch.level
    dims=np.r_[part.span,thickness]
    roll=rotation(0.)
    angle=.35
    roll[0,0]=roll[2,2]=np.cos(angle)
    roll[0,2],roll[2,0]=np.sin(angle),-np.sin(angle)
    source=roll@down(np.pi/2)
    pts=frame.xyz[(frame.depth>0)&np.isfinite(frame.xyz).all(axis=2)]-plate
    pts=pts[np.linalg.norm(pts[:,:2],axis=1)<.18]
    options=[]
    # Two classes retained by the exposed optical and physical sweep:
    # intermediate grip and quarter turn, and the end grip with a right-angle turn.
    lateral=np.sign(side[1])
    end=min(.024,part.span[0]/2-.016)
    for dx,yaw,shift in ((.020,75.,np.array([0.,lateral*.004])),
                         (end,90.,np.array([1.,lateral])*.008/np.sqrt(2.))):
        phi=np.deg2rad(lateral*yaw)
        turn=rotation(phi)
        desired=turn@source
        grip=part.top+[dx,0.,-depth]
        if (dx<.016 or -desired[:2,2]@side<.25 or np.linalg.norm(shift)+np.linalg.norm(part.span)/2+.010>radius
                or not pinch.check(grip,source,grip,source)["allowed"] or not pinch.source_clear(cloud,grip,source)):
            continue
        arms=[(np.zeros(2),0.)]
        arms.extend((rot(a)[:,0]*.0015,0.) for a in np.arange(8)*np.pi/4)
        arms.extend((np.zeros(2),np.deg2rad(y)) for y in (-.15,.15))
        stress=[mapping.evaluate(shift+t,phi+a,part.span,thickness,force=j==0) for j,(t,a) in enumerate(arms)]
        if (any(row["status"]!="bracketed" for row in stress)
                or stress[0]["force"]["0.2"]!="balanced"):
            continue
        normal=SimpleNamespace(grip=grip-part.top,size=dims,width=dims[1],rot=source)
        local=pts.copy()
        local[:,:2]=(pts[:,:2]-shift)@rot(phi)
        minimum=height(local,dims[:2]/2,.003)
        if minimum is None:
            continue
        shells=tool(normal)
        z=max(minimum,*[shape.required(local,.0021 if name=="palm" else .002)
                        for name,shape in shells.items()])
        z=np.ceil(2000*z+1.e-6)/2000.
        center=plate+np.r_[shift,0.]
        level=thickness-depth+z
        aim=center+turn@np.r_[grip[:2]-part.top[:2],0.]+[0.,0.,level]
        hover=.050
        high=np.r_[aim[:2],hover]
        if high[2]-aim[2]<.005:
            continue
        span=abs(turn[:2,:2])@part.span
        offset=np.r_[center[:2]-aim[:2],depth]
        clearance=plate_release_rise(cloud,high,aim,desired,dims[1],plate,radius,pinch.capability,
                                     span,thickness,offset,.003)
        if clearance!=0.:
            continue
        access=np.r_[side*.13,0.]
        chain=[np.r_[grip[:2],.218],np.r_[aim[:2],.218]+access,high+access,high]
        if not low_box_entry_clear(cloud,chain,desired,pinch.capability.tool_envelope_m,
                                   span,thickness,offset,.006):
            continue
        fall=z-height(local,dims[:2]/2,0.)
        options.append(Proposal(grip,source,aim,desired,center,level,hover,fall,
                                min(v["margin_mm"] for v in stress)))
    return min(options,key=lambda option:option.drop,default=None)
