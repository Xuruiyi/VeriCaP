"""Public-only support hypotheses. No simulator, scorer, asset or episode input."""
from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .plate_support import PlateSupport

YAWS = (0,-15,15,-30,30,-45,45,-60,60,-75,75,-90,90,180)
DIRECTIONS = (None,0,45,90,135,180,225,270,315)
Z_TOL = 1.e-8  # numerical coplanarity only, metres


def rot(angle):
    c,s = np.cos(angle), np.sin(angle)
    return np.array([[c,-s],[s,c]])


def rotation(angle):
    r=np.eye(3)
    r[:2,:2]=rot(angle)
    return r


def pool():
    for i,deg in enumerate(YAWS):
        for j,d in enumerate(DIRECTIONS):
            shift = np.zeros(2) if d is None else rot(np.deg2rad(d))[:,0]*.008
            yield i*len(DIRECTIONS)+j,shift,np.deg2rad(deg),f"{deg%180}_{j}"


def perturbations():
    yield "base",np.zeros(2),0.,0.
    for mm in (1,16):
        for axis,sign in product((0,1),(-1,1)):
            yield f"axis{axis}_{sign*mm:+d}mm",np.eye(2)[axis]*sign*mm*.001,0.,0.
    for sign in (-1,1):
        yield f"yaw_{sign:+d}",np.zeros(2),sign*np.arccos(.985),0.
    for mm in (-1,1,-5,5):
        yield f"height_{mm:+d}mm",np.zeros(2),0.,mm*.001


def gravity_balance(points,normals,com,mu):
    """Test an inscribed octagonal friction cone. Separate unknown and outer-cone exclusion."""
    if normals is None or mu is None or com is None or not len(points):
        return "unknown"
    normals=np.asarray(normals,float)
    points=np.asarray(points,float)
    coef=np.broadcast_to(np.asarray(mu,float),(len(points),2))
    if (not np.isfinite(normals).all() or not np.isfinite(points).all() or not np.isfinite(com).all()
            or not np.isfinite(coef).all() or (coef<0).any() or (normals[:,2]<=0).any()):
        return "unknown"
    n=normals/np.linalg.norm(normals,axis=1,keepdims=True)
    u=np.cross([0.,1.,0.],n)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    v=np.cross(n,u)
    angles=np.arange(8)*np.pi/4
    slopes=(coef[:,0,None,None]*u[:,None,:]*np.cos(angles)[None,:,None]
            +coef[:,1,None,None]*v[:,None,:]*np.sin(angles)[None,:,None])
    b=np.array([0.,0.,1.,0.,0.,0.])

    def solve(scale):
        rays=n[:,None,:] if not np.any(coef) else n[:,None,:]+slopes*scale
        moments=np.cross(((points-com)*1000)[:,None,:],rays)
        matrix=np.concatenate((rays,moments),axis=2).reshape(-1,6).T
        result=linprog(np.ones(matrix.shape[1]),A_eq=matrix,b_eq=b,bounds=(0,None),method="highs")
        if result.status==2:
            return False
        if result.success and result.x.min()>=-1.e-9 and np.max(abs(matrix@result.x-b))<1.e-7:
            return True
        return None

    inner=solve(1.)
    if inner:
        return "balanced"
    if inner is None:
        return "unknown"
    if not np.any(coef) or solve(1/np.cos(np.pi/8)) is False:
        return "excluded"
    return "unknown"


def plane_contacts(xyz,center,thickness):
    """Minimum plane over observed samples at the translated footprint centre."""
    if len(xyz)<3 or not np.isfinite(xyz).all() or thickness<=0:
        return None
    points=xyz.copy()
    points[:,:2]-=center
    # Work near the local origin in millimetres.
    points*=1000.
    design=np.column_stack([points[:,:2],np.ones(len(points))])
    fit,_,rank,_=np.linalg.lstsq(design,points[:,2],rcond=None)
    if rank!=3:
        return None
    if np.max(abs(design@fit-points[:,2]))<=Z_TOL*1000:
        eq=np.array([-fit[0],-fit[1],1.,-fit[2]])
    else:
        try:
            planes=ConvexHull(points).equations
        except QhullError:
            return None
        top=planes[planes[:,2]>1e-8]
        if not len(top):
            return None
        heights=-top[:,3]/top[:,2]
        eq=top[np.argmin(heights)]
        # Different support planes tied at the projected centre do not
        # establish which face bears the load. Coplanar triangles are fine.
        tied=top[heights<=heights.min()+Z_TOL*1000]
        if np.any(np.linalg.norm(tied[:,:3]-eq[:3],axis=1)>1.e-6):
            return None
    eq=eq/np.linalg.norm(eq[:3])
    distances=points@eq[:3]+eq[3]
    contact=np.flatnonzero(abs(distances)<=1000*Z_TOL)
    if len(contact)<3 or distances.max()>1000*Z_TOL:
        return None
    poly=cv2.convexHull(np.float32(points[contact,:2]),returnPoints=False).ravel()
    corners=contact[poly]
    if len(corners)<3:
        return None
    com=eq[:3]*thickness/2
    com[:2]+=center
    com[2]+=-eq[3]/eq[2]/1000
    margin=cv2.pointPolygonTest(np.float32(points[corners,:2]),tuple((com[:2]-center)*1000),True)
    return dict(contact=contact,corners=corners,margin_mm=float(margin),normal=eq[:3],
                clearance_m=-eq[3]/eq[2]/1000,com=com,
                near_only=int(((distances < -1000*Z_TOL)&(distances >= -.5)).sum()))


@dataclass
class Surface:
    mapping: PlateSupport
    cloud: np.ndarray
    tree: cKDTree
    cell_indices: np.ndarray

    @classmethod
    def bind(cls,image,center,radius):
        mapping=PlateSupport.bind(image,center,radius)
        if mapping is None:
            return None
        xyz=image.xyz.reshape(-1,3)-center
        depth=image.depth.ravel()
        valid=np.isfinite(depth)&(depth>0)&np.isfinite(xyz).all(axis=1)
        points=xyz[valid & (np.linalg.norm(xyz[:,:2],axis=1)<=radius)]
        return cls(mapping,points,cKDTree(points[:,:2]),mapping.xy.reshape(-1,2))

    def local_normals(self,indices,center,axes,warp):
        normals=[]
        for point in self.cloud[indices]:
            pts=self.cloud[self.tree.query_ball_point(point[:2],.005)].copy()
            if len(pts)<10:
                return None
            if warp:
                xy=(pts[:,:2]-center)@axes
                pts[:,2]+=warp*np.sign(xy[:,0]*xy[:,1])
            d=pts[:,:2]-point[:2]
            model=np.c_[d,np.ones(len(d))]
            coeff,_,rank,_=np.linalg.lstsq(model,pts[:,2],rcond=None)
            if rank!=3 or np.quantile(abs(model@coeff-pts[:,2]),.95)>.001:
                return None
            unit=np.r_[-coeff[:2],1.]
            normals.append(unit/np.linalg.norm(unit))
        return np.array(normals)

    def evaluate(self,shift,angle,span,thickness,warp=0.,*,force=False):
        axes=rot(angle)
        half=np.asarray(span)/2
        corners=np.array(list(product((-1.,1.),repeat=2)))*half@axes.T+shift
        if np.max(np.linalg.norm(corners,axis=1))>self.mapping.radius:
            return dict(status="outside")
        grid=abs((self.cell_indices-shift)@axes)
        required=np.linalg.norm(np.maximum(grid-half,0.),axis=1)<=self.mapping.cell/np.sqrt(2)
        if not self.mapping.known.ravel()[required].all():
            return dict(status="unknown")
        flat=bool(self.mapping.flat.ravel()[required].all())
        xy=(self.cloud[:,:2]-shift)@axes
        indices=np.flatnonzero(np.all(abs(xy)<=half,axis=1))
        pts=self.cloud[indices].copy()
        if len(pts)<60 or np.max(abs(pts[:,2]))>.025:
            return dict(status="unknown")
        pts[:,2]+=warp*np.sign(np.prod(xy[indices],axis=1))
        solved=plane_contacts(pts,shift,thickness)
        if solved is None:
            return dict(status="unknown")
        margin=solved["margin_mm"]
        status="bracketed" if margin>1.e-5 else "insufficient"
        answer=dict(status=status,margin_mm=margin,flat=flat,
                    eccentric_1mm=margin>1.,contacts=len(solved["contact"]),
                    additional_near=solved["near_only"],height_mm=solved["clearance_m"]*1000,
                    horizontal_reference_mm=pts[:,2].max()*1000,
                    tilt_deg=np.rad2deg(np.arccos(solved["normal"][2])))
        if force:
            active=indices[solved["contact"]]
            normals=self.local_normals(active,shift,axes,warp)
            answer["force"]={str(mu):gravity_balance(pts[solved["contact"]],normals,solved["com"],mu)
                             for mu in (0.,.2,.5)}
            answer["contact_xy_mm"]=self.cloud[active,:2]*1000
            answer["normal"]=normals
        return answer
