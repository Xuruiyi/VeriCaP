"""Geometric requirements shared by proposed and observed handoffs (metres)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations
from math import pi
from typing import Any

import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ..libero40 import groceries
from ..libero40.finger_sweep import _FINGER, _PAD, HAND, plate_finger_sweep
from ..libero40.kitchen_vision import Unresolved
from ..libero40.motion import HIGH, LOW, down, kinematics
from .capabilities import EmbodimentCapability, resolve_bot_capability
from .carried_planner import CandidateSpec, conservative_clearance, select_candidate
from .transfer_evidence import _segment_hits, jaw_basis, separate_observations, transfer_sweep


def sightline_side(profile, source, target):
    """Choose the source side of a fixed camera's sightline across a receiver."""
    if profile is None or profile.origin is None or not profile.samples:
        return None
    body = np.concatenate([xyz for _, xyz in profile.samples])
    ray = body.mean(axis=0) - profile.origin
    length = np.linalg.norm(ray[:2])
    if not np.isfinite(length) or length < .001:
        return None
    axis = ray[:2] / length
    lateral = np.array([-axis[1], axis[0]])
    along = (target[:2] - profile.origin[:2]) @ axis
    if not 0 < along < length:
        return None
    projected = profile.origin + ray * (along / length)
    if abs((projected - target)[:2] @ lateral) > .060 or not 0 < projected[2] - target[2] < .35:
        return None
    side = (source[:2] - projected[:2]) @ lateral
    return np.sign(side) * lateral if abs(side) > .100 else None


def cup_approach(profiles, hand, approach, tool):
    """Raise the empty hand before crossing a protected cup's camera rays."""
    height = max(hand[2], approach[2])
    for profile in profiles:
        if profile.origin is None or not profile.rim:
            continue
        rim = np.concatenate([xyz for _, xyz, _ in profile.rim])
        origin = profile.origin
        ray = rim.mean(axis=0) - origin
        length = np.linalg.norm(ray[:2])
        if length < .001:
            continue
        along = ray[:2] / length
        normal = np.array([-along[1], along[0]])
        a, b = (np.array([hand[:2], approach[:2]]) - origin[:2]) @ normal
        if a * b >= 0 or min(abs(a), abs(b)) <= profile.radius:
            continue
        crossing = hand + a / (a - b) * (approach - hand)
        near = (crossing[:2] - origin[:2]) @ along - np.linalg.norm(tool[:2])
        if not 0 < near < length:
            continue
        depth = (rim[:, :2] - origin[:2]) @ along
        if np.any(depth <= 0):
            continue
        peak = np.max(origin[2] + (rim[:, 2] - origin[2]) * (near / depth))
        height = max(height, peak + .026)
    if height <= max(hand[2], approach[2]):
        return ()
    return (np.r_[hand[:2], height], np.r_[approach[:2], height])


def lateral_box_pickup(part, start, cup, profile, cloud, table, capability):
    """Approach below the protected rays, then lift away from them.

    Only use an off-centre pinch if both open fingers fit, the pads remain
    on the box, and the low legs clear the observed surroundings.
    """
    if (part is None or part.kind != "box" or profile.origin is None
            or not np.isfinite(np.r_[cup, part.top, part.span, table]).all()
            or np.linalg.norm(part.top[:2] - start[:2]) > .004):
        return None
    rotation = down(np.pi / 2)
    tool = capability.tool_envelope_m
    half = part.span / 2
    height = part.top[2] - table
    if (not .018 < height < .050 or np.linalg.norm(start[:2] - cup[:2]) > profile.radius + .132
            or profile.lift_occlusion(profile.origin, start, rotation, start[2] + .174, tool) < .5):
        return None
    side = np.sign(start[1] - cup[1])
    dx = min(.016, half[0] - .016)
    dy = min(.006, capability.gripper_span_m / 2 - half[1] - .008)
    if not side or dx <= 0 or dy <= 0:
        return None
    pinch = start + [np.sign(profile.origin[0] - start[0]) * dx, side * dy, 0.]
    approach = part.top[2] - pinch[2] + .015
    pre = pinch + [0., 0., approach]
    outer = pre + [0., side * capability.gripper_span_m, 0.]
    lift = pinch + [0., 0., .016]
    outward = outer + [0., 0., height]
    args = dict(payload=np.r_[half, height], offset=part.top - pinch, error_m=.006)
    for a, b in ((outer + [0., 0., .15], outer), (outer, pre), (pre, pinch)):
        sweep = transfer_sweep(cloud, a, a, b, rotation, tool, **args)
        if not sweep or any(sweep[-1].values()):
            return None
    # The measured source now travels with the jaws. Retain surrounding
    # depth, including the supporting table, for the loaded lateral sweep.
    delta = cloud - part.top
    source = (np.all(abs(delta[:, :2]) < half + .005, axis=1)
              & (cloud[:, 2] > table + .0035) & (delta[:, 2] < .005))
    sweep = transfer_sweep(cloud[~source], lift, outward, outward, rotation, tool,
                           transit_only=True, **args)
    if not sweep or any(sweep[0].values()):
        return None
    return pinch, (outer + [0., 0., .15], outer), approach, (lift, outward)


def side_landing(center, radius, span, side, camera):
    """Keep the full footprint inside the plate, including the 10 mm binding error."""
    spare = radius - .5 * np.linalg.norm(span) - .010
    if not np.isfinite(spare) or spare <= 0:
        return center
    # Stop at the projected sightline. A sub-resolution adjustment only
    # shifts the load away from the flat centre of the plate.
    distance = (camera[:2] - center[:2]) @ side
    if distance <= .003:
        return center
    return center + np.r_[side * min(.008, spare, distance), 0.]


def pad_coverage(part, thickness, grip, rotation, capability):
    """Minimum fraction of each Panda pad projected onto the aligned box side.

    Inset the estimated side by 1 mm on all edges for grip tracking. This
    bounds available contact area, not actual grasp force or possession.
    """
    basis = jaw_basis(rotation)
    if (basis is None or capability.envelope_source != "panda_calibrated" or part.kind != "box"
            or not np.isfinite(np.r_[thickness, grip, part.top, part.span]).all()
            or thickness <= .002 or min(part.span) <= .002 or part.span[1] >= capability.gripper_span_m):
        return 0.
    half = part.span[0] / 2 - .001
    # Intersect in millimetres to avoid the absolute numerical tolerance
    # of the polygon clipping routine on sub-millimetre edge distances.
    side = np.float32([[-half, -.001], [half, -.001], [half, .001-thickness], [-half, .001-thickness]]) * 1000
    cover = []
    for sign in (-1, 1):
        inner = _PAD[_PAD[:, 1] == _PAD[:, 1].min()] * [sign, sign, 1.]
        inner[:, 1] += sign * part.span[1] / 2
        relative = inner @ rotation.T @ basis + (grip - part.top)
        projected = cv2.convexHull(np.float32(relative[:, [0, 2]] * 1000))
        area = cv2.contourArea(projected)
        if not area:
            return 0.
        overlap, _ = cv2.intersectConvexConvex(side, projected)
        cover.append(np.clip(overlap / area, 0., 1.))
    return float(min(cover))


def _jaw_floor(rotation, *, tolerance=0.):
    """Lowest possible point of either finger or pad throughout the stroke."""
    vertices = np.vstack([
        (piece + [0., y, 0.])*[sign, sign, 1.]
        for sign in (-1, 1) for piece in (_FINGER, _PAD) for y in (0., .041)
    ]) @ rotation.T
    xy = np.linalg.norm(vertices[:, :2], axis=1)
    z = vertices[:, 2]
    return float(np.where(
        np.arctan2(xy, -z) <= tolerance, -np.linalg.norm(vertices, axis=1),
        z*np.cos(tolerance) - xy*np.sin(tolerance),
    ).min())


def _box_support(frame, top, table):
    """Measure a local support surface apart from the package and its silhouette."""
    if (not hasattr(frame, "depth") or np.shape(frame.depth) != frame.xyz.shape[:2]
            or not np.isfinite(np.r_[top,table]).all()):
        raise Unresolved("missing box support depth")
    valid = (frame.depth > 0) & np.isfinite(frame.depth) & np.isfinite(frame.xyz).all(axis=2)
    points = frame.xyz[valid]
    delta = points[:, :2] - top[:2]
    radius = np.linalg.norm(delta, axis=1)
    z = points[:, 2]
    ring = (radius > .050) & (radius < .125) & (abs(z-table) < .002)
    if ring.sum() < 24:
        raise Unresolved("missing local support")
    level = float(np.median(z[ring]))
    ring &= abs(z-level) < .0005
    edges = np.linspace(-np.pi, np.pi, 9)
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    sectors = [ring & (angle > a) & (angle <= b) for a,b in zip(edges[:-1],edges[1:],strict=True)]
    observed = [z[band] for band in sectors if band.sum() >= 24 and np.ptp(angle[band]) > .1]
    if len(observed) < 5 or np.ptp([np.median(band) for band in observed]) > .0005:
        raise Unresolved("inconsistent local support")
    return level, float(max(band.max() for band in observed) + .0001)


@dataclass(frozen=True)
class BoxPinch:
    """Calibrated public geometry and feedback for a low, horizontal box."""
    part: groceries.Package
    level: float
    ceiling: float
    capability: EmbodimentCapability

    @classmethod
    def bind(cls, part, frame, table, capability, *, inset=.011):
        if part.kind != "box" or capability.envelope_source != "panda_calibrated":
            return None
        # Only change the default grip if the calibrated tip could strike the
        # support. The tilted approach is the deeper of the stock approaches.
        old = Rotation.from_rotvec([0.,.35,0.]).as_matrix() @ down(pi/2)
        if part.top[2] - inset + _jaw_floor(old,tolerance=.012) - table > .0009:
            return None
        level, ceiling = _box_support(frame,part.top,table)
        if not np.isfinite(part.span).all() or part.top[2] <= ceiling or min(part.span) <= .002:
            raise Unresolved("box dimensions unavailable")
        return cls(part,level,ceiling,capability)

    def check(self, p, rotation, target, orientation):
        residual = np.linalg.norm(p-target)
        angle = Rotation.from_matrix(rotation @ orientation.T).magnitude()
        coverage = []
        for dz in (0.,.0015):
            part = groceries.Package(self.part.name,"box",self.part.top-[0.,0.,dz],self.part.span)
            coverage.append(pad_coverage(part,part.top[2]-self.level,p,rotation,self.capability))
        clearance = p[2] + _jaw_floor(rotation) - self.ceiling
        return dict(allowed=bool(residual<=.00030 and angle<=.012 and min(coverage)>=.50 and clearance>0.),
                    residual_m=residual,angle_rad=angle,coverage=coverage,clearance_m=clearance)

    def adjust(self, grasp, cloud):
        """Preserve grasp end and approach class. Balance contact and tip clearance."""
        if grasp is None:
            return None
        grip, old, risk = grasp
        tilt = abs(old[2,0])>.08
        sign = np.sign(grip[0]-self.part.top[0])
        if jaw_basis(old) is None:
            return None
        angles = (.10, .16, .22, .26, .30, .32, .34, .35) if tilt and sign else ((.10,) if tilt else (0.,))
        for angle in angles:
            choice = self._at_angle(grip, old, risk, cloud, sign, angle)
            if choice is not None:
                return choice
        return None

    def _at_angle(self, grip, old, risk, cloud, sign, angle):
        orientation = down(pi/2)
        if angle:
            orientation = Rotation.from_rotvec([0.,np.copysign(angle,sign),0.]).as_matrix() @ orientation
        if old[1,1]>0:
            orientation = orientation @ np.diag([-1.,-1.,1.])
        height = self.part.top[2]-self.ceiling
        ceiling = height + _jaw_floor(orientation,tolerance=.012)-.0009
        # The midpoint of the usable pad lies 3.6 mm above the grip site.
        # Account for the 1 mm edge inset and a further 1.5 mm lid error.
        required = .0025 + .0036*abs(orientation[2,2])
        depths = np.arange(.005,min(.011,ceiling)+1.e-10,.00025)
        choices = sorted((d for d in depths if required<=d<ceiling),
                         key=lambda d:-min(ceiling-d,d-required))
        if not choices and required < ceiling:
            choices = [(required+ceiling)/2]
        # The coarse approach scores at a steeper tilt than the calibrated
        # pinch. If flattening it blocked the palm, move along the same end.
        offsets = [0.]
        if angle and sign and choices:
            edge = self.part.span[0] / 2 - abs(grip[0] - self.part.top[0])
            spare = edge - np.max(abs(_PAD[:, 0])) - .0025
            offsets.extend(sign * np.arange(.002, spare + 1.e-10, .002))
            if spare > abs(offsets[-1]) + 1.e-6:
                offsets.append(sign * spare)
        for dx in offsets:
            for depth in choices:
                target = np.array([grip[0] + dx, grip[1], self.part.top[2] - depth])
                if not self.check(target,orientation,target,orientation)["allowed"]:
                    continue
                if not self.source_clear(cloud,target,orientation):
                    continue
                return target,orientation,risk
        return None

    def source_clear(self,cloud,grip,rotation):
        """Sweep open fingers to the source. Only the target can meet the closing jaws."""
        pts = cloud[(np.linalg.norm(cloud[:,:2]-grip[:2],axis=1)<.16) & (cloud[:,2]>self.ceiling)]
        if not len(pts):
            return False
        rel = pts-self.part.top
        inside = (np.all(abs(rel[:,:2])<=self.part.span/2+.0015,axis=1)
                  & (rel[:,2]<=.0001))
        # Retain unidentified low or high returns outside the observed contour.
        local = (pts-grip)@rotation
        high = np.array([0.,0.,.22])@rotation
        # The actual calibrated palm narrows towards its rounded ends.
        # Sweep the convex collision mesh with the full 2 mm clearance.
        hull = np.vstack((HAND, HAND + high))
        near = local[np.all((local >= hull.min(axis=0)-.002) & (local <= hull.max(axis=0)+.002), axis=1)]
        if len(near):
            planes = ConvexHull(hull).equations
            if np.any(np.all(near @ planes[:, :3].T + planes[:, 3] <= .002, axis=1)):
                return False
        for sign in (-1,1):
            for mesh in (_FINGER,_PAD):
                opened = (mesh+[0.,.041,0.])*[sign,sign,1.]
                shut = (mesh+[0.,self.part.span[1]/2-.003,0.])*[sign,sign,1.]
                open_sweep = np.vstack([opened,opened+high])
                both = np.vstack([open_sweep,shut,shut+high])
                for shape,points in ((open_sweep,local),(both,local[~inside])):
                    near = points[np.all((points>=shape.min(axis=0)-.0009)&(points<=shape.max(axis=0)+.0009),axis=1)]
                    if len(near):
                        eq = ConvexHull(shape).equations
                        if np.any(np.all(near@eq[:,:3].T+eq[:,3]<=.0009,axis=1)):
                            return False
        return True

    def correct(self,bot,p,r):
        error = p-bot.p
        turn = Rotation.from_matrix(r@bot.R.T).as_rotvec()
        if np.linalg.norm(error)>.00090 or np.linalg.norm(turn)>.012:
            raise Unresolved("box outside alignment range")
        lateral = 3.2*error[:2]
        lateral *= min(1.,.0012/max(1.e-12,np.linalg.norm(lateral)))
        # Counter upward pad reaction as the fingers engage. Keep the
        # commanded correction bounded and check the full tip path below.
        vertical = 1.1*error[2]
        if getattr(bot, "width", 1.) < .7 and -.00030 <= error[2] < -.00008:
            vertical = max(-.00045, 2.0*error[2])
        command = np.r_[lateral,vertical,1.2*turn]
        _,_,jac = kinematics(bot.q)
        dq = jac.T @ np.linalg.solve(jac@jac.T+1.e-6*np.eye(6),command)
        target = bot.q+dq
        if (not np.isfinite(target).all() or np.max(abs(dq))>=.012
                or np.any(target<LOW) or np.any(target>HIGH)):
            raise Unresolved("box servo outside joint limits")
        for t in (0.,.5,1.):
            tip,axes,_ = kinematics(bot.q+t*dq)
            if (np.linalg.norm(tip-p)>=.00091 or Rotation.from_matrix(axes@r.T).magnitude()>.012
                    or tip[2]+_jaw_floor(axes)<=self.ceiling):
                raise Unresolved("unsafe box alignment")
        return target

    def close(self,bot,p,r):
        nominal = self.check(p,r,p,r)
        if bot.limit-bot.steps<20 or not nominal["allowed"]:
            raise Unresolved("insufficient budget or invalid box pinch")
        previous = bot.after_control
        # At the shallow limit a small settling error can leave less than
        # half the pad on the box. Bias the fine servo within its 0.30 mm
        # tolerance, keeping all safety checks relative to the planned pose.
        fine = p
        if min(nominal["coverage"]) < .51 and p[2]+_jaw_floor(r,tolerance=.012)-self.ceiling > .0008:
            fine = p - [0., 0., .00015]

        def monitor():
            if previous is not None:
                previous()
            gap = bot.p[2]+_jaw_floor(bot.R)-self.ceiling
            bot.event("box_tip_clearance",clearance_m=gap)
            if not np.isfinite(gap) or gap<=0.:
                raise Unresolved("box support clearance lost")

        bot.after_control = monitor
        try:
            if not bot.move(p,r,speed=.003,tol=.0009):
                raise Unresolved("unresolved box approach")
            stable = 0
            for _ in range(12):
                if bot.limit-bot.steps<=18:
                    raise Unresolved("insufficient box alignment budget")
                target = fine if np.linalg.norm(bot.p - p) < .0006 else p
                bot.step(self.correct(bot,target,r),1.)
                result = self.check(bot.p,bot.R,p,r)
                bot.event("box_alignment",**result)
                stable = stable+1 if result["allowed"] else 0
                if stable>=2:
                    break
            if stable<2 or not .90<=bot.width<=1.:
                raise Unresolved("box closure refused")
            for _ in range(18):
                bot.step(self.correct(bot,fine,r),0.)
                result = self.check(bot.p,bot.R,p,r)
                bot.event("box_closure",**result)
                if not result["allowed"]:
                    raise Unresolved("box contact alignment lost")
            bot.event("close",ticks=18,p=bot.p,width=bot.width)
            if not abs(bot.width*self.capability.gripper_span_m-self.part.span[1])<=.006:
                raise Unresolved("unconfirmed box pinch")
            return bot.width
        finally:
            bot.after_control = previous


def plate_release_rise(cloud, high, low, rotation, width, center, radius, capability,
                       span, height, offset, error):
    """Lowest release clearing the load, tapered palm, pads and fingers.

    The receiver is included in the point cloud. A plate hit on the fingers
    blocks the path just like a neighbouring object. Keep the hover fixed.
    """
    points = np.asarray(cloud, float)
    if (not len(points) or not np.isfinite(points).all()
            or not np.isfinite(np.r_[height, span, offset, error]).all()
            or np.any(np.asarray(span) <= 0) or height <= 0 or error < 0):
        return None
    slope = capability.palm_taper_slope
    axes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, slope], [-1, 0, slope]])
    a, b = capability.palm_taper_bounds
    lower = np.r_[capability.palm_local_lo, a, a] - .0021
    upper = np.r_[capability.palm_local_hi, b, b] + .0021
    projected = points @ rotation @ axes.T
    half = (upper - lower) / 2
    origin = (upper + lower) / 2
    body = offset - [0., 0., height / 2]
    body_half = np.r_[span / 2, height / 2] + error
    for dz in np.arange(0., min(height, high[2] - low[2] - .005) + 1e-9, .002):
        end = low + [0., 0., dz]
        if _segment_hits(points, high + body, end + body, body_half):
            continue
        start_local, end_local = np.array([high, end]) @ rotation @ axes.T + origin
        if _segment_hits(projected, start_local, end_local, half):
            continue
        hits = plate_finger_sweep(points, high, end, rotation, width, center, radius,
                                  capability, clearance=.002)
        if hits is not None and not any(hits.values()):
            return float(dz)
    return None


def _clear_aperture(rotation, height, inside, width):
    """Continuous swept jaw hull crossing the mouth of a straight-sided cavity."""
    # Include the worst possible finger travel, a 2 mm gap and the original
    # 1.5 mm position plus 0.012 rad angular tracking envelope.
    reserve = .002 + .0015 + .012 * .090
    if not np.isfinite(np.r_[height,inside,width]).all() or not 0 < width <= .080:
        return False
    for sign in (-1,1):
        for part in (_FINGER,_PAD):
            points = np.vstack([(part+[0.,w,0.])*[sign,sign,1.]
                                for w in (max(0.,width/2-.003),.041)]) @ rotation.T
            vertices = points + [0.,0.,height]
            low = vertices[vertices[:,2]<=reserve]
            if not len(low):
                continue
            high = vertices[vertices[:,2]>reserve]
            if len(high):
                # Extremal intersections of a clipped convex hull occur on
                # its edges. Checking all pairs also covers those edges.
                delta = high[None,:,:] - low[:,None,:]
                t = (reserve-low[:,2,None])/delta[:,:,2]
                edges = low[:,None,:]+delta*t[:,:,None]
                low = np.vstack([low,edges.reshape(-1,3)])
            if np.any(abs(low[:,:2])+reserve>=inside):
                return False
    return True


def _upper_walls(basket, cloud):
    """Require visible rim and upper wall returns on all four sides."""
    local = cloud-basket.top
    for axis in (0,1):
        for side in (-1.,1.):
            band = abs(side*local[:,axis] - basket.span[axis]/2) < .024
            band &= abs(local[:,1-axis]) < basket.span[1-axis]/2-.015
            for level in (0.,.008,.016,.024,.032,.04):
                if np.count_nonzero(band & (abs(local[:,2]+level)<.004))<12:
                    return False
    return True


def measured_arm_background(cloud,opening,raised,joints):
    """Update only confirmed old forearm returns when the same ray now sees the background."""
    from scipy.spatial import cKDTree

    from ..libero40.motion import link_transforms
    from .transfer_evidence import _LINK5

    if (getattr(opening,"camera_origin",None) is None or getattr(raised,"camera_origin",None) is None
            or opening.xyz.shape!=raised.xyz.shape
            or np.linalg.norm(opening.camera_origin-raised.camera_origin)>1.e-7):
        return cloud
    if not np.isfinite(cloud).all():
        return cloud
    points=opening.xyz.reshape(-1,3)
    origins,axes=link_transforms(joints)
    projections=((points-origins[4])@axes[4])@_LINK5[:,:3].T*1000
    valid=np.all((projections>=_LINK5[:,3])&(projections<=_LINK5[:,4]),axis=1)
    old,new=opening.depth.ravel(),raised.depth.ravel()
    fresh=raised.xyz.reshape(-1,3)
    valid &= np.isfinite(new)&(old>0.)&(new>old+.025)
    if not valid.any():
        return cloud
    delta=(points[valid]-opening.camera_origin)/old[valid,None]
    now=(fresh[valid]-raised.camera_origin)/new[valid,None]
    verified=np.flatnonzero(valid)[np.linalg.norm(delta-now,axis=1)<1.e-6]
    if not len(verified):
        return cloud
    repaired=cloud.copy()
    distance,index=cKDTree(points[verified]).query(cloud,distance_upper_bound=1.e-8)
    mask=distance<1.e-8
    repaired[mask]=fresh[verified[index[mask]]]
    return repaired


def level_bin_entry(start, point, original, orientation, basket, part, pinch, cloud, *,
                    width, measured, uncertainty, remaining, table, arm_cloud):
    """Turn above an empty mouth and descend with a level, centrally held box."""
    cap = start.capability
    if cap is None or cap.envelope_source!="panda_calibrated":
        return None
    if (part.kind!="box" or basket.kind!="bin" or abs(orientation[2,2]+1.)>.001
            or np.linalg.norm(pinch[:2]-part.top[:2])>.002 or abs(width-part.span[1])>.006
            or not np.isfinite(np.r_[measured,uncertainty,width]).all() or uncertainty<0.
            or np.linalg.norm(measured)>.003 or not _upper_walls(basket,cloud)):
        return None
    # The calibrated hand housing starts 26 mm above the grip. Retain
    # 6 mm before the rim and limit entry to the observed wall band.
    min_z = .006-.026
    inside = basket.span/2-.020-abs(point[:2]-basket.top[:2])
    if np.min(inside)<=0.:
        return None
    height = part.top[2]-table
    error = max(.003,uncertainty)
    if not .0<height<.025 or abs(point[2]-basket.top[2])<.05:
        return None
    # Preserve the original approach and visible obstacle sweep. Bound
    # the in-place yaw at the high waypoint before descending.
    payload = np.r_[part.span/2,height]
    same = part.top-pinch+measured
    transit = transfer_sweep(cloud,start.p,point,point,orientation,cap.tool_envelope_m,
                             payload=payload,offset=same,error_m=error,transit_only=True)
    if not transit or any(any(t.values())for t in transit):
        return None
    local = cloud-point
    if np.any((np.linalg.norm(local[:,:2],axis=1)<.125)&(local[:,2]>-.035)&(local[:,2]<.135)):
        return None
    high = start.extend([point],orientation)
    if high is None:
        return None
    for yaw in (0.,pi/4,-pi/4):
        spin = Rotation.from_rotvec([0.,0.,yaw]).as_matrix()
        axes = spin @ orientation
        z = next((t for t in np.arange(min_z,0.,.001)
                  if _clear_aperture(axes,t,inside,width)),None)
        if z is None or original[2]-basket.top[2]-z<.020:
            continue
        target = np.r_[point[:2],basket.top[2]+z]
        offset = spin @ same
        half = abs(spin[:2,:2]) @ (part.span/2)
        if np.any(half+abs(offset[:2])+error>=inside):
            continue
        sweep = transfer_sweep(cloud,point,point,target,axes,cap.tool_envelope_m,
                               payload=np.r_[half,height],offset=offset,error_m=error)
        if not sweep or any(any(t.values())for t in sweep):
            continue
        fingers = plate_finger_sweep(cloud,point,target,axes,width,basket.top,
                                     np.linalg.norm(basket.span)/2,cap,clearance=.002)
        if fingers is None or any(fingers.values()):
            continue
        turn = high.extend([point],axes)
        if turn is None:
            continue
        route, hits = turn.descend(target,arm_cloud)
        if route is None or hits:
            continue
        back = route.extend([point],axes)
        returned = back.extend([point],orientation) if back is not None else None
        if returned is None or returned.ticks+30>remaining:
            continue
        return dict(yaw=yaw,rotation=axes,aim=target,points=[point,point,target,point,point],
                    cost=returned.ticks+30,sweep=[*transit,*sweep],finger_sweep=fingers,
                    reserved_half_m=inside,offset=offset)
    return None


def low_box_entry_clear(cloud, chain, rotation, tool, span, height, offset, error):
    """Check every transit leg, including the low lateral approach to the plate."""
    if len(chain) < 2:
        return False
    for start, end in zip(chain, chain[1:]):
        sweep = transfer_sweep(
            cloud, start, end, end, rotation, tool, payload=np.r_[span / 2, height],
            offset=offset, error_m=error, transit_only=True,
        )
        if not sweep or any(any(hits.values()) for hits in sweep):
            return False
    # Last segment is traversed in reverse with open fingers after release.
    withdrawal = transfer_sweep(
        cloud, chain[-2], chain[-2], chain[-1], rotation, tool,
        payload=np.r_[span / 2, height], offset=offset, error_m=error,
    )
    return bool(withdrawal) and not any(withdrawal[-1].values())


@dataclass(frozen=True)
class Route:
    p: np.ndarray
    rotation: np.ndarray
    joints: np.ndarray
    ticks: int = 0
    capability: EmbodimentCapability | None = None

    @classmethod
    def start(cls, bot, *, capability: EmbodimentCapability | None = None):
        cap = capability or resolve_bot_capability(bot)
        return cls(bot.p, bot.R, bot.q, 0, cap)

    def extend(self, points, rotation):
        cap = self.capability or resolve_bot_capability(None)
        p, R, q, ticks = self.p, self.rotation, self.joints, self.ticks
        for dest in points:
            path = cap.plan_cartesian(p, R, q, dest, rotation)
            if path is None:
                return None
            ticks += cap.estimate_ticks(path)
            p, R, q = dest, rotation, path[-1]
        return Route(p, R, q, ticks, cap)

    def descend(self, aim, cloud):
        """Evaluate the arm along a vertical entry without a second IK branch."""
        cap = self.capability
        if (cap is None or cap.forearm_overlap is None
                or not np.allclose(self.p[:2], aim[:2]) or aim[2] > self.p[2]):
            return None, "unsupported"
        if (np.ndim(cloud) != 2 or np.shape(cloud)[1] != 3
                or not np.isfinite(cloud).all(axis=1).any()):
            return None, "missing_cloud"
        path = cap.plan_cartesian(self.p, self.rotation, self.joints, aim, self.rotation)
        if path is None or len(path) < 2 or not np.isfinite(path).all():
            return None, "unreachable"
        hits = max(cap.forearm_overlap(cloud, q) for q in path)
        if hits:
            return None, hits
        return Route(aim, self.rotation, path[-1], self.ticks + cap.estimate_ticks(path), cap), 0


def transfer_route(start, points, rotation, *, sweep, remaining, overhead, suffix=()):
    """Reject a blocked carry, unreachable release/exit or unaffordable successor."""
    if not sweep or any(not leg or any(leg.values()) for leg in sweep):
        return None, "sweep"
    if (len(points) < 3 or not np.isfinite(points).all() or not np.isfinite(rotation).all()
            or not np.isfinite([remaining, overhead]).all() or overhead < 0):
        return None, "invalid"
    route = start.extend(points, rotation)
    for xyz, orientation in suffix:
        if route is None:
            break
        if not np.isfinite(xyz).all() or not np.isfinite(orientation).all():
            return None, "invalid"
        route = route.extend([xyz], orientation)
    if route is None:
        return None, "ik"
    return route, "budget" if route.ticks + overhead > remaining else None


@dataclass(frozen=True)
class Placement:
    part: groceries.Package
    offset: np.ndarray
    grasp: tuple
    landing: float


def drawer_sweep(rim, roof, handle, facing):
    """Distance from the rim to the swept drawer and gripper approach rectangle."""
    lateral = abs(rim.center[0] - roof[0]) - 0.125
    along = (rim.center[1] - handle[1]) * facing
    longitudinal = max(-along, along - 0.18)
    gap = np.hypot(max(0, lateral), max(0, longitudinal)) - rim.radius
    return float(gap - 0.012)


def drawer_plate_clearance(scene, roof, handle, facing, travel):
    """Measure vertical room where the moving drawer front crosses a plate rim."""
    lateral = abs(scene.x - roof[0]) < .115
    behind = facing * (handle[1] - scene.y)
    front = lateral & (behind > .015) & (behind < .035) & (scene.z < handle[2])
    face = scene.xyz[front & (scene.h > .006)]
    if len(face) < 50:
        return None
    low = np.quantile(face[:, 2], .02)
    start = np.median(face[:, 1])
    along = facing * (scene.y - start)
    sweep = lateral & (along >= 0.) & (along <= travel)
    gaps = []
    for plate in scene.plate_rims():
        radius = np.hypot(scene.x - plate.xy[0], scene.y - plate.xy[1])
        edge = sweep & (abs(radius - plate.radius) < .009) & (abs(scene.z - plate.z) < .010)
        if np.count_nonzero(edge) >= 20:
            gaps.append(float(low - np.quantile(scene.z[edge], .98)))
    return min(gaps, default=None)


def can_radius(part):
    return float(min(part.span) / 2)


def package_footprint_half_extents(part) -> np.ndarray:
    """Return 2D (hx, hy) half-extents for any package shape (can, box, carton, bottle)."""
    span = np.asarray(part.span, dtype=float)
    if part.kind == "can":
        r = float(min(span) / 2)
        return np.array([r, r], dtype=float)
    if part.kind == "box":
        return np.maximum(span / 2, np.array([0.022, 0.018]))
    if part.kind == "carton":
        side = max(0.032, float(np.max(span) / 2))
        return np.array([side, side], dtype=float)
    # bottle or generic compact package
    r = max(0.022, float(np.max(span) / 2))
    return np.array([r, r], dtype=float)


def package_radius(part) -> float:
    return float(np.max(package_footprint_half_extents(part)))


def refine_bin_rim(frame, basket):
    """Re-measure four outer edges without trimming the thin rim as a solid lid.

    Use the median of local extrema along each straight side. Round corners,
    sparse edges and uncorroborated protrusions cannot enlarge the bin.
    """
    xyz = frame.xyz.reshape(-1, 3)
    keep = np.isfinite(xyz).all(axis=1) & (abs(xyz[:, 2] - basket.top[2]) < .005)
    if getattr(frame, "depth", None) is None:
        return None
    depth = frame.depth.ravel()
    xy = xyz[keep & np.isfinite(depth) & (depth > 0), :2] - basket.top[:2]
    half = basket.span / 2
    bounds = np.empty((2, 2))
    for axis in (0, 1):
        cross = xy[:, 1 - axis]
        cuts = np.linspace(-.5, .5, 9) * half[1 - axis]
        for edge, sign in enumerate((-1., 1.)):
            outward = xy[:, axis] * sign
            near = abs(outward - half[axis]) < .005
            peaks = []
            for left, right in zip(cuts, cuts[1:]):
                strip = outward[near & (cross >= left) & (cross < right)]
                if len(strip) < 4:
                    return None
                peaks.append(strip.max())
            extent = np.median(peaks)
            if abs(extent - half[axis]) > .003 or np.ptp(peaks) > .006:
                return None
            bounds[axis, edge] = sign * extent
    return replace(basket, top=basket.top + np.r_[bounds.mean(axis=1), 0.], span=np.ptp(bounds, axis=1))


def fit_cylinder_bin(frame, basket, parts, occupied):
    """Refine ambiguous measurements only when the continuous packing fails its hard margin."""
    if (len(parts) + len(occupied) != 2 or any(p.kind != "can" for p in parts)
            or any(np.ndim(r) != 0 for _, r in occupied)):
        return None
    best = max((margin for _, margin in footprints(basket, parts, occupied)), default=0.)
    if conservative_clearance(best)[0] > 0:
        return None
    return refine_bin_rim(frame, basket)


def footprints(basket, parts, occupied):
    """Construct complete packings, leaving room for a later release.

    occupied holds *measured* (centre relative to basket, radius) pairs.
    """
    radii = [can_radius(p) for p in parts]
    room = basket.span / 2 - 0.018 - max(radii)
    if np.min(room) <= 0:
        return
    if len(parts) == 1 and not occupied:
        yield (np.zeros(2),), float(room.min())
        return
    diagonal = np.linalg.norm(room)
    if diagonal <= 0:
        return
    pitch = min(diagonal, max(radii) + 0.005)
    # For unequal radii the original common diagonal wastes space. At a given
    # wall clearance m, opposite corners maximize attainable centre distance.
    # Bisect the largest m also separating both payloads (or the measured one).
    rooms = [basket.span / 2 - .018 - r for r in radii]
    for signs in ((-1, 1), (1, -1), (1, 1), (-1, -1)):
        if len(parts) == 2 or occupied:
            low, high = 0., min(float(x.min()) for x in rooms)
            best = None
            for _ in range(20):
                m = (low + high) / 2
                loc = tuple((r - m) * signs * (-1)**i for i, r in enumerate(rooms))
                other = [*occupied, *zip(loc[1:], radii[1:], strict=True)]
                if all(np.linalg.norm(loc[0] - xy) >= radii[0] + radius + m for xy, radius in other):
                    low, best = m, loc
                else:
                    high = m
            if best is not None:
                yield best, low
        axis = room * signs / diagonal
        if occupied:
            # Intersect this ray with the exclusion disc of the first *observed* can.
            xy, r = occupied[0]
            along = float(xy @ axis)
            limit = (r + radii[0] + 0.006) ** 2 - float(xy @ xy) + along**2
            pitch = min(diagonal, max(0.0, along + np.sqrt(max(0.0, limit))))
        for distance in (pitch, diagonal) if occupied else (pitch,):
            offset = axis * distance
            locations = (offset, -offset) if len(parts) == 2 else (offset,)
            margin = float(np.min(room - abs(offset)))
            used = list(occupied)
            for xy, radius in zip(locations, radii, strict=True):
                for other, r in used:
                    margin = min(margin, float(np.linalg.norm(xy - other) - radius - r))
                used.append((xy, radius))
            if margin >= -1e-8:
                yield locations, margin


def general_footprints(basket, parts, occupied, *, balance_walls=False):
    """Shape-aware 2D footprints for mixed packages (cans, boxes, cartons, bottles)."""
    # Once the box has been placed the remaining goal may be a single can.
    # Keep rectangular occupied footprints out of the cylinder-only solver.
    if all(p.kind == "can" for p in parts) and all(np.ndim(ext) == 0 for _, ext in occupied):
        yield from footprints(basket, parts, occupied)
        return

    extents = [package_footprint_half_extents(p) for p in parts]
    inner_half = np.asarray(basket.span, dtype=float) / 2 - 0.014

    def wall_margin(xy, ext):
        return float(np.min(inner_half - (np.abs(xy) + ext)))

    def pair_margin(xy1, ext1, xy2, ext2):
        # Separating axis gap: positive if separated along X or Y
        dx = abs(xy1[0] - xy2[0]) - (ext1[0] + ext2[0])
        dy = abs(xy1[1] - xy2[1]) - (ext1[1] + ext2[1])
        return float(max(dx, dy))

    used_obs = [
        (np.asarray(xy, dtype=float), np.array([r, r], dtype=float) if np.ndim(r) == 0 else np.asarray(r, dtype=float))
        for xy, r in occupied
    ]

    if len(parts) == 1 and not used_obs:
        m = wall_margin(np.zeros(2), extents[0])
        if m >= -0.005:
            yield (np.zeros(2),), m
        return

    # Candidate layout axes: exact unequal-half-extent 3-gap equalizer (Y/X),
    # opposite-corner bisection, plus legacy symmetric candidates.
    if len(parts) == 2 and not used_obs:
        e0, e1 = extents
        cand_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        # Closed-form equal-clearance split along each axis for unequal half-extents:
        # g0 = g1 = g_mid = (2 * inner_half[ax] - 2 * (e0[ax] + e1[ax])) / 3
        axis_best = -np.inf
        for ax in (1, 0):
            m_star = (2.0 * float(inner_half[ax]) - 2.0 * float(e0[ax] + e1[ax])) / 3.0
            for sign in (1.0, -1.0):
                p0 = np.zeros(2, dtype=float)
                p1 = np.zeros(2, dtype=float)
                p0[ax] = sign * (float(inner_half[ax]) - float(e0[ax]) - m_star)
                p1[ax] = -sign * (float(inner_half[ax]) - float(e1[ax]) - m_star)
                axis_best = max(
                    axis_best,
                    min(wall_margin(p0, e0), wall_margin(p1, e1), pair_margin(p0, e0, p1, e1)),
                )
                cand_pairs.append((p0, p1))
        # Opposite-corner bisection for mixed rectangular footprints (only keeps
        # diagonal corners if they strictly improve over centered single-axis splits).
        diag_hi = min(wall_margin(np.zeros(2), e0), wall_margin(np.zeros(2), e1))
        if diag_hi > 0.0:
            for sx, sy in ((-1.0, 1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, -1.0)):
                lo, hi = 0.0, diag_hi
                best_pair = None
                for _ in range(24):
                    m = 0.5 * (lo + hi)
                    p0 = np.array(
                        [sx * (inner_half[0] - e0[0] - m), sy * (inner_half[1] - e0[1] - m)],
                        dtype=float,
                    )
                    p1 = np.array(
                        [-sx * (inner_half[0] - e1[0] - m), -sy * (inner_half[1] - e1[1] - m)],
                        dtype=float,
                    )
                    if (
                        wall_margin(p0, e0) >= m - 1e-9
                        and wall_margin(p1, e1) >= m - 1e-9
                        and pair_margin(p0, e0, p1, e1) >= m - 1e-9
                    ):
                        lo = m
                        best_pair = (p0, p1)
                    else:
                        hi = m
                if best_pair is not None and lo > axis_best + 1e-5:
                    cand_pairs.append(best_pair)
        cand_pairs.extend([
            (np.array([0.0, 0.034]), np.array([0.0, -0.034])),
            (np.array([0.0, -0.034]), np.array([0.0, 0.034])),
            (np.array([0.0, max(0.030, (e0[1] + e1[1]) / 2 + 0.004)]), np.array([0.0, -max(0.030, (e0[1] + e1[1]) / 2 + 0.004)])),
            (np.array([0.032, 0.0]), np.array([-0.032, 0.0])),
            (np.array([-0.032, 0.0]), np.array([0.032, 0.0])),
            (np.array([-0.026, 0.032]), np.array([0.026, -0.032])),
            (np.array([0.026, -0.032]), np.array([-0.026, 0.032])),
        ])
        seen_pairs: set[tuple[float, float, float, float]] = set()
        for p0, p1 in cand_pairs:
            key = (round(float(p0[0]), 4), round(float(p0[1]), 4), round(float(p1[0]), 4), round(float(p1[1]), 4))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            m = min(wall_margin(p0, e0), wall_margin(p1, e1), pair_margin(p0, e0, p1, e1))
            if m >= -0.006:
                yield (p0, p1), m
        return

    # Single remaining item with existing occupied footprints
    if len(parts) != 1:
        return
    e0 = extents[0]
    grid = [
        np.array([0.0, 0.036]),
        np.array([0.0, -0.036]),
        np.array([0.0, 0.044]),
        np.array([0.0, -0.044]),
        np.array([0.034, 0.0]),
        np.array([-0.034, 0.0]),
        np.array([-0.028, 0.034]),
        np.array([0.028, -0.034]),
        np.array([0.028, 0.034]),
        np.array([-0.028, -0.034]),
        np.zeros(2),
    ]
    if balance_walls:
        # The available interval is bounded by both the placed package
        # and the sloping inner wall. Prefer the 18 mm sloped-wall allowance
        # matching footprints() so second items do not crowd the angled rim.
        wall_half = np.asarray(basket.span, dtype=float) / 2 - 0.018
        inner_half = wall_half
        centered = []
        for xy, ext in used_obs:
            for axis in range(2):
                sign = -1. if xy[axis] > 0 else 1.
                lower = sign * xy[axis] + ext[axis] + e0[axis]
                upper = wall_half[axis] - e0[axis]
                if lower <= upper:
                    candidate = np.zeros(2)
                    candidate[axis] = sign * (lower + upper) / 2
                    centered.append(candidate)
        grid = centered + grid
    for loc in grid:
        m = wall_margin(loc, e0)
        for o_xy, o_ext in used_obs:
            m = min(m, pair_margin(loc, e0, o_xy, o_ext))
        if m >= -0.006:
            yield (loc,), m


def revised_bin_entries(basket, part, planned, pending, occupied, fit):
    """Small lateral alternatives after the nominal loaded descent is obstructed."""
    extent = package_footprint_half_extents(part)
    if not np.isfinite(fit.error_m) or fit.error_m < 0:
        return
    if part.kind == "carton" and not pending and occupied and fit.offset is not None:
        # In an occupied basket, bias the carried centre toward the middle
        # only as far as the gap to the first measured article permits.
        axis = int(np.argmax(abs(planned)))
        for mm in (1, 2, 3, 4):
            delta = fit.correction().copy()
            delta[axis] -= np.sign(planned[axis]) * .001 * mm
            xy = planned + delta[:2] + fit.offset[:2]
            wall = float(np.min(basket.span / 2 - .018 - extent - abs(xy)))
            gap = min(float(np.max(abs(xy - other) - extent - width)) for other, width in occupied)
            if conservative_clearance(min(wall, gap), trans_err_m=max(.003, fit.error_m))[0] <= 0:
                continue
            for rise in (0., .008, .016, .024, .032, .040):
                yield delta + [0., 0., rise]
        return
    if part.kind != "bottle" or occupied or fit.offset is not None or len(pending) != 1:
        return
    offsets = sorted((i*i+j*j, i, j) for i in range(-4, 5) for j in range(-4, 5) if 0 < i*i+j*j <= 16)
    for _, i, j in offsets:
        delta = .004 * np.array([i, j, 0.])
        xy = planned + delta[:2]
        if np.any(abs(xy) + extent + fit.error_m > basket.span / 2 - .014):
            continue
        available = general_footprints(basket, pending, [(xy, extent)], balance_walls=True)
        if any(conservative_clearance(margin)[0] > 0 for _, margin in available):
            yield delta


def constrained_package_grasp(part, cloud, *, avoid_sides=(), approach=None, prefer_end=False):
    """Score package grasps while respecting model/recovery side or approach directives.

    approach:
      - None: default combined vertical + tilted search (legacy compatible)
      - "top" / "top_only": strictly vertical top-down pinches (tilt == 0.0)
      - "tilted": strictly angled/tilted end grasps (abs(tilt) >= 0.1)
    """
    if not avoid_sides and approach is None:
        return groceries._grasp(part, cloud)

    inset = {"can": 0.024, "box": 0.011, "carton": 0.027, "bottle": 0.021}[part.kind]
    center = part.top - [0, 0, inset]
    relative = cloud - center
    obstacle = (relative[:, 2] > 0.001) & (relative[:, 2] < 0.205)
    obstacle &= (
        (abs(relative[:, 0]) > 0.045)
        | (abs(relative[:, 1]) > 0.035)
        | (relative[:, 2] > inset + 0.005)
    )
    obstacle &= np.max(abs(relative[:, :2]), axis=1) < 0.18
    points = cloud[obstacle]

    options = [(0.0, 0.0, pi / 2)]
    if part.kind == "box" or approach == "tilted":
        options.extend(
            (dx, tilt, pi / 2) for tilt in (0.0, 0.35) for dx in (0.016, -0.016, 0.024, -0.024)
        )
        # The tracker excludes the central 15 mm on either side of the
        # gripper. Leave at least a millimetre of the near end in view.
        end_inset = 0.016 if part.kind == "box" else 0.011
        end = min(0.028, max(0.016, float(part.span[0]) / 2 - end_inset))
        if prefer_end and part.kind == "box":
            preferred = min(.024, end)
            options.extend((dx, .35, pi / 2) for dx in (preferred, -preferred))
        options.extend(
            (dx, 0.35, pi / 2 + skew) for skew in (0.22, -0.22, 0.32, -0.32) for dx in (end, -end)
        )
    if part.kind in ("bottle", "can"):
        options.extend((0.0, 0.0, yaw) for yaw in (0.0, pi / 4, 3 * pi / 4))
        if approach == "tilted":
            options.extend((dx, 0.30, yaw) for yaw in (0.0, pi / 2) for dx in (0.014, -0.014))

    best = None
    for dx, angle, yaw in options:
        if approach == "tilted" and abs(angle) < 0.1:
            continue
        if approach in ("top", "top_only") and abs(angle) >= 0.1:
            continue
        if "+x" in avoid_sides and dx > 0.005:
            continue
        if "-x" in avoid_sides and dx < -0.005:
            continue
        if ("+y" in avoid_sides or "left" in avoid_sides) and abs(yaw - pi / 2) < 0.15 and angle == 0.0:
            continue
        if ("-y" in avoid_sides or "right" in avoid_sides) and abs(yaw) < 0.15 and angle == 0.0:
            continue
        grasp = center + [dx, 0, 0]
        tilt = float(np.copysign(angle, dx if dx != 0 else 1.0))
        skew = yaw - pi / 2
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.0]) if skew else np.array([0.0, 1.0, 0.0])
        orientation = Rotation.from_rotvec(tilt * axis).as_matrix() @ down(yaw)
        x, y, z = (points - grasp).T
        along = abs(x * np.cos(yaw) + y * np.sin(yaw))
        side = -x * np.sin(yaw) + y * np.cos(yaw)
        hand = (abs(side + 0.060 * np.sin(tilt)) < 0.036) & (along < 0.108) & (z > 0.026)
        fingers = (abs(side) < 0.016) & (along < 0.069)
        risk = int(np.count_nonzero(hand | fingers))
        # With a protected sightline, move the wrist outwards without
        # trading source clearance or the 16 mm end allowance for visibility.
        distance = abs(dx)
        if prefer_end and part.kind == "box" and approach == "tilted":
            distance = abs(preferred - abs(dx))
        cost = risk + distance * 100 + abs(tilt) * 10 + abs(skew) * (25 if part.kind == "box" else 0.1)
        if best is None or cost < best[0]:
            best = (cost, grasp, orientation, risk)
    return best[1:] if best is not None else None


def pack(bot, basket, parts, occupied, cloud, *, ordered=False, capability=None):
    """Original cylinder packing (preserved for exact Stage 1-4 compatibility)."""
    if not 1 <= len(parts) <= 2 or any(p.kind != "can" for p in parts):
        return None
    return pack_general(
        bot, basket, parts, occupied, cloud, ordered=ordered, capability=capability
    )


PACK_TRACKING_RESERVE = 32  # Calibrated R10 reserve for cans/bottles (max observed 25 ticks/item)
PACK_TRACKING_RESERVE_BOX = 40  # Calibrated R10 reserve for boxes/cartons (max observed 30 ticks/item)


def pack_tracking_reserve(parts) -> int:
    """Shape-calibrated per-item tracking/refit reserve derived from R10 measurements."""
    return sum(
        PACK_TRACKING_RESERVE_BOX if p.kind in ("box", "carton") else PACK_TRACKING_RESERVE
        for p in parts
    )


def pack_general(
    bot,
    basket,
    parts,
    occupied,
    cloud,
    *,
    ordered=False,
    avoid_sides=None,
    approaches=None,
    capability=None,
    successor_lookahead: bool = True,
    ranking_mode: str | None = None,
    observation_pose=None,
    box_pinches=None,
    thin_profiles=None,
):
    """Generalized multi-shape packing routed through the shared carried_planner pipeline.

    ranking_mode:
      - "successor_aware": default when successor_lookahead=True (full multi-item margin + visibility)
      - "current_only": ranks solely by first-action margin while keeping identical hard checks
      - "fixed_baseline": canonical first-feasible candidate order with identical hard checks
    """
    if not 1 <= len(parts) <= 2:
        return None
    eff_mode = ranking_mode or ("successor_aware" if successor_lookahead else "current_only")
    avoid_map = avoid_sides or {}
    approach_map = approaches or {}
    grasps = {}
    pinches = box_pinches or {}
    for p in parts:
        g = constrained_package_grasp(
            p,
            cloud,
            avoid_sides=avoid_map.get(p.name, ()),
            approach=approach_map.get(p.name),
        )
        if p.name in pinches:
            if thin_profiles is None:
                g = pinches[p.name].adjust(g, cloud)
            else:
                from .thin_live import adjust

                g = adjust(bot, pinches[p.name], g, cloud, thin_profiles)
        if g is None:
            return None
        grasps[p.name] = g

    choices = []
    for order in [parts] if ordered else permutations(parts):
        for locations, margin in general_footprints(basket, order, occupied, balance_walls=True):
            moves = []
            for part, xy in zip(order, locations, strict=True):
                landing = groceries._landing(part.kind, basket, xy)
                if part.name in pinches:
                    landing += .011 - (part.top[2] - grasps[part.name][0][2])
                moves.append(Placement(part, xy, grasps[part.name], landing))
            choices.append((margin, moves))

    def _first_margin(moves):
        first = moves[0]
        if len(moves) > 1:
            padding = 0.018 if all(p.kind == "can" for p in parts) else 0.014
            ext = package_footprint_half_extents(first.part)
            return float(np.min(basket.span / 2 - padding - abs(first.offset) - ext))
        return None

    def priority(pair):
        margin, moves = pair
        first = moves[0]
        if eff_mode == "current_only" and len(moves) > 1:
            fm = _first_margin(moves)
            if fm is not None:
                margin = fm
        return -margin, first.grasp[2]

    if hasattr(bot, "event"):
        bot.event("packing_candidates", candidates=[
            dict(order=[m.part.name for m in moves], offsets=[m.offset for m in moves],
                 hard_margin=margin, priority=priority((margin, moves)))
            for margin, moves in choices])

    cap = capability or resolve_bot_capability(bot)
    remaining = int(bot.limit - bot.steps)
    specs: list[CandidateSpec] = []
    sweep_cache: dict[str, Any] = {}
    for idx, (margin, moves) in enumerate(choices):
        legs = []
        sweeps_for_cand = []
        for move in moves:
            grip, R, _ = move.grasp
            xyz = basket.top + np.r_[move.offset, 0.0]
            lift_clearance = {
                "box": 0.069,
                "can": 0.112,
                "bottle": 0.185,
                "carton": 0.185,
            }[move.part.kind]
            z = max(xyz[2] + lift_clearance, 0.218, move.part.top[2] + 0.078)
            source = np.r_[grip[:2], z]
            aim = np.r_[xyz[:2] + grip[:2] - move.part.top[:2], xyz[2] + move.landing]
            entry = np.r_[aim[:2], z]
            # Include the two intermediate approach/lift waypoints and the
            # return for an unobstructed view that execution issues per item.
            legs.append(((source, grip + [0., 0., .037], grip, grip + [0., 0., .050],
                          source, entry, aim, entry), R))
            if observation_pose is not None:
                clear_p, clear_R = observation_pose
                legs.append(((clear_p,), clear_R))
            leg_sweep = transfer_sweep(
                cloud, source, entry, aim, R, cap.tool_envelope_m,
                payload=np.r_[package_footprint_half_extents(move.part), move.part.top[2] + .028],
                offset=move.part.top - grip, error_m=.003, transit_only=True,
            )
            sweeps_for_cand.extend(leg_sweep or [None])
        cid = f"bin_{idx}_{'_'.join(m.part.name for m in moves)}"
        sweep_cache[cid] = sweeps_for_cand
        first = moves[0]
        cur_margin = _first_margin(moves)
        specs.append(
            CandidateSpec(
                candidate_id=cid,
                caller="bin_pack",
                goal_keys=tuple(m.part.name for m in moves),
                order=tuple(m.part.name for m in moves),
                method=f"pack_{first.part.kind}_{'tilted' if approach_map.get(first.part.name) == 'tilted' else 'top'}",
                legs=tuple(legs),
                nominal_margin_m=float(cur_margin if cur_margin is not None else margin),
                successor_margin_m=float(margin),
                apply_error_margin=True,
                grasp_risk=int(first.grasp[2]),
                # Per item: 18 + 18 jaw ticks, 4 + 6 holds and shape-calibrated
                # execution reserve for waypoint tracking and loaded refits.
                overhead_ticks=46 * len(moves) + 12 * len(pinches) + pack_tracking_reserve([m.part for m in moves]),
                successor_constraints={"pending_count": len(moves), "ordered": bool(ordered)},
                required_observations=("receiver:rim", "source:package_top", "post_release:bin_view"),
                require_cloud=True,
                payload=(margin, moves),
            )
        )

    selection = select_candidate(
        specs,
        Route.start(bot, capability=cap),
        cloud,
        caller="bin_pack",
        remaining_ticks=remaining,
        ranking_mode=eff_mode,
        sweep_fn=lambda spec: sweep_cache.get(spec.candidate_id),
        emit=getattr(bot, "event", None),
    )

    for ev in selection.evaluations:
        if not ev.feasible and hasattr(bot, "event"):
            margin_v, moves_v = ev.candidate.payload
            if ev.rejection_stage in ("entry_sweep", "exit_sweep", "occlusion"):
                bot.event(
                    "packing_exclusion",
                    item=moves_v[0].part.name,
                    reason="sweep",
                    sweep=sweep_cache.get(ev.candidate.candidate_id),
                )
            bot.event(
                "rejected",
                reason="unreachable" if ev.failure_category != "budget_exhausted" else "budget",
                category=ev.failure_category,
                order=[m.part.name for m in moves_v],
                stage=ev.rejection_stage,
            )

    if selection.chosen is None:
        return None
    chosen_ev = selection.chosen
    margin, moves = chosen_ev.candidate.payload
    if hasattr(bot, "event"):
        bot.event(
            "packing",
            order=[p.part.name for p in moves],
            kinds=[p.part.kind for p in moves],
            offsets=[p.offset for p in moves],
            occupied=occupied,
            margin_m=margin,
            candidates=len(choices),
            estimated_ticks=chosen_ev.estimated_ticks,
            tracking_reserve_ticks=pack_tracking_reserve([m.part for m in moves]),
            nominal_ticks=chosen_ev.estimated_ticks - pack_tracking_reserve([m.part for m in moves]),
            successor_lookahead=bool(eff_mode == "successor_aware"),
            ranking_mode=eff_mode,
        )
        for ev in selection.evaluations:
            if ev.feasible and ev is not chosen_ev:
                o_margin, o_moves = ev.candidate.payload
                bot.event(
                    "rejected",
                    reason="lower clearance, approach rank or tie",
                    margin_m=o_margin,
                    order=[m.part.name for m in o_moves],
                    offsets=[m.offset for m in o_moves],
                )
    return moves[0]


def lid_offset(frame, basket, expected, radius):
    """Locate the visible horizontal cap inside the rim, without segmentation truth."""
    pts = frame.xyz.reshape(-1, 3) - basket.top
    inside = np.all(abs(pts[:, :2]) < basket.span / 2 - 0.015, axis=1)
    mask = inside & (pts[:, 2] > -0.088) & (pts[:, 2] < -0.021)
    pts = pts[mask]
    pts = pts[np.linalg.norm(pts[:, :2] - expected, axis=1) < radius + 0.013]
    if len(pts) < 45:
        return None
    bins = np.rint(pts[:, 2] * 1000).astype(int) + 100
    lid = pts[abs(bins - np.bincount(bins).argmax()) <= 3, :2]
    if len(lid) < 40:
        return None
    lo, hi = np.quantile(lid, [0.02, 0.98], axis=0)
    if min(hi - lo) < radius * 0.62:
        return None
    centre = (lo + hi) / 2
    return centre if np.linalg.norm(centre - expected) <= 0.023 else None


def separated_tall_tops(frames, shapes):
    """Disambiguate a round bottle cap and a folded carton above one basket rim."""
    if (len(shapes) != 2 or {s[2] for s in shapes.values()} != {"bottle", "carton"}
            or len(frames) != 2 or any(b is None for _, b in frames)):
        return {}
    centers = [getattr(f, "camera_origin", None) for f, _ in frames]
    if (any(np.shape(c) != (3,) or not np.isfinite(c).all() for c in centers)
            or np.linalg.norm(centers[0]-centers[1]) <= .1):
        return {}
    previous = {}
    for frame, basket in frames:
        if np.shape(getattr(frame, "depth", None)) != frame.xyz.shape[:2]:
            return {}
        pts = frame.xyz - basket.top
        inside = np.all(abs(pts[:, :, :2]) < basket.span / 2 - .015, axis=2)
        mask = (inside & (pts[:, :, 2] > -.008) & (pts[:, :, 2] < .135)
                & np.isfinite(frame.depth) & (frame.depth > 0))
        count, labels = cv2.connectedComponents(mask.astype(np.uint8))
        fits = {}
        for i in range(1, count):
            surface = pts[labels == i]
            if len(surface) < 60:
                continue
            low, high = np.quantile(surface, [.01, .99], axis=0)
            dx, dy, dz = high - low
            if high[2] < .006 or dz < .006:
                return {}
            if min(dx, dy) > .022 and max(dx, dy) < .043 and abs(dx - dy) < .006:
                kind = "bottle"
            elif .044 < max(dx, dy) < .083 and .010 < min(dx, dy) < .8 * max(dx, dy):
                kind = "carton"
            else:
                return {}
            if kind in fits:
                return {}
            fits[kind] = (low[:2] + high[:2]) / 2
        if len(fits) != 2:
            return {}
        witnesses, current = [], {}
        for name, (expected, extent, kind) in shapes.items():
            point = fits[kind]
            world = point + basket.top[:2]
            if (np.linalg.norm(point - expected) > .020
                    or (name in previous and np.linalg.norm(world - previous[name]) > .010)
                    or not separate_observations(world, extent, witnesses)):
                return {}
            witnesses.append((world, extent))
            current[name] = world
        previous = current
    return {name: point - basket.top[:2] for name, point in previous.items()}


def bin_presence_offset(frame, basket, expected, half_extents, kind):
    """Confirm any package shape (can, box, carton, bottle) inside an open bin from real RGB-D points.

    Never fabricates `expected` as a measurement. Distinguishes an empty basket floor from
    actual placed object geometry across cans, flat boxes, tall cartons, and bottles.
    """
    if kind == "can":
        r = float(np.min(half_extents))
        found = lid_offset(frame, basket, expected, r)
        if found is not None:
            return found
    pts = frame.xyz.reshape(-1, 3) - basket.top
    if not len(pts):
        return None
    # Reject blank / occluded frames immediately
    valid = np.isfinite(pts).all(axis=1) & (np.linalg.norm(frame.xyz.reshape(-1, 3), axis=1) > 1e-4)
    pts = pts[valid]
    if len(pts) < 50:
        return None

    inside = np.all(abs(pts[:, :2]) < basket.span / 2 - 0.010, axis=1)
    # Basket bottom floor is typically around z ~ -0.095..-0.115 relative to basket.top;
    # boxes rise >= 20 mm above floor (-0.095..0.010), cartons/bottles rise up to +0.130 m above top rim.
    if kind == "box":
        z_low, z_high = -0.105, 0.035
    elif kind in ("carton", "bottle"):
        z_low, z_high = -0.085, 0.135
    else:
        z_low, z_high = -0.095, 0.025

    mask = inside & (pts[:, 2] > z_low) & (pts[:, 2] < z_high)
    cand = pts[mask]
    if len(cand) < 30:
        return None

    # Check if the candidate points are genuinely elevated above the empty basket floor:
    # measure the lowest interior percentile across the whole bin as floor proxy.
    all_inside = pts[inside & (pts[:, 2] > -0.15) & (pts[:, 2] < 0.14)]
    if len(all_inside) >= 60:
        floor_z = float(np.quantile(all_inside[:, 2], 0.08))
    else:
        floor_z = -0.115

    # Search around expected placement first (allowing realistic slide/tilt up to 75 mm inside bin)
    radius = float(np.max(half_extents)) + 0.040
    near = cand[np.linalg.norm(cand[:, :2] - expected, axis=1) < radius]
    if len(near) < 25:
        return None

    top_z = float(np.quantile(near[:, 2], 0.94))
    # Reject flat empty basket floor (must protrude at least 18 mm above floor proxy or above -0.078 m)
    if top_z < max(floor_z + 0.018, -0.082):
        return None

    cap = near[near[:, 2] > top_z - 0.018, :2]
    if len(cap) < 18:
        return None
    lo, hi = np.quantile(cap, [0.05, 0.95], axis=0)
    centre = (lo + hi) / 2
    # Must be inside bin footprint and within physically plausible offset from expected landing
    if np.linalg.norm(centre - expected) > 0.075:
        return None
    return centre
