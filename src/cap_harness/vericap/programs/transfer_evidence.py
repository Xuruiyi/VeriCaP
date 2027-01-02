"""Public observations for carried loads and open-bin transfers, in base metres."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class LoadFit:
    """A visible load can have an unresolved centre. Keep that distinction on the wire."""

    offset: np.ndarray | None
    error_m: float
    camera: str
    samples: int

    def correction(self):
        if self.offset is None:
            return np.zeros(3)
        return np.where(abs(self.offset) > self.error_m, -self.offset, 0.0)


def jaw_basis(rotation):
    """Horizontal object axes when its short dimension is parallel to the closing axis."""
    y = np.array(rotation[:, 1], float)
    if not np.isfinite(y).all() or abs(y[2]) > 0.08 or abs(y[1]) < 0.8:
        return None
    y[2] = 0
    y *= np.sign(y[1]) / np.linalg.norm(y)
    z = np.array([0.0, 0.0, 1.0])
    return np.column_stack((np.cross(y, z), y, z))


def fit_jaw_end(frame, part, expected, hand, camera, rotation, aperture_m):
    """Check the short end between the pads after an angled pinch.

    The first fit predicts alignment with the jaws. Require a populated
    vertical end plane with that measured normal, width and signed offset.
    A jaw opening alone, a flat patch, or a finger cannot pass the check.
    """
    basis = jaw_basis(rotation)
    dx = hand[0] - expected[0]
    if (basis is None or abs(dx) <= 0.008 or not np.isfinite(aperture_m)
            or abs(aperture_m - part.span[1]) > 0.006):
        return None
    nominal = expected - hand
    local = (frame.xyz.reshape(-1, 3) - hand) @ basis - nominal
    half = np.asarray(part.span) / 2
    sign = np.sign(dx)
    # Exclude both pad surfaces and the area above the lifted object.
    mask = (abs(local[:, 1] + nominal[1]) < aperture_m / 2 - 0.001)
    mask &= (abs(local[:, 0] - sign * half[0]) < 0.012)
    mask &= (local[:, 2] > -0.033) & (local[:, 2] < 0.006)
    if hasattr(frame, "depth"):
        if np.shape(frame.depth) != frame.xyz.shape[:2]:
            return None
        depths = frame.depth.ravel()
        mask &= np.isfinite(depths) & (depths > 0)
    pts = local[mask]
    if len(pts) < 60:
        return None
    end = np.quantile(pts[:, 0] * sign, 0.99)
    face = pts[pts[:, 0] * sign > end - 0.004]
    if len(face) < 30:
        return None
    low, high = np.quantile(face, [0.01, 0.99], axis=0)
    _, _, normals = np.linalg.svd(face - np.mean(face, axis=0), full_matrices=False)
    if (abs(normals[-1, 0]) < 0.985 or abs(end - half[0]) > 0.006
            or abs(high[1] - low[1] - part.span[1]) > 0.006
            or not -.006 <= high[2] <= .004 or high[2] - low[2] < .012):
        return None
    # The upper edge and the interior must move with the hand. Two visible
    # pad edges, or a lower strip of a slipping load, do not bound its pose.
    cells, _, _ = np.histogram2d(face[:, 1], face[:, 2], bins=(6, 4),
                                 range=((low[1], high[1]), (low[2], high[2])))
    if np.mean(cells > 0) < .8 or not np.all(cells[2:4, 1:3]):
        return None
    local_error = np.array([sign * (end - half[0]), (low[1] + high[1]) / 2, 0.0])
    offset = basis @ (nominal + local_error) - nominal
    if not np.isfinite(offset).all() or np.linalg.norm(offset) > 0.012:
        return None
    return LoadFit(offset, 0.003, camera, len(face))


def confirm_opposite_lid(frame, part, expected, hand, rotation, end_fit, origin):
    """Pair a measured short end with a wrist view of the opposite lid edge."""
    basis = jaw_basis(rotation)
    if (basis is None or end_fit.offset is None or np.linalg.norm(end_fit.offset) > .003
            or abs(hand[0] - expected[0]) <= .008
            or np.shape(frame.depth) != frame.xyz.shape[:2]
            or np.shape(frame.camera_origin) != (3,) or not np.isfinite(frame.camera_origin).all()
            or np.linalg.norm(frame.camera_origin - origin) <= .10):
        return None
    sign = np.sign(hand[0] - expected[0])
    local = (frame.xyz[(frame.depth > 0) & np.isfinite(frame.depth)] - hand) @ basis
    # Discard the tool strip and the gripped end. The free edge must predict
    # the same box centre as the separately measured end between the pads.
    points = local[sign * local[:, 0] < -.015] - (expected - hand)
    half = np.asarray(part.span) / 2
    mask = np.all(abs(points[:, :2]) < half + .010, axis=1) & (abs(points[:, 2]) < .006)
    lid = points[mask]
    if len(lid) < 120:
        return None
    lo, hi = np.quantile(lid, [.01, .99], axis=0)
    edge = lo[0] if sign > 0 else hi[0]
    offset = np.array([edge + sign * half[0], (hi[1] + lo[1]) / 2])
    if (hi[0] - lo[0] < .60 * part.span[0] or abs(hi[1] - lo[1] - part.span[1]) > .004
            or max(abs(lo[2]), abs(hi[2])) > .003 or hi[2] - lo[2] > .003
            or np.linalg.norm(offset) > .003 or np.linalg.norm(offset - end_fit.offset[:2]) > .003):
        return None
    cells, _, _ = np.histogram2d(lid[:, 0], lid[:, 1], bins=(6, 4),
                                 range=((lo[0], hi[0]), (lo[1], hi[1])))
    if not np.all(cells >= 3):
        return None
    return LoadFit(np.zeros(3), .003, "paired_end_and_lid", end_fit.samples + len(lid))


def confirm_box_end(frames, part, expected, hand, rotation, aperture_m):
    """Corroborate rigid carriage. Do not steer from two biased visual offsets."""
    if (len(frames) != 2 or not np.isfinite(aperture_m)
            or abs(aperture_m - part.span[1]) > .006):
        return None
    centers = []
    fits = []
    for camera, frame in frames:
        center = getattr(frame, "camera_origin", None)
        if (np.shape(center) != (3,) or not np.isfinite(center).all()
                or getattr(frame, "depth", None) is None):
            return None
        fit = fit_jaw_end(frame, part, expected, hand, camera, rotation, aperture_m)
        if fit is None or np.linalg.norm(fit.offset) > .003:
            return None
        fits.append(fit)
        centers.append(np.asarray(center))
    if (fits[0].camera == fits[1].camera or np.linalg.norm(centers[0]-centers[1]) <= .10
            or np.linalg.norm(fits[0].offset-fits[1].offset) > .003):
        return None
    return LoadFit(np.zeros(3), .003, "rigid_box_two_views", sum(f.samples for f in fits))


def fit_box(frame, part, expected, hand, camera):
    """Fit both ends, or the exposed end of a known-width box with an off-centre grip."""
    pts = np.asarray(frame.xyz).reshape(-1, 3) - expected
    half = np.asarray(part.span) / 2
    mask = np.all(abs(pts[:, :2]) < half + 0.012, axis=1)
    mask &= (pts[:, 2] > -0.033) & (pts[:, 2] < 0.006)
    mask &= abs(pts[:, 0] + expected[0] - hand[0]) > 0.015
    visible = pts[mask]
    if len(visible) < 60 or np.ptp(visible[:, 1]) < 0.012:
        return None
    low, high = np.quantile(visible, [0.01, 0.99], axis=0)
    residual = abs(high[:2] - low[:2] - part.span)
    # An end pinch can hide the entire lid. The vertical face must
    # independently match its measured width, side and depth extent.
    if residual[1] <= 0.006 and high[2] - low[2] >= 0.010:
        dx = hand[0] - expected[0]
        # Check whichever vertical end face(s) are actually exposed outside the hand
        # occlusion mask; an end pinch can hide the gripped end while exposing the free end.
        signs = (-1, 1) if (abs(dx) > 0.008 or residual[0] > 0.008) else ()
        faces = []
        for sign in signs:
            end = high[0] if sign > 0 else low[0]
            edge = visible[abs(visible[:, 0] - end) < 0.003]
            if (
                len(edge) >= 30
                and np.ptp(edge[:, 1]) >= 0.65 * part.span[1]
                and np.ptp(edge[:, 2]) >= 0.008
                and abs(end - sign * half[0]) < 0.006
            ):
                faces.append((end - sign * half[0], len(edge)))
        if faces:
            centers, samples = zip(*faces, strict=True)
            offset = np.array([np.mean(centers), (low[1] + high[1]) / 2, 0.0])
            if np.ptp(centers) > 0.006 or np.linalg.norm(offset) > 0.008:
                return None
            return LoadFit(offset, 0.003, camera, sum(samples))
    if (
        residual[0] > 0.008
        and residual[1] <= 0.006
        and high[0] - low[0] >= 0.65 * part.span[0]
        and abs(hand[0] - expected[0]) > 0.008
    ):
        # Partial lateral coverage is a possession witness only.
        return LoadFit(None, 0.012, camera, len(visible))
    if np.any(residual > 0.008) or low[0] > -0.5 * half[0] or high[0] < 0.5 * half[0]:
        return None
    offset = (low[:2] + high[:2]) / 2
    if not np.isfinite(offset).all() or np.linalg.norm(offset) > 0.008:
        return None
    return LoadFit(np.r_[offset, 0.0], max(0.002, float(residual.max()) / 2), camera, len(visible))


def fit_tall_body(frame, part, expected, camera, *, aperture=None):
    """Check the body below the jaws instead of fitting to a thin folded seam."""
    pts = frame.xyz.reshape(-1, 3) - expected
    window = (pts[:, 2] > -0.105) & (pts[:, 2] < -0.060)
    visible = pts[window & np.all(abs(pts[:, :2]) < 0.045, axis=1)]
    if len(visible) < 60:
        return None
    lo, hi = np.quantile(visible[:, :2], [0.015, 0.985], axis=0)
    if part.kind == "carton" and aperture is not None and hi[0]-lo[0] < .004:
        # A face-on carton exposes just one vertical wall below the jaws.
        # Demand full width, depth extent and a matching physical aperture.
        span = float(max(part.span))
        wall, center_y = np.median(visible[:, 0]), (hi[1]+lo[1])/2
        center_x = wall - np.copysign(span/2, wall)
        if (.042 < span < .061 and abs(aperture-span) <= .006
                and abs(hi[1]-lo[1]-span) <= .004 and np.hypot(center_x,center_y) <= .005
                and np.ptp(visible[:,2]) >= .036 and len(visible) >= 150):
            return LoadFit(np.array([center_x, center_y, 0.]), .004, camera, len(visible))
    if hi[1] - lo[1] < 0.022 or hi[0] - lo[0] < 0.008:
        return None
    if part.kind == "bottle":
        # One side of an oval shoulder cannot determine the cap centre.
        return LoadFit(None, 0.012, camera, len(visible))
    span = float(max(part.span))
    if abs(hi[1] - lo[1] - span) > 0.008 or hi[0] - lo[0] < span * 0.5:
        return None
    # Infer the other side of a square carton only from a dense vertical face.
    sides = []
    for edge, sign in ((lo[0], -1), (hi[0], 1)):
        face = visible[abs(visible[:, 0] - edge) < 0.003]
        if len(face) >= 30 and np.ptp(face[:, 1]) > span * 0.5:
            sides.append(edge - sign * span / 2)
    if not sides:
        return None
    offset = np.array([np.mean(sides), (hi[1] + lo[1]) / 2, 0.0])
    if np.linalg.norm(offset) > 0.010:
        return None
    return LoadFit(offset, 0.004, camera, len(visible))


def rim_at_capture(frame, prior):
    """Re-anchor an overhead image to visible rim edges using the known bin span.

    Rejects invalid depth, solid filled plates, tilted rims, discontinuous/fragmented
    walls, truncated/occluded rim fragments that disagree with a full opposite wall
    beyond calibration tolerance (>3 mm), and weak fragments rather than averaging
    a clipped or corrupted wall against an unobstructed wall.
    """
    xyz = np.asarray(frame.xyz, dtype=float).reshape(-1, 3)
    valid = np.all(np.isfinite(xyz), axis=1)
    if hasattr(frame, "depth") and frame.depth is not None:
        depth = np.asarray(frame.depth, dtype=float).reshape(-1)
        if depth.size != len(xyz):
            return None
        valid &= np.isfinite(depth) & (depth > 0.0)
    if not np.any(valid):
        return None
    pts = xyz[valid] - prior.top
    half = prior.span / 2
    rim = pts[(abs(pts[:, 2]) < 0.003) & np.all(abs(pts[:, :2]) < half + 0.012, axis=1)]
    if len(rim) < 80:
        return None
    # Reject solid flat surfaces (tables/lids): a real basket rim is hollow inside.
    interior = rim[(abs(rim[:, 0]) < max(0.0, half[0] - 0.020)) & (abs(rim[:, 1]) < max(0.0, half[1] - 0.020))]
    if len(interior) > 0.25 * len(rim):
        return None
    # Reject significantly tilted rims that bias hi[2] upward by more than 1.1 mm at edges.
    design = np.column_stack((rim[:, 0], rim[:, 1], np.ones(len(rim))))
    try:
        coef, _, rank, _ = np.linalg.lstsq(design, rim[:, 2], rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank == 3 and max(abs(float(coef[0])) * float(half[0]), abs(float(coef[1])) * float(half[1])) > 0.0011:
        return None

    def _is_full_wall(line_coords: np.ndarray, expected_span: float) -> bool:
        if len(line_coords) < 150:
            return False
        ptp = float(np.ptp(line_coords))
        if ptp < max(0.080, 0.55 * expected_span):
            return False
        ordered = np.sort(line_coords)
        max_gap = float(np.max(np.diff(ordered)))
        if max_gap > min(0.020, 0.25 * ptp):
            return False
        edges = np.linspace(ordered[0], ordered[-1], 9)
        counts, _ = np.histogram(ordered, bins=edges)
        return int(np.count_nonzero(counts)) >= 7

    lo, hi = np.quantile(rim, [0.01, 0.99], axis=0)
    delta = []
    for axis in (0, 1):
        expected_other = float(prior.span[1 - axis])
        candidates = []
        for edge, sign in ((lo[axis], -1.0), (hi[axis], 1.0)):
            diff = float(edge - sign * half[axis])
            line = rim[abs(rim[:, axis] - edge) < 0.004, 1 - axis]
            span_other = float(np.ptp(line)) if len(line) else 0.0
            if len(line) < 20 or span_other <= 0.020:
                continue
            if abs(diff) >= 0.007:
                # Two ends of perpendicular walls can span the full width when
                # the near wall is out of view. A populated middle or outward
                # extension contradicts the prior instead of proving occlusion.
                if sign * diff > 0 or np.count_nonzero(abs(line) < half[1 - axis] / 2) >= 20:
                    return None
                continue
            candidates.append((diff, sign, len(line), span_other, _is_full_wall(line, expected_other)))
        if not candidates:
            return None
        if len(candidates) == 2:
            (d0, _s0, n0, p0, full0), (d1, _s1, n1, p1, full1) = candidates
            if abs(d1 - d0) > 0.003:
                # Measured span < known basket span iff d0 > d1 (inward-clipped wall).
                shrunk = d0 > d1
                if shrunk and full1 and not full0:
                    candidates = [candidates[1]]
                elif shrunk and full0 and not full1:
                    candidates = [candidates[0]]
                else:
                    return None
            elif abs(d1 - d0) > 0.002 and (abs(d0) >= 0.006 or abs(d1) >= 0.006):
                return None
            else:
                # Do not allow a sparse/tiny fragment to bias a well-supported opposite wall.
                weak0 = n0 < 100 or p0 < 0.040
                weak1 = n1 < 100 or p1 < 0.040
                if weak0 and full1:
                    candidates = [candidates[1]]
                elif weak1 and full0:
                    candidates = [candidates[0]]
                elif weak0 or weak1:
                    return None
        if len(candidates) == 1 and (not candidates[0][4] or abs(candidates[0][0]) >= 0.0055):
            return None
        delta.append(float(np.mean([c[0] for c in candidates])))
    return replace(prior, top=prior.top + np.r_[delta, hi[2]])


def box_signature(frame, part):
    """Colour distribution of the visible top face in the source view."""
    delta = frame.xyz - part.top
    area = (abs(delta[:, :, 2]) < 0.004) & np.all(abs(delta[:, :, :2]) < part.span / 2, axis=2)
    rgb = frame.rgb[area].astype(float)
    if len(rgb) < 40:
        return None
    chroma = rgb / np.maximum(1.0, rgb.sum(axis=1, keepdims=True))
    return np.quantile(chroma, [0.1, 0.5, 0.9], axis=0)


def _fit_box_region(delta, rgb_arr, basket, extents, signature, take, *, expected=None):
    pts = delta[take]
    if len(pts) < 50:
        return None
    rgb = rgb_arr[take].astype(float)
    chroma = rgb / np.maximum(1.0, rgb.sum(axis=1, keepdims=True))
    mask = ((chroma >= signature[0] - 0.035) & (chroma <= signature[-1] + 0.035)).all(axis=1)
    # Exclude uniform grey basket wall/floor when the object signature carries chroma.
    sig_chroma = max(float(np.ptp(row)) for row in signature)
    if sig_chroma > 0.03:
        mask &= np.ptp(chroma, axis=1) >= 0.025
    pts = pts[mask]
    if len(pts) < 40:
        return None
    bins = np.rint(pts[:, 2] * 1000).astype(int) + 125
    z = int(np.bincount(bins).argmax())
    top = pts[abs(bins - z) <= 3, :2]
    if len(top) < 40:
        return None
    lo, hi = np.quantile(top, [0.025, 0.975], axis=0)
    if np.any((hi - lo) < extents * 0.7):
        return None
    xy = (lo + hi) / 2
    if np.any(abs(xy) + extents > basket.span / 2):
        return None
    if expected is not None and np.linalg.norm(xy - expected) > 0.035:
        return None
    return xy


def box_in_bin(frame, basket, expected, extents, signature):
    """Fit a box top in the open bin. Exclude the rim and other levels before matching colour."""
    if signature is None:
        return None
    delta = frame.xyz - basket.top
    half = basket.span / 2 - 0.016
    in_bin = np.all(abs(delta[:, :, :2]) < half, axis=2) & (delta[:, :, 2] > -0.120) & (delta[:, :, 2] < -0.055)
    # First look near the planned footprint; exclude neutral-grey basket walls
    # when the source box signature is chromatic so an empty target cannot spoof it.
    local = in_bin & np.all(abs(delta[:, :, :2] - expected) < extents + 0.009, axis=2)
    found = _fit_box_region(delta, frame.rgb, basket, extents, signature, local, expected=expected)
    if found is not None:
        return found
    # If the box bounced away from the nominal drop site inside the bin, recover
    # its true resting location across the whole open interior when chromatic.
    if max(float(np.ptp(row)) for row in signature) > 0.03:
        return _fit_box_region(delta, frame.rgb, basket, extents, signature, in_bin, expected=None)
    return None


def separate_observations(xy, half, others):
    """Reject duplicate matches even if both individual detections look plausible."""
    return all(
        np.linalg.norm(xy - observed) >= min(half) + min(ext) - 0.004 for observed, ext in others
    )


def _segment_hits(cloud, a, b, half):
    """Number of observed points inside a box swept along a straight segment."""
    lo, hi = np.minimum(a, b) - half, np.maximum(a, b) + half
    pts = cloud[np.all((cloud >= lo) & (cloud <= hi), axis=1)]
    if not len(pts):
        return 0
    direction = b - a
    enter = np.zeros(len(pts))
    leave = np.ones(len(pts))
    for k in np.flatnonzero(abs(direction) > 1e-10):
        first = (pts[:, k] - a[k] - half[k]) / direction[k]
        last = (pts[:, k] - a[k] + half[k]) / direction[k]
        enter = np.maximum(enter, np.minimum(first, last))
        leave = np.minimum(leave, np.maximum(first, last))
    return int(np.count_nonzero(enter <= leave))


def transfer_sweep(
    cloud, hand, high, aim, rotation, tool, *, payload, offset, error_m, round_load=False, transit_only=False,
    pinch_radius_m=None,
):
    """Check visible obstacles on loaded transit, descent and empty withdrawal.

    The payload is an axis-aligned footprint centred on its measured top,
    with the last element giving the full height. The hand and open fingers
    are separate volumes to avoid treating the gap between fingers as solid.
    """
    points = np.asarray(cloud, dtype=float)
    if points.ndim < 2 or points.shape[-1] != 3:
        return None
    points = points.reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    paths = np.array([hand, high] if transit_only else [hand, high, aim, high])
    if (
        not len(points)
        or not np.isfinite(paths).all()
        or not np.isfinite(rotation).all()
        or not np.isfinite(tool).all()
        or not np.isfinite(payload).all()
        or np.any(np.asarray(payload) <= 0)
        or not np.isfinite(offset).all()
        or not np.isfinite(error_m)
        or error_m < 0
    ):
        return None
    if pinch_radius_m is not None and (not transit_only or not np.isfinite(pinch_radius_m)
                                       or pinch_radius_m <= 0):
        return None
    palm_half = abs(rotation) @ np.array([tool[0], tool[1], tool[2] / 2])
    palm_offset = rotation @ np.array([0.0, 0.0, -0.026 - tool[2] / 2])
    finger_half = abs(rotation) @ np.array([0.016, 0.010, 0.019])
    body = np.array([payload[0], payload[1], payload[2] / 2]) + error_m
    center = offset - np.array([0.0, 0.0, payload[2] / 2])
    results = []
    for i, (start, end) in enumerate(zip(paths, paths[1:])):
        hits = {"palm": _segment_hits(points, start + palm_offset, end + palm_offset, palm_half)}
        if i < 2:
            # The cylindrical wall has no corners. The final approach is vertical.
            if pinch_radius_m is not None:
                # Every point on the tilted load is bounded in Euclidean
                # distance from the pinch. Its sweep is a capsule, not a box.
                d = end - start
                relative = points - start
                t = np.clip((relative @ d) / max(float(d @ d), 1e-16), 0., 1.)
                dist = np.linalg.norm(relative - t[:, None] * d, axis=1)
                hits["load"] = int(np.count_nonzero(dist <= pinch_radius_m + error_m))
            elif round_load and np.allclose(start[:2], end[:2]):
                p = points - (start + center)
                radial = np.linalg.norm(p[:, :2], axis=1) <= max(body[:2])
                hits["load"] = int(
                    np.count_nonzero(
                        radial & (p[:, 2] >= end[2] - start[2] - body[2]) & (p[:, 2] <= body[2])
                    )
                )
            else:
                hits["load"] = _segment_hits(points, start + center, end + center, body)
        hits["fingers"] = 0
        width = 0.050 if i == 2 else min(0.050, float(abs(rotation[:2, 1]) @ body[:2]) + 0.010)
        for sign in (-1, 1):
            shift = rotation @ np.array([0.0, sign * width, -0.010])
            hits["fingers"] += _segment_hits(points, start + shift, end + shift, finger_half)
        results.append(hits)
    return results


# Outer projections in mm of the public Panda link5.stl collision mesh.
# Each interval is rounded outwards. These bounds are robot data, not scene poses.
_LINK5 = np.array(
    [
        [0, 0, 1, -265, 53],
        [0, 1, 0, -56, 130],
        [0, 1, 1, -315, 156],
        [0, 1, -1, -33, 314],
        [1, 0, 0, -56, 56],
        [1, 0, 1, -315, 74],
        [1, 0, -1, -74, 315],
        [1, 1, 0, -78, 156],
        [1, 1, 1, -337, 174],
        [1, 1, -1, -52, 337],
        [1, -1, 0, -156, 78],
        [1, -1, 1, -337, 53],
        [1, -1, -1, -173, 337],
    ],
    dtype=float,
)


def link5_overlap(points, q):
    """Visible obstacles inside a conservative 26-plane envelope for the forearm."""
    from ..libero40.motion import link_transforms

    origins, rot = link_transforms(q)
    pts = (points - origins[4]) @ rot[4]
    inside = np.all((pts >= [-0.056, -0.056, -0.265]) & (pts <= [0.056, 0.130, 0.053]), axis=1)
    if not inside.any():
        return 0
    projections = pts[inside] @ _LINK5[:, :3].T * 1000
    return int(
        np.count_nonzero(
            np.all((projections >= _LINK5[:, 3]) & (projections <= _LINK5[:, 4]), axis=1)
        )
    )
