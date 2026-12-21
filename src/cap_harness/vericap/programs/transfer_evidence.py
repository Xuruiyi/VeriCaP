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
            or high[2] - low[2] < 0.008):
        return None
    local_error = np.array([sign * (end - half[0]), (low[1] + high[1]) / 2, 0.0])
    offset = basis @ (nominal + local_error) - nominal
    if not np.isfinite(offset).all() or np.linalg.norm(offset) > 0.012:
        return None
    return LoadFit(offset, 0.003, camera, len(face))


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
        # A central pinch can occlude the far face. Use a visible vertical
        # end only when its dimensions and distance to the expected end agree.
        signs = (np.sign(dx),) if abs(dx) > 0.008 else (-1, 1) if residual[0] > 0.008 else ()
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


def fit_tall_body(frame, part, expected, camera):
    """Check the body below the jaws instead of fitting to a thin folded seam."""
    pts = frame.xyz.reshape(-1, 3) - expected
    window = (pts[:, 2] > -0.105) & (pts[:, 2] < -0.060)
    visible = pts[window & np.all(abs(pts[:, :2]) < 0.045, axis=1)]
    if len(visible) < 60:
        return None
    lo, hi = np.quantile(visible[:, :2], [0.015, 0.985], axis=0)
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
    """Re-anchor an overhead image to visible rim edges using the known bin span."""
    pts = frame.xyz.reshape(-1, 3) - prior.top
    half = prior.span / 2
    rim = pts[(abs(pts[:, 2]) < 0.003) & np.all(abs(pts[:, :2]) < half + 0.012, axis=1)]
    if len(rim) < 80:
        return None
    lo, hi = np.quantile(rim, [0.01, 0.99], axis=0)
    delta = []
    for axis in (0, 1):
        sides = []
        for edge, sign in ((lo[axis], -1.0), (hi[axis], 1.0)):
            diff = edge - sign * half[axis]
            line = rim[abs(rim[:, axis] - edge) < 0.004, 1 - axis]
            if abs(diff) < 0.007 and len(line) >= 20 and np.ptp(line) > 0.020:
                sides.append(diff)
        if not sides or np.ptp(sides) > 0.008:
            return None
        delta.append(float(np.mean(sides)))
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


def box_in_bin(frame, basket, expected, extents, signature):
    """Fit a box top in the open bin. Exclude the rim and other levels before matching colour."""
    if signature is None:
        return None
    delta = frame.xyz - basket.top
    half = basket.span / 2 - 0.016
    take = np.all(abs(delta[:, :, :2]) < half, axis=2)
    # The floor is below the package top. Restrict the search to the
    # measured box footprint, so a nearby can lid cannot explain it.
    take &= np.all(abs(delta[:, :, :2] - expected) < extents + 0.009, axis=2)
    take &= (delta[:, :, 2] > -0.120) & (delta[:, :, 2] < -0.055)
    pts = delta[take]
    if len(pts) < 50:
        return None
    rgb = frame.rgb[take].astype(float)
    chroma = rgb / np.maximum(1.0, rgb.sum(axis=1, keepdims=True))
    mask = (chroma >= signature[0] - 0.035) & (chroma <= signature[-1] + 0.035)
    pts = pts[mask.all(axis=1)]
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
    if np.any(abs(xy) + extents > basket.span / 2) or np.linalg.norm(xy - expected) > 0.035:
        return None
    return xy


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
