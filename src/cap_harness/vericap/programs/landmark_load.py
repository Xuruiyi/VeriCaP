"""Same-frame load attribution, independent of the protected landmark fit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from ..libero40.kitchen_vision import Unresolved
from .landmark_profile import FixedRays


@dataclass(frozen=True)
class HandSample:
    tick: int
    position: np.ndarray
    rotation: np.ndarray
    aperture: float
    closing: bool


@dataclass(frozen=True)
class LoadObservation:
    """A witness for pixels on one observed payload in one observation only."""

    frame: object
    tick: int
    pixels: np.ndarray
    top: np.ndarray
    residual: float

    def attributed(self, frame, tick):
        if frame is not self.frame or tick != self.tick:
            raise Unresolved("stale load evidence")
        return self.pixels


def _require(test, reason):
    if not test:
        raise Unresolved(reason)


def _cover_plane(x, y, z, usable, width, length):
    """Only a side observed independently on both sides of the pads may bridge them."""
    surface = np.zeros(len(x), bool)
    # The last 4 mm can belong to either face. Keep those pixels for
    # classification, but never let the end face bias the plane estimate.
    flank = (abs(x) > .018) & (abs(x) < length/2 - .004)
    for sign in (-1., 1.):
        side = usable & (abs(y-sign*width/2) <= .004) & (z > .004)
        offsets = []
        for at in (-1., 1.):
            end = side & flank & (at*x > 0.)
            if end.sum() < 25 or np.ptp(z[end]) < .035:
                break
            value = np.median(y[end])
            if np.quantile(abs(y[end] - value), .95) > .002:
                break
            offsets.append(value)
        if len(offsets) == 2 and abs(offsets[1]-offsets[0]) <= .002:
            surface |= usable & (abs(y-np.mean(offsets)) <= .002)
    return surface


@dataclass
class EdgeLoad:
    """Track a measured book edge between the pads from contact through transfer.

    The hand predicts only a search volume. A fitted cover and two distinct
    ends of the edge must move with the grip before assigning any pixels.
    """

    camera: FixedRays
    original: object
    pick: np.ndarray
    jaw: np.ndarray
    edge: np.ndarray
    length: float
    width: float
    height: float
    previous: HandSample | None = None
    previous_top: np.ndarray | None = None
    lifted: bool = False
    lost: bool = False

    @classmethod
    def bind(cls, scene, source, pick, jaw):
        local = (source.points - pick) @ jaw
        length, width = np.ptp(local[:, :2], axis=0)
        height = source.reference[2] - scene.table
        _require(.084 < length < .136 and .015 < width < .047 and .122 < height < .150,
                 "unresolved opening book edge")
        _require(source.book and np.count_nonzero(source.rgb[:, 0] > 70) >= 12
                 and np.count_nonzero(source.rgb[:, 0] < 70) >= 40, "book appearance missing")
        return cls(source.camera, source, pick.copy(), jaw.copy(), (source.reference-pick) @ jaw,
                   float(length), float(width), float(height))

    def observe(self, frame, hand, *, tick):
        if self.lost:
            raise Unresolved("lost load history")
        try:
            return self._observe(frame, hand, tick)
        except Unresolved:
            self.lost = True
            raise

    def _observe(self, frame, hand, tick):
        _require(hand.tick == tick and (self.previous is None or tick == self.previous.tick+1),
                 "stale load sample")
        _require(hand.closing and abs(hand.aperture-self.width) <= .006, "jaw span does not match edge")
        p, r = hand.position, hand.rotation
        _require(np.shape(p) == (3,) and np.shape(r) == (3,3) and np.isfinite(p).all()
                 and np.allclose(r.T@r, np.eye(3), atol=1e-5) and np.linalg.det(r) > 0.,
                 "invalid hand transform")
        if self.previous is None:
            _require(np.linalg.norm(p-self.pick) <= .006 and np.linalg.norm(self.jaw-r) <= .10,
                     "not observed at source pinch")

        center = p + r@self.edge
        valid = np.isfinite(frame.depth) & (frame.depth > 0)
        roi = valid & np.all(abs(frame.xyz-center) < self.height+.025, axis=2)
        ix = np.nonzero(roi)
        local = (frame.xyz[ix] - center) @ r
        x,y,z = local.T
        rgb = frame.rgb[ix].astype(np.int16)
        neutral = np.ptp(rgb, axis=1) <= 24
        inside = (abs(x) < self.length/2+.009) & (abs(y) < self.width/2+.009)
        # The central gripper zone is never identity evidence.
        top = neutral & inside & (abs(z) <= .009) & (abs(x) > .018)
        ends = []
        for side in (-1., 1.):
            mask = top & (side*x > 0.)
            _require(mask.sum() >= 25 and np.count_nonzero(mask & (rgb[:,0] < 70)) >= 16
                     and np.count_nonzero(mask & (rgb[:,0] > 70)) >= 6, "missing distinct cover and pages")
            lo, hi = np.quantile(local[mask], [.01, .99], axis=0)
            _require(abs(hi[1]-lo[1]-self.width) <= .006, "inconsistent edge thickness")
            ends.append(np.array([lo[0] if side < 0. else hi[0], .5*(lo[1]+hi[1]), lo[2]]))
        direction = ends[1]-ends[0]
        _require(abs(direction[0]-self.length) <= .006 and np.linalg.norm(direction[1:]) <= .006,
                 "edge direction or length changed")
        shift = (ends[0]+ends[1])*.5
        residual = float(np.linalg.norm(shift))
        _require(residual <= .006, "slip relative to gripper")
        measured = center+r@shift
        if self.previous is not None:
            prior = self.previous.position + self.previous.rotation@self.edge
            error = (measured-self.previous_top) - (center-prior)
            _require(np.linalg.norm(error) <= .006, "load motion inconsistent with hand")
        dx,dy,dz = (local-shift).T
        # Only admit near-surface points connected to a corresponding end.
        on_side = ((abs(abs(dx)-self.length/2) <= .004)
                   | (abs(abs(dy)-self.width/2) <= .004))
        shape = ((abs(dx) <= self.length/2+.004) & (abs(dy) <= self.width/2+.004)
                 & (dz >= -.004) & (dz <= self.height+.004))
        shell = neutral & shape & (on_side | (dz <= .008) | (abs(dz-self.height) <= .004))
        # The pad corridor is excluded from identity fitting. Its exposed
        # cover can only continue an already measured, coplanar surface.
        side = _cover_plane(dx, dy, dz, shell & (rgb[:,0] < 70), self.width, self.length)
        shell &= (abs(x) > .018) | (dz > .032) | (abs(dz) <= .002) | side
        deep = shell & on_side & (dz >= .045) & (rgb[:,0] < 70)
        _require(deep.sum() >= 40 and np.ptp(dz[deep]) >= .035, "missing cover below edge")
        mask = np.zeros_like(valid)
        mask[ix] = shell
        regions, _ = label(mask, structure=np.ones((3,3),bool))
        ids = regions[ix]
        tied = set()
        for sign in (-1,1):
            values, counts = np.unique(ids[top & (sign*dx > 0.)],return_counts=True)
            matches = [k for k,n in zip(values,counts,strict=True) if k and n >= 12]
            _require(bool(matches), "disconnected book end")
            tied.update(matches)
        mask = np.isin(regions,list(tied))
        _require(np.count_nonzero(mask[ix] & deep) >= 40, "orphan cover")
        self.camera.verify(frame, np.nonzero(mask))
        self.previous = hand
        self.previous_top = measured
        if not self.lifted:
            if (measured[2]-self.original.reference[2] < .008 or center[2]-self.original.reference[2] < .008):
                return None
            self.lifted = True
        self.camera.verify(frame,self.original.ix)
        difference = abs(frame.depth[self.original.ix] - self.original.depth)
        _require((difference > .002).mean() >= .80, "source edge still present or unknown")
        # A stationary surface is never excused by proximity to the payload.
        mask &= abs(frame.depth-self.original.opening_depth) > .002
        return LoadObservation(frame, tick, mask, measured, residual)
