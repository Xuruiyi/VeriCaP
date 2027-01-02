"""Fixed-camera, public RGB-D evidence for stationary caddy and book landmarks."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import binary_dilation

from ..libero40.kitchen_vision import Unresolved, bounds, components


def _require(ok, reason):
    if not ok:
        raise Unresolved(reason)


@dataclass(frozen=True)
class FixedRays:
    shape: tuple[int, int]
    origin: np.ndarray
    basis: np.ndarray

    @classmethod
    def recover(cls, frame):
        origin = np.asarray(frame.camera_origin, float)
        _require(origin.shape == (3,) and np.isfinite(origin).all(), "missing fixed camera origin")
        h, w = frame.depth.shape
        v, u = np.mgrid[0:h:max(1, h // 12), 0:w:max(1, w // 12)]
        v, u = v.ravel(), u.ravel()
        z = frame.depth[v, u]
        ok = np.isfinite(z) & (z > 0) & np.isfinite(frame.xyz[v, u]).all(axis=1)
        _require(ok.sum() >= 24, "insufficient camera rays")
        rays = (frame.xyz[v[ok], u[ok]] - origin) / z[ok, None]
        pixels = np.c_[u[ok] + .5 - w / 2, v[ok] + .5 - h / 2, np.ones(ok.sum())]
        basis, _, rank, _ = np.linalg.lstsq(pixels, rays, rcond=None)
        norm = np.linalg.norm(basis, axis=1)
        _require(rank == 3 and np.all(norm > 0) and abs(norm[2] - 1.) <= 1e-5,
                 "invalid camera model")
        rotation = basis / norm[:, None]
        _require(np.max(abs(rotation @ rotation.T - np.eye(3))) <= 1e-5
                 and np.linalg.det(rotation) > 0
                 and np.max(abs(pixels @ basis - rays)) <= 1e-5, "inconsistent camera rays")
        return cls((h, w), origin.copy(), basis)

    def verify(self, frame, ix):
        now = FixedRays.recover(frame)
        h, w = self.shape
        _require(now.shape == self.shape and np.linalg.norm(now.origin - self.origin) <= 1e-6
                 and np.max(abs(now.basis - self.basis) * np.array([[w], [h], [1]])) <= 1e-5,
                 "changed camera calibration")
        v, u = ix
        rays = (u[:, None] + .5 - w/2) * self.basis[0] + (v[:, None] + .5 - h/2) * self.basis[1] + self.basis[2]
        z = frame.depth[ix]
        _require(np.all(np.isfinite(z) & (z > 0))
                 and np.max(abs((frame.xyz[ix] - self.origin) / z[:, None] - rays)) <= 1e-5,
                 "missing or inconsistent landmark depth")


def rim_mask(scene):
    return scene.room & (scene.h > .160) & (scene.h < .190) & (scene.red < 94)


def caddy_candidates(scene, regions):
    """Each candidate must expose the whole tall rear rim and raised front bay."""
    for region in regions:
        points = scene.xyz[region]
        lo, hi = bounds(points, .003)
        depth, width = (hi - lo)[:2]
        if not (.100 < depth < .190 and .31 < width < .49):
            continue
        rear = points[points[:, 0] < lo[0] + .012]
        front = points[points[:, 0] > hi[0] - .012]
        if (len(rear) >= 60 and np.ptp(rear[:, 1]) >= .85 * width
                and len(front) >= 60 and np.ptp(front[:, 1]) >= .21 * width):
            yield region, lo, hi


def _corner_patches(points, *, book):
    xy = points[:, :2]
    if book:
        # Project book top onto its own short/long axes.
        xy = xy @ np.linalg.eigh(np.cov(xy.T))[1]
    lo, hi = bounds(xy, .003)
    regions = []
    for x in (lo[0], hi[0]):
        # A caddy's front bay spans only part of its long side.
        band = xy[abs(xy[:, 0] - x) < .012]
        for y in (band[:, 1].min(), band[:, 1].max()):
            near = np.hypot(xy[:, 0] - x, xy[:, 1] - y) <= .012
            if near.sum() >= 6:
                if book:
                    # Keep the exposed cover boundary in a narrow corner.
                    # Interior pages can pull both centroids toward the spine.
                    distances = abs(xy[:, 0] - x)
                    near &= distances <= max(.003, np.partition(distances[near], 5)[5])
                regions.append(near)
    return tuple(regions)


def _cross_wall(points, low, high):
    """A side rail runs along X at fixed Y. Scattered end fragments do not."""
    side = points[(points[:, 0] > low[0] + .012) & (points[:, 0] < high[0] - .012)]
    if len(side) < 12:
        return False
    for y in np.unique(np.round(side[:, 1] / .006) * .006):
        strip = side[abs(side[:, 1] - y) <= .006]
        if (len(strip) >= 12 and np.ptp(strip[:, 0]) >= .025
                and len(np.unique(np.floor(strip[:, 0] / .006))) >= 5):
            return True
    return False


@dataclass(frozen=True)
class Observation:
    xyz: np.ndarray
    translation_bound: float
    rotation_bound: float
    visible: int
    anchors: int


@dataclass(frozen=True)
class Profile:
    camera: FixedRays
    ix: tuple
    depth: np.ndarray
    opening_depth: np.ndarray
    points: np.ndarray
    rgb: np.ndarray
    reference: np.ndarray
    patches: tuple
    book: bool
    bright_border: np.ndarray | None = None

    @classmethod
    def bind(cls, frame, ix, reference, *, book):
        camera = FixedRays.recover(frame)
        camera.verify(frame, ix)
        points = frame.xyz[ix]
        patches = _corner_patches(points, book=book)
        return cls(camera, ix, frame.depth[ix], frame.depth.copy(), points, frame.rgb[ix].astype(np.int16),
                   reference.copy(), patches, book)

    @classmethod
    def caddy(cls, frame, scene):
        candidates = list(caddy_candidates(scene, components(rim_mask(scene), 120)))
        _require(len(candidates) == 1, "missing or ambiguous caddy")
        ix, lo, hi = candidates[0]
        profile = cls.bind(frame, ix, (lo + hi) / 2, book=False)
        # An anti-aliased edge may cross the dark-colour threshold when
        # foreground enters an adjacent ray. Record only existing high surfaces.
        original = np.zeros(profile.camera.shape, bool)
        original[ix] = True
        border = (binary_dilation(original, np.ones((3, 3), bool)) & scene.room
                  & (scene.h > .160) & (scene.h < .190) & (scene.red >= 94))
        if border.any():
            profile.camera.verify(frame, np.nonzero(border))
        return replace(profile, bright_border=border)

    def _foreground_neighbor(self, frame, ix):
        dv, du = np.mgrid[-1:2, -1:2].reshape(2, -1)
        h, w = self.camera.shape
        v, u = ix
        neighbors = (np.clip(v[:, None]+dv, 0, h-1), np.clip(u[:, None]+du, 0, w-1))
        near = frame.depth[neighbors] <= np.minimum(
            self.opening_depth[neighbors], self.opening_depth[ix][:, None]) - .025
        _require(np.all(near.any(axis=1)), "contradictory landmark colour")
        self.camera.verify(frame, (neighbors[0][near], neighbors[1][near]))

    def front_face(self, frame, scene):
        """Bind the two outer edges of the raised caddy front before any motion."""
        lo, hi = bounds(self.points, .003)
        mask = (scene.room & (abs(scene.x - hi[0]) < .005)
                & (scene.y >= lo[1]) & (scene.y <= hi[1])
                & (scene.h > .021) & (scene.h < .174) & (scene.red < 94))
        ix = np.nonzero(mask)
        _require(len(ix[0]) >= 300, "missing caddy front")
        y, z = scene.y[ix], scene.h[ix]
        patches = []
        for edge in (lo[1], hi[1]):
            side = abs(y - edge) < .009
            _require(side.sum() >= 30, "missing caddy end")
            for height in np.quantile(z[side], [.04, .96]):
                strip = side & (abs(z - height) < .008)
                _require(strip.sum() >= 12, "missing caddy corner")
                patches.append(strip)
        # The three surviving front corners alone can leave pitch poorly
        # constrained. Keep the independently observed rear corners as well.
        if hi[0] - lo[0] > .10:
            rear = self.patches[:2]
            use = np.logical_or.reduce(rear)
            ix = tuple(np.r_[a, b[use]] for a, b in zip(ix, self.ix, strict=True))
            patches = [np.r_[p, np.zeros(use.sum(), bool)] for p in patches]
            patches.extend(np.r_[np.zeros(len(y), bool), p[use]] for p in rear)
        face = Profile.bind(frame, ix, self.reference, book=False)
        return replace(face, patches=tuple(patches))

    def observe_front(self, frame):
        drift, visible = self._visible(frame)
        # Require both outer boundaries, not just the flat central panel.
        for pair in (self.patches[:2], self.patches[2:4]):
            _require(any((patch & visible).sum() >= .8 * patch.sum() for patch in pair),
                     "hidden caddy end")
        return self._pose(drift, visible, final=False)

    def _visible(self, frame):
        self.camera.verify(frame, self.ix)
        dz = frame.depth[self.ix] - self.depth
        delta = frame.xyz[self.ix] - self.points
        same = (abs(dz) <= .001) & (np.linalg.norm(delta, axis=1) <= .002)
        nearer = dz <= -.025
        _require(np.all(same | nearer), "unexplained landmark displacement")
        colour = np.max(abs(frame.rgb[self.ix] - self.rgb), axis=1) <= 35
        mixed = same & ~colour
        if mixed.any():
            _require(mixed.mean() <= .02, "contradictory landmark colour")
            # Test the full image neighbourhood. The foreground edge may
            # be just outside the landmark, never a part of its pose fit.
            self._foreground_neighbor(frame, (self.ix[0][mixed], self.ix[1][mixed]))
        visible = same & colour
        _require(visible.mean() >= .55, "insufficient visible landmark")
        return delta, visible

    def _rim_membership(self, frame, scene, visible, load=None, tick=None):
        mask = rim_mask(scene)
        foreground = frame.depth[self.ix] <= self.depth - .025
        mixed = ~visible & ~foreground
        if load is not None:
            from .landmark_load import LoadObservation

            _require(isinstance(load, LoadObservation), "unverified load")
            assigned = load.attributed(frame, tick) & mask
            _require(not np.any(assigned[self.ix] & ~foreground), "load overlaps protected surface")
            mask &= ~assigned
        on_rim = mask[self.ix]
        _require(not np.any(on_rim & foreground), "foreground substitutes a rim boundary")
        extra = mask.copy()
        extra[self.ix] = False
        if extra.any():
            _require(self.bright_border is not None and np.all(self.bright_border[extra]),
                     "new or competing rim boundary")
            ix = np.nonzero(extra)
            self.camera.verify(frame, ix)
            depth = frame.depth[ix]
            old = self.opening_depth[ix]
            delta = (frame.xyz[ix] - self.camera.origin) * (1. - old/depth)[:, None]
            _require(extra.sum() + mixed.sum() <= .02 * len(visible)
                     and np.all(abs(depth - old) <= .001)
                     and np.all(np.linalg.norm(delta, axis=1) <= .002), "unresolved rim boundary")
            self._foreground_neighbor(frame, ix)
        # The bounding box of a truncated fragment can move even if every
        # surviving point is stationary. Only proven original rays qualify.
        stable = np.zeros_like(mask)
        stable[self.ix] = visible & on_rim
        candidates = list(caddy_candidates(scene, components(mask, 120)))
        _require(len(candidates) <= 1, "competing caddy")
        for ix, lo, hi in candidates:
            if np.linalg.norm((lo + hi) / 2 - self.reference) > .018:
                _require(np.all(stable[ix]) and np.all(on_rim | foreground)
                         and not extra.any() and foreground.any(), "unattributed displaced caddy")
        return visible & on_rim

    def observe(self, frame, scene, *, final=False, load=None, tick=None):
        drift, visible = self._visible(frame)
        if not self.book:
            visible = self._rim_membership(frame, scene, visible, load, tick)
            _require(visible.mean() >= .55, "insufficient visible rim")
            # Check for non-parallel side walls in addition to the two long edges.
            pts = self.points[visible]
            lo, hi = bounds(self.points, .003)
            _require(_cross_wall(pts, lo, hi) and np.all(np.ptp(pts[:, :2], axis=0) >= .5 * (hi - lo)[:2]),
                     "parallel or truncated rim fragments")
        return self._pose(drift, visible, final=final)

    def _pose(self, drift, visible, *, final):
        matches = [p & visible for p in self.patches if (p & visible).sum() >= max(6, .8 * p.sum())]
        _require(len(matches) >= 3, "unresolved corner identities")
        points = np.stack([self.points[m].mean(axis=0) for m in matches])
        offsets = np.stack([drift[m].mean(axis=0) for m in matches])
        center = points.mean(axis=0)
        singular = np.linalg.svd(points - center, compute_uv=False)
        _require(singular[1] > 0., "degenerate landmarks")
        # For every compatible rotation, ||(R-I) X||_F on the centered
        # landmarks is between 2 sin(theta/2) sigma_2(X) and sqrt(n) e.
        error = .003 + np.linalg.norm(offsets, axis=1).max()
        chord = np.sqrt(len(points)) * error / singular[1]
        translation = error + chord * np.linalg.norm(center - self.reference)
        _require(chord <= 2*np.sin(np.deg2rad(15.) / 2)
                 and translation <= (.012 if final else .018), "pose bounds not observable")
        return Observation(self.reference + offsets.mean(axis=0), float(translation),
                           float(2*np.arcsin(chord / 2)), int(visible.sum()), len(matches))


def book_top(frame, scene, fixture):
    """Independently bind the exposed standing book top, including its two ends."""
    near = np.hypot(scene.x - fixture.book[0], scene.y - fixture.book[1]) < .073
    ix = np.nonzero(near & (abs(scene.z - fixture.book[2]) < .008))
    _require(len(ix[0]) >= 50, "missing standing book top")
    return Profile.bind(frame, ix, fixture.book, book=True)
