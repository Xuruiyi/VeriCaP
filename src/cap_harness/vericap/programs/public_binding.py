"""Public RGB-D bindings for a selected handled pot and a caddy-side landing."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from ..libero40.kitchen_book import caddy
from ..libero40.kitchen_common import OPEN_X, above, route, transfer, turn
from ..libero40.kitchen_vision import Scene, Unresolved, components
from ..libero40.motion import down
from ..libero40.vision import Frame
from .caddy_support import stationary_support, support_samples
from .landmark_profile import FixedRays, Profile, book_top, caddy_candidates, rim_mask
from .relations import Reading
from .semantics import ordered_pots, other_pot_label


def visible_scene(frame):
    """Never fit geometry to invalid camera rays, including stale XYZ at zero depth."""
    depth = getattr(frame, "depth", None)
    if depth is None or depth.shape != frame.xyz.shape[:2]:
        raise Unresolved("missing binding depth")
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(frame.xyz).all(axis=2)
    if not valid.all():
        frame = Frame(frame.rgb, np.where(valid[..., None], frame.xyz, np.nan), depth, frame.camera_origin)
    scene = Scene(frame)
    scene.frame = frame
    return scene


def _table_patch(scene, xy, radius):
    """Require visible support under the center, footprint and perimeter."""
    dx, dy = scene.x - xy[0], scene.y - xy[1]
    disk = np.hypot(dx, dy) < radius
    if np.any(disk & ((scene.h <= -.004) | ((scene.h >= .004) & (scene.h < .30)))):
        return False
    near = (abs(dx) <= radius + .004) & (abs(dy) <= radius + .004)
    ix = np.nonzero(near & (abs(scene.h) < .004))
    points = scene.xyz[ix]
    if len(points) < 60:
        return False
    frame = getattr(scene, "frame", None)
    if frame is not None and frame.camera_origin is not None:
        try:
            FixedRays.recover(frame).verify(frame, ix)
        except Unresolved:
            return False
    samples = support_samples(radius)
    return bool(np.max(cKDTree(points[:, :2]).query(samples + xy)[0]) <= .004)


def released(bot, since):
    return bool(
        since < getattr(bot, "last_open_step", -1) <= getattr(bot, "release_verified_at", -1) <= bot.steps
        and not getattr(bot, "release_pending", False) and not getattr(bot, "release_unconfirmed", False)
        and .90 <= getattr(bot, "width", 0.) <= 1.
    )


def _lid(scene, cap):
    """Require the bright broad metal lid below the compact knob and beside the handle."""
    disk = np.hypot(scene.x - cap[0], scene.y - cap[1]) < .055
    band = (scene.z < cap[2] - .008) & (scene.z > cap[2] - .025)
    metal = (scene.red > 110) & (abs(scene.red - scene.blue) < 28)
    pts = scene.xyz[disk & band & metal]
    return len(pts) >= 90 and np.all(np.ptp(pts[:, :2], axis=0) > (.047, .055))


@dataclass(frozen=True)
class PotPair:
    source: np.ndarray
    other: np.ndarray
    burner: np.ndarray

    @classmethod
    def bind(cls, scene, protected):
        pots = sorted(scene.pots(), key=lambda p: p[0][1])
        if (len(pots) != 2 or pots[1][0][1] - pots[0][0][1] < .035
                or not all(np.isfinite(p).all() and _lid(scene, p[0]) for p in pots)):
            raise Unresolved("need two distinct handled pots with separated lateral positions")
        burner = scene.stove().burner
        if not scene.lit(burner):
            raise Unresolved("missing active burner")
        if any(np.linalg.norm(cap[:2] - burner[:2]) < .125 for cap, _ in pots):
            raise Unresolved("pot already at burner")
        src, other = pots if protected == "moka_pot[right]" else reversed(pots)
        if np.linalg.norm(src[1][:2] - other[0][:2]) < .105:
            raise Unresolved("adjacent pot in handle approach")
        return cls(src[0], other[0], burner)

    def observe_other(self, scene):
        # Assignment by the opening identity survives transport across the other pot.
        matches = [p for p, _ in scene.pots() if np.linalg.norm(p - self.other) < .070]
        if len(matches) != 1 or not _lid(scene, matches[0]):
            raise Unresolved("protected pot unobserved")
        if not scene.lit(self.burner):
            raise Unresolved("active burner unobserved")
        return matches[0]

    def grasp(self, scene):
        self.observe_other(scene)
        pots = scene.pots()
        selected = [(c, h) for c, h in pots if np.linalg.norm(c - self.source) < .012]
        if len(pots) != 2 or len(selected) != 1 or not _lid(scene, selected[0][0]):
            raise Unresolved("changed selected pot")
        return selected[0]

    def landing(self, scene):
        self.observe_other(scene)
        # Re-run the same knob, lid and handle detector at the measured support height.
        elevated = copy(scene)
        elevated.table = self.burner[2]
        elevated.h = elevated.z - elevated.table
        placed = [p for p, _ in elevated.pots() if np.linalg.norm(p[:2] - self.burner[:2]) < .060]
        if len(placed) != 1 or not _lid(elevated, placed[0]):
            raise Unresolved("missing distinct pot on burner")
        if not _table_patch(scene, self.source[:2], .035):
            raise Unresolved("pot source not visibly clear")
        return placed[0]


@dataclass
class OrderedPots:
    """Keep the two opening identities even after the first crosses the centre line."""
    order: tuple[str, str]
    origins: dict[str, np.ndarray]
    burner: np.ndarray
    placed: dict[str, np.ndarray]

    @classmethod
    def bind(cls, scene, goals):
        by_side = {}
        for goal in goals:
            pair = PotPair.bind(scene, other_pot_label((goal,)))
            by_side[goal.subject.label] = pair.source.copy()
        if set(by_side) != {"moka_pot[left]", "moka_pot[right]"}:
            raise Unresolved("incomplete distinct pot binding")
        return cls(tuple(by_side), by_side, pair.burner.copy(), {})

    @property
    def guarded(self):
        return self.order[0] if self.placed else self.order[1]

    def guard_xyz(self):
        return self.placed.get(self.guarded, self.origins[self.guarded])

    def observe(self, scene):
        if not scene.lit(self.burner):
            raise Unresolved("missing active stove during ordered placement")
        detected = self.elevated(scene) if self.placed else scene.pots()
        matches = [p for p,_ in detected if np.linalg.norm(p-self.guard_xyz()) < .070]
        if len(matches)!=1 or not _lid(scene,matches[0]):
            raise Unresolved("retained pot not identifiable")
        return matches[0]

    def elevated(self, scene):
        high = copy(scene)
        high.table = self.burner[2]
        high.h = high.z-high.table
        return high.pots()

    def approach(self, scene, label, camera):
        if len(self.placed)>=2 or self.order[len(self.placed)] != label:
            raise Unresolved("wrong or repeated pot in ordered transfer")
        fixed = self.observe(scene)
        used = self.origins[label]
        choices = [(p,h) for p,h in scene.pots() if np.linalg.norm(p-used)<.012 and _lid(scene,p)]
        if len(choices)!=1 or np.linalg.norm(choices[0][1][:2]-fixed[:2])<.105:
            raise Unresolved("ordered handle unobserved or obstructed")
        # Fill the camera-facing pocket first. The remaining descent then
        # passes behind the first knob rather than across its line of sight.
        view = np.asarray(camera, dtype=float)
        if view.shape != (3,) or not np.isfinite(view).all() or view[2] <= self.burner[2]:
            raise Unresolved("missing viewpoint for retained pot")
        near = 1 if np.dot(view[:2]-self.burner[:2],[.044,.024])>0 else -1
        sign = near if not self.placed else -near
        target = self.burner + np.array([sign*.044,sign*.024,0.])
        return choices[0], PotPair(used,fixed,target)

    def check_placement(self, scene, label, target):
        if (len(self.placed)>=2 or self.order[len(self.placed)] != label
                or not _table_patch(scene,self.origins[label][:2],.035)):
            raise Unresolved("unverified vacated pot origin")
        self.observe(scene)
        pots = [p for p,_ in self.elevated(scene) if np.linalg.norm(p[:2]-self.burner[:2])<.105]
        matches = [p for p in pots if np.linalg.norm(p[:2]-target[:2])<.04 and _lid(scene,p)]
        if (len(pots) != 1+len(self.placed) or len(matches)!=1
                or any(np.linalg.norm(p[:2]-matches[0][:2])<.075 for p in self.placed.values())):
            raise Unresolved("missing distinct supported pot")
        return matches[0]

    def set_guard(self, solver):
        role, xyz = self.guarded, self.guard_xyz().copy()
        solver.protected_baselines[role] = xyz
        solver.scene.set_baseline(role, Reading("ordered_pot", tuple(xyz), solver.frame_step,.018), protected=True)
        solver.bot.event("protection_baseline",role=role,xyz=xyz,observed=True,
                         source="ordered_pot",observed_at=solver.frame_step)


def execute_ordered_pot(solver, goal):
    group = solver.fixtures["ordered_pots"]
    label = goal.subject.label
    scene = visible_scene(solver.frame)
    pot, landing = group.approach(scene,label,solver.frame.camera_origin)
    solver.measure(label,"pot_handle",pot[1],.010)
    solver.measure(goal.target.role,"flat_surface",group.burner,.010)
    solver.invalidate_role(label,reason="ordered_pot_transfer")
    since = solver.bot.steps
    prior = None
    if group.placed:
        from ..libero40.kettle_release import prior_envelope

        prior = prior_envelope(solver.frame, landing.other[:2], landing.burner[2])
    transfer_pot(solver.bot,landing,pot,scene.table,prior=prior)
    solver.refresh("ordered pot release")
    solver._check_explicit_protections(stage="ordered_pot_release")
    observed = group.check_placement(visible_scene(solver.frame),label,landing.burner)
    if not released(solver.bot,since):
        raise Unresolved("missing ordered pot release")
    solver.verify_goal(goal, True, observed=observed, source=group.origins[label],
                       target=landing.burner, retained=group.guarded)
    pending = group.guarded
    group.placed[label] = observed.copy()
    if len(group.placed)==1:
        solver.protected_baselines.pop(pending)
        group.set_guard(solver)


def transfer_pot(bot, pair, pot, table, *, prior=None):
    """Use the existing handle pinch and tilt correction with bystander clearance."""
    cap, grip = pot
    start = grip - [0., 0., .009]
    end = start + pair.burner - np.r_[cap[:2], table] + [0., 0., .010]
    height = max(end[2] + .090, pair.other[2] + start[2] - table + .050)
    for yaw in (0., OPEN_X):
        for pitch, reach in ((22., 9.), (19., 17.), (29., 17.), (18., 26.)):
            wrist = turn("y", -reach) @ turn("x", pitch) @ down(yaw)
            final = turn("x", 43.) @ down(yaw)
            poses = [(p, wrist) for p in (above(start, start[2] + .093), start, above(start, height))]
            poses.extend((p, final) for p in (above(end, height), end + [0., 0., .036], end, above(end, height)))
            if route(bot, poses):
                transfer(bot, start, end, wrist, height, approach=.093, final=final, pot_support=pair.burner,
                         prior=prior)
                return
    raise Unresolved("no bystander-clear pot route")


def execute_selected_pot(solver, goal):
    pair = solver.fixtures.get("pot_pair")
    if pair is None:
        raise Unresolved("no opening pot pair")
    scene = visible_scene(solver.frame)
    pot = pair.grasp(scene)
    solver.measure(goal.subject.label, "pot_handle", pot[1], .010)
    solver.measure(goal.target.role, "flat_surface", pair.burner, .010)
    solver.invalidate_role(goal.subject.label, reason="pot_handle_transfer")
    since = solver.bot.steps
    transfer_pot(solver.bot, pair, pot, scene.table)
    solver.refresh("selected pot release")
    placed = pair.landing(visible_scene(solver.frame))
    solver.verify_goal(goal, released(solver.bot, since), observed=placed, target=pair.burner,
                       other=pair.other, source=pair.source, lit=True)


class SupportGap(Unresolved):
    """No directly visible free landing in a single view."""


@dataclass(frozen=True)
class Caddy:
    center: np.ndarray
    edge_y: float
    profile: Profile | None = None

    @classmethod
    def bind(cls, scene):
        # The tall rear rim extends across all bays. The right bay also
        # has a tall front wall. The book itself is below this height band.
        matches = [cls((lo + hi) / 2, float(hi[1]))
                   for _, lo, hi in caddy_candidates(scene, components(rim_mask(scene), 120))]
        if len(matches) != 1:
            raise Unresolved("missing or ambiguous caddy rim")
        return matches[0]

    def destination(self, scene, cup):
        # Include the full handle on the wall-facing side and a tracking allowance.
        target = np.array([self.center[0], self.edge_y + cup.radius + .042 + .010, scene.table])
        for offset in (0., -.008, .008, -.016, .016, -.024, .024, -.032, .032):
            aim = target + [offset, 0., 0.]
            disk = np.hypot(scene.x - aim[0], scene.y - aim[1])
            if (np.any((disk < cup.radius + .048) & (scene.h >= .004) & (scene.h < .30))
                    or np.any((disk < cup.radius + .010) & (scene.h <= -.004))):
                if offset == 0.:
                    raise Unresolved("occupied cup or handle descent or unsupported caddy-side landing")
                continue
            if _table_patch(scene, aim[:2], cup.radius + .010):
                return aim
        raise SupportGap("no visible free support beside caddy")


def _bay_interior(scene, fixture):
    dx = scene.x - fixture.bay[0]
    # Exclude the rear panel. Its face can share a connected component
    # with the newly inserted spine and dominate the position estimate.
    return (dx > -.020) & (dx < .036) & (abs(scene.y - fixture.bay[1]) < .058)


def empty_slot(scene, fixture):
    """Require a visible divider spanning the expected entry, without a higher obstruction."""
    near = _bay_interior(scene, fixture)
    divider = scene.y[near & (abs(scene.z - fixture.divider) < .004)]
    if len(divider) < 40 or np.ptp(divider) < .072 or np.any(near & (scene.z > fixture.divider + .012)):
        raise Unresolved("rear entry not visibly clear")


def _slot_region(scene, fixture):
    """Reacquire the long book edge above the divider, inside its measured bay."""
    near = _bay_interior(scene, fixture)
    band = near & (scene.z > fixture.divider + .012) & (scene.z < fixture.rim + .016)
    matches = []
    for region in components(band, 70):
        pts = scene.xyz[region]
        if (np.ptp(pts[:, 1]) > .072 and np.ptp(pts[:, 0]) >= .016
                and np.count_nonzero(scene.red[region] > 70) >= 40):
            matches.append(region)
    if len(matches) != 1:
        raise Unresolved("inserted book not visible in rear bay")
    return matches[0]


def _slot_edge(scene, fixture):
    """Return a local shape candidate. Identity needs the original book and empty bay."""
    return np.median(scene.xyz[_slot_region(scene, fixture)], axis=0)


def inserted_book(frame, scene, fixture, source, opening):
    """Require a newly occupied bay, vacated source and a matching exposed book."""
    region = _slot_region(scene, fixture)
    source.camera.verify(frame, source.ix)
    source.camera.verify(frame, region)
    if not np.all(frame.depth[source.ix] > source.depth + .025):
        raise Unresolved("original book edge not vacated")
    if not _table_patch(scene, fixture.book[:2], .035):
        raise Unresolved("book source not clear")
    if np.mean(opening.depth[region] > frame.depth[region] + .004) < .8:
        raise Unresolved("book candidate already present at opening")
    pts = scene.xyz[region]
    reference = np.median(pts, axis=0)
    axes = np.linalg.eigh(np.cov(source.points[:, :2].T))[1]
    width, length = np.ptp(source.points[:, :2] @ axes, axis=0)
    if (abs(np.ptp(pts[:, 1]) - length) > .015 or abs(np.ptp(pts[:, 0]) - width) > .012
            or np.count_nonzero(scene.red[region] < 70) < 40):
        raise Unresolved("book cover or dimensions disagree")
    result = Profile.bind(frame, region, reference, book=True)
    result.observe(frame, scene)
    return result


def observe_landmark(solver, frame, role):
    """Re-measure a protected instance. Never reassign by current left/right rank."""
    try:
        scene = visible_scene(frame)
        if role in ("caddy", "book"):
            key = role + "_profile"
            profile = solver.fixtures.get(key)
            if profile is None:
                if solver.bot.steps:
                    raise Unresolved("no opening landmark")
                if role == "caddy":
                    if getattr(frame, "camera_origin", None) is None:
                        # Legacy orthographic grids allow an opening shape
                        # measurement only. A pinhole camera needs its origin.
                        if not (np.allclose(scene.x, scene.x[:, :1], atol=1e-8)
                                and np.allclose(scene.y, scene.y[:1, :], atol=1e-8)):
                            return None
                        return Caddy.bind(scene).center
                    profile = Profile.caddy(frame, scene)
                else:
                    profile = book_top(frame, scene, caddy(scene))
                solver.fixtures[key] = profile
            if role == "caddy" and "caddy_front" in solver.fixtures and solver.bot.steps:
                # The transported book can occupy the same height band as
                # the rim. Verify the previously bound facade in that frame.
                try:
                    return solver.fixtures["caddy_front"].observe_front(frame).xyz
                except Unresolved:
                    pass
            return profile.observe(frame, scene).xyz
        if (pots := solver.fixtures.get("ordered_pots")) is not None and pots.guarded == role:
            return pots.observe(scene)
        pair = solver.fixtures.get("pot_pair")
        if pair is None:
            if solver.bot.steps or role != other_pot_label(solver.goal.goals):
                return None
            pair = solver.fixtures["pot_pair"] = PotPair.bind(scene, role)
        return pair.observe_other(scene)
    except Unresolved:
        return None


def protect_book(solver, xyz, part):
    """Start a continuous witness when the book becomes a bystander."""
    if "book" in solver.protected_baselines:
        return
    solver.goal = replace(solver.goal, protect=(*solver.goal.protect, "preserve:book"))
    solver.protected_baselines["book"] = xyz.copy()
    solver.scene.set_baseline("book", Reading(part, tuple(xyz), solver.frame_step, .018), protected=True)
    solver.bot.event("protection_baseline", role="book", observed=True, source=part,
                     xyz=xyz, observed_at=solver.frame_step)


def adjacent_target(solver, scene, cup):
    anchor = Caddy.bind(scene)
    profile = solver.fixtures.get("caddy_profile")
    if profile is not None:
        profile.observe(solver.frame, scene, final=True)
        anchor = replace(anchor, profile=profile)
    if any(g.subject.role == "book" and g.key in solver.completed for g in solver.goal.goals):
        fixture = solver.fixtures.get("back_compartment")
        origin = solver.fixtures.get("book_opening")
        if fixture is None or origin is None:
            raise Unresolved("missing previous book placement")
        if "book_profile" not in solver.fixtures:
            source, opening = origin
            placed = inserted_book(solver.frame, scene, fixture, source, opening)
            solver.fixtures["book_profile"] = placed
            protect_book(solver, placed.reference, "retained_slot_edge")
        solver.fixtures["book_profile"].observe(solver.frame, scene)
    try:
        target = anchor.destination(scene, cup)
    except SupportGap:
        if "back_compartment" in solver.fixtures:
            raise
        target = stationary_support(solver, scene, anchor, cup)
    return anchor, target


def preflight(solver):
    """Resolve newly supported roles before the opening gripper command."""
    goals = solver.goal.goals
    other = other_pot_label(goals)
    if ordered_pots(goals, solver.goal.ordered):
        if solver.bot.steps or "ordered_pots" in solver.fixtures:
            raise Unresolved("do not rebind an ordered pair after motion")
        opening = visible_scene(solver.frame)
        group = OrderedPots.bind(opening, goals)
        group.approach(opening, group.order[0],solver.frame.camera_origin)
        solver.fixtures["ordered_pots"] = group
        group.set_guard(solver)
        solver.bot.event("ordered_pots", order=group.order, origins=group.origins, receiver=group.burner)
    for g in goals:
        if g.subject.role == "moka_pot" and other:
            scene = visible_scene(solver.frame)
            pair = solver.fixtures.get("pot_pair")
            if pair is None:
                raise Unresolved("missing initial pot pair")
            pair.grasp(scene)
            solver.bot.event("pot_pair", selected=g.subject.label, source=pair.source,
                             protected=other, other=pair.other, receiver=pair.burner)
        if g.target and g.target.role == "caddy":
            scene = visible_scene(solver.frame)
            _, cup = solver._bind_mug_by_role(scene, g.subject.role)
            anchor = Caddy.bind(scene)
            slot = next((x for x in goals if x.target and x.target.role == "back_compartment"), None)
            if slot:
                fixture = caddy(scene)
                empty_slot(scene, fixture)
                source = book_top(solver.frame, scene, fixture)
                source.observe(solver.frame, scene)
                solver.fixtures["book_opening"] = (source, solver.frame)
                profile = solver.fixtures.get("caddy_profile")
                if profile is not None:
                    try:
                        front = profile.front_face(solver.frame, scene)
                        front.observe_front(solver.frame)
                    except Unresolved:
                        pass
                    else:
                        solver.fixtures["caddy_front"] = front
            elif not any(x.subject.role == "book" for x in goals):
                try:
                    fixture = caddy(scene)
                except Unresolved:
                    # A caddy can be addressed without a book in the scene.
                    fixture = None
                if fixture is not None:
                    source = book_top(solver.frame, scene, fixture)
                    source.observe(solver.frame, scene)
                    solver.fixtures["book_profile"] = source
                    protect_book(solver, fixture.book, "upright_book_edge")
            try:
                target = anchor.destination(scene, cup)
            except SupportGap:
                if slot is None:
                    target = stationary_support(solver, scene, anchor, cup)
                elif ((solver.goal.ordered and goals.index(g) < goals.index(slot))
                      or (g.key, slot.key) in solver.goal.causal_edges):
                    raise
                else:
                    # The book may obscure the table. Only the independently
                    # feasible slot action may precede a new landing measurement.
                    edges = (*solver.goal.causal_edges, (slot.key, g.key))
                    solver.goal = replace(solver.goal, causal_edges=tuple(dict.fromkeys(edges)))
                    solver.bot.event("deferred_support", role=g.subject.role, requires=slot.key)
                    continue
            solver.bot.event("adjacent_support", anchor=anchor.center, edge_y=anchor.edge_y,
                             subject=g.subject.label, source=cup.xy, target=target)


def adjacent_effect(scene, before, placed, anchor, target):
    if placed is None or not _table_patch(scene, before.xy, before.radius + .010):
        return None, "unresolved_cup_or_source"
    current = Caddy.bind(scene)
    if anchor.profile is not None:
        anchor.profile.observe(scene.frame, scene, final=True)
    if np.linalg.norm(current.center - anchor.center) > .012:
        return False, "reference_displaced"
    if (abs(placed.radius - before.radius) > .006 or abs(placed.z - before.z) > .009
            or placed.xy[1] - current.edge_y < placed.radius
            or np.linalg.norm(placed.xy - target[:2]) > .022):
        return False, "wrong_side_or_support"
    return True, "confirmed"
