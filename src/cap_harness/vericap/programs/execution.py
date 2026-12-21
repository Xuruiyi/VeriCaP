"""Closed-loop shelf, drawer and basket programs using only public RGB-D and robot state."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import pi

import numpy as np
from scipy.spatial.transform import Rotation

from ..libero40 import bowls, groceries
from ..libero40 import bowls_vision as vision
from ..libero40.experience import RIM_SLIP_M
from ..libero40.motion import down
from .geometry import Route, can_radius, drawer_sweep, lid_offset, pack
from .lesson import RimRule
from .program import PROMPT, Goal, InvalidProgram, compile_goal, literal_calls


class Blocked(RuntimeError):
    """A stop with an explicit public reason. Only named alternatives may be resumed."""

    def __init__(self, reason, alternatives=()):
        super().__init__(reason)
        self.alternatives = tuple(alternatives)


@dataclass
class Execution:
    bot: object
    goal: Goal
    frame: object
    completed: dict = field(default_factory=dict)
    occupied: dict = field(default_factory=dict)
    pending_release: tuple | None = None
    lesson: RimRule | None = None

    def __post_init__(self):
        self.clear = self.bot.p.copy(), self.bot.R.copy()

    def refresh(self, reason, *, clear=False):
        if clear and not self.bot.move(*self.clear):
            raise Blocked("cannot reach observation pose")
        self.frame = self.bot.observe()
        self.bot.event("refresh", reason=reason, retained=list(self.completed))

    def check(self, relation, value, **evidence):
        self.bot.event("witness", relation=relation, verdict=value, **evidence)
        if value is not True:
            raise Blocked(f"unconfirmed {relation}")
        self.completed[relation] = self.bot.steps

    def carry_can(self, part, grasp, aim, above, R, *, require_fit=False):
        # Below the fingertips the cylindrical wall should travel with the hand.
        expected = self.bot.p + part.top - grasp
        radius = can_radius(part)
        for camera in ("agentview", "robot0_eye_in_hand"):
            pts = self.bot.observe(camera).xyz.reshape(-1, 3) - self.bot.p
            pts = pts[(pts[:, 2] < -0.028) & (pts[:, 2] > -0.075)]
            pts = pts[np.linalg.norm(pts[:, :2], axis=1) < radius + 0.012]
            if len(pts) < 35:
                continue
            # A partial wall supports a lift check even when the arc is too short to fit.
            centre, radii = vision._circle(pts[:, :2])
            fit = abs(np.median(radii) - radius) < 0.004 and np.std(radii) < 0.003
            error = centre - (expected - self.bot.p)[:2]
            delta = np.zeros(3)
            fitted = bool(fit and np.linalg.norm(error) < 0.008)
            if fitted:
                delta[:2] = -error
            self.bot.event(
                "load",
                item=part.name,
                camera=camera,
                points=len(pts),
                fitted=fitted,
                correction=delta,
            )
            if require_fit and not fitted:
                continue
            if Route.start(self.bot).extend([above + delta, aim + delta, above + delta], R) is None:
                return None
            return delta
        self.bot.event("unresolved_load", item=part.name)
        return None

    def basket(self):
        occupied = self.occupied
        while True:
            objects = groceries.detect(self.frame)
            basket = objects.get("basket")
            if basket is None:
                raise Blocked("ambiguous packaging or receiver", ("observe_again",))
            if self.pending_release is not None:
                name, expected, radius, overhead = self.pending_release
                # The basket lip occludes the near side in the external view. The
                # withdrawal pose offers a clear overhead view before returning to survey.
                xy = lid_offset(overhead, basket, expected, radius)
                camera = "robot0_eye_in_hand"
                if xy is None:
                    xy = lid_offset(self.frame, basket, expected, radius)
                    camera = "agentview"
                # A new cap in the assigned region plus the disappearance of the source
                # is a local witness. The independent evaluator still checks true identity.
                still_at_source = (
                    name in objects
                    and np.linalg.norm(objects[name].top[:2] - basket.top[:2]) > 0.12
                )
                self.check(
                    f"{name} in basket",
                    None if xy is None else not bool(still_at_source),
                    expected=expected,
                    measured=xy,
                    camera=camera,
                )
                occupied[name] = (xy, radius)
                for other, (where, r) in occupied.items():
                    if other != name:
                        measured = lid_offset(overhead, basket, where, r)
                        if measured is None:
                            measured = lid_offset(self.frame, basket, where, r)
                        self.check(
                            f"{other} in basket",
                            None if measured is None else True,
                            measured=measured,
                        )
                if len(occupied) == len(self.goal.items):
                    return
                self.pending_release = None
            pending = [name for name in self.goal.items if name not in occupied]
            if any(name not in objects for name in pending):
                raise Blocked("unresolved source after observation", ("observe_again",))
            cloud = groceries._obstacle_cloud(self.frame, self.bot.p, objects)
            choice = pack(
                self.bot,
                basket,
                [objects[name] for name in pending],
                list(occupied.values()),
                cloud,
                ordered=self.goal.ordered,
            )
            if choice is None:
                raise Blocked("no compatible packing and withdrawal")
            destination = basket.top + np.r_[choice.offset, 0.0]
            ok = groceries._transport(
                self.bot,
                choice.part,
                destination,
                choice.landing,
                cloud,
                grasp_plan=choice.grasp,
                on_lift=self.carry_can,
            )
            if not ok:
                raise Blocked("can transfer interrupted")
            self.pending_release = (
                choice.part.name,
                choice.offset,
                can_radius(choice.part),
                self.bot.observe("robot0_eye_in_hand"),
            )
            self.refresh("release and withdraw", clear=True)

    def rim_transfer(self, rim, target, *, facing=0, offset=0.0, suffix=(), reserve=0):
        # Evaluate the actual retreat and first waypoint of a pending closure with the same IK chain.
        bot = self.bot

        def after_grasp(plan):
            path = Route.start(bot).extend(
                [
                    plan.approach,
                    plan.grip,
                    plan.approach,
                    plan.transit,
                    *plan.descent,
                    plan.transit,
                ],
                plan.R,
            )
            if path is not None:
                for position, rotation in suffix:
                    path = path.extend([position], rotation)
                    if path is None:
                        break
            feasible = path is not None and path.ticks + 40 + reserve <= bot.limit - bot.steps
            bot.event(
                "rim_preflight",
                grip=plan.grip,
                exit=plan.transit,
                reserve=reserve,
                closure=bool(suffix),
                feasible=feasible,
                ticks=path.ticks if path is not None else None,
            )
            return feasible

        def lifted(item, plan):
            measured = None
            expected = bot.p + item.center - plan.grip
            for camera in ("agentview", "robot0_eye_in_hand"):
                frame = bot.observe(camera)
                fits = [
                    b for b in vision.rims(frame) if np.linalg.norm(b.center - expected) < 0.036
                ]
                if len(fits) == 1:
                    shift = fits[0].center - expected
                    measured = float(-shift[2])
                    delta = np.zeros(3)
                    # Keep the reviewed vertical slip allowance. Only correct a measurable
                    # lateral error, so the vertical component cannot be compensated twice.
                    # Small apparent radial shifts include tilt about the gripped lip.
                    # Keep the 6 mm tracking reserve on constrained entries.
                    deadband = 0.006 if plan.entry_offset else 0.002
                    if deadband < np.linalg.norm(shift[:2]) < 0.009:
                        delta[:2] = -shift[:2]
                    plan = replace(plan, release=plan.release + delta)
                    bot.event("load", item="bowl", camera=camera, shift=shift, correction=delta)
                    break
            else:
                # At lift height the lower wall must be visible below the fingertips.
                local = frame.xyz.reshape(-1, 3) - expected
                wall = abs(np.linalg.norm(local[:, :2], axis=1) - item.radius) < 0.018
                count = int(np.sum(wall & (local[:, 2] < -0.021) & (local[:, 2] > -0.060)))
                bot.event("load", item="bowl", camera=camera, wall_points=count)
                if count < 30:
                    return None
            if self.lesson:
                height, reason = self.lesson.select(
                    measured, constrained=bool(plan.entry_offset), closing=bool(suffix)
                )
                release = plan.release + [0.0, 0.0, height - RIM_SLIP_M]
                bot.event(
                    "release_decision",
                    version=self.lesson.version,
                    measured_m=measured,
                    reason=reason,
                    chosen_m=height,
                    target=release,
                )
                plan = replace(plan, release=release)
            if Route.start(bot).extend([plan.transit, *plan.descent, plan.transit], plan.R) is None:
                return None
            return plan

        if not bowls.transfer(
            bot,
            self.frame,
            rim,
            target,
            facing=facing,
            entry_offset=offset,
            accept=after_grasp,
            on_lift=lifted,
        ):
            raise Blocked("rim transfer interrupted")

    def bind_bowl(self, near=None):
        candidates = vision.rims(self.frame)
        if near is not None:
            candidates = [r for r in candidates if np.linalg.norm(r.center[:2] - near[:2]) < 0.075]
        if len(candidates) != 1:
            raise Blocked("cannot bind unique bowl", ("observe_again",))
        return candidates[0]

    def bowl(self):
        bot = self.bot
        rim = self.bind_bowl()
        dest = self.goal.receiver
        if dest == "plate":
            plate = vision.find_plate(self.frame)
            if plate is None:
                raise Blocked("missing plate", ("observe_again",))
            self.rim_transfer(rim, plate + [0, 0, 0.006])
            self.refresh("plate release", clear=True)
            placed = self.bind_bowl(plate)
            self.check(
                "bowl on plate",
                bool(np.linalg.norm(placed.center[:2] - plate[:2]) < 0.05),
                observed=placed.center,
            )
            return

        roof = vision.cabinet(self.frame)
        level = dest.split("_")[0]
        bar = vision.rail(self.frame, roof, level) if roof is not None else None
        closed = vision.rail(self.frame, roof, "middle") if roof is not None else None
        if bar is None or closed is None:
            raise Blocked("drawer rails ambiguous", ("observe_again",))
        facing = 1 if roof[1] < 0 else -1
        opening = facing * (bar[1] - closed[1])
        if opening < 2 * rim.radius + 0.026:
            if facing != 1 or level != "top":
                raise Blocked("unsupported opening geometry")
            gap = drawer_sweep(rim, roof, bar, facing)
            park = gap < 0
            bot.event("access", margin_m=gap, park=bool(park), opening=opening)
            anchor = rim.center
            if park:
                anchor = bowls._park(self.frame, rim, bar)
                if anchor is None:
                    raise Blocked("no reachable regrasp site")
                self.rim_transfer(rim, anchor, reserve=820)
                self.refresh("temporary placement")
            bar = bowls._open_drawer(bot, roof, bar, level)
            if bar is None or not bot.move(bot.p, down(pi / 2)):
                raise Blocked("drawer pull unverified")
            self.refresh("drawer pulled")
            rim = self.bind_bowl(anchor)
            opening = facing * (bar[1] - closed[1])
        self.check("access", bool(opening >= 2 * rim.radius + 0.026), opening=opening)
        suffix = ()
        if facing < 0:
            target, offset = bowls._bottom_entry(bar, closed, roof, rim.radius)
        else:
            target, offset = bowls._drawer_target(bar, closed, roof, facing), 0.0
        if self.goal.close_after:
            if facing != -1:
                raise Blocked("unsupported closing direction")
            R = Rotation.from_euler("x", 33, degrees=True).as_matrix() @ down()
            suffix = ((bar + [0.014, -0.029, 0.15], R),)
        self.rim_transfer(
            rim, target, facing=facing, offset=offset, suffix=suffix, reserve=240 if suffix else 0
        )
        self.refresh("drawer release")
        if self.goal.close_after:
            # The closure skill observes the bowl again from the push approach before contact.
            if not bowls._close_drawer(bot, roof, bar, closed):
                raise Blocked("closure interrupted")
            # The access predicate was temporary. A successful close invalidates it.
            self.completed.pop("access")
            self.refresh("after withdrawal")
            end = vision.rail(self.frame, roof, level)
            self.check(
                "closed", None if end is None else bool(abs(end[1] - closed[1]) < 0.008), handle=end
            )
        else:
            placed = self.bind_bowl(target)
            end = vision.rail(self.frame, roof, level)
            inside = np.linalg.norm(placed.center[:2] - target[:2]) < 0.052
            self.check("inside", bool(inside), observed=placed.center)
            self.check(
                "open",
                None if end is None else bool((end[1] - closed[1]) * facing >= 0.14),
                handle=end,
            )

    def execute(self):
        if self.goal.receiver == "basket":
            self.basket()
        else:
            self.bowl()


def solve(bot, instruction, author):
    """One opening request and at most two fresh, bounded revisions. No reset or history."""
    frame = bot.observe()
    session = None
    reason = ""
    seen = set()
    alternatives = ()
    for turn in range(3):
        request = dict(
            instruction=instruction,
            remaining=bot.limit - bot.steps,
            reason=reason,
            completed=dict(session.completed) if session else {},
            turn=turn,
        )
        request["prompt"] = PROMPT
        if session:
            request["prompt"] = "Select one of these recovery calls: " + ", ".join(
                x + "()" for x in alternatives
            )
        text = author(request, session.frame if session else frame)
        bot.event("proposal", **request, code=text)
        try:
            if session is None:
                goal = compile_goal(text, instruction)
                session = Execution(bot, goal, frame)
                bot.event(
                    "program",
                    items=goal.items,
                    receiver=goal.receiver,
                    opening=goal.open_first,
                    closing=goal.close_after,
                    ordered=goal.ordered,
                )
                if goal.receiver != "basket":
                    bot.open(5)
            else:
                ops = list(literal_calls(text))
                if len(ops) != 1 or len(ops[0]) != 1 or ops[0][0] not in alternatives:
                    raise Blocked("invalid recovery request")
                # A second read at the same tick adds no evidence. Reobserve only
                # while the hand is empty and the current stage can be resumed.
                bot.hold(5)
                session.refresh("requested recovery")
            session.execute()
            bot.event("stop", completed=session.completed)
            return True
        except (InvalidProgram, Blocked) as exc:
            reason = str(exc)
            alternatives = getattr(exc, "alternatives", ())
            bot.event("blocked", reason=reason, options=alternatives)
            if session and session.completed and not session.occupied:
                return False
            if (session and not alternatives) or reason in seen:
                return False
            seen.add(reason)
    return False
