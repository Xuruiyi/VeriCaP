"""Bounded relation solver using RGB-D, proprioception and the episode clock."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..libero40 import bowls, groceries
from ..libero40 import bowls_vision as vision
from ..libero40 import kitchen_oven as door
from ..libero40.kitchen import activate
from ..libero40.kitchen_common import turn
from ..libero40.kitchen_slide import plate_center, push_along_corridor
from ..libero40.kitchen_vision import Scene, Unresolved
from ..libero40.motion import down
from .capabilities import resolve_bot_capability
from .execution import Blocked, Execution
from .geometry import can_radius, drawer_sweep, lid_offset, pack
from .insertion import edge_insertion, handle_insertion
from .program import InvalidProgram, literal_calls
from .relations import (
    PROMPT,
    Fact,
    Plan,
    Reading,
    Relation,
    SceneState,
    compile_plan,
    public_request,
)


@dataclass
class Solver(Execution):
    goal: Plan
    fixtures: dict = field(default_factory=dict)
    scene: SceneState = field(default_factory=SceneState)

    def __post_init__(self):
        super().__post_init__()
        self.frame_step = self.bot.steps

    def refresh(self, reason, *, clear=False):
        super().refresh(reason, clear=clear)
        self.frame_step = self.bot.steps

    def measure(self, role, part, xyz, tolerance, camera="agentview", *, observed_at=None):
        tick = self.frame_step if observed_at is None else observed_at
        reading = Reading(part, tuple(xyz), tick, tolerance, camera=camera)
        self.scene.measure(role, reading)
        self.bot.event(
            "binding",
            role=role,
            observed_at=tick,
            **{k: v for k, v in asdict(reading).items() if k != "step"},
        )

    def verify(self, rel, verdict, **evidence):
        self.scene.facts[rel.key] = Fact(verdict, (rel.subject, rel.target), self.bot.steps)
        self.bot.event("relation", key=rel.key, fact=asdict(self.scene.facts[rel.key]))
        self.check(rel.key, verdict, **evidence)

    def cylinders(self, goals):
        bot = self.bot
        if self.occupied:
            self.refresh("plan next source")
        objects = groceries.detect(self.frame)
        receiver = goals[0].target
        basket = objects.get(receiver)
        if basket is None or any(g.subject not in objects for g in goals):
            bot.event("local_recovery", reason="unresolved source")
            bot.hold(3)
            self.refresh("retry before requesting help")
            objects = groceries.detect(self.frame)
            basket = objects.get(receiver)
            if basket is None or any(g.subject not in objects for g in goals):
                raise Blocked("unresolved source after rescan", ("rescan",))
        self.measure(receiver, "rim", basket.top, 0.006)
        parts = [objects[g.subject] for g in goals]
        for part in parts:
            self.measure(part.name, "cap", part.top, 0.006)
        cloud = groceries._obstacle_cloud(self.frame, bot.p, objects)
        choice = pack(
            bot, basket, parts, list(self.occupied.values()), cloud, ordered=self.goal.ordered
        )
        if choice is None:
            raise Blocked("no compatible packing and withdrawal")
        part = choice.part
        self.scene.invalidate(part.name, receiver)
        destination = basket.top + np.r_[choice.offset, 0.0]
        if not groceries._transport(
            bot,
            part,
            destination,
            choice.landing,
            cloud,
            grasp_plan=choice.grasp,
            on_lift=self.carry_can,
        ):
            raise Blocked("transfer interrupted")
        overhead = bot.observe("robot0_eye_in_hand")
        overhead_step = bot.steps
        self.refresh("release and withdraw", clear=True)
        objects = groceries.detect(self.frame)
        basket = objects.get(receiver)
        if basket is None:
            raise Blocked("lost rim")
        self.measure(receiver, "rim", basket.top, 0.006)
        self.occupied[part.name] = (choice.offset, can_radius(part))
        for rel in self.goal.goals:
            name = rel.subject
            if rel.target != receiver or name not in self.occupied:
                continue
            expected, radius = self.occupied[name]
            camera = "robot0_eye_in_hand"
            xy = lid_offset(overhead, basket, expected, radius)
            if xy is None:
                camera = "agentview"
                xy = lid_offset(self.frame, basket, expected, radius)
            outside = (
                name in objects and np.linalg.norm(objects[name].top[:2] - basket.top[:2]) > 0.12
            )
            self.verify(
                rel,
                None if xy is None else not bool(outside),
                expected=expected,
                measured=xy,
                camera=camera,
            )
            self.occupied[name] = (xy, radius)
            self.measure(
                name,
                "lid_xy",
                basket.top[:2] + xy,
                0.023,
                camera,
                observed_at=overhead_step if camera == "robot0_eye_in_hand" else self.frame_step,
            )
            bot.event("witness", relation=f"{name} in basket", verdict=True, measured=xy)

    def rails(self, target):
        roof = vision.cabinet(self.frame)
        level = target.split("_")[0]
        bar = vision.rail(self.frame, roof, level) if roof is not None else None
        closed = vision.rail(self.frame, roof, "middle") if roof is not None else None
        if bar is None or closed is None:
            raise Blocked("ambiguous rails")
        self.measure(target, "rail", bar, 0.008)
        return roof, bar, closed, 1 if roof[1] < 0 else -1

    def pull(self, rel):
        bot = self.bot
        roof, bar, closed, facing = self.rails(rel.subject)
        rim = self.bind_bowl()
        self.measure("bowl", "rim", rim.center, 0.01)
        opening = facing * (bar[1] - closed[1])
        required = 2 * rim.radius + 0.026
        if opening < required:
            gap = drawer_sweep(rim, roof, bar, facing) - self.goal.clearance_m
            bot.event("access", margin_m=gap, park=bool(gap < 0), opening=opening)
            if facing != 1:
                raise Blocked("unsupported pull direction")
            anchor = rim.center
            if gap < 0:
                anchor = bowls._park(self.frame, rim, bar)
                if anchor is None:
                    raise Blocked("no reachable regrasp")
                bot.event("recovery", parent=rel.key, reason="swept corridor", temporary=anchor)
                self.scene.invalidate("bowl")
                self.rim_transfer(rim, anchor, reserve=820)
                self.refresh("temporary placement")
            bar = bowls._open_drawer(bot, roof, bar, rel.subject.split("_")[0])
            if bar is None or not bot.move(bot.p, down(np.pi / 2)):
                raise Blocked("unconfirmed pull")
            self.refresh("drawer pulled")
            rim = self.bind_bowl(anchor)
            self.measure("bowl", "rim", rim.center, 0.01)
            opening = facing * (bar[1] - closed[1])
        self.fixtures[rel.subject] = (roof, bar, closed, facing)
        self.verify(rel, bool(opening >= required), opening=opening)

    def place_rim(self, rel, close):
        rim = self.bind_bowl()
        self.measure(rel.subject, "rim", rim.center, 0.01)
        self.scene.invalidate(rel.subject)
        if rel.target == "plate":
            plate = vision.find_plate(self.frame)
            if plate is None:
                raise Blocked("missing support")
            self.measure(rel.target, "support", plate, 0.01)
            self.rim_transfer(rim, plate + [0, 0, 0.006])
            self.refresh("release", clear=True)
            target = plate
        else:
            if rel.target not in self.fixtures:
                self.fixtures[rel.target] = self.rails(rel.target)
            roof, bar, closed, facing = self.fixtures[rel.target]
            opening = facing * (bar[1] - closed[1])
            access = Relation("open", rel.target, "access", "temporary" if close else "maintain")
            self.verify(access, bool(opening >= 2 * rim.radius + 0.026), opening=opening)
            if facing < 0:
                target, offset = bowls._bottom_entry(bar, closed, roof, rim.radius)
            else:
                target, offset = bowls._drawer_target(bar, closed, roof, facing), 0.0
            suffix = ()
            if close:
                if facing != -1:
                    raise Blocked("unsupported push direction")
                suffix = ((bar + [0.014, -0.029, 0.15], turn("x", 33.0) @ down()),)
            self.rim_transfer(
                rim,
                target,
                facing=facing,
                offset=offset,
                suffix=suffix,
                reserve=240 if close else 0,
            )
            self.refresh("drawer release")
            if close:
                # The push approach is the first unobstructed view. Stop there to
                # verify the placement before allowing contact with the rail.
                p, R = suffix[0]
                if not bowls._move(self.bot, p, R):
                    raise Blocked("approach failed")
                self.refresh("pre-contact")
            else:
                end = vision.rail(self.frame, roof, rel.target.split("_")[0])
                self.verify(
                    access,
                    None if end is None else bool(facing * (end[1] - closed[1]) >= 0.14),
                    handle=end,
                )
        placed = self.bind_bowl(target)
        self.measure(rel.subject, "rim", placed.center, 0.01)
        self.verify(
            rel,
            bool(np.linalg.norm(placed.center[:2] - target[:2]) < 0.052),
            observed=placed.center,
        )

    def close(self, rel):
        bot = self.bot
        fixture = self.fixtures[rel.subject]
        if isinstance(fixture, door.Oven):
            door.close_door(bot, fixture)
            self.refresh("withdraw from door")
            seen = Scene(self.frame)
            dx, dy = seen.x - fixture.hinge[0], seen.y - fixture.hinge[1]
            edge = (
                (dx > 0.10)
                & (dx < 0.23)
                & (abs(dy) < 0.035)
                & (seen.h > 0.07)
                & (seen.h < 0.22)
                & (seen.red < 100)
            )
            self.verify(rel, bool(edge.sum() > 80), edge_points=int(edge.sum()))
            return
        roof, bar, closed, _ = fixture
        key = Relation("open", rel.subject, "access").key
        self.scene.facts.pop(key, None)
        self.completed.pop(key, None)
        bot.event("retire", relation=key)
        if not bowls._close_drawer(bot, roof, bar, closed, at_approach=True):
            raise Blocked("closure interrupted")
        self.refresh("after withdrawal")
        end = vision.rail(self.frame, roof, rel.subject.split("_")[0])
        self.verify(rel, None if end is None else bool(abs(end[1] - closed[1]) < 0.008), handle=end)

    def insert(self, rel, close):
        bot = self.bot
        scene = Scene(self.frame)
        if rel.target == "back_compartment":
            move = edge_insertion(scene)
        else:
            oven = door.measure_oven(scene)
            angle = door.door_angle(scene, oven)
            if angle > -2.0:
                door.sweep_door(bot, oven, angle, opening=True)
            move = handle_insertion(scene, oven)
        self.measure(rel.subject, move.part, move.pick, 0.008)
        self.measure(rel.target, "entry", move.entry, 0.01)
        self.fixtures[rel.target] = move.fixture
        move.predict(bot, 600 if close else 0)
        self.scene.invalidate(rel.subject)
        move.execute(bot)
        self.verify(rel, move.observe_effect(bot))
        if close and move.part == "handle":
            door.raise_handle(bot, move.fixture, move.release, move.final)
        self.refresh("after insertion")

    def contact(self, rel):
        bot = self.bot
        scene = Scene(self.frame)
        if rel.verb == "push":
            plates = scene.plates()
            if len(plates) != 1:
                raise Blocked("unbound plate")
            start = plates[0].xy
            goal = push_along_corridor(bot, scene)
            end = plate_center(bot)
            delta = end - start
            self.verify(
                rel,
                bool(delta @ (goal - start) > 0 and np.linalg.norm(end - goal) < 0.06),
                displacement=delta,
                residual=end - goal,
            )
        else:
            stove = scene.stove()
            self.measure(rel.subject, "dial", stove.dial, 0.01)
            activate(bot, stove)
            seen = Scene(bot.observe())
            final = seen.stove()
            angle = (final.yaw - stove.yaw + np.pi / 2) % np.pi - np.pi / 2
            self.verify(rel, bool(angle > 0.3 and seen.lit(stove.burner)), angle_rad=angle)
        self.refresh("contact result")

    def advance(self, pending):
        rel = pending[0]
        close = any(g.verb == "close" and g.subject == rel.target for g in pending)
        cap = resolve_bot_capability(self.bot)
        if self.bot.limit - self.bot.steps < 50 or not cap.has_gripper:
            raise Blocked("insufficient budget or capability")
        if rel.verb == "open":
            execute, args = self.pull, (rel,)
            requirements, propose, check = (
                "rail and swept corridor",
                "pull or park and regrasp",
                "rail displacement",
            )
        elif rel.verb == "close":
            execute, args = self.close, (rel,)
            requirements, propose, check = (
                "placed and withdrawn",
                "rail stroke or door arc",
                "closed edge",
            )
        elif rel.verb in ("push", "rotate"):
            execute, args = self.contact, (rel,)
            requirements, propose, check = (
                "visible contact part",
                "corridor or dial arc",
                "displacement or rotation and light",
            )
        elif rel.target == "basket":
            group = [g for g in pending if g.target == rel.target]
            execute, args = self.cylinders, (group,)
            requirements, propose, check = (
                "visible cylinders and rim",
                "packing and vertical transfer",
                "lid and vacated source",
            )
        elif rel.target in ("plate", "top_drawer", "bottom_drawer"):
            execute, args = self.place_rim, (rel, close)
            requirements, propose, check = (
                "rim and exposed support",
                "rim grips, entry and exit",
                "remeasured rim on support",
            )
        elif rel.target in ("back_compartment", "microwave"):
            execute, args = self.insert, (rel, close)
            requirements, propose, check = (
                "edge or handle and aperture",
                "guided insertion and retreat",
                "slot fill or exposed handle",
            )
        else:
            raise Blocked("unsupported geometry")
        self.bot.event(
            "skill",
            requires=requirements,
            propose=propose,
            predict=[g.key for g in group] if rel.target == "basket" else [rel.key],
            execute=execute.__name__,
            check=check,
            successors=[g.key for g in pending[1:]],
            reserve_closure=close,
            remaining=self.bot.limit - self.bot.steps,
        )
        execute(*args)

    def execute(self):
        for _ in self.goal.goals:
            pending = self.goal.pending(self.scene)
            if not pending:
                break
            self.advance(pending)
        if self.goal.pending(self.scene):
            raise Blocked("unresolved goal")


def solve(bot, instruction, author, *, lesson=None):
    frame = bot.observe()
    session = None
    reason = ""
    seen = set()
    for turn_id in range(3):
        prompt = (
            PROMPT
            if session is None
            else 'Continue only with rescan("base","N"), N=5 or 10 hold ticks. Preserve completed placements.'
        )
        request = public_request(
            instruction, bot, turn_id, session.completed if session else {}, reason, prompt
        )
        code = author(request, session.frame if session else frame)
        bot.event("proposal", **request, code=code)
        try:
            if session is None:
                plan = compile_plan(code, instruction)
                bot.event("program", **asdict(plan))
                session = Solver(bot, plan, frame, lesson=lesson)
                if plan.goals[0].target != "basket":
                    bot.open(5)
            else:
                calls = list(literal_calls(code))
                if len(calls) != 1 or calls[0] not in (
                    ("rescan", "base", "5"),
                    ("rescan", "base", "10"),
                ):
                    raise Blocked("invalid resumption")
                ticks = int(calls[0][2])
                if bot.limit - bot.steps < ticks + 50:
                    raise Blocked("insufficient rescan budget")
                bot.hold(ticks)
                session.refresh("model rescan")
            session.execute()
            bot.event("stop", completed=session.completed)
            return True
        except (InvalidProgram, Blocked, Unresolved) as exc:
            reason = str(exc)
            bot.event("blocked", reason=reason)
            if reason in seen or (session and not getattr(exc, "alternatives", ())):
                return False
            seen.add(reason)
    return False
