"""Public-state end grasp for thin boxes in the calibrated aperture range."""

from dataclasses import asdict

import numpy as np

from cap_harness.progress import bounded_reference
from cap_harness.vericap.libero40.motion import (
    BudgetReached,
    ReleaseUnconfirmed,
    Robot,
    check_open_for_retreat,
)

from ..libero40.motion import release_for_retreat
from . import thin_core as t
from .geometry import Route, _jaw_floor, package_footprint_half_extents, transfer_route
from .thin_core import scaled
from .transfer_evidence import transfer_sweep

CLOSURE = "CCCCCOCOOCCOOCOCCO"


class Controlled(Robot):
    pulse_index = None
    extended = False

    def begin_load(self):
        if self.release_unconfirmed or self.release_pending or self.pulse_index is not None:
            raise ReleaseUnconfirmed("ambiguous jaw state")
        if self.grip != 1.0 or not 0.9 <= self.width <= 1.0:
            raise ReleaseUnconfirmed("missing empty-opening measurement")
        self.empty_opening = self.width
        self.release_verified_at = -1
        self.pulse_index = 0

    def step(self, q, grip=None):
        if self.pulse_index is None or self.release_pending:
            return super().step(q, grip)
        if self.release_unconfirmed:
            raise ReleaseUnconfirmed("load unresolved")
        try:
            if grip is not None:
                raise ValueError("ambiguous simultaneous jaw commands")
            if self.steps >= self.limit:
                raise BudgetReached
            k = self.pulse_index
            pulse = CLOSURE[k] if k < len(CLOSURE) else "CO"[(k - len(CLOSURE)) % 2]
            q = np.asarray(q, float)
            if k >= len(CLOSURE):
                q = (
                    bounded_reference(self.q, q, 0.04 - 1.0e-14)
                    if self.extended
                    else scaled(self.q, q - self.q)
                )
            if not np.isfinite(q).all() or np.max(abs(q - self.q)) > (
                0.04 if self.extended else 0.0075
            ):
                raise ValueError("invalid load command")
            self.grip = float(pulse == "O")
            self.event("pulse_target", jaw=self.grip, target=q.copy(), phase=k)
            super().step(q)
            self.pulse_index = k + 1
        except BaseException:
            self.release_unconfirmed = True
            raise

    def open(self, n=16, *, settle=False):
        if self.pulse_index is None:
            return super().open(n, settle=settle)
        if settle:
            raise ReleaseUnconfirmed("unexpected opening mode under pulse control")
        if self.release_unconfirmed or self.release_pending:
            raise ReleaseUnconfirmed("load unresolved")
        loaded = self.width
        self.release_pending = True
        try:
            if self.pulse_index < len(CLOSURE):
                raise ReleaseUnconfirmed("incomplete squeeze")
            if n < 1 or self.limit - self.steps < n:
                raise BudgetReached
            self.last_open_step = self.steps + 1
            width = self._jaw(1.0, n)
            if not check_open_for_retreat(self, empty=self.empty_opening, loaded=loaded):
                raise ReleaseUnconfirmed("not open")
            self.release_verified_at = self.steps
            self.pulse_index = None
            return width
        finally:
            self.release_unconfirmed = self.release_verified_at != self.steps
            self.release_pending = False


def finish(bot, m, above, start):
    bot.phase = "brake"
    bot.hold(4)
    if bot.grip == 1.0:
        if bot.steps - start + 3 > 140 or bot.limit - bot.steps < 25:
            return "no extra brake budget"
        bot.step(bot._target.copy())
    if bot.grip != 0.0 or bot.steps - start + 2 > 140:
        return "phase or budget"
    bot.phase = "open"
    if not release_for_retreat(bot, empty=bot.empty_opening, ticks=18):
        return "release"
    bot.phase = "retreat"
    if not bot.move(above, m.r, speed=0.009):
        return "retreat"
    bot.phase = "settle"
    bot.hold(6)
    return "complete"


class Live(Controlled):
    phase = None
    thin_active = False

    def step(self, q, grip=None):
        if not self.thin_active:
            return super().step(q, grip)
        if self.release_verified_at >= 0 and grip == 0.0:
            raise ReleaseUnconfirmed("thin box already released")
        if not velocity_available(self):
            raise t.Unresolved("missing thin-box feedback")
        if self.pulse_index is None or self.release_pending:
            q = bounded_reference(self.q, q, 0.04 - 1.0e-14)
            if self.phase == "precursor":
                try:
                    t.check(self.profile, self.q, "above")
                except t.Unresolved:
                    pass
                else:
                    q = t.propose(self.profile, self.q, self.dq, "above")
        return super().step(q, grip)


def plan(bot, m, cloud, aim, above, rim, context, on_lift):
    frames = {}
    observer = bot._observe

    def observe(name):
        frames[name] = observer(name)
        return frames[name]

    bot._observe = observe
    try:
        verified = on_lift(m.guard.part, m.p, aim, above, m.r)
    finally:
        bot._observe = observer
    if verified is None:
        return None
    fit = context.carried_fit
    delta = fit.correction() if fit is not None else None
    bot.event("load_fit", readout=asdict(fit) if fit else None)
    if fit is None or delta is None or fit.offset is None or fit.camera not in frames:
        return None
    part = m.guard.part
    expected = bot.p + part.top - m.p
    pts = frames[fit.camera].xyz.reshape(-1, 3) - expected
    mask = np.all(abs(pts[:, :2]) < part.span / 2 + 0.012, axis=1)
    mask &= (
        (pts[:, 2] > -0.033)
        & (pts[:, 2] < 0.006)
        & (abs(pts[:, 0] + expected[0] - bot.p[0]) > 0.015)
    )
    if mask.sum() < 60:
        return None
    depth = max(-pts[mask, 2].min(), part.top[2] - m.guard.level)
    payload = np.r_[package_footprint_half_extents(part), depth + 0.00005 * 140 + 0.0015]
    payload[1] = max(payload[1], bot.width * 0.04)
    payload[:2] += 0.006 + abs(fit.offset[:2])
    offset = part.top - m.p + fit.offset
    for rise in (0.0, 0.008, 0.016, 0.024, 0.032, 0.040):
        target = aim + delta + [0.0, 0.0, rise]
        points = [above + delta, target, above + delta]
        margin = target[2] + offset[2] - payload[2] - fit.error_m - rim[2]
        sweep = transfer_sweep(
            cloud,
            bot.p,
            points[0],
            points[1],
            m.r,
            m.guard.capability.tool_envelope_m,
            payload=payload,
            offset=offset,
            error_m=fit.error_m,
        )
        route, reason = transfer_route(
            Route.start(bot, capability=m.guard.capability),
            points,
            m.r,
            sweep=sweep,
            remaining=bot.limit - bot.steps,
            overhead=30,
        )
        bot.event(
            "route",
            points=points,
            sweep=sweep,
            payload=payload,
            offset=offset,
            margin=margin,
            rise=rise,
            reason=reason,
            depth=depth,
            cost=route.ticks + 30 if route else None,
        )
        if margin > 0 and reason is None:
            return points
    return None


def run(bot, m, rim, aim, cloud, context, on_lift):
    bot.phase = "source"
    bot.profile = m
    top = max(0.218, rim[2] + 0.069, m.guard.part.top[2] + 0.078)
    if not bot.move(np.r_[m.p[:2], top], m.r):
        return "source"
    bot.phase = "precursor"
    if not bot.move(m.p + [0.0, 0.0, 0.037], m.r, speed=0.008, tol=0.0003):
        return "precursor"
    ctrl = t.Controller(m)

    class JointGate(t.Sequence):
        def observe(self, q):
            phase = self.phase
            out = super().observe(q)
            if phase in ("high", "transfer"):
                public = m.guard.check(bot.p, bot.R, m.high if phase == "high" else m.p, m.r)
                if not (public["residual_m"] <= 0.0003 if phase == "high" else public["allowed"]):
                    self.phase = phase
                    self.stable = 0
            return out

    ctrl.seq = JointGate(m)
    while True:
        action = ctrl.next(bot.q, bot.dq, bot.width, bot.limit - bot.steps)
        if action is None:
            break
        bot.phase = ctrl.phase
        if bot.phase == "closed" and bot.pulse_index is None:
            bot.begin_load()
        bot.step(action[0], None if bot.phase == "closed" else action[1])
        if bot.p[2] + _jaw_floor(bot.R) - m.guard.ceiling <= 1.0e-8:
            return "clearance"
        if bot.phase in ("high", "transfer", "closed"):
            result = m.guard.check(bot.p, bot.R, m.high if bot.phase == "high" else m.p, m.r)
            if result["angle_rad"] > 0.012 or result["residual_m"] > 0.0009:
                return "pose"
            if bot.phase != "high":
                near = m.p.copy()
                near[2] = np.clip(bot.p[2], m.p[2], m.high[2])
                if np.linalg.norm(bot.p - near) > 0.0003 or (
                    bot.phase == "closed" and not result["allowed"]
                ):
                    return "alignment"
    closed = bot.width
    bot.phase = "lift"
    if not bot.move(m.p + [0.0, 0.0, 0.05], m.r, speed=0.004):
        return "lift"
    if bot.width < closed * 0.60 or abs(bot.width * 0.08 - m.guard.part.span[1]) > 0.006:
        return "lift width"
    bot.extended = True
    bot.phase = "raise"
    if not bot.move(np.r_[m.p[:2], top], m.r, speed=0.008):
        return "raise"
    if bot.width < closed * 0.60 or abs(bot.width * 0.08 - m.guard.part.span[1]) > 0.006:
        return "raise width"
    start = bot.steps
    points = plan(bot, m, cloud, aim, np.r_[aim[:2], top], rim, context, on_lift)
    if points is None:
        return "route"
    bot.phase = "horizontal"
    if not bot.move(points[0], m.r, speed=0.007) or bot.width < closed * 0.60:
        return "horizontal"
    bot.phase = "lower"
    if not bot.move(points[1], m.r, speed=0.005, tol=0.0015):
        return "lower"
    return finish(bot, m, points[2], start)


def transport(context, choice, destination, cloud, profile, on_lift):
    bot = context.bot
    part = choice.part
    p, r, risk = choice.grasp
    if (
        not isinstance(bot, Live)
        or bot.pulse_index is not None
        or bot.release_unconfirmed
        or bot.limit - bot.steps < 22
        or bot.grip != 1.0
        or profile.guard.part is not part
        or not np.array_equal(profile.p, p)
        or not np.array_equal(profile.r, r)
        or not profile.guard.check(p, r, p, r)["allowed"]
        or not all(profile.guard.source_clear(cloud, x, r) for x in (profile.high, p))
    ):
        raise t.Unresolved("invalid thin-box transition")
    aim = destination + np.r_[p[:2] - part.top[:2], choice.landing]
    bot.thin_active = True
    bot.event("thin_box_entry", item=part.name, p=p, r=r, risk=risk, aim=aim)
    try:
        status = run(bot, profile, destination, aim, cloud, context, on_lift)
        bot.event("thin_box_end", status=status, steps=bot.steps)
        return status == "complete"
    finally:
        bot.phase = None
        bot.extended = False
        if bot.pulse_index is not None:
            bot.release_unconfirmed = True


def velocity_available(bot):
    # The adapter fills an absent velocity vector with zeros.
    return bot.dq.shape == (7,) and np.isfinite(bot.dq).all() and bool(np.any(bot.dq))


def matches(bot, plan, goals, parts, receiver, method):
    if (
        not isinstance(bot, Live)
        or bot.thin_active
        or not velocity_available(bot)
        or plan.is_recovery
        or method != "top"
        or receiver != "basket"
    ):
        return False
    if len(parts) != 1 or len(plan.goals) != 1 or tuple(goals) != plan.goals:
        return False
    goal = plan.goals[0]
    return (
        goal.verb == "place"
        and goal.relation == "in"
        and goal.condition is None
        and goal.lifetime == "final"
        and goal.target is not None
        and goal.target.label == "basket"
        and goal.subject.label == parts[0].name
        and parts[0].kind == "box"
    )


def adjust(bot, guard, original, cloud, profiles):
    chosen, profile = t.select(guard, original, cloud)
    if profile is not None:
        profiles[guard.part.name] = profile
        bot.event("thin_box_selection", item=guard.part.name, fallback=True, available=True)
    return chosen
