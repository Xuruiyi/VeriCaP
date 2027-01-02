"""Calibrated Panda single-box geometry and feedback. No scene or simulator access."""

from dataclasses import dataclass
from math import atan2, cos, sin

import numpy as np
from scipy.spatial.transform import Rotation

from ..libero40.motion import HIGH, LOW, down, kinematics
from .geometry import _PAD, Unresolved, _jaw_floor, jaw_basis

WIDE, FINE, ANGLE = 0.00090, 0.00030, 0.012
EDGE, LID = 0.001, 0.0015


def bounds(span, height, offset, tilt=0.0):
    """Return the nominal necessary bounds and, for vertical grips, a closing interval."""
    width, short = span
    if not np.isfinite([width, short, height, offset, tilt]).all() or not (
        width > 2 * EDGE and 2 * EDGE < short < 0.080 and height > LID + 2 * EDGE
    ):
        return None
    align = down(np.pi / 2)
    rotation = Rotation.from_rotvec([0.0, tilt, 0.0]).as_matrix() @ align
    limit = height + _jaw_floor(rotation, tolerance=ANGLE)
    zmin, zmax = _PAD[:, 2].min(), _PAD[:, 2].max()
    mid = -(zmin + zmax) / 2
    radial = short / 2 + _PAD[:, 1].min()
    # At the nominal tilt both pad centres have the same projected height.
    necessary = EDGE + LID + FINE + mid * cos(tilt)
    report = dict(necessary=necessary, upper_open=limit - FINE, coarse_upper_open=limit - WIDE)
    if tilt or atan2(radial, mid) < ANGLE:
        return report
    # Exclude clipping by either side or the bottom at every closing depth.
    half = abs(_PAD[:, 0]).max()
    side = width / 2 - EDGE - abs(offset) - FINE - half - abs(zmin) * sin(ANGLE)
    bottom = height - EDGE - limit - zmax - np.hypot(half, radial) * sin(ANGLE)
    low = EDGE + LID + FINE + mid * cos(ANGLE) + radial * sin(ANGLE)
    report.update(side_margin=side, bottom_margin=bottom, lower=low)
    if min(side, bottom) > 0 and low < limit - FINE:
        close = (low + limit - FINE) / 2
        report.update(close=close, approach=close - (WIDE - FINE), margin=limit - FINE - close)
    return report


def select(guard, grasp, cloud):
    """Keep original solutions. Return a separate controller only for an empty depth interval."""
    old = guard.adjust(grasp, cloud)
    if old is not None or grasp is None:
        return old, None
    grip, axes, risk = grasp
    if abs(axes[2, 0]) > 0.08 or jaw_basis(axes) is None:
        return None, None
    part = guard.part
    top = part.top
    if (
        guard.level > guard.ceiling
        or not np.isfinite(np.r_[grip, axes.ravel(), top, guard.level]).all()
    ):
        return None, None
    # Offset end grip only. Leave half of the 6 mm aperture tolerance
    # for tracking error around the 40 mm pulse midpoint.
    if (
        guard.capability.envelope_source != "panda_calibrated"
        or guard.capability.gripper_span_m != 0.080
        or guard.capability.max_joint_step_rad != 0.0075
        or abs(part.span[1] - 0.040) > 0.003
        or abs(grip[0] - top[0]) <= 0.008
        or abs(grip[1] - top[1]) > FINE
    ):
        return None, None
    cert = bounds(part.span, top[2] - guard.ceiling, grip[0] - top[0])
    # 10 nm covers the XML versus rounded mesh displacement measured in v3.
    if not cert or cert.get("margin", 0) <= 1.0e-8 or cert["coarse_upper_open"] > 0.0025 + 0.0036:
        return None, None
    r = down(np.pi / 2)
    if axes[1, 1] > 0:
        r = r @ np.diag([-1.0, -1.0, 1.0])
    p = np.r_[grip[:2], top[2] - cert["close"]]
    servo = Correction(guard, p, r)
    if not guard.check(p, r, p, r)["allowed"] or not all(
        guard.source_clear(cloud, x, r) for x in (servo.high, p)
    ):
        return None, None
    return (p, r, risk), servo


@dataclass(frozen=True)
class Correction:
    """Pure kinematic model for the high, transfer and closing phases."""

    guard: object
    p: np.ndarray
    r: np.ndarray

    @property
    def high(self):
        """Open-jaw approach target."""
        return self.p + [0.0, 0.0, WIDE - FINE]

    def check(self, q, phase):
        """Check the measured state, including the local descent corridor."""
        if not np.isfinite(q).all() or np.any(q < LOW) or np.any(q > HIGH):
            raise Unresolved("joint limits")
        p, r, _ = kinematics(q)
        goal = self.high if phase == "high" else self.p
        if phase not in ("high", "transfer", "closed"):
            raise Unresolved("invalid phase")
        angle = Rotation.from_matrix(self.r @ r.T).magnitude()
        residual = np.linalg.norm(goal - p)
        gap = p[2] + _jaw_floor(r) - self.guard.ceiling
        if not (residual <= WIDE and angle <= ANGLE and gap > 1.0e-8):
            raise Unresolved("alignment envelope")
        if phase == "high":
            return dict(
                residual_m=residual, angle_rad=angle, clearance_m=gap, allowed=residual <= FINE
            )
        near = self.p.copy()
        near[2] = np.clip(p[2], self.p[2], self.high[2])
        if np.linalg.norm(p - near) > FINE:
            raise Unresolved("outside transfer corridor")
        result = self.guard.check(p, r, self.p, self.r)
        if phase == "closed" and not result["allowed"]:
            raise Unresolved("closure gate")
        return result


@dataclass
class Sequence:
    """Consume one measured posture per tick. Width and possession are external checks."""

    model: Correction
    phase: str = "high"
    stable: int = 0
    aligned: int = 0
    closed: int = 0

    def observe(self, q):
        """Advance on measured checks, never on the commanded target."""
        result = self.model.check(q, self.phase)
        if self.phase == "closed":
            self.closed += 1
            if self.closed == 18:
                self.phase = "done"
        else:
            self.aligned += 1
            self.stable = self.stable + 1 if result["allowed"] else 0
            if self.stable == 2:
                self.phase = "transfer" if self.phase == "high" else "closed"
                self.stable = 0
        return result


def scaled(q, delta):
    cap = 0.0075 - 8 * np.spacing(max(abs(LOW).max(), abs(HIGH).max()))
    return q + delta * min(1.0, cap / max(abs(delta).max(), 1.0e-12))


def solve(q, goal, axes):
    p, r, j = kinematics(q)
    err = np.r_[goal - p, Rotation.from_matrix(axes @ r.T).as_rotvec()]
    return j.T @ np.linalg.solve(j @ j.T + 1.0e-6 * np.eye(6), err)


def check(m, q, phase):
    if phase not in ("above", "descent"):
        return m.check(q, phase)
    p, r, _ = kinematics(q)
    goal = m.p + [0.0, 0.0, 0.037]
    if phase == "descent":
        goal[2] = np.clip(p[2], m.high[2], goal[2])
    angle = Rotation.from_matrix(m.r @ r.T).magnitude()
    gap = p[2] + _jaw_floor(r) - m.guard.ceiling
    error = np.linalg.norm(p - goal)
    if not (
        np.all((q >= LOW) & (q <= HIGH)) and angle <= 0.012 and gap > 1.0e-8 and error <= 0.0009
    ):
        raise Unresolved("approach corridor")
    return dict(residual_m=error, angle_rad=angle, clearance_m=gap, allowed=bool(error <= 0.0003))


def propose(m, q, v, phase):
    if not np.isfinite(v).all():
        raise Unresolved("velocity")
    check(m, q, phase)
    goal = dict(above=m.p + [0.0, 0.0, 0.037], high=m.high).get(phase, m.p)
    delta = solve(q, goal, m.r)
    delta = 3.2 * delta - 0.14 * v
    delta = scaled(q, delta) - q
    for scale in [*2.0 ** (-np.arange(9)), 0.0]:
        try:
            check(m, q + 0.5 * scale * delta, phase)
            target = q + scale * delta
            check(m, target, phase)
            return target
        except Unresolved:
            pass
    raise Unresolved("no safe reference")


def bounded(x, radius):
    return x * min(1.0, radius * 0.99 / max(np.linalg.norm(x), 1.0e-12))


class Carry:
    def __init__(self, m):
        self.m = m
        self.integral = np.zeros(6)
        self.entry = None

    def proposal(self, q, v, phase):
        m = self.m
        check(m, q, phase)
        p, r, j = kinematics(q)
        vel = j @ v
        anchor = m.high.copy() if phase in ("high", "descent") else m.p.copy()
        err = np.r_[anchor - p, Rotation.from_matrix(m.r @ r.T).as_rotvec()]
        if phase == "descent":
            err[2] = 0.0
            self.integral += err
            cmd = 3.2 * err + 0.25 * self.integral - 0.14 * vel
            cmd[2] = max(-0.003, 1.25 * (m.p[2] - p[2]))
        else:
            if self.entry is None:
                self.entry = min(-1.0e-5, vel[2])
            cmd = (
                3.2 * err
                - 0.14 * vel
                + 0.25 * self.integral * np.clip(vel[2] / self.entry, 0.0, 1.0)
            )
        if phase in ("descent", "transfer"):
            anchor[2] = (
                np.clip(p[2] + cmd[2], m.high[2], m.p[2] + 0.037)
                if phase == "descent"
                else np.clip(p[2] + cmd[2], m.p[2], m.high[2])
            )
        cmd[:3] = (
            anchor
            - p
            + bounded(p + cmd[:3] - anchor, 0.0009 if phase in ("descent", "high") else 0.0003)
        )
        raw = j.T @ np.linalg.solve(j @ j.T + 1.0e-6 * np.eye(6), cmd)
        delta = scaled(q, raw) - q
        for s in [*2.0 ** (-np.arange(9)), 0.0]:
            try:
                check(m, q + 0.5 * s * delta, phase)
                check(m, q + s * delta, phase)
                return q + s * delta
            except Unresolved:
                pass
        raise Unresolved("no safe reference")


def admit(m, q, v):
    if q.shape != (7,) or v.shape != (7,) or not np.isfinite(np.r_[q, v]).all():
        raise Unresolved("proprioception")
    for state in (q, q + 0.020 * v):
        check(m, state, "above")


class Controller:
    """Consume one observed posture per call. Return an absolute target or finish."""

    def __init__(self, profile):
        self.m = profile
        self.seq = Sequence(profile)
        self.path = Carry(profile)
        self.phase = "above"
        self.sent = 0

    def next(self, q, v, width, remaining):
        m = self.m
        if self.sent == 0:
            admit(m, q, v)
        if not np.isfinite(np.r_[q, v, width]).all() or not 0.0 <= width <= 1.0:
            raise Unresolved("box feedback")
        if self.phase in ("high", "transfer", "closed"):
            self.seq.observe(q)
            self.phase = self.seq.phase
        if self.phase == "done":
            if abs(width * m.guard.capability.gripper_span_m - m.guard.part.span[1]) > 0.006:
                raise Unresolved("unconfirmed box pinch")
            return None
        if (self.phase != "closed" or self.seq.closed == 0) and width < 0.9:
            raise Unresolved("box opening")
        p, _, j = kinematics(q)
        if self.phase == "above":
            above = check(m, q, self.phase)
            if (
                above["allowed"]
                and above["angle_rad"] <= 0.003
                and np.linalg.norm(j[:3] @ v) <= 0.001
                and np.linalg.norm(j[3:] @ v) <= 0.01
            ):
                self.phase = "descent"
        if self.phase == "descent" and np.linalg.norm(p - m.high) <= WIDE:
            self.phase = "high"
        if self.phase in ("above", "descent") and self.sent >= 180:
            raise Unresolved("approach budget")
        if self.phase in ("high", "transfer") and self.seq.aligned >= 12:
            raise Unresolved("alignment budget")
        need = 18 - self.seq.closed
        if self.phase != "closed":
            need += (2 if self.phase == "transfer" else 4) - self.seq.stable
            if self.phase in ("above", "descent"):
                need += 1
        if remaining < need:
            raise Unresolved("remaining box budget")
        target = (
            propose(m, q, v, self.phase)
            if self.phase == "above"
            else self.path.proposal(q, v, self.phase)
        )
        self.sent += 1
        return target, float(self.phase != "closed")
