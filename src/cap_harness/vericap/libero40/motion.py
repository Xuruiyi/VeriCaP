"""Closed-loop motion from calibrated Panda kinematics and public robot feedback.

The only environment operations are the two callbacks supplied to Robot. The
Panda chain and the fixed hand-to-grip transform are robot specifications.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from cap_harness.panda_tools import PANDA_HAND_TO_GRIP_M
from cap_harness.progress import bounded_reference

from .vision import Frame

# Fixed base transforms in the public Panda description (metres, radians).
_OFFSETS = np.array(
    [
        [0, 0, 0.333],
        [0, 0, 0],
        [0, -0.316, 0],
        [0.0825, 0, 0],
        [-0.0825, 0.384, 0],
        [0, 0, 0],
        [0.088, 0, 0],
    ]
)
_TWIST = np.array([0.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0])
_C = 1.0 - np.abs(_TWIST)
_HAND = Rotation.from_quat([0, 0, -0.383, 0.924]).as_matrix()
_LENGTH = 0.1065 + PANDA_HAND_TO_GRIP_M
LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]) + 0.015
HIGH = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]) - 0.015


def down(yaw=0.0):
    """Vertical approach. The public hand Y axis closes along the requested yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[s, -c, 0.0], [-c, -s, 0.0], [0.0, 0.0, -1.0]])


def link_transforms(q):
    """Joint origins and rotations of the public Panda chain in the base frame."""
    s, c = np.sin(q), np.cos(q)
    # Rx(link twist) @ Rz(joint), with the pre-joint translation in the parent.
    local = np.empty((7, 3, 3))
    local[:, 0, 0], local[:, 0, 1], local[:, 0, 2] = c, -s, 0.0
    local[:, 1, 0], local[:, 1, 1], local[:, 1, 2] = _C * s, _C * c, -_TWIST
    local[:, 2, 0], local[:, 2, 1], local[:, 2, 2] = _TWIST * s, _TWIST * c, _C
    rot = local.copy()
    for i in range(1, 7):
        rot[i] = rot[i - 1] @ local[i]
    xyz = _OFFSETS.copy()
    xyz[1:] = np.einsum("ijk,ik->ij", rot[:-1], _OFFSETS[1:])
    origins = np.cumsum(xyz, axis=0)
    return origins, rot


def kinematics(q):
    """TCP position, right_hand rotation and base-frame geometric Jacobian."""
    origins, rot = link_transforms(q)
    axes = rot[:, :, 2]
    position = origins[-1] + _LENGTH * axes[-1]
    jacobian = np.concatenate((np.cross(axes, position - origins), axes), axis=1).T
    return position, rot[-1] @ _HAND, jacobian


def _angle(R):
    return Rotation.from_matrix(R).as_rotvec()


def _solve(p, R, initial_q, iterations):
    q = np.clip(initial_q, LOW, HIGH)
    best, stale = np.inf, 0
    for _ in range(iterations):
        origin, orientation, J = kinematics(q)
        diff = p - origin
        axis = _angle(R @ orientation.T)
        error = np.dot(diff, diff) + 0.04 * np.dot(axis, axis)
        if error < 2.5e-9:
            return q
        if error < best * 0.9999:
            best, stale = error, 0
        else:
            stale += 1
            if stale >= 5:
                break
        motion = np.concatenate((diff, axis))
        # Resolve near a joint limit by freezing only axes that point outwards.
        for _ in range(4):
            dq = J.T @ np.linalg.solve(J @ J.T + np.eye(6) * 0.000036, motion)
            outward = ((q <= LOW + 0.0001) & (dq < 0.0)) | ((q >= HIGH - 0.0001) & (dq > 0.0))
            if not np.any(outward):
                break
            J[:, outward] = 0.0
        q = np.clip(q + dq * min(1.0, 0.25 / max(1e-8, np.max(np.abs(dq)))), LOW, HIGH)
    return None


def solve_ik(p, R, q, *, alternative=True):
    p, R, q = np.asarray(p, float), np.asarray(R, float), np.asarray(q, float)
    if p.shape != (3,) or R.shape != (3, 3) or q.shape != (7,):
        raise ValueError("expected XYZ, 3x3 hand orientation and 7 Panda joints")
    solution = _solve(p, R, q, 40)
    if solution is not None or not alternative:
        return solution
    # Same TCP, alternative elbow postures. Never silently change jaw direction.
    offset = np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    for sign in (1, -1):
        solution = _solve(p, R, q + sign * offset * 0.85, 50)
        if solution is not None:
            return solution
    return None


def cartesian_path(p0, R0, q0, p, R):
    """Preflight an entire Cartesian segment before issuing its first tick."""
    d = p - p0
    rotvec = _angle(R @ R0.T)
    n = max(1, math.ceil(np.linalg.norm(d) / 0.018), math.ceil(np.linalg.norm(rotvec) / 0.095))
    path = [q0]
    for t in np.linspace(1 / n, 1.0, n):
        goal_R = Rotation.from_rotvec(t * rotvec).as_matrix() @ R0
        q = solve_ik(p0 + d * t, goal_R, path[-1], alternative=False)
        if q is None or np.max(np.abs(q - path[-1])) > 0.52:
            return None
        path.append(q)
    return np.array(path)


def travel_budget(path, distance, speed):
    """Bound a segment by both its translational and its slowest joint travel.

    At 20 Hz the saturated Panda controller moved at most 7.9–8.1 mrad/tick
    in the initial free-space traces. Roll in place can dominate a short
    Cartesian move. Keep the original 180-tick allowance for shorter paths.
    """
    joint_ticks = np.max(np.abs(np.diff(path, axis=0)), axis=1) / 0.0075
    cart_ticks = distance / (speed * len(joint_ticks))
    nominal = float(np.maximum(joint_ticks, cart_ticks).sum())
    return max(180, math.ceil(1.15 * nominal) + 24)


class ReleaseUnconfirmed(RuntimeError):
    """Opening was commanded, but unloaded withdrawal is not justified."""


def _aperture(value):
    try:
        width = float(value)
    except (ValueError, TypeError):
        return None
    return width if np.isfinite(width) and 0. <= width <= 1. else None


def check_open_for_retreat(bot, *, empty, loaded):
    """Measure release against the current pinch, on the normalized Panda gripper."""
    empty, loaded, width = map(_aperture, (empty, loaded, getattr(bot, "width", None)))
    # 80 mm nominal span. Require both a return within 6 mm of the
    # empty opening and at least 4 mm enlargement over the payload.
    ok = bool(None not in (empty, loaded, width) and empty >= .90
              and width >= max(.90, empty - .075, loaded + .05))
    if hasattr(bot, "event"):
        bot.event("withdrawal_gate", open_verified=ok, width=width, empty=empty, loaded=loaded)
    return ok


def release_for_retreat(bot, *, empty, ticks=None, settle=False):
    """Shared release for transport primitives, including non-Robot adapters."""
    loaded = getattr(bot, "width", None)
    try:
        if settle:
            bot.open(ticks, settle=True)
        elif ticks is None:
            bot.open()
        else:
            bot.open(ticks)
    except ReleaseUnconfirmed:
        return False
    if (isinstance(bot, Robot) and bot.release_verified_at == bot.steps
            and bot.last_open_step > 0 and not bot.release_unconfirmed):
        return True
    if check_open_for_retreat(bot, empty=empty, loaded=loaded):
        return True
    bot.release_unconfirmed = True
    return False


class BudgetReached(Exception):
    """No more policy ticks may be issued."""


class Robot:
    """All policy-visible state is from the public proprioceptive and RGB-D interface."""

    def __init__(self, state, step, observe, emit, max_steps=2200):
        self._send = step
        self._observe = observe
        self._emit = emit
        self.steps = 0
        self.limit = max_steps
        self.grip = 1.0
        self.last_open_step = -1
        self.empty_opening = None
        self.release_pending = False
        self.release_unconfirmed = False
        self.release_verified_at = -1
        self.after_control = None
        self._update(state)
        self._target = self.q.copy()

    def _update(self, state):
        self.q = state.joint_positions["primary"].copy()
        self.dq = state.joint_velocities["primary"].copy()
        self.width = float(state.gripper_positions["primary"])
        pose = state.end_effector_poses["primary"].as_matrix()
        self.p, self.R = pose[:3, 3], pose[:3, :3]

    def event(self, name, **fields):
        self._emit({"event": name, "step": self.steps, **fields})

    def observe(self, camera="agentview") -> Frame:
        return self._observe(camera)

    def ik(self, p, R, q=None):
        return solve_ik(p, R, self.q if q is None else q)

    def step(self, q, grip=None):
        if self.release_unconfirmed:
            raise ReleaseUnconfirmed("previous release unresolved")
        if self.steps >= self.limit:
            raise BudgetReached
        if grip is not None:
            if grip not in (0.0, 1.0):
                raise ValueError("jaw command must be open or closed")
            if self.grip == 1.0 and grip == 0.0:
                self.empty_opening = self.width
                self.release_verified_at = -1
            if self.grip == 0.0 and grip == 1.0:
                self.last_open_step = self.steps + 1
            self.grip = float(grip)
        self._target = np.asarray(q, float).copy()
        self._update(self._send(self._target, self.grip))
        self.steps += 1
        if self.after_control is not None:
            self.after_control()

    def hold(self, n=8):
        reference = self.q.copy()
        for _ in range(n):
            self.step(reference)
        self.event("hold", ticks=n, p=self.p, width=self.width)

    def _jaw(self, grip, n, *, settle=False):
        if n < 1:
            raise ValueError("jaw pulses must be positive")
        reference = self.q.copy()
        loaded = self.width
        for _ in range(n):
            previous = self.width
            self.step(reference, grip)
        if settle:
            # Complete a still-moving opening in place. Never retry a failed
            # withdrawal check, move the wrist, or force a stalled finger.
            empty = _aperture(self.empty_opening)
            for _ in range(6):
                if (empty is None or empty < .90 or _aperture(loaded) is None
                        or not max(.90, loaded + .05) <= self.width < empty - .075
                        or not self.width > previous or self.steps >= self.limit):
                    break
                previous = self.width
                self.step(reference, grip)
                n += 1
        self.event("open" if grip else "close", width=self.width, p=self.p, ticks=n)
        return self.width

    def open(self, n=16, *, settle=False):
        if self.grip == 1.0:
            return self._jaw(1.0, n)
        before = self.width
        self.release_pending = True
        try:
            width = self._jaw(1.0, n, settle=settle)
            if not check_open_for_retreat(self, empty=self.empty_opening, loaded=before):
                raise ReleaseUnconfirmed("jaw did not reopen from measured load")
            self.release_verified_at = self.steps
            return width
        finally:
            self.release_unconfirmed = self.release_verified_at != self.steps
            self.release_pending = False

    def close(self, n=16):
        return self._jaw(0.0, n)

    def move(self, p, R=None, *, speed=0.012, tol=0.002, linear=True, max_steps=None):
        if speed <= 0 or tol <= 0 or (max_steps is not None and max_steps < 1):
            raise ValueError("bad motion bound")
        p = np.asarray(p, float)
        R = np.asarray(R, float) if R is not None else self.R.copy()
        start = self.steps
        if linear:
            path = cartesian_path(self.p, self.R, self.q, p, R)
        else:
            q = self.ik(p, R)
            path = None if q is None else np.array([self.q, q])
        if path is None:
            self.event("unreachable", p=self.p, target=p, R=R, linear=linear)
            return False
        # Pin progress to the measured joints. A slow or blocked payload cannot
        # advance the reference through subsequent waypoints on elapsed time alone.
        n = len(path) - 1
        delta = np.diff(path, axis=0)
        progress = 0.0
        length = np.linalg.norm(p - self.p)
        if max_steps is None:
            max_steps = travel_budget(path, length, speed)
        speed_cap = speed * 5.5 * n / max(length, 0.001)
        best, stale = np.inf, 0
        status = "limit"
        checkpoint = length
        for elapsed in range(max_steps):
            remaining = np.linalg.norm(p - self.p)
            angle = np.linalg.norm(_angle(R @ self.R.T))
            if remaining <= tol and angle <= 0.012:
                status = "arrived"
                break
            if elapsed and elapsed % 12 == 0:
                if (self.grip == 0. and remaining < .015 and angle < .012
                        and checkpoint - remaining < .00035):
                    status = "contact_stall"
                    break
                checkpoint = remaining
            dist = remaining + 0.13 * angle
            if dist < best - 0.00007:
                best, stale = dist, 0
            else:
                stale += 1
                if stale >= 17:
                    status = "stalled"
                    break
            i = min(int(progress), n - 1)
            for k in range(i, min(i + 3, n)):
                d = delta[k]
                t = np.dot(self.q - path[k], d) / max(np.dot(d, d), 1e-14)
                if t < 0:
                    break
                progress = max(progress, k + min(1.0, t))
                if t < 1.0:
                    break
            # Gain 1.25 accelerates final settling without a discontinuous endpoint.
            lead = min(n, progress + speed_cap)
            if linear:
                # Advancing to a distant joint endpoint distorts straight paths.
                d = delta[min(int(progress), n - 1)]
                lead = min(lead, progress + 0.050 / max(np.max(np.abs(d)), 1e-9))
            k = min(int(lead), n - 1)
            reference = path[k] + delta[k] * (lead - k)
            command = bounded_reference(self.q, self.q + 1.25 * (reference - self.q))
            self.step(np.clip(command, LOW, HIGH))
        self.event(
            "move",
            status=status,
            start=start,
            p=self.p,
            target=p,
            R=R,
            distance_m=float(np.linalg.norm(p - self.p)),
            expected_m=float(length),
            progress_m=float(length - np.linalg.norm(p - self.p)),
            error_xyz_m=p-self.p,
            angle_rad=float(np.linalg.norm(_angle(R @ self.R.T))),
            linear=linear,
            speed=speed,
            tol=tol,
            width=self.width,
            max_steps=max_steps,
        )
        return status == "arrived"
