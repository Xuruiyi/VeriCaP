"""Unified contact, load, release state machine and reusable safe unload/withdrawal."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from .kitchen_vision import Unresolved
from .motion import cartesian_path


class ContactPhase(str, Enum):
    """Distinct physical contact and load states. Commands never equal object outcomes."""

    EMPTY_HAND = "empty_hand"
    POSSIBLE_HOLD = "possible_hold"
    VERIFIED_HOLD = "verified_hold"
    CONTACT_ADVANCING = "contact_advancing"
    STALLED_OR_BLOCKED = "stalled_or_blocked"
    PENDING_UNLOAD = "pending_unload"
    OPEN_UNCONFIRMED = "open_unconfirmed"
    CONFIRMED_RELEASED = "confirmed_released"
    EVIDENCE_UNKNOWN = "evidence_unknown"


class InvalidContactTransition(RuntimeError):
    """Raised when attempting an unsafe contact transition (e.g., regrasp while hold unconfirmed)."""


@dataclass
class ContactStateMachine:
    """Tracks measured contact/load/release state across skills with strict safety guards."""

    phase: ContactPhase = ContactPhase.EMPTY_HAND
    target_role: str | None = None
    empty_opening: float | None = None
    loaded_opening: float | None = None
    stall_count: int = 0
    last_residual_m: float | None = None
    last_secondary_view: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def transition(
        self,
        new_phase: ContactPhase,
        *,
        step: int,
        reason: str = "",
        target_role: str | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> ContactPhase:
        ev = dict(evidence or {})
        prev = self.phase

        if new_phase is ContactPhase.CONFIRMED_RELEASED:
            if not (ev.get("open_verified") is True and ev.get("object_evidence") is True):
                raise InvalidContactTransition(
                    "cannot enter confirmed_released without both open_verified and object_evidence"
                )

        if new_phase is ContactPhase.VERIFIED_HOLD and (
            prev is not ContactPhase.POSSIBLE_HOLD or ev.get("object_evidence") is not True
        ):
            raise InvalidContactTransition("verified hold needs measured payload evidence")
        if prev in (ContactPhase.OPEN_UNCONFIRMED, ContactPhase.POSSIBLE_HOLD,
                    ContactPhase.VERIFIED_HOLD, ContactPhase.EVIDENCE_UNKNOWN) and new_phase in (
            ContactPhase.EMPTY_HAND, ContactPhase.CONTACT_ADVANCING, ContactPhase.POSSIBLE_HOLD
        ):
            raise InvalidContactTransition("unconfirmed load or release")
        if prev in (ContactPhase.STALLED_OR_BLOCKED, ContactPhase.PENDING_UNLOAD):
            if new_phase is ContactPhase.EMPTY_HAND and not (
                prev is ContactPhase.PENDING_UNLOAD and ev.get("retreated") is True
                and ev.get("reobserved") is True
            ):
                raise InvalidContactTransition("missing withdrawal evidence")
            if new_phase in (ContactPhase.CONTACT_ADVANCING, ContactPhase.POSSIBLE_HOLD):
                raise InvalidContactTransition("cannot resume contact before unload")

        self.phase = new_phase
        if target_role is not None:
            self.target_role = target_role
        elif new_phase in (ContactPhase.EMPTY_HAND, ContactPhase.CONFIRMED_RELEASED):
            self.target_role = None
        if new_phase is not ContactPhase.CONTACT_ADVANCING:
            self.stall_count = 0
            if new_phase is not ContactPhase.STALLED_OR_BLOCKED:
                self.last_residual_m = None
        self.history.append(
            {
                "step": int(step),
                "from": prev.value,
                "to": new_phase.value,
                "reason": reason,
                "role": self.target_role,
                "evidence": ev,
            }
        )
        return self.phase

    def record_progress(
        self,
        residual_m: float,
        *,
        step: int,
        min_progress_m: float = 0.00035,
        stall_limit: int = 2,
    ) -> bool:
        """Return True if progress stalled over consecutive checkpoints."""
        res = float(residual_m)
        if not np.isfinite(res):
            self.transition(ContactPhase.EVIDENCE_UNKNOWN, step=step, reason="nonfinite_residual")
            return True
        if self.last_residual_m is not None and (self.last_residual_m - res) < min_progress_m:
            self.stall_count += 1
        else:
            self.stall_count = 0
        self.last_residual_m = res
        if self.stall_count >= stall_limit:
            if self.phase is ContactPhase.CONTACT_ADVANCING:
                self.transition(
                    ContactPhase.STALLED_OR_BLOCKED,
                    step=step,
                    reason=f"progress_stalled:{self.stall_count}",
                    evidence={"residual_m": res},
                )
            return True
        return False

    def record_secondary_view(self, info: dict[str, Any]) -> None:
        """Store the actual secondary-view measurement so downstream decisions consume it."""
        self.last_secondary_view = dict(info)

    def blocks_blind_recovery(self) -> bool:
        return self.phase in (
            ContactPhase.POSSIBLE_HOLD,
            ContactPhase.VERIFIED_HOLD,
            ContactPhase.CONTACT_ADVANCING,
            ContactPhase.PENDING_UNLOAD,
            ContactPhase.OPEN_UNCONFIRMED,
            ContactPhase.STALLED_OR_BLOCKED,
            ContactPhase.EVIDENCE_UNKNOWN,
        )

    def can_regrasp(self) -> bool:
        return self.phase in (ContactPhase.EMPTY_HAND, ContactPhase.CONFIRMED_RELEASED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "target_role": self.target_role,
            "stall_count": self.stall_count,
            "blocks_blind_recovery": self.blocks_blind_recovery(),
            "can_regrasp": self.can_regrasp(),
            "last_secondary_view": self.last_secondary_view,
            "transitions": len(self.history),
        }


def safe_contact_unload(
    bot: Any,
    *,
    target: np.ndarray,
    localize_fn: Callable[[Any], Any],
    retreat_pose: np.ndarray,
    retreat_rotation: np.ndarray | None = None,
    confirm_view_fn: Callable[[Any, Any], dict[str, Any] | bool] | None = None,
    post_check_fn: Callable[[Any, Any], tuple[bool, dict[str, Any]]] | None = None,
    min_budget_ticks: int = 299,
    require_open_jaw: bool = True,
    require_downward_wrist: bool = True,
    max_contact_z: float | None = 0.05,
    state_machine: ContactStateMachine | None = None,
    event_name: str = "contact_unload",
    role: str = "contact_object",
    goto_fn: Callable[..., Any] | None = None,
    route_fn: Callable[..., bool] | None = None,
) -> dict[str, Any]:
    """Reusable safe stop -> relieve load -> localize -> secondary confirm -> retreat -> re-observe.

    Shared across independent contact surfaces (flat dish push and prismatic drawer rail push).
    Never equates a commanded open/stop with confirmed unloading or object stability.
    """
    sm = state_machine or ContactStateMachine(phase=ContactPhase.CONTACT_ADVANCING, target_role=role)
    step = int(getattr(bot, "steps", 0))
    width = float(getattr(bot, "width", float("nan")))
    grip = float(getattr(bot, "grip", float("nan")))
    p = np.asarray(getattr(bot, "p", ()), dtype=float)
    R = np.asarray(getattr(bot, "R", ()), dtype=float)
    rot_exit = R.copy() if retreat_rotation is None else np.asarray(retreat_rotation, dtype=float)
    remaining = int(getattr(bot, "limit", 0)) - step

    if sm.phase not in (ContactPhase.CONTACT_ADVANCING, ContactPhase.STALLED_OR_BLOCKED):
        raise Unresolved(f"{event_name} not in a push contact")
    if (
        post_check_fn is None or np.shape(retreat_pose) != (3,)
        or not np.isfinite(retreat_pose).all() or rot_exit.shape != (3, 3)
        or not np.isfinite(rot_exit).all()
        or getattr(bot, "release_unconfirmed", False) or getattr(bot, "release_pending", False)
        or (require_open_jaw and (grip != 1.0 or not 0.90 <= width <= 1.0))
        or remaining < min_budget_ticks
        or p.shape != (3,)
        or not np.isfinite(p).all()
        or R.shape != (3, 3)
        or not np.isfinite(R).all()
        or (require_downward_wrist and R[2, 2] > -0.9)
        or (max_contact_z is not None and not p[2] < max_contact_z)
    ):
        if sm.phase not in (ContactPhase.STALLED_OR_BLOCKED, ContactPhase.PENDING_UNLOAD):
            sm.transition(ContactPhase.STALLED_OR_BLOCKED, step=step, reason="unload_precondition_failed")
        raise Unresolved(f"{event_name} unavailable")

    sm.transition(ContactPhase.PENDING_UNLOAD, step=step, reason="servo_hold_unload", target_role=role)
    bot.hold(1)

    obj = localize_fn(bot)
    if obj is None:
        sm.transition(ContactPhase.EVIDENCE_UNKNOWN, step=int(bot.steps), reason="contact_not_localized")
        raise Unresolved(f"{event_name} contact not localized")

    confirmed = confirm_view_fn is None
    sec_info: dict[str, Any] = {"confirmed": None, "camera": None, "step": int(bot.steps)}
    if confirm_view_fn is not None:
        raw_confirm = confirm_view_fn(bot, obj)
        if isinstance(raw_confirm, dict):
            value = raw_confirm.get("confirmed")
            confirmed = (isinstance(value, (bool, np.bool_)) and bool(value)
                         and raw_confirm.get("step", bot.steps) == bot.steps)
            sec_info = {"step": int(bot.steps), **raw_confirm}
        else:
            confirmed = bool(raw_confirm)
            sec_info = {"confirmed": confirmed, "camera": "secondary", "step": int(bot.steps)}
        sm.record_secondary_view(sec_info)

    if hasattr(bot, "event"):
        bot.event(
            event_name,
            role=role,
            wrist_confirmed=confirmed and sec_info.get("camera") == "robot0_eye_in_hand",
            secondary_view=sec_info,
            residual=np.asarray(target, float) - p,
            contact_phase=sm.phase.value,
        )

    width_now = float(getattr(bot, "width", float("nan")))
    if require_open_jaw and not 0.90 <= width_now <= 1.0:
        sm.transition(ContactPhase.OPEN_UNCONFIRMED, step=int(bot.steps), reason="jaw_not_open")
        raise Unresolved(f"{event_name} withdrawal unavailable")

    if route_fn is not None:
        reachable = bool(route_fn(bot, [(retreat_pose, rot_exit)]))
    else:
        reachable = cartesian_path(p, R, bot.q, np.asarray(retreat_pose, float), rot_exit) is not None

    if not confirmed or not reachable:
        sm.transition(
            ContactPhase.EVIDENCE_UNKNOWN if not confirmed else ContactPhase.STALLED_OR_BLOCKED,
            step=int(bot.steps),
            reason="secondary_unconfirmed" if not confirmed else "retreat_unreachable",
        )
        raise Unresolved(f"{event_name} withdrawal unavailable")
    if callable(getattr(bot, "entry_clear", None)) and not bool(bot.entry_clear()):
        sm.transition(
            ContactPhase.STALLED_OR_BLOCKED,
            step=int(bot.steps),
            reason="retreat_interlock_blocked",
        )
        if hasattr(bot, "event"):
            bot.event(
                f"{event_name}_blocked",
                role=role,
                reason="retreat_interlock_blocked",
                contact_phase=sm.phase.value,
                can_regrasp=sm.can_regrasp(),
            )
        raise Unresolved(f"{event_name} retreat blocked by interlock")

    if goto_fn is not None:
        reached = goto_fn(bot, retreat_pose, rot_exit, 0.004)
        # goto raises on failure, whereas bowls._move reports False.
        if reached is not None and not reached:
            sm.transition(ContactPhase.STALLED_OR_BLOCKED, step=int(bot.steps), reason="retreat_motion_failed")
            raise Unresolved(f"{event_name} retreat failed")
    else:
        ok = bot.move(np.asarray(retreat_pose, float), rot_exit, speed=0.004)
        if not ok:
            sm.transition(ContactPhase.STALLED_OR_BLOCKED, step=int(bot.steps), reason="retreat_motion_failed")
            raise Unresolved(f"{event_name} retreat failed")
    bot.hold()

    post_ok, post_info = post_check_fn(bot, obj)
    if not post_ok or (require_open_jaw and not .90 <= float(bot.width) <= 1.):
        sm.transition(
            ContactPhase.EVIDENCE_UNKNOWN,
            step=int(bot.steps),
            reason="post_unload_displaced_or_unseen",
            evidence=post_info,
        )
        raise Unresolved(f"{event_name} object moved or unseen during withdrawal")

    sm.transition(
        ContactPhase.EMPTY_HAND,
        step=int(bot.steps),
        reason="unloaded_and_reobserved",
        evidence={"retreated": True, "reobserved": True, "open_verified": True if require_open_jaw else None},
    )
    return {
        "unloaded": True,
        "secondary_view": sec_info,
        "post_check": post_info,
        "contact_phase": sm.phase.value,
    }
