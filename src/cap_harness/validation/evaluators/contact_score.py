"""Three-valued scoring and stored evidence checks for contact settlement."""

from collections.abc import Mapping
from dataclasses import dataclass

SETTLEMENT_TICKS = 10


def conjunction(values):
    values = tuple(values)
    return False if False in values else None if None in values else True


def settlement_complete(settlement, ticks):
    return settlement.get("status") == "complete" and len(settlement.get("native_goal_trace", ())) == ticks


def settlement_stability(final, settlement, ticks):
    return conjunction((
        final, settlement.get("native_at_policy_stop"),
        *(row["goal"] for row in settlement.get("native_goal_trace", ())),
        True if settlement_complete(settlement, ticks) else None,
    ))


def contact_terminal(stable, preserve, releases, missing_steps):
    return conjunction((stable, preserve, *releases, None if missing_steps else True))


@dataclass(frozen=True)
class ContactScore:
    stable: bool | None
    terminal: bool | None


def _label(record, key):
    value = record.get(key)
    if value is not None and type(value) is not bool:
        raise ValueError(f"{key} is not a Boolean or null")
    return value


def _check_label(record, key, expected):
    if key in record and _label(record, key) is not expected:
        raise ValueError(f"{key}={record[key]!r} disagrees with recomputed {expected!r}")


def _mapping(record, key):
    value = record.get(key, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} is not an object")
    return value


def _roles(values, field):
    if not isinstance(values, (list, tuple, Mapping)) or any(not isinstance(role, str) for role in values):
        raise ValueError(f"{field} does not name valid roles")
    return set(values)


def score_contact_settlement(audit, *, strategy_steps=None, scoring_steps=None, declaration=None):
    """Recompute contact-settle-v1 from the recorded window and audit components."""
    stated_settlement = audit.get("settlement")
    # The historical offline scorer did not open a window for zero-action runs.
    settlement = {} if stated_settlement is None else _mapping(audit, "settlement")
    trace = settlement.get("native_goal_trace", [])
    if not isinstance(trace, list) or any(not isinstance(row, Mapping) for row in trace):
        raise ValueError("native_goal_trace is not a list of step records")
    for name, count in (("strategy_steps", strategy_steps), ("scoring_steps", scoring_steps)):
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError(f"{name} is not a nonnegative step count")
    steps = [row.get("step") for row in trace]
    if any(type(step) is not int or step < 1 for step in steps):
        raise ValueError("invalid settlement step")
    first_step = strategy_steps + 1 if strategy_steps is not None else (steps[0] if steps else 1)
    if steps != list(range(first_step, first_step + len(steps))):
        raise ValueError("settlement steps are not contiguous with policy stop")
    if "native_goal_trace" in settlement and scoring_steps is not None and len(steps) != scoring_steps:
        raise ValueError("settlement trace disagrees with recorded scoring step count")
    budget = settlement.get("budget")
    if budget is not None and (type(budget) is not int or budget != SETTLEMENT_TICKS):
        raise ValueError("incorrect contact settlement budget")
    if len(steps) > SETTLEMENT_TICKS:
        raise ValueError("too many contact settlement ticks")
    if ("native_goal_trace" in settlement and settlement.get("status") == "complete"
            and not settlement_complete(settlement, SETTLEMENT_TICKS)):
        raise ValueError("complete settlement lacks ten ticks")

    goals = [_label(row, "goal") for row in trace]
    if "first_success_step" in settlement:
        first_success = next((step for step, goal in zip(steps, goals) if goal is True), None)
        reported = settlement["first_success_step"]
        if reported != first_success or (reported is not None and type(reported) is not int):
            raise ValueError("settlement first_success_step disagrees with trace")
    final = _label(audit, "native_success")
    _label(settlement, "native_at_policy_stop")
    if goals and goals[-1] is not None and final is not None and goals[-1] is not final:
        raise ValueError("last settlement goal disagrees with final native goal")
    # Normalize missing per-step labels to Unknown.
    settlement = {**settlement, "native_goal_trace": [{"goal": goal} for goal in goals]}
    stable = settlement_stability(final, settlement, SETTLEMENT_TICKS)
    _check_label(audit, "stable", stable)

    requirements = _mapping(declaration or {}, "required")
    if declaration is not None and not {"released", "preserve_position"} <= requirements.keys():
        raise ValueError("contact declaration lacks explicit release or position obligations")
    required_releases = _roles(requirements.get("released", ()), "released")
    release_stop = _mapping(settlement, "released_at_policy_stop")
    release_final = _mapping(audit, "released_at_settlement_and_final")
    releases = []
    for role in release_stop.keys() | release_final.keys() | required_releases:
        at_stop, throughout = _label(release_stop, role), _label(release_final, role)
        if at_stop is False and throughout is True:
            raise ValueError(f"{role} was held at stop but recorded as released throughout")
        if role in required_releases or role in release_stop:
            releases.append(conjunction((at_stop, throughout)))
        else:
            releases.append(throughout)
    if "released_at_policy_stop" not in settlement or "released_at_settlement_and_final" not in audit:
        releases.append(None)

    required = _label(audit, "protection_required")
    protections = []
    for obligation, evidence in (
        ("preserve_position", "protected_relations"), ("preserve_tilt_rad", "protected_tilt"),
        ("preserve_joint_range", "protected_joints"),
    ):
        checks = _mapping(audit, evidence)
        roles = _roles(requirements.get(obligation, ()), obligation)
        protections.extend(_label(checks, role) for role in checks.keys() | roles)
    if protections:
        if required is False:
            raise ValueError("protection evidence contradicts protection_required")
        preserve = conjunction(protections)
    elif required is False:
        preserve = True
    else:
        preserve = None
    _check_label(audit, "episode_protected", preserve if protections else None)

    missing = audit.get("missing_observation_steps")
    if missing is not None and not isinstance(missing, list):
        raise ValueError("missing_observation_steps is not a list")
    terminal = contact_terminal(stable, preserve, releases, missing != [])
    _check_label(audit, "protocol_success", terminal)
    return ContactScore(stable=stable, terminal=terminal)
