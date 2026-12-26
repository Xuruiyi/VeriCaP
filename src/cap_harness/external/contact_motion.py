"""Independent evidence of directional contact and ordered drawer operations."""

from __future__ import annotations

import numpy as np


def _complete(rows, expected):
    if (type(expected) is not int or expected < 11 or len(rows) != expected or
            any(type(r["step"]) is not int or r["step"] != i for i, r in enumerate(rows, 1))):
        raise ValueError("missing, repeated or incomplete control rows")
    for r in rows:
        if (type(r["loaded"]) is not bool or not isinstance(r["touching"], list)
                or not np.isfinite([r["red"], r["tcp"]]).all()
                or not np.isfinite(list(r["loads"].values())).all()):
            raise ValueError("missing physical evidence")
        if (("giver" not in r["touching"] and (r["loaded"] or r["loads"]["giver"] != 0.))
                or (r["loaded"] and r["loads"]["giver"] < .5)):
            raise ValueError("contradictory gripper contact or load")


def co_motion(contacts, object_along, tcp_along, *, minimum=.001):
    """Find a continuous contact run with concurrent positive projected motion."""
    if not len(contacts) == len(object_along) == len(tcp_along):
        raise ValueError("inconsistent lengths")
    if not np.isfinite([object_along, tcp_along]).all():
        raise ValueError("nonfinite displacement")
    streak = 0.
    for i in range(1, len(contacts)):
        step = min(object_along[i] - object_along[i - 1], tcp_along[i] - tcp_along[i - 1])
        if not (contacts[i - 1] and contacts[i] and step > 0):
            streak = 0.
            continue
        streak += step
        if streak > minimum:
            return i
    return None


def directional_push(rows, *, start, target, expected, blocked=False):
    _complete(rows, expected)
    direction = np.subtract(target[:2], start[:2])
    if not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-6:
        raise ValueError("missing direction")
    direction = direction / np.linalg.norm(direction)
    when = co_motion(["giver" in r["touching"] and not r["loaded"] for r in rows],
                     [r["red"][:2] @ direction for r in rows], [r["tcp"][:2] @ direction for r in rows])
    tail = rows[-10:]
    if blocked:
        terminal = all(np.linalg.norm(np.subtract(r["red"][:2], target[:2])) >= .055
                       and r["tcp"][2] < .075 for r in tail)
    else:
        terminal = all(np.linalg.norm(np.subtract(r["red"][:2], target[:2])) < .055
                       and r["tcp"][2] > .08 and r["loads"]["table"] >= .5
                       and "table" in r["touching"] and "giver" not in r["touching"] for r in tail)
    return dict(passed=when is not None and terminal, terminal=terminal,
                first_motion=None if when is None else rows[when]["step"])


def drawer_sequence(rows, *, expected):
    _complete(rows, expected)
    for r in rows:
        if (type(r["drawer_contact"]) is not bool or not np.isfinite(r["slide"])
                or ("tray" not in r["touching"] and r["loads"]["tray"] != 0.)):
            raise ValueError("missing handle or tray evidence")

    def first(test):
        return next((i for i, r in enumerate(rows) if test(r)), None)

    def travel(section, sign):
        index = co_motion([r["drawer_contact"] for r in section],
                          [sign * r["slide"] for r in section],
                          [-sign * r["tcp"][1] for r in section])
        return section[index]["step"] if index is not None else None

    def supported(row):
        return ("giver" not in row["touching"] and "tray" in row["touching"]
                and row["loads"]["tray"] >= .5 and abs(row["red"][0] - .05) < .048
                and abs(row["red"][1] - (.06 - row["slide"])) < .044)

    opened = first(lambda r: r["slide"] >= .06)
    lifted = first(lambda r: r["loaded"] and r["red"][2] >= .08)
    placed = first(supported)
    closing = next((i for i, r in enumerate(rows) if placed is not None and i > placed
                    and abs(r["slide"]) <= .025), None)
    pull = travel(rows[:opened + 1], 1) if opened is not None else None
    push = travel(rows[placed:closing + 1], -1) if closing is not None else None
    order = (None not in (opened, lifted, placed, closing) and opened < lifted < placed < closing
             and all(r["slide"] >= .06 for r in rows[opened:placed + 1]))
    retained = placed is not None and all(supported(r) for r in rows[placed:])
    settled = all(abs(r["slide"]) <= .025 and not r["drawer_contact"] and supported(r) for r in rows[-10:])
    return dict(passed=order and retained and settled and pull is not None and push is not None,
                order=order, retained=retained, settled=settled, pull=pull, push=push,
                opened=None if opened is None else opened + 1, lifted=None if lifted is None else lifted + 1,
                placed=None if placed is None else placed + 1, closed=None if closing is None else closing + 1)
