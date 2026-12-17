"""Offline evidence for the second familiar pilot. Never imported into the policy namespace."""

import json
from math import dist, isfinite
from pathlib import Path

from .learning import first_change, screening_keys, valid_successor, verdict

TRANSFER = {"libero_90-40": "entry_track", "libero_90-74": "book_on"}
DIAGNOSTICS = {"libero_90-28", "libero_90-8", "libero_90-63"}


def difficulty(name, geometry):
    def point(role):
        obj = geometry[role]
        if (
            obj["root_body"] != role + "_main"
            or len(obj["xyz"]) != 3
            or not all(map(isfinite, obj["xyz"]))
        ):
            raise ValueError("invalid object binding")
        return obj["xyz"]

    if name == "libero_90-8":
        return abs(point("akita_black_bowl_1")[0] - point("wooden_cabinet_1")[0])
    if name == "libero_90-28":
        top = geometry["white_cabinet_1"]
        if top["joint"] != "white_cabinet_1_top_level" or not isfinite(top["open_m"]):
            raise ValueError("invalid drawer joint")
        return top["open_m"]
    if name == "libero_90-40":
        return abs(point("chefmate_8_frypan_1")[0] - point("wooden_two_layer_shelf_1")[0])
    if name == "libero_90-63":
        return dist(point("akita_black_bowl_2")[:2], point("wooden_tray_1")[:2])
    raise ValueError("no stress metric")


def split_layouts(name, task, entries):
    keys = task["development"]
    if [e["seed"] for e in entries] != keys + task["validation"] or any(
        e["goal"] or e["duplicate_of_seed"] is not None for e in entries
    ):
        raise ValueError("reset order or eligibility changed")
    ordinary, stress = task["ordinary"], task["stress"]
    if len(keys) < ordinary + stress or set(keys) & set(task["validation"]):
        raise ValueError("invalid partition")
    reserve = entries[ordinary : len(keys)]
    ranked = (
        sorted(reserve, key=lambda e: (-difficulty(name, e["private_geometry"]), e["seed"]))
        if stress
        else []
    )
    screen = dict(ordinary=keys[:ordinary], stress=[e["seed"] for e in ranked[:stress]])
    screening_keys(task | {"screen": screen})
    return screen


def events(row):
    return json.loads((Path(row["native_run"]) / "source/vericap.json").read_text())["stages"]


def withdrawal(row):
    """Report actual horizontal exit and upward clearance, including a second approach."""
    log = events(row)
    moves = [x for x in log if x["event"] == "motion"]
    pushes = [x["step"] for x in log if x["event"] == "closure_recontact"]
    old = next((x for x in log if x["event"] == "closure_before_withdrawal"), None)
    if (
        old
        and old["following"]
        and any(
            m["start_step"] == old["step"] and m["target_m"][1] > moves[5]["target_m"][1]
            for m in moves[6:]
        )
    ):
        pushes.append(old["step"])
    samples = row["common"]["contact_samples"]
    goals = row["common"]["strategy_native_trace"]
    exited = (
        len(moves) >= 3
        and moves[-3]["target_m"][1] - moves[-2]["target_m"][1] > 0.079
        and abs(moves[-1]["target_m"][2] - moves[-2]["target_m"][2] - 0.15) < 1e-6
        and all(
            m["step"] > m["start_step"]
            and m["completion"] != "failed"
            and m["position_error_m"] <= limit
            and m["angular_error_rad"] <= 0.14
            for m, limit in zip(moves[-2:], (0.030, 0.033), strict=True)
        )
        and all(s["hand_drawer"] is False for s in samples[row["steps"] :])
    )
    return dict(
        exited=exited,
        pushes=pushes,
        already_closed=sum(goals[t] for t in pushes),
        closed_and_clear=exited and verdict(row) is True,
    )


def eligible_pair(old, new):
    if not valid_successor(old, new):
        return False
    if old["task"] == "libero_90-28":
        quality = withdrawal(new)
        return quality["exited"] and not quality["already_closed"]
    return True


def choose(task, pool):
    """Do not turn a safety hold, a diagnostic or a saturated tie into a replacement."""
    keys = screening_keys(task)
    baseline = task["arms"][0]
    if set(pool) != set(task["arms"]) or any(
        [x["seed"] for x in rs] != keys for rs in pool.values()
    ):
        raise ValueError("incomplete development matrix")
    n = task["ordinary"]
    gains = {}
    for arm in task["arms"][1:]:
        if arm in task["diagnostic"]:
            continue
        pairs = list(zip(pool[baseline], pool[arm], strict=True))
        if not all(eligible_pair(a, b) for a, b in pairs):
            continue
        saved = [int(not verdict(a) and verdict(b)) for a, b in pairs]
        if sum(saved):
            gains[arm] = [sum(saved[:n]), sum(saved[n:])]
    return dict(finalist=max(gains, key=gains.get, default=None), gains=gains)


def entry_effect(a, b):
    """Was the first limited action difference inside the matched entry request?"""
    if a["task"] == "libero_90-74":
        from .skill_evidence import compare_intervention

        result = compare_intervention(
            a, b, skill="route_joint", phase="entry", lineage="book-verifier"
        )
        return bool(result["attributable"])
    return segment_effect(a, b, "pan_entry")


def segment_effect(a, b, segment):
    """Match the first issued difference to the same request with tracking toggled."""
    fork = first_change(a, b)
    if fork["kind"] != "issued":
        return False
    requests = []
    for row, enabled in ((a, False), (b, True)):
        log = events(row)
        relevant = [
            e
            for e in log
            if e["event"] == "segment_request"
            and e["segment"] == segment
            and e["step"] < fork["tick"]
        ]
        if not relevant:
            return False
        req = relevant[-1]
        motion = next(
            (x for x in log if x["event"] == "motion" and x["start_step"] == req["step"]), None
        )
        if not motion or motion["step"] < fork["tick"] or req["track"] is not enabled:
            return False
        requests.append({k: v for k, v in req.items() if k != "track"})
    return requests[0] == requests[1]


def learn_pan_controls(pool, keys):
    """Fit two switches on exposed layouts. Keep interactions and counterexamples."""
    profiles = ("paired_00", "pan_grip", "entry_track", "pan_both")
    if not keys or len(keys) != len(set(keys)) or set(pool) != set(profiles):
        raise ValueError("need crossed grip and entry trajectories")
    for rows in pool.values():
        if [r["seed"] for r in rows] != keys or any(
            r["task"] != "libero_90-40" or verdict(r) is None for r in rows
        ):
            raise ValueError("incomplete training split")
    effects = {}
    for left, right, segment in (
        ("paired_00", "pan_grip", "pan_grip"),
        ("paired_00", "entry_track", "pan_entry"),
        ("pan_grip", "pan_both", "pan_entry"),
        ("entry_track", "pan_both", "pan_grip"),
    ):
        pairs = list(zip(pool[left], pool[right], strict=True))
        changes = [a["seed"] for a, b in pairs if segment_effect(a, b, segment)]
        gains = [a["seed"] for a, b in pairs if not verdict(a) and verdict(b)]
        losses = [a["seed"] for a, b in pairs if verdict(a) and not verdict(b)]
        effects[left + "->" + right] = dict(
            changes=changes,
            gains=gains,
            losses=losses,
            enabled=bool(gains)
            and set(gains) <= set(changes)
            and all(valid_successor(a, b) for a, b in pairs),
        )
    # Accept a joint change only when each addition preserves either starting point.
    accepted = [p for p in ("pan_grip", "entry_track") if effects["paired_00->" + p]["enabled"]]
    if all(v["enabled"] for v in effects.values()):
        accepted.append("pan_both")
    choice = max(accepted, key=lambda p: sum(verdict(r) for r in pool[p]), default="paired_00")
    return dict(training_keys=keys, effects=effects, choice=choice)


def learn_entry(old, new):
    if len(old) != len(new) or not old:
        raise ValueError("missing intervention")
    pairs = list(zip(old, new, strict=True))
    affected = [a["seed"] for a, b in pairs if entry_effect(a, b)]
    rescues = [
        a["seed"] for a, b in pairs if not verdict(a) and verdict(b) and a["seed"] in affected
    ]
    preserved = all(valid_successor(a, b) for a, b in pairs)
    return dict(
        enabled=bool(rescues) and preserved, affected=affected, rescues=rescues, preserved=preserved
    )


def transfer_switch(target, source, segment, pairs, *, expected):
    """Learn one phase on an independent task. Incomplete or harmful arms cannot enable it."""
    if target == source or not pairs or len(set(expected)) != len(expected):
        raise ValueError("distinct source task and registered keys required")
    changed, wins, losses = [], [], []
    for key, (old, new) in zip(expected[:len(pairs)], pairs, strict=True):
        if any((r["task"], r["seed"]) != (source, key) or verdict(r) is None for r in (old, new)):
            raise ValueError("unmatched training evidence")
        affected = (entry_effect(old, new) if segment == "entry"
                    else segment_effect(old, new, segment))
        if affected:
            changed.append(key)
        if not valid_successor(old, new):
            losses.append(key)
        if not verdict(old) and verdict(new):
            wins.append(key)
    complete = len(pairs) == len(expected)
    return dict(source=source, segment=segment, complete=complete, changed=changed,
                rescues=wins, vetoes=losses,
                enabled=complete and not losses and bool(wins) and set(wins) <= set(changed))
