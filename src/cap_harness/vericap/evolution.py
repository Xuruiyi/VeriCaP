"""Bounded whole-program search with distinct execution prefixes and independent holdout ballots."""

import json
from pathlib import Path

from cap_harness.call_trace import read_calls

from .course import ballots, frontier
from .learning import (
    _change,
    feedback,
    finalists,
    first_change,
    native_complete,
    read_control,
    verdict,
    viable,
)


def _signature(actions):
    """Mean issued control per channel and segment, independent of program text."""
    if not actions:
        return ()
    # Compare the same fractions of each trajectory even when its duration changes.
    blocks = min(12, len(actions))
    windows = [len(actions) * i // blocks for i in range(blocks + 1)]
    return tuple(
        tuple(
            round(sum(channel) / (end - begin), 5)
            for channel in zip(*actions[begin:end], strict=True)
        )
        for begin, end in zip(windows, windows[1:])
    )


def _same_motion(left, right):
    # Compare against the first representative instead of assigning hard bins at which
    # infinitesimal changes could manufacture a second strategy.
    return len(left) == len(right) and all(
        len(a) == len(b)
        and all(
            len(u) == len(v) and all(abs(x - y) <= 0.05 for x, y in zip(u, v, strict=True))
            for u, v in zip(a, b, strict=True)
        )
        for a, b in zip(left, right, strict=True)
    )


def _witnesses(root, steps):
    """Use measured public contact and anchored checks. Stalling alone never establishes a lift."""
    contact = False
    if (root / "trace/calls.jsonl").is_file() or (root / "trace/calls").is_dir():
        for name, payload in read_calls(root).items():
            if not name.endswith(("-close-gripper", "-set-gripper", "-set-grippers")):
                continue
            result = payload.get("output") or {}
            details = result.get("diagnostics", {})
            jaw = details.get("final_position")
            if (
                details.get("completion") == "contact_stall"
                and jaw is not None
                and 0.02 < jaw < 0.8
                and result.get("steps_executed", 0) > 0
            ):
                contact = True
    report = root / "source/vericap.json"
    checks = json.loads(report.read_text()).get("checks", []) if report.is_file() else []
    anchors = {}
    held = set()
    released = set()
    for check in checks:
        if check.get("verdict") is not True or not 0 <= check.get("step", -1) <= steps:
            continue
        item = (check.get("label"), check.get("camera"))
        if not all(item):
            continue
        if check["check"] == "anchor":
            anchors[item] = check.get("event_id")
            held.discard(item)
            released.discard(item)
        elif item in anchors and anchors[item] == check.get("anchor_event_id"):
            if check["check"] == "holding":
                held.add(item)
            elif check["check"] == "released" and item in held:
                released.add(item)
    return dict(contact=contact, held=sorted(held), released=sorted(released))


def public_branch(row, *, suffix_reserve, horizon):
    """Stages describe issued motion, contact, witnessed hold and witnessed release respectively."""
    steps = row.get("steps") or 0
    branch = dict(
        stage=0,
        margin=horizon - steps - suffix_reserve,
        behavior=(),
        reached=False,
        steps=steps,
        next_action=None,
        rewind=False,
    )
    if not native_complete(row) or not row.get("native_journal") or not row.get("native_run"):
        return branch
    root = Path(row["native_run"])
    actions, _ = read_control(row)
    result = json.loads((root / "source/program-result.json").read_text())
    calls = result.get("calls", [])
    motion = any(
        c.get("tool") in ("move_to_pose", "move_to_joints", "execute_trajectory")
        and (c.get("outputs_summary") or {}).get("steps_executed", steps) > 0
        for c in calls
    )
    observed = _witnesses(root, steps)
    stage = (
        4
        if observed["released"]
        else 3
        if observed["held"]
        else 2
        if observed["contact"]
        else int(motion)
    )
    suggestions = (
        None,
        "change approach and observe target alignment",
        "verify object motion during lift",
        "check the transport and receiving path",
        "check the target relation after withdrawal",
    )
    return branch | dict(
        stage=stage,
        behavior=_signature(actions),
        reached=bool(stage),
        next_action=suggestions[stage],
        observed=observed,
    )


def archives(pool, champion, *, horizon, suffix_reserve=250, width=2, cache=None):
    """Retain the whole reset vector. A lucky reset cannot stand in for an unreached one."""
    branches = []
    signatures = {}
    for name, rows in pool.items():
        if cache is not None and name in cache:
            samples = cache[name]
        else:
            samples = [
                public_branch(r, horizon=horizon, suffix_reserve=suffix_reserve) for r in rows
            ]
            if cache is not None:
                cache[name] = samples
        failed = [s for r, s in zip(rows, samples, strict=True) if verdict(r) is False]
        weakest = min(failed, key=lambda s: (s["stage"], s["margin"]), default=None)
        protected = bool(rows) and all(map(viable, rows))
        behavior = tuple(s["behavior"] for s in samples)
        measured = bool(samples) and all(behavior)
        duplicate = None
        if measured:
            behavior = next((b for b in signatures if _same_motion(b, behavior)), behavior)
            duplicate = signatures.get(behavior)
            signatures.setdefault(behavior, name)
        branches.append(
            dict(
                name=name,
                behavior=behavior,
                measured=measured,
                duplicate_of=duplicate,
                stage=weakest["stage"] if weakest else 0,
                stages=[s["stage"] for s in samples],
                witnesses=[s.get("observed") for s in samples],
                successes=[r["seed"] for r in rows if verdict(r) is True],
                protected=protected,
                steps=sum(s["steps"] for s in samples),
                margin=min((s["margin"] for s in failed), default=0),
                reached=protected and bool(failed) and all(s["reached"] for s in samples),
                next_action=weakest["next_action"] if weakest else None,
                rewind=False,
            )
        )
    return frontier(branches, champion, width), branches


def _proposals(propose, parents, hints, generation, width):
    """Allocate lane jobs before assigning their parents. Never request unused actor proposals."""
    if hasattr(propose, "propose_lane"):
        for i, lane in enumerate(propose.lanes[:width]):
            owner = parents[(i + generation - 1) % len(parents)]
            yield owner, lane, propose.propose_lane(owner, hints[owner.name], generation, lane)
        return
    # Compatibility for local, pre-computed iterators with unconstrained family names.
    seen = set()
    deferred = []
    for owner in parents[:width]:
        for child in propose(owner, hints[owner.name], generation):
            if child.family in seen:
                deferred.append((owner, child.family, child))
                continue
            seen.add(child.family)
            yield owner, child.family, child
            if len(parents) >= width:
                break
    yield from deferred


def search(
    parent,
    evaluate,
    propose,
    dev,
    validation,
    *,
    horizon,
    generations=2,
    width=2,
    validate_incumbent=True,
    record=lambda *_: None,
    observe=feedback,
):
    """Evaluate a committed population before exposing any validation outcomes."""
    if (
        not dev
        or not validation
        or len(set(dev)) != len(dev)
        or len(set(validation)) != len(validation)
        or set(dev) & set(validation)
        or min(width, generations, horizon) < 1
    ):
        raise ValueError("nonempty disjoint splits and a positive campaign budget are required")
    programs = {parent.name: parent}
    seen = {parent.code}
    pool = {parent.name: evaluate(parent, "development", dev)}
    score = ballots(pool, parent.name, dev)
    summaries = []
    cache = {}
    other = []
    for generation in range(1, generations + 1):
        # Even an inert draft may supply public diagnostics. It has no deployment privilege.
        champion = score["winner"] or parent.name
        if not pool[champion] or any(
            not native_complete(row) and row.get("status") != "zero_actions"
            for row in pool[champion]
        ):
            break
        names = [champion, *other]
        parents = [programs[n] for n in names]
        hints = {n: [observe(r) for r in pool[n]] for n in names}
        children = []
        attempts = []
        for owner, lane, child in _proposals(propose, parents, hints, generation, width):
            attempt = dict(parent=owner.name, family=lane, generation=generation, steps=0)
            attempts.append(attempt)
            if child is None:
                attempt["status"] = "no_submission"
                continue
            if child.parent != owner.name or not child.hypothesis.strip() or child.family != lane:
                raise ValueError("proposal does not identify its parent and intervention")
            if child.code in seen:
                attempt["status"] = "duplicate_source"
                continue
            if child.name in programs:
                raise ValueError("proposal name collision")
            seen.add(child.code)
            programs[child.name] = child
            rows = evaluate(child, "development", dev)
            pool[child.name] = rows
            changes = [
                _change(x, y, first_change) for x, y in zip(pool[owner.name], rows, strict=True)
            ]
            attempt.update(
                status="evaluated", name=child.name, steps=sum(r.get("steps") or 0 for r in rows)
            )
            children.append(
                dict(
                    name=child.name,
                    parent=owner.name,
                    family=lane,
                    changes=changes,
                    hypothesis=child.hypothesis,
                )
            )
            if len(children) == width:
                break
        score = ballots(pool, parent.name, dev)
        other, branches = archives(
            pool,
            score["winner"] or parent.name,
            horizon=horizon,
            width=max(1, width - 1),
            cache=cache,
        )
        if width == 1:
            other = []
        score["supply"]["distinct_executed"] = sum(
            b["measured"] and b["duplicate_of"] is None for b in branches
        )
        duplicates = {
            b["name"]: b["duplicate_of"] for b in branches if b["duplicate_of"] is not None
        }
        summary = dict(
            generation=generation,
            parents=names,
            children=children,
            attempts=attempts,
            duplicate_behaviors=duplicates,
            prospects=other,
            decision=score,
        )
        record("generation", summary)
        summaries.append(summary)
        if not children:
            break
    selected = finalists(score, parent.name)
    record("finalists", selected)
    if not selected or (len(selected) == 1 and not validate_incumbent):
        record("delivery", score)
        return programs.get(score["winner"]), summaries, score
    results = {n: evaluate(programs[n], "validation", validation) for n in selected}
    vote = ballots(results, parent.name, validation, allow_retain=parent.name in score["eligible"])
    record("validation", vote)
    return programs.get(vote["winner"]), summaries, vote
