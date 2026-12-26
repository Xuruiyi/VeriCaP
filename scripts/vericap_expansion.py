"""Stage-host adapter for a single 5C window. No direct policy or author launcher.

The caller holds the authorized panel, ledger and candidate lock. Its review checks
those bindings, journal location and attempt ledger (including unresolved requests).
begin_window verifies prior releases and returns {(prefix, reason), ...} for this
prefix or raises on rejection. run_slot accepts one registered row. receipt is a read-only
independent reconstruction, returning Completion or None for an unsettled slot.
Only the host can authorize and perform replay_only on an existing reservation.
"""

from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path

from cap_harness.vericap.programs.author_settings import author_settings
from cap_harness.vericap.programs.expansion import (
    MAX_ATTEMPTS,
    Completion,
    check_receipt,
    content_id,
    extend_prefix,
    roll_window,
    validate_plan,
    window_report,
)


def registration(rows, *, version, candidate, accepted_version, accepted_candidate):
    """Validate ordered rows already allocated by the development preflight."""
    plan = dict(
        stage="5C-development-only",
        version=version,
        accepted_version=accepted_version,
        candidate=candidate,
        accepted_candidate=accepted_candidate,
        planner="v5-astra",
        channel="codex_subscription",
        author_settings=author_settings("v5-astra", qualification=True),
        budget=dict(model_attempts_max=MAX_ATTEMPTS),
        rows=rows,
    )
    validate_plan(plan)
    return plan


def _line(event):
    return (
        json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _read(stream, plan):
    history, ids = [], set()
    releases = []
    held = review = None
    rows = plan["rows"]
    prefix = content_id(plan)
    barrier = False
    model_count = 0
    stream.seek(0)
    for n, raw in enumerate(stream):
        record = json.loads(raw)
        if raw != _line(record):
            raise ValueError("partial or non-canonical journal line")
        event = record.pop("event")
        i = len(history)
        if n == 0:
            if event != "registered" or record != {"plan": prefix}:
                raise ValueError("journal registration changed")
        elif event == "reserved":
            if held or barrier or i == len(rows):
                raise ValueError("unexpected reservation")
            expected = dict(version=plan["version"], slot=rows[i]["slot"])
            if review and review["pause"]:
                expected["release"] = dict(prefix=prefix, reasons=review["pause"])
            if record != expected:
                raise ValueError("registration or pause release changed")
            if "release" in record:
                releases.extend((prefix, reason) for reason in record["release"]["reasons"])
            held = record["slot"]
            review = None
        elif event == "terminal":
            if not held:
                raise ValueError("unreserved terminal")
            for field in ("alerts", "request_ids"):
                if not isinstance(record[field], list):
                    raise ValueError("invalid receipt sequence")
                record[field] = tuple(record[field])
            result = Completion(**record)
            check_receipt(rows[i], result, plan["version"], ids)
            history.append(result)
            prefix = extend_prefix(prefix, result)
            held = review = None
            model_count += int(result.arm == "model")
            state = window_report(plan, history, prefix)
            barrier = model_count >= 20 or state["batch_end"] or state["decision"] != "continue"
        elif event == "review":
            state = window_report(plan, history, prefix, in_flight=held)
            if "resources" in record["pause"]:
                state["pause"] = sorted({*state["pause"], "resources"})
                state["decision"] = "pause"
                if "service_error" in record:
                    state["service_error"] = record["service_error"]
            if state["decision"] == "continue":
                state["decision"] = "complete" if i == len(rows) else "checkpoint"
            if _line(state) != _line(record):
                raise ValueError("journal review disagrees with terminal evidence")
            review = record
            model_count = 0
            barrier = bool(state["stop"])
        else:
            raise ValueError("unknown journal event")
    return history, ids, held, prefix, review, releases


def run_window(plan, journal: Path, *, host, replay_only=False):
    """Lock, reconcile and submit at most one window. Never reissue an interrupted slot."""
    validate_plan(plan)
    with journal.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history, ids, held, prefix, review, releases = _read(stream, plan)
        rows = plan["rows"]

        def audit(in_flight, current):
            approvals = host.review(plan, journal, tuple(history), in_flight, current)
            if not isinstance(approvals, (set, frozenset, tuple, list)):
                raise ValueError("missing prefix review")
            return approvals

        approved = audit(held, prefix)
        for row, result in zip(rows[: len(history)], history, strict=True):
            original = host.receipt(row)
            if not isinstance(original, Completion) or _line(asdict(original)) != _line(
                asdict(result)
            ):
                raise ValueError("changed or missing original receipt")

        def append(event):
            stream.write(_line(event))
            stream.flush()
            os.fsync(stream.fileno())

        if not stream.tell():
            append(dict(event="registered", plan=prefix))
            fd = os.open(journal.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

        def persist(event):
            if event["event"] == "review":
                audit(event["in_flight"], event["prefix"])
            append(event)

        def dispatch(row):
            host.run_slot(row)
            return host.receipt(row)

        # A signed live host may start a new window only after all original
        # receipts agree. Never consume an operation on inspection or recovery.
        if (not replay_only and not held and len(history) < len(rows)
                and (not history or review) and not (review and review["stop"])):
            approved = host.begin_window(tuple(history), prefix, tuple(releases),
                                         tuple(review["pause"]) if review else ())
            if not isinstance(approved, (set, frozenset, tuple, list)):
                raise ValueError("missing window authorization")
        if (
            not held
            and review
            and (
                replay_only
                or review["stop"]
                or len(history) == len(rows)
                or any((prefix, reason) not in approved for reason in review["pause"])
            )
        ):
            return review
        if held or replay_only or (history and not review):
            if held:
                row = rows[len(history)]
                receipt = host.receipt(row)
                if receipt is None and replay_only:
                    host.replay_only(row)
                    receipt = host.receipt(row)
                if receipt is not None:
                    check_receipt(row, receipt, plan["version"], ids)
                    append(dict(event="terminal", **asdict(receipt)))
                    history.append(receipt)
                    prefix = extend_prefix(prefix, receipt)
                    held = None
                elif review:
                    return review
            report = window_report(plan, history, prefix, in_flight=held)
            if report["decision"] == "continue":
                report["decision"] = "complete" if len(history) == len(rows) else "checkpoint"
            persist(dict(event="review", **report))
            return report

        return roll_window(
            plan,
            history,
            dispatch=dispatch,
            persist=persist,
            service_ready=host.service_ready,
            cleared=approved,
            prior_pause=review["pause"] if review else (),
        )
