"""Ordinal reservations for frozen evaluation. This module cannot launch a policy or mint a grant."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path

from vericap_formal_results import Outcome
from vericap_formal_roster import COMPLETE, FIRST, MIXED_COMPLETE, MIXED_FIRST, state_count

from cap_harness.vericap.programs.author_ledger import _strict_json_line
from cap_harness.vericap.programs.expansion import content_id


def _line(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _freeze(rows, version, registration):
    from collections import Counter

    n = len(rows)
    mixed = n in (sum(MIXED_FIRST.values()), sum(MIXED_COMPLETE.values()))
    first, complete = (MIXED_FIRST, MIXED_COMPLETE) if mixed else (FIRST, COMPLETE)
    boundary, total = sum(first.values()), sum(complete.values())
    if (n not in (boundary, total) or Counter(r["panel"] for r in rows[:boundary]) != first
            or (n == total and Counter(r["panel"] for r in rows) != complete)
            or len({r["slot"] for r in rows}) != n or not version or not registration):
        raise ValueError("invalid evaluation registration")
    j = 0
    while j < n:
        head = rows[j]
        count = state_count(head["task"]) if mixed else 5
        group = rows[j:j+count]
        if len(group) != count or any(
            type(r["saved_index"]) is not int or r["saved_index"] != i
            or r["task"] != head["task"] or r["panel"] != head["panel"]
            or r["slot"] != f"{r['panel']}/{r['task']}/{i}" for i, r in enumerate(group)
        ):
            raise ValueError("changed ordinal or saved-state identity")
        j += count
    return dict(event="registered", stage="7-formal", registration=registration, version=version,
                count=n, order=content_id(rows))


def _decode(data):
    if type(data["requests"]) is not list:
        raise ValueError("invalid request sequence")
    return Outcome(**dict(data, requests=tuple(data["requests"])))


class FormalJournal:
    """One local dispatch owner. Denials and low scores do not allocate another slot."""

    def __init__(self, path, rows, *, version, registration):
        self.path = Path(path)
        self.rows = deepcopy(rows)
        self.version = version
        self.registration = _freeze(rows, version, registration)
        self._file = None
        self._reset()

    def _reset(self):
        self.done = []
        self.open_slot = None
        self.proofs = []
        self.admissions = []
        self.requests = set()
        self.registered = False
        self.prefix = content_id(self.registration)

    @contextmanager
    def locked(self, *, readonly=False):
        if self._file is not None or self.path.is_symlink() or self.path.resolve() != self.path.absolute():
            raise ValueError("duplicate owner or indirect journal")
        flags = os.O_NOFOLLOW | (os.O_RDONLY if readonly else os.O_RDWR | os.O_APPEND | os.O_CREAT)
        with os.fdopen(os.open(self.path, flags, 0o600), "rb" if readonly else "a+b") as stream:
            fcntl.flock(stream.fileno(), (fcntl.LOCK_SH if readonly else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            self._reset()
            stream.seek(0)
            for line in stream:
                if not line.endswith(b"\n"):
                    raise ValueError("partial evaluation journal")
                record = _strict_json_line(line)
                if line != _line(record):
                    raise ValueError("noncanonical evaluation journal")
                self._apply(record)
            self._file = stream
            try:
                if not self.registered:
                    if readonly:
                        raise ValueError("no registered evaluation")
                    self._append(self.registration)
                    fd = os.open(self.path.parent, os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                yield self
            finally:
                self._file = None

    def _apply(self, record):
        if not self.registered:
            if _line(record) != _line(self.registration):
                raise ValueError("evaluation registration or order changed")
            self.registered = True
            return
        i = len(self.done)
        if (i >= len(self.rows) or type(record.get("ordinal")) is not int or record["ordinal"] != i
                or record["slot"] != self.rows[i]["slot"] or record.get("previous") != self.prefix):
            raise ValueError("wrong evaluation prefix")
        if record["event"] == "reserved":
            if self.open_slot is not None or set(record) != {"event", "slot", "ordinal", "previous", "admission"}:
                raise ValueError("duplicate or malformed reservation")
            if type(record["admission"]) is not str or not record["admission"]:
                raise ValueError("missing frozen admission")
            self.open_slot = dict(record)
        elif record["event"] == "settled":
            if (self.open_slot is None or set(record) != {"event", "slot", "ordinal", "previous", "proof", "result"}
                    or type(record["proof"]) is not str or not record["proof"]):
                raise ValueError("settlement without reservation or proof")
            result = _decode(record["result"])
            if (result.status not in {"terminal", "technical_missing"} or result.version != self.version
                    or result.slot != record["slot"] or self.requests.intersection(result.requests)
                    or len(set(result.requests)) != len(result.requests)):
                raise ValueError("unsettled, misbound or duplicate formal receipt")
            self.done.append(result)
            self.proofs.append(record["proof"])
            self.admissions.append(self.open_slot["admission"])
            self.requests.update(result.requests)
            self.open_slot = None
        else:
            raise ValueError("unexpected evaluation event")
        self.prefix = content_id(record)

    def _append(self, record):
        stream = self._file
        if stream is None or not stream.writable():
            raise ValueError("no evaluation writer")
        raw = _line(record)
        self._apply(_strict_json_line(raw))
        try:
            if stream.write(raw) != len(raw):
                raise OSError("short journal write")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            # The write may have reached disk. Never infer rollback.
            self._file = None
            raise

    def claim(self, row, admission):
        i = len(self.done)
        if i >= len(self.rows) or _line(row) != _line(self.rows[i]):
            raise ValueError("wrong slot or evaluation already finished")
        self._append(dict(event="reserved", ordinal=i, slot=row["slot"], previous=self.prefix,
                          admission=admission))

    def settle(self, outcome, proof):
        self._append(dict(event="settled", ordinal=len(self.done), slot=outcome.slot, previous=self.prefix,
                          proof=proof, result=asdict(outcome)))

    def verify_prefix(self, rebuild):
        """Read original evidence, including certification of any closed technical missing case."""
        for i, (outcome, proof, admission) in enumerate(zip(self.done, self.proofs, self.admissions, strict=True)):
            value, identity, accepted = rebuild(self.rows[i])
            if accepted != admission or identity != proof or _line(asdict(value)) != _line(asdict(outcome)):
                raise ValueError("changed formal evidence")

    def snapshot(self, *, held=None):
        items = list(self.done)
        if self.open_slot:
            if held is None:
                held = Outcome(self.open_slot["slot"], self.version, "interrupted", reason="pending_evidence")
            if (held.status != "interrupted" or held.slot != self.open_slot["slot"] or held.version != self.version
                    or self.requests.intersection(held.requests) or len(set(held.requests)) != len(held.requests)):
                raise ValueError("ambiguous active opportunity")
            items.append(held)
        elif held is not None:
            raise ValueError("unreserved active opportunity")
        items.extend(Outcome(row["slot"], self.version, "unstarted") for row in self.rows[len(items):])
        return items


def recovery_route(*, reserved, terminal, native, identity, unresolved, issued, delivered, verified_prefix):
    """Do not reissue a reservation. A recoverable delivery still needs the frozen host's live state."""
    if any(type(x) is not bool for x in (reserved, terminal, native, identity, unresolved,
                                        issued, delivered, verified_prefix)):
        raise ValueError("ambiguous recovery state")
    if unresolved:
        return "hold_for_ledger"
    if not reserved:
        if terminal or native or issued or delivered:
            return "hold_for_registration"
        return "unstarted"
    if terminal:
        return "read_only" if identity and verified_prefix else "hold_for_evidence"
    if native:
        return "replay_only" if identity and verified_prefix else "hold_for_evidence"
    if issued:
        return "hold_for_prefix"
    if delivered:
        return "reuse_receipt" if identity and verified_prefix else "hold_for_evidence"
    return "hold_before_dispatch"
