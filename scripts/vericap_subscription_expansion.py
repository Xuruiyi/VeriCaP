"""Bind each 5C journal reservation to exactly one scored native/replay pair."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
from io import BytesIO

from vericap_astra_subscription import ledger_state
from vericap_author_quota import subscription_check
from vericap_expansion import _read, registration, run_window
from vericap_program_pilot import development_lane, read
import vericap_r12_host as legacy

from cap_harness.vericap.programs.expansion import MAX_ATTEMPTS, Completion, content_id

STAGE = "5C-development-only"


def schedule(lock, plan=None):
    """Each pair shares its model input. The rule is a distinct opportunity."""
    if (lock.get("stage") != STAGE or not lock.get("accepted_initial")
            or not (lock["accepted_initial"]["passed"] is True or (
                lock["accepted_initial"]["passed"] is False
                and lock["accepted_initial"].get("gate_status") == "REVIEW_REQUIRED"))
            or lock["accepted_initial"]["completed"] != 130
            or lock["accepted_initial"]["snapshot"] != lock["snapshot"]
            or not lock["accepted_initial"]["receipt_sha256"]):
        raise ValueError("no same-version initial admission")
    planned = {r["case"]: r for r in plan["rows"]} if plan else {}
    rows = []
    for design in lock["rows"]:
        paired = design["group"] == "Combination"
        if paired != bool(design["rule_control"]):
            raise ValueError("5C only pairs combinations")
        for arm in ("model", "rule") if paired else ("model",):
            key = design["key"] if arm == "model" else design["key"] + "_rule"
            layout = str(design["seed"])
            if plan:
                actual = planned[key]
                if (actual["episode"]["seed"] != design["seed"] or actual["arm"] != arm
                        or actual["template"] != design["template"] or actual["axes"] != design["axes"]
                        or actual["condition"] != design["group"] or actual["block"] != design["block"]
                        or not actual["expected_initial"]):
                    raise ValueError("5C admission does not match design")
                layout = actual["expected_initial"]
            group = design["axes"][0] if design["group"] == "Single" else design["group"]
            rows.append(dict(slot=key, arm=arm, group=group, axes=design["axes"], layout=layout,
                             task=design["template"], batch=design["block"]+1))
    if plan and [r["case"] for r in plan["rows"]] != [r["slot"] for r in rows]:
        raise ValueError("5C native order changed")
    return registration(rows, version=lock["snapshot"], candidate=lock["snapshot"],
                        accepted_version=lock["accepted_initial"]["snapshot"],
                        accepted_candidate=lock["accepted_initial"]["snapshot"])


def completion(entry, record, version, attempts, events):
    if (entry["slot"] != record["case"] or record["initial"] != entry["layout"]
            or record["arm"] != entry["arm"] or record["snapshot_sha256"] != version
            or type(record["strict"]) is not bool
            or record["attempts"] != [a["attempt_id"] for a in attempts]):
        raise ValueError("5C receipt attribution mismatch")
    alerts = tuple(record["alerts"])
    # An observed policy refusal is a failure; incomplete technical evidence is unknown.
    verified = set(alerts) <= {"false_accept", "protection_loss"}
    failed = not record["strict"] or alerts
    cause = ""
    if failed:
        cause = next((event.get("category") or event.get("reason") for event in reversed(events)
                      if event["event"] == "blocked" and (event.get("category") or event.get("reason"))), "")
        cause = alerts[0] if alerts else cause or record["program"]
    return Completion(entry["slot"], version, entry["group"], entry["task"], entry["layout"], entry["arm"],
                      verified, bool(not failed) if verified else None, failure=cause, alerts=alerts,
                      requests=len(attempts), request_ids=tuple(record["attempts"]),
                      tokens=sum(a["usage"]["input_tokens"]+a["usage"]["output_tokens"] for a in attempts),
                      queue_s=sum(a["queue_s"] for a in attempts), request_s=sum(a["latency_s"] for a in attempts))


def verify_charges(order, history, in_flight, charges, registration):
    """Bind the serial ledger to slot, arm, turn and receipt, including the open suffix."""
    completed = []
    for index, result in enumerate(history):
        row = order["rows"][index]
        if (result.slot != row["slot"] or result.arm != row["arm"]
                or len(result.request_ids) > (3 if row["arm"] == "model" else 0)):
            raise ValueError("5C arm or turn mismatch")
        completed.extend((f"{result.slot}/0000", n, aid) for n, aid in enumerate(result.request_ids))
    if (len(charges) > MAX_ATTEMPTS or len(charges) < len(completed)
            or (in_flight is not None and (len(history) >= len(order["rows"])
                                           or order["rows"][len(history)]["slot"] != in_flight))):
        raise ValueError("unmatched 5C ledger prefix")
    for index, (key, rows) in enumerate(charges.items()):
        if not rows or any(r["registration"] != registration for r in rows):
            raise ValueError("changed 5C registration")
        if index < len(completed):
            slot, turn, attempt = completed[index]
            if (len(rows) != 3 or rows[-1]["phase"] != "finished"
                    or rows[-1]["attempt_id"] != attempt):
                raise ValueError("incomplete or exchanged 5C receipt")
        else:
            turn = index - len(completed)
            if (not in_flight or order["rows"][len(history)]["arm"] != "model" or turn >= 3):
                raise ValueError("orphaned 5C request")
            slot = f"{in_flight}/0000"
        if (key != (slot, turn) or type(key[1]) is not int
                or any(r["opportunity"] != slot or type(r["turn"]) is not int or r["turn"] != turn for r in rows)):
            raise ValueError("wrong 5C opportunity or turn")


def resume_binding(prefix, completed, charges, releases):
    """Public comparison fields for independent issuance on a settled prefix."""
    return dict(prefix=prefix, completed=completed, in_flight=None,
                ledger=content_id(list(charges.values())),
                prior_releases=content_id(list(releases)))


def verify_clearances(grant, binding, releases, pause):
    if content_id(grant.get("reviewed_prefix")) != content_id(binding):
        raise ValueError("operation is for a different 5C prefix")
    expected = {(binding["prefix"], reason) for reason in pause}
    items = grant.get("clearances", [])
    approved = {(item["prefix"], item["reason"]) for item in items}
    if (len(approved) != len(items) or not set(releases) <= approved
            or approved - set(releases) != expected):
        raise ValueError("stale, missing or extraneous 5C pause clearance")
    return expected


def inspect_for_issuance(panel, plan):
    """Reconstruct a settled prefix without creating a log or taking a simulation lane."""
    host = ExpansionHost(panel, plan, lane=None)
    journal = host.journal
    with (journal.open("rb") if journal.is_file() else BytesIO()) as stream:
        history, _, held, prefix, review, releases = _read(stream, host.order)
    if (held or len(history) == len(host.order["rows"]) or (history and not review)
            or (review and review["stop"])):
        raise ValueError("open, unreviewed, stopped or finished 5C prefix")
    host.review(host.order, journal, history, held, prefix)
    for item, row in zip(history, host.order["rows"]):
        actual = host.receipt(row)
        if actual is None or content_id(asdict(actual)) != content_id(asdict(item)):
            raise ValueError("unverified 5C prefix receipt")
    return dict(reviewed_prefix=resume_binding(prefix, len(history), host.charges, releases),
                prior_releases=[dict(prefix=p, reason=r) for p, r in releases],
                pending_reasons=review["pause"] if review else [])


class ExpansionHost:
    def __init__(self, panel, plan, lane):
        self.panel = panel
        self.plan = plan
        self.lane = lane
        self.order = schedule(panel.lock, plan)
        self.indices = {row["case"]: i for i, row in enumerate(plan["rows"])}
        self.journal = panel.panel / "5c.jsonl"
        self.cached = {}
        self.attempts = {}
        self.charges = {}
        self.checkpoint = None

    def refresh(self):
        history, active = ledger_state(self.panel.ledger)
        self.charges = history
        self.attempts = {v[-1]["attempt_id"]: v[-1] for v in history.values() if len(v) == 3}
        return history, active

    def review(self, plan, journal, history, in_flight, prefix):
        root = self.panel
        if journal != self.journal or journal.is_symlink() or plan != self.order:
            raise ValueError("wrong expansion file or registration")
        charges, _ = self.refresh()
        verify_charges(plan, history, in_flight, charges, root.registration)
        finished = {result.slot for result in history}
        allowed = finished | ({in_flight} if in_flight else set())
        for suffix in ("reserved", "terminal"):
            actual = {path.stem for path in root.panel.glob("*." + suffix)}
            if not finished <= actual <= allowed:
                raise ValueError("unmatched 5C slot markers")
        return ()

    def begin_window(self, history, prefix, releases, pause):
        root = self.panel
        if self.lane is None:
            raise ValueError("offline 5C dispatch")
        binding = resume_binding(prefix, len(history), self.charges, releases)
        if root.grant is None:
            grant = legacy.verify_external_authorization(**root.auth, run=True, consume_nonce=False)
            approved = verify_clearances(grant, binding, releases, pause)
            root.authorize(run=True)
            if root.grant != grant:
                raise ValueError("operation changed during 5C authorization")
            return approved
        if self.checkpoint != binding or pause:
            raise ValueError("5C continuation needs review of the new prefix")
        return ()

    def service_ready(self):
        self.panel.before_request("reserve")
        return bool(subscription_check(phase="reserve"))

    def run_slot(self, row):
        i = self.indices[row["slot"]]
        if self.lane is None or self.order["rows"][i] != row:
            raise ValueError("unregistered 5C slot")
        self.panel.run_one(self.plan, i, self.plan["rows"][i], None, lane=self.lane, offline=False)
        self.refresh()

    def replay_only(self, row):
        i = self.indices[row["slot"]]
        native = self.plan["rows"][i]
        if self.panel.route(native, self.plan) not in ("read_only", "replay_only"):
            raise ValueError("no verifiable native trace")
        self.panel.run_one(self.plan, i, native, None, lane=None, offline=True)

    def receipt(self, row):
        key = row["slot"]
        root = self.panel.panel
        marker = root / (key + ".terminal")
        if not marker.is_file():
            return None
        native = self.plan["rows"][self.indices[key]]
        reservation = read(root / (key + ".reserved"))
        if (marker.is_symlink() or (root / (key + ".reserved")).is_symlink()
                or reservation["case"] != key or reservation["registration"] != self.panel.registration
                or type(reservation["ordinal"]) is not int or reservation["ordinal"] != self.indices[key]
                or reservation["initial"] != native["expected_initial"]):
            raise ValueError("5C slot reservation mismatch")
        receipt = read(marker)
        # Reuse the terminal verification within this process. A new process
        # always rebuilds the prefix from the native and independent evidence.
        if key not in self.cached:
            if self.panel.route(native, self.plan) != "read_only" or not (root/key/"0000/row.json").is_file():
                raise ValueError("terminal without independent trace")
            rebuilt = legacy._terminal_libero(root, self.plan, native, expected_snap=self.order["version"])
            if content_id(rebuilt) != content_id(receipt):
                raise ValueError("divergent 5C receipt")
            events = legacy._lines(root/key/"0000/events.jsonl")
            result = completion(row, receipt, self.order["version"],
                                [self.attempts[aid] for aid in receipt["attempts"]], events)
            self.cached[key] = (content_id(receipt), result)
        identity, result = self.cached[key]
        if identity != content_id(receipt):
            raise ValueError("5C receipt changed during execution")
        expected = [(key + "/0000", i) for i in range(len(result.request_ids))]
        if any(self.charges.get(turn, [{}])[-1].get("attempt_id") != aid
               for turn, aid in zip(expected, result.request_ids, strict=True)):
            raise ValueError("5C receipt not charged to current slot")
        return result


def windows(panel, plan, *, offline):
    if plan["stage"] != STAGE:
        raise ValueError("not a 5C plan")
    with (nullcontext() if offline else development_lane()) as lane:
        host = ExpansionHost(panel, plan, lane)
        while True:
            result = run_window(host.order, host.journal, host=host, replay_only=offline)
            if offline or result["decision"] != "checkpoint":
                failed = []
                if result["passed_all_thresholds"]:
                    for row in plan["rows"]:
                        if row["arm"] == "model" and len(row["axes"]) == 1:
                            if not host.cached[row["case"]][1].passed:
                                failed.append(row["design_slot"])
                return dict(result, failed_single_sources=failed, registration_sha256=panel.registration,
                            admission_sha256=legacy._sha256_file(panel.panel/"admitted.json"),
                            source_dir=str(panel.panel))
            releases = [(e["release"]["prefix"], reason) for e in legacy._lines(host.journal)
                        if e["event"] == "reserved" and "release" in e for reason in e["release"]["reasons"]]
            host.checkpoint = resume_binding(result["prefix"], result["completed"], host.charges, releases)
