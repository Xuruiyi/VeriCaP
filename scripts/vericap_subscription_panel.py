"""Signed seeded development panels. No general evaluation or unsupervised CLI fallback."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import fcntl
from itertools import combinations
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from vericap_astra_subscription import ACTOR, CHANNEL, TIMEOUT, SubscriptionAuthor, ledger_state
from vericap_author_quota import QuotaUnavailable, subscription_check
from vericap_panel_gate import (
    check_reviews,
    decide,
    diagnostic_decision,
    initial_stop,
    qualification_decision,
    validate_allocation,
    validate_qualification,
)
from vericap_program_pilot import BASE, CASES, development_lane, read, worker
import vericap_r12_host as legacy
from vericap_stage5_preflight import check_group, verify_reset
from vericap_subscription_probe import manifest as probe_manifest
import vericap_validation_geometry as geometry

from cap_harness.vericap.programs.author_ledger import (
    _strict_json_line,
    verify_historical_immutability,
)
from cap_harness.vericap.programs.expansion import (
    MODEL_SLOTS,
    QUALIFICATION_TOTAL,
    RULE_SLOTS,
    TOTAL,
)
from cap_harness.vericap.programs.recovery_audit import (
    compute_snapshot_digest,
    inspect_slot,
    verify_slot_identity,
)

AXES = ("Position", "Object", "Semantic", "Task", "Environment")
STAGES = {"5-integration": (1, 1), "5-validation": (50, 10), "5-recovery": (4, 8), "5-initial": (100, 20), "5C-development-only": (MODEL_SLOTS, RULE_SLOTS), "6-qualification": (QUALIFICATION_TOTAL, 0)}
RECOVERY = (("short", "double"), ("occluded", "mugs_plates"),
            ("entrance", "double"), ("release", "soup_cheese"))
D2_SCOPE = "d2-occluded-v1"
ROOT = Path.cwd()
digest = legacy._sha256_file


def save_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def manifest():
    scripts = ("subscription_panel", "panel_gate", "subscription_expansion", "expansion", "formal_variants",
               "platform_exposure", "intervention_history", "robocasa_probe", "robocasa_sandbox",
               "formal_platform_policy", "formal_marker", "validation_geometry")
    paths = [Path(__file__).with_name(f"vericap_{name}.py") for name in scripts]
    paths.append(legacy.REPO / "src/cap_harness/vericap/programs/expansion.py")
    paths.append(legacy.REPO / "src/cap_harness/libero/workspace_center.py")
    paths.append(legacy.REPO / "src/cap_harness/libero/fixture_sample.py")
    paths.extend(sorted((legacy.REPO / "src/cap_harness/external").glob("*.py")))
    return {**probe_manifest(), **{str(p.relative_to(legacy.REPO)): digest(p) for p in paths}}


def reserve_window():
    """Apply the weekly stop only before new slots, including rule and platform partners."""
    reading = subscription_check(phase="reserve")
    weekly = reading["by_minutes"].get("10080")
    if weekly is None:
        raise QuotaUnavailable("missing_weekly_window")
    if weekly["remaining_percent"] <= 1:
        raise QuotaUnavailable("weekly_stop")
    if weekly["remaining_percent"] > 95:
        raise QuotaUnavailable("weekly_reset_stop")
    return reading


def preflight_openings(folder, plan):
    """Check every current model opening against quarantine before reserving any slots."""
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image
    from vericap_astra_subscription import (
        AuthorAttemptError,
        check_retired,
        frame_png_bytes,
        sha256_bytes,
        subscription_packet,
    )

    from cap_harness.vericap.programs.relations import public_request
    from cap_harness.vericap.programs.semantics import PROMPT_V5

    receipts = []
    for row in plan["rows"]:
        if row["arm"] != "model":
            continue
        path = folder / "check" / row["reset_check"] / f"{row['slot']:04d}" / "initial.png"
        with Image.open(path) as image:
            png = frame_png_bytes(np.asarray(image))
        bot = SimpleNamespace(steps=0, limit=row.get("prereg_budget_limit") or row["episode"]["max_steps"])
        request = public_request(row["instruction"], bot, 0, {}, "", PROMPT_V5)
        packet = subscription_packet(request, png)
        rec = dict(case=row["case"], request_sha256=sha256_bytes(packet), view_sha256=sha256_bytes(png))
        try:
            check_retired(rec["request_sha256"], rec["view_sha256"])
        except AuthorAttemptError:
            rec["rejected"] = True
        receipts.append(rec)
    return receipts


def d2_item(seed):
    """Single future draw. Historical exposure and reservations are checked again at preflight."""
    if type(seed) is not int or not 0 < seed < 2**32 or seed in range(87153001, 87153005):
        raise ValueError("requires a fresh D2 seed")
    fault, template = RECOVERY[1]
    suite, task, index = CASES[template]
    return dict(key="D2", template=template, suite=suite, task_id=task, index=index, seed=seed,
                axes=[], group="Original", rule_control=None, model="v5-astra", fault=fault, block=0)


def validate_design(lock):
    """Check strata and pairings before opening any simulator or author connection."""
    stage = lock["stage"]
    if "complete_registered" in lock and (stage != "5-initial" or lock["complete_registered"] != 130):
        raise ValueError("unsupported full-panel registration")
    if "network_retry" in lock and (stage != "5-initial" or lock["network_retry"] != "same-slot-v1"):
        raise ValueError("unregistered network recovery")
    if stage not in STAGES or lock["channel"] != CHANNEL or lock["actor"] != ACTOR or lock["planner"] != "v5-astra":
        raise ValueError("unqualified development author or stage")
    models, rules = STAGES[stage]
    if "recovery_scope" in lock:
        if (stage != "5-recovery" or lock["recovery_scope"] != D2_SCOPE or lock["render"] != "egl"
                or {"prior_preflight", "generator", "geometry_retries", "workspace_sampling",
                    "geometry_policy"} & lock.keys()):
            raise ValueError("unsupported D2 recovery scope")
        models, rules = 1, 2
    budget = dict(model_attempts_max=(2 if stage == "5-recovery" else 3) * models,
                  timeout_s=TIMEOUT, current_image_per_request=1,
                  model_slots=models, rule_slots=rules, max_steps=2200)
    if lock["budget"] != budget or lock["render"] not in {"egl", "osmesa"}:
        raise ValueError("invalid development budget or renderer")
    rows = lock["rows"]
    if len(rows) != models or len({r["seed"] for r in rows}) != models:
        raise ValueError("wrong count or duplicate seed")
    geometry.chains(lock)
    names = set()
    for item in rows:
        axes = item["axes"]
        if (not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,75}", item["key"])
                or type(item["seed"]) is not int or not 0 < item["seed"] < 2**32
                or item["model"] != "v5-astra" or item["rule_control"] not in (None, "v5")
                or (item["suite"], item["task_id"], item["index"]) != CASES[item["template"]]
                or item["suite"] not in {"libero_10", "libero_goal", "libero_spatial", "libero_object"}
                or len(axes) > 2 or len(set(axes)) != len(axes) or not set(axes) <= set(AXES)
                or item["group"] != ("Original", "Single", "Combination")[len(axes)]):
            raise ValueError("invalid input binding")
        names.add(item["key"])
        if item["rule_control"]:
            names.add(item["key"] + "_rule")
    if stage == "5-recovery":
        if lock.get("recovery_scope") == D2_SCOPE:
            item = rows[0]
            if (item != d2_item(item["seed"]) or any(type(item[k]) is not int for k in ("block", "task_id", "index"))
                    or any(type(v) is not int for v in lock["budget"].values())):
                raise ValueError("changed D2 recovery comparison")
            return
        if (len(names) != 4 or any(r["axes"] or r["rule_control"] for r in rows)
                or tuple((r.get("fault"), r["template"]) for r in rows) != RECOVERY):
            raise ValueError("changed recovery comparison")
        return
    if len(names) != models + rules or sum(bool(i["rule_control"]) for i in rows) != rules:
        raise ValueError("ambiguous cases or rule count")
    if stage == "5-initial":
        legacy._platform_version(lock)
        validate_allocation(rows, lock["platforms"], lock["execution_order"])
        return
    if stage == "6-qualification":
        if lock.get("generator") != "general-v1":
            raise ValueError("requires reviewed qualification generator")
        validate_qualification(rows)
        return
    if stage == "5C-development-only":
        if lock.get("generator") != "general-v1":
            raise ValueError("requires reviewed expansion generator")
        from vericap_subscription_expansion import schedule

        schedule(lock)
        return
    if stage == "5-integration":
        if rows[0]["group"] != "Original":
            raise ValueError("integration requires original input")
        return
    for n, sizes in enumerate(([5]*4, [5]*4, [2, 2, 3, 3])):
        group = [r for r in rows if len(r["axes"]) == n]
        if sorted(Counter(r["suite"] for r in group).values()) != sizes:
            raise ValueError("unbalanced suite allocation")
        if len({r["template"] for r in group}) != len(group):
            raise ValueError("duplicate template within stratum")
    if (Counter(r["axes"][0] for r in rows if len(r["axes"]) == 1) != dict.fromkeys(AXES, 4)
            or {frozenset(r["axes"]) for r in rows if len(r["axes"]) == 2}
            != {frozenset(p) for p in combinations(AXES, 2)}
            or any(bool(r["rule_control"]) != (r["axes"] in (["Semantic"], ["Task"]))
                   for r in rows if len(r["axes"]) < 2)):
        raise ValueError("axis or rule coverage")


def recovery_rows(rows, items):
    expanded = []
    for arm, planner in (("local", "v5+local-only"), ("det", "v5+no-recovery"), ("model", "v5-astra")):
        for row, item in zip(rows, items, strict=True):
            if item["key"] != row["case"] or item["model"] != "v5-astra":
                raise ValueError("inconsistent recovery registration")
            expanded.append(dict(deepcopy(row), case=row["case"] + "_" + arm,
                                 planner=planner, d_group=row["case"], d_arm=arm,
                                 arm="model" if arm == "model" else "rule", fault=item["fault"]))
    return expanded


def check_d2_plan(lock, plan):
    """Require exactly one admitted input and its three unmodified, ordered arms."""
    if (lock["stage"] != "5-recovery" or lock.get("recovery_scope") != D2_SCOPE
            or plan.get("stage") != "5-recovery" or plan.get("recovery_scope") != D2_SCOPE
            or plan["model_limit"] != 2 or plan["max_model_attempts"] != 2
            or plan["planner"] != "v5-astra" or len(plan["rows"]) != 3):
        raise ValueError("invalid D2 plan or author budget")
    item, = lock["rows"]
    local = plan["rows"][0]
    episode = legacy.Episode(item["task_id"], item["seed"], suite=item["suite"], max_steps=2200)
    if (not local.get("expected_initial") or local.get("reset_check") != "D2_local"
            or not local.get("instruction") or local.get("variant_v5")
            or local["episode"] != episode.identity() or local["template"] != item["template"]
            or local["slot"] != 0 or local["condition"] != "Original" or local["axes"]
            or local["index"] != item["index"] or local["block"] != 0):
        raise ValueError("changed D2 input")
    original = dict(local, case=item["key"])
    if plan["rows"] != recovery_rows([original], [item]):
        raise ValueError("changed D2 arm or shared input")


def disposition(info, *, verified, pending=False):
    """Never recreate a prefix. Verification covers actual identity, controls and receipts."""
    if info.delivery_ambiguous or pending or info.status == "corrupted":
        return "hold"
    if info.status == "unstarted":
        return "unstarted"
    if info.status == "interrupted_prefix" or not verified:
        return "technical_missing"
    return {"needs_replay_only": "replay_only", "complete": "read_only"}[info.status]


class Panel:
    def __init__(self, path, exposure):
        self.path = path
        self.lock = lock = _strict_json_line(path.read_bytes())
        validate_design(lock)
        self.panel = folder = Path(lock["panel_dir"])
        self.ledger = Path(lock["ledger"])
        self.registration = digest(path)
        self.exposure = exposure
        if (folder.parent != BASE or not re.fullmatch("r15_[a-z0-9_]+", folder.name)
                or folder.resolve() != folder or self.ledger != folder / "subscription.jsonl"
                or folder / "code" != legacy.REPO or sys.flags.optimize
                or os.environ.get("MUJOCO_GL") != lock["render"]
                or os.environ.get("PYOPENGL_PLATFORM") != lock["render"]):
            raise ValueError("wrong frozen panel, interpreter or renderer")
        self.guard()
        if digest(exposure) != lock["exposure_sha256"]:
            raise ValueError("exposure changed")
        self.auth = dict(lock=lock, lock_path=path, folder=folder, decision_dir=ROOT, subscription=True)
        self.grant = None
        self.owner = None
        os.environ["VERICAP_DEV_DECLARATIONS"] = str(folder / "dev-declarations.json")

    def guard(self):
        if (digest(self.path) != self.registration
                or compute_snapshot_digest(self.panel / "code") != self.lock["snapshot"]
                or legacy._sha256_json(manifest()) != self.lock["host_sha256"]):
            raise ValueError("panel source or registration changed")
        history = verify_historical_immutability(ROOT)
        if not all(e["sha256_ok"] for e in history["ledgers"].values()):
            raise ValueError("historical seals changed")

    @contextmanager
    def exclusive(self):
        with (self.panel / ".supervisor.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.owner = stream.fileno()
            try:
                yield
            finally:
                self.owner = None

    def review_binding(self):
        decisions = {role: _strict_json_line((self.path.parent / (role + "_decision.json")).read_bytes())
                     for role in ("main", "independent", "audit")}
        prior = self.path.parent / "initial-receipt.json" if self.lock["stage"] == "5C-development-only" else None
        check_reviews(self.lock, self.registration, decisions,
                      receipt=_strict_json_line(prior.read_bytes()) if prior else None,
                      receipt_sha256=digest(prior) if prior else None)
        if digest(self.path.parent / "evidence.json") != self.lock["evidence_sha256"]:
            raise ValueError("reviewed evidence has changed")
        if self.lock["stage"] == "6-qualification":
            path = self.path.parent / "expansion-receipt.json"
            data = _strict_json_line(path.read_bytes())
            if (digest(path) != self.lock["accepted_expansion_sha256"]
                    or data["version"] != self.lock["snapshot"] or data["completed"] != TOTAL
                    or data["decision"] != "complete" or data["passed_all_thresholds"] is not True):
                raise ValueError("expansion not passed")
        return legacy._sha256_json(decisions)

    def authorize(self, *, run):
        if self.grant is not None:
            raise ValueError("operation already active")
        self.guard()
        if self.lock["stage"] in ("5-initial", "5C-development-only", "6-qualification"):
            approval = legacy.verify_external_authorization(**self.auth, run=run, consume_nonce=False)
            if approval.get("review_sha256") != self.review_binding():
                raise ValueError("operator grant omits or changes dual review")
        self.grant = legacy.verify_external_authorization(**self.auth, run=run)

    def expansion_source(self):
        """Bind planned stability repeats to the actual accepted expansion, never to a prior trial."""
        if self.lock["stage"] != "6-qualification":
            raise ValueError("treatment repeats outside qualification")
        receipt = self.path.parent/"expansion-receipt.json"
        data = _strict_json_line(receipt.read_bytes())
        source = Path(data["source_dir"])
        admitted = source/"admitted.json"
        path = source/"plan.json"
        if (digest(receipt) != self.lock["accepted_expansion_sha256"] or source != source.resolve()
                or not re.fullmatch(r"r15_[a-z0-9_]+",source.name) or source == self.panel
                or data["version"] != self.lock["snapshot"] or data["completed"] != TOTAL
                or data["decision"]!="complete" or data["passed_all_thresholds"] is not True
                or data["admission_sha256"]!=digest(admitted)):
            raise ValueError("different or unapproved expansion")
        approval = _strict_json_line(admitted.read_bytes())
        if (approval["files"]["plan.json"] != digest(path) or approval["snapshot"] != self.lock["snapshot"]
                or approval["registration"] != data["registration_sha256"]):
            raise ValueError("different source admission")
        plan = _strict_json_line(path.read_bytes())
        if (plan["registration_sha256"] != approval["registration"] or plan["snapshot_sha256"] != data["version"]
                or plan["author_settings"] != ACTOR or plan["channel"] != CHANNEL
                or plan["ledger"] != str(source/"subscription.jsonl")):
            raise ValueError("unbound expansion plan")
        return plan, source.name

    def preflight(self):
        if {p.name for p in self.panel.iterdir()} != {".supervisor.lock", "code"}:
            raise ValueError("prior registration or preflight present")
        idx = read(self.exposure)
        legacy_index = read(legacy.LEGACY_HISTORY_PATH)
        if not idx["coverage"]["complete"] or idx["skipped_dirs"] or not idx["records"]:
            raise ValueError("incomplete exposure inventory")
        excluded = set(legacy_index["excluded_seeds"]) | {r.get("seed") for r in idx["records"]}
        seeds = geometry.chains(self.lock) or [i["seed"] for i in self.lock["rows"]]
        if any(seed in excluded for seed in seeds):
            raise ValueError("old seed")
        if "prior_preflight" in self.lock:
            return self.rebind_preflight()
        if any(r["lo"] <= seed <= r["hi"] for r in idx.get("reserved_ranges", ()) for seed in seeds):
            raise ValueError("seed falls in another registered allocation")
        platform_check = None
        if self.lock["stage"] == "5-initial":
            from vericap_platform_exposure import compare

            legacy._physx_render_environment()
            if not (legacy.REPO / "src/cap_harness/external/platform_replay.py").is_file():
                raise ValueError("missing independent platform replay audit")
            platform_check = compare(self.lock["platforms"], idx)
            if platform_check["collisions"]:
                raise ValueError("historical platform layout or mobile seed")
        with development_lane() as lane:
            self.authorize(run=False)
            if platform_check is not None:
                save_new(self.panel / "platform-dedup.json", platform_check)
            plan = legacy.compile_rows(self.panel, self.lock, tag=self.panel.name)
            if "network_retry" in self.lock:
                plan["network_retry"] = self.lock["network_retry"]
            plan.update(registration_sha256=self.registration, cli_version=self.lock["cli_version"])
            if plan["stage"] in ("5-validation", "5-initial", "5C-development-only", "6-qualification"):
                from vericap_intervention_history import compare, verify_repetitions

                cross = compare(plan["rows"], idx["interventions"])
                if plan["stage"] == "6-qualification":
                    cross["registered_repetitions"] = verify_repetitions(
                        plan["rows"], cross, *self.expansion_source())
                elif cross["missing"] or cross["matching"]:
                    raise ValueError("previously registered or unbound intervention")
                save_new(self.panel/"interventions.json", cross)
            if plan["stage"] == "5-recovery":
                plan.update(model_limit=2, rows=recovery_rows(plan["rows"], self.lock["rows"]))
                if self.lock.get("recovery_scope") == D2_SCOPE:
                    plan.update(recovery_scope=D2_SCOPE, jobs=1)
            if plan["stage"] == "5-initial":
                plan["platform_audit"] = self.lock["platform_audit"]
                lookup = {r["case"]: r for r in plan["rows"]}
                plan["rows"] = [lookup[x["key"]] for x in self.lock["execution_order"] if x["kind"] == "libero"]
            checks = check_group(self.panel, plan, lane=lane)
            extra = 0
            if "geometry_retries" in self.lock:
                extra = geometry.resolve(self.panel, self.lock, plan, checks, lane=lane, reserve=save_new)
            if any("Position" in r["axes"] for r in plan["rows"]) and all(c["valid"] for c in checks):
                by_case = {r["key"]: r for r in self.lock["rows"]}
                ordered = [by_case[r["case"]] for r in plan["rows"] if r["arm"] == "model"]
                legacy.position_check(self.panel, dict(self.lock, rows=ordered), plan, lane=lane)
        if (not all(c.get("valid") is True for c in checks)
                or len(checks) != len(self.lock["rows"]) or self.ledger.exists()):
            raise ValueError("invalid preflight, no substitutions")
        if self.lock.get("recovery_scope") == D2_SCOPE:
            check_d2_plan(self.lock, plan)
        registry = legacy.ProceduralRegistry()
        for i, row in enumerate(plan["rows"]):
            verify_reset(self.panel, plan, row)
            legacy.check_transform(self.panel, row, registry)
            if row["arm"] == "rule" and plan["stage"] != "5-recovery":
                legacy.paired_check(plan["rows"][i-1], row, subscription=True)
        dedup = legacy.check_layout_dedup(idx, self.panel, legacy_index, expected_count=len(checks))
        save_new(self.panel / "dedup.json", dedup)
        if dedup["collisions"]:
            raise ValueError("layout collision")
        if plan["stage"] != "5-recovery":
            openings = preflight_openings(self.panel, plan)
            save_new(self.panel / "openings.json", openings)
            if len(openings) != len(checks) or any(r.get("rejected") for r in openings):
                raise ValueError("incomplete or quarantined model openings, no substitutions")
        save_new(self.panel / "plan.json", plan)
        self.guard()
        if legacy.verify_external_authorization(**self.auth, run=False, consume_nonce=False) != self.grant:
            raise ValueError("preflight authorization changed")
        admission = dict(registration=self.registration, snapshot=self.lock["snapshot"],
                         files=self.inventory(), controls=0, submissions=0, resets=len(checks)+extra)
        save_new(self.panel / "admitted.json", admission)
        return {"resets": len(checks)+extra, "admission_sha256": digest(self.panel / "admitted.json")}

    def rebind_preflight(self):
        """Only for a proven pre-worker reservation on the identical integration input."""
        if self.lock["stage"] != "5-integration":
            raise ValueError("preflight handoff is integration-only")
        prior = self.lock["prior_preflight"]
        old = BASE / prior["batch"]
        if (old.parent != BASE or old.resolve() != old or old == self.panel
                or not old.name.startswith("r15_integration_")):
            raise ValueError("wrong source panel")
        case = self.lock["rows"][0]["key"]
        allowed = {".supervisor.lock", "admitted.json", "code", "check", "plan.json", "design.json",
                   "preflight.json", "dedup.json", "dev-declarations.json", case + ".reserved"}
        if {p.name for p in old.iterdir()} != allowed:
            raise ValueError("cannot prove absence of original worker")
        if (digest(old / (case + ".reserved")) != prior["reservation"]
                or digest(old / "admitted.json") != prior["admission"]
                or digest(old / "plan.json") != prior["plan"]):
            raise ValueError("changed prior reservation or admission")
        admission = read(old / "admitted.json")
        if (admission["registration"] != prior["registration"]
                or any(digest(old / k) != v for k, v in admission["files"].items())
                or admission["resets"] != 1 or admission["controls"] or admission["submissions"]):
            raise ValueError("incomplete original admission")
        plan = read(old / "plan.json")
        left, right = plan["rows"]
        item = self.lock["rows"][0]
        if (plan["stage"] != self.lock["stage"] or plan["author_settings"] != ACTOR
                or plan["cli_version"] != self.lock["cli_version"] or left["case"] != case
                or left["template"] != item["template"] or left["episode"]["seed"] != item["seed"]
                or left["episode"]["task_id"] != item["task_id"] or left["episode"]["suite"] != item["suite"]
                or right["case"] != case + "_rule" or read(old / "dedup.json")["collisions"]):
            raise ValueError("changed integration assignment")
        legacy.paired_check(left, right, subscription=True)
        self.authorize(run=False)
        for name in ("preflight.json", "dev-declarations.json", "dedup.json"):
            shutil.copyfile(old / name, self.panel / name)
        shutil.copytree(old / "check", self.panel / "check")
        for record, filename in ((read(old / "design.json"), "design.json"), (plan, "plan.json")):
            record.update(registration_sha256=self.registration, ledger=str(self.ledger),
                          version=self.panel.name, snapshot_sha256=self.lock["snapshot"])
            save_new(self.panel / filename, record)
        for row in plan["rows"]:
            verify_reset(self.panel, plan, row)
            legacy.check_transform(self.panel, row, legacy.ProceduralRegistry())
        openings = preflight_openings(self.panel, plan)
        save_new(self.panel / "openings.json", openings)
        if len(openings) != 1 or openings[0].get("rejected"):
            raise ValueError("incomplete or quarantined handoff")
        self.guard()
        if legacy.verify_external_authorization(**self.auth, run=False, consume_nonce=False) != self.grant:
            raise ValueError("authorization changed during handoff")
        save_new(self.panel / "admitted.json", dict(registration=self.registration,
                 snapshot=self.lock["snapshot"], files=self.inventory(), controls=0, submissions=0,
                 resets=0, prior_preflight=prior))
        return {"resets": 0, "admission_sha256": digest(self.panel / "admitted.json")}

    def inventory(self):
        files = [self.panel / name for name in ("plan.json", "preflight.json", "design.json",
                                                 "dev-declarations.json", "dedup.json")]
        if self.lock["stage"] != "5-recovery":
            files.append(self.panel / "openings.json")
        if self.lock["stage"] == "5-initial":
            files.append(self.panel / "platform-dedup.json")
        if self.lock["stage"] in ("5-validation", "5-initial", "5C-development-only", "6-qualification"):
            files.append(self.panel / "interventions.json")
        if (self.panel / "positions.json").is_file():
            files.append(self.panel / "positions.json")
        files += [p for name in ("check", "scenes", "position-controls", "geometry")
                  for p in (self.panel / name).rglob("*") if p.is_file()]
        return {str(p.relative_to(self.panel)): digest(p) for p in files}

    def load_plan(self):
        self.guard()
        admission = _strict_json_line((self.panel / "admitted.json").read_bytes())
        plan = _strict_json_line((self.panel / "plan.json").read_bytes())
        if self.lock.get("recovery_scope") == D2_SCOPE:
            check_d2_plan(self.lock, plan)
        if "geometry_retries" in self.lock:
            journal = _strict_json_line((self.panel / "geometry/journal.json").read_bytes())["rows"]
            legacy.verify_seed_derivation(self.lock, plan, journal)
            if admission["resets"] != len(self.lock["rows"]) + len(journal):
                raise ValueError("incorrect geometry attempt count")
        if (admission["files"] != self.inventory() or admission["registration"] != self.registration
                or plan.get("workspace_sampling") != self.lock.get("workspace_sampling")
                or plan.get("network_retry") != self.lock.get("network_retry")
                or plan.get("geometry_policy") != self.lock.get("geometry_policy")
                or plan["registration_sha256"] != self.registration or plan["ledger"] != str(self.ledger)
                or plan["channel"] != CHANNEL or plan["author_settings"] != ACTOR
                or plan.get("platform_audit") != self.lock.get("platform_audit")
                or plan["snapshot_sha256"] != self.lock["snapshot"]
                or plan["cli_version"] != self.lock["cli_version"]):
            raise ValueError("admission differs from registered inputs")
        return plan

    def before_request(self, phase):
        # The author also calls this with "reserve" inside an active episode.
        if phase == "new_slot":
            reserve_window()
        self.guard()
        if (not self.grant or legacy.verify_external_authorization(
                **self.auth, run=True, consume_nonce=False) != self.grant):
            raise ValueError(f"operation expired or revoked at {phase}")
        if (self.lock["stage"] in ("5-initial", "5C-development-only", "6-qualification")
                and self.grant.get("review_sha256") != self.review_binding()):
            raise ValueError("stage review has changed")
        if subprocess.check_output(["codex", "--version"], text=True).strip() != self.lock["cli_version"]:
            raise ValueError("Codex version changed")
        if shutil.disk_usage(self.panel).free < 5 * 1024**3:
            raise ValueError("insufficient storage for current slot")

    def route(self, row, plan):
        slot = self.panel / row["case"] / "0000"
        info = inspect_slot(slot)
        if info.status == "unstarted":
            return "unstarted"
        if info.status not in ("complete", "needs_replay_only"):
            return disposition(info, verified=False)
        verify_slot_identity(slot, row, plan=plan, batch_dir=self.panel, require_complete=info.has_score_json)
        return disposition(info, verified=True)

    def replay(self, i, lane):
        # Independent process has neither operator credentials nor author configuration.
        env = {k: v for k, v in os.environ.items() if k in {
            "PATH", "HOME", "LANG", "PYTHONPATH", "LIBERO_CONFIG_PATH", "MUJOCO_GL",
            "MUJOCO_EGL_DEVICE_ID", "PYOPENGL_PLATFORM", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
            "VERICAP_DEV_DECLARATIONS", "VERICAP_EVIDENCE_ROOT", "MPLCONFIGDIR", "PYTHONDONTWRITEBYTECODE",
        }}
        cmd = [sys.executable, "-B", str(legacy.REPO / "scripts/vericap_program_pilot.py"),
               self.panel.name, "--worker", str(i), "replay"]
        if lane is not None:
            env["VERICAP_SIMULATION_FD"] = str(lane)
        with (self.panel / f"{i:04d}-replay-{time.time_ns()}.log").open("xb") as log:
            subprocess.run(cmd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT,
                           pass_fds=() if lane is None else (lane,))

    def run(self, *, offline=False):
        plan = self.load_plan()
        if plan["stage"] == "5C-development-only":
            from vericap_subscription_expansion import windows

            return windows(self, plan, offline=offline)
        # Claim capacity before consuming a grant or reserving an opportunity.
        # Offline reconciliation uses a lane only if a replay is actually needed.
        with (nullcontext() if offline else development_lane()) as lane:
            return self._run(plan, lane=lane, offline=offline)

    def _run(self, plan, *, lane, offline):
        done = []
        initial = plan["stage"] == "5-initial"
        lookup = {r["case"]: (i, r) for i, r in enumerate(plan["rows"])}
        order = self.lock["execution_order"] if initial else [
            dict(kind="libero", key=r["case"]) for r in plan["rows"]]
        stop = None
        for entry in order:
            if initial and self.lock.get("complete_registered") != 130 and (stop := initial_stop(done)):
                break
            if entry["kind"] == "platform":
                existing = self.platform_case(entry["key"], done, offline=offline, lane=lane)
                if existing is None:
                    break
                done.append(existing)
                if existing["alerts"]:
                    break
                continue
            i, row = lookup[entry["key"]]
            rec = self.run_one(plan, i, row, done, lane=lane, offline=offline)
            if rec is None:
                break
            done.append(rec)
            if rec["alerts"]:
                break
        history = self.reconcile(done)
        if plan["stage"] == "6-qualification":
            receipt = self.path.parent / "expansion-receipt.json"
            if digest(receipt) != self.lock["accepted_expansion_sha256"]:
                raise ValueError("expansion receipt changed")
            failed = _strict_json_line(receipt.read_bytes())["failed_single_sources"]
            return dict(qualification_decision(done, plan, failed_sources=failed),
                        attempts=len(history), registration=self.registration)
        if plan["stage"] == "5-validation":
            report = diagnostic_decision(plan, done, legacy._pairs(self.panel, done))
            if report["attempts"] != len(history):
                raise ValueError("validation author ledger mismatch")
            return dict(report, registration_sha256=self.registration, snapshot=self.lock["snapshot"])
        if initial:
            pairs = legacy._pairs(self.panel, [r for r in done if r["kind"] == "libero"])
            return dict(decide(self.lock, done, pairs), pairs=pairs, early_stop=stop, snapshot=self.lock["snapshot"],
                        registration_sha256=self.registration)
        return dict(registered=len(plan["rows"]), completed=len(done), attempts=len(history),
                    strict=sum(r["strict"] for r in done), alerts=[r["alerts"] for r in done if r["alerts"]],
                    pairs=[] if plan["stage"] == "5-recovery" else legacy._pairs(self.panel, done))

    def run_one(self, plan, i, row, done, *, lane, offline):
        case = row["case"]
        slot = self.panel / case / "0000"
        reserved = self.panel / (case + ".reserved")
        terminal = self.panel / (case + ".terminal")
        route = self.route(row, plan)
        if route == "unstarted":
            if reserved.exists() or terminal.exists() or slot.exists():
                raise ValueError("prior reservation, review before continuation")
            if offline:
                return None
            if done is not None:
                self.reconcile(done)
            if self.grant is None:
                self.authorize(run=True)
            # 5C checks availability before the outer journal claims a slot.
            if plan["stage"] != "5C-development-only":
                self.before_request("new_slot")
            backend = None
            if row["arm"] == "model":
                backend = SubscriptionAuthor(ledger=self.ledger, registration=self.registration,
                                             opportunity=str(slot.relative_to(self.panel)),
                                             max_requests=self.lock["budget"]["model_attempts_max"],
                                             network_retry=self.lock.get("network_retry") == "same-slot-v1",
                                             recovery_only=plan["stage"] == "5-recovery",
                                             cli_version=self.lock["cli_version"], authorize=self.before_request)
            save_new(reserved, dict(case=case, ordinal=i, registration=self.registration,
                                    initial=row["expected_initial"], started=time.time()))
            worker(self.panel, row, plan["planner"], "native", plan=plan, subscription=backend,
                   expected_snapshot_sha256=self.lock["snapshot"])
            route = self.route(row, plan)
        if (not reserved.is_file() or read(reserved)["registration"] != self.registration
                or read(reserved)["ordinal"] != i or read(reserved)["case"] != case
                or read(reserved)["initial"] != row["expected_initial"]):
            raise ValueError("missing or altered reservation")
        if route == "replay_only" and not terminal.exists():
            self.replay(i, lane)
            route = self.route(row, plan)
        if route != "read_only":
            raise ValueError(f"{case} halted for reconciliation: {route}")
        rec = legacy._terminal_libero(self.panel, plan, row, expected_snap=self.lock["snapshot"])
        if terminal.exists():
            if read(terminal) != rec:
                raise ValueError("changed terminal")
        else:
            save_new(terminal, rec)
        return rec

    def platform_case(self, case, done, *, offline, lane):
        terminal = self.panel / "platforms" / (case + ".terminal")
        reserved = terminal.with_suffix(".reserved")
        snapshot = self.lock["snapshot"]
        case_path = legacy.platform_case_path(self.panel, case)
        if reserved.is_symlink() or terminal.is_symlink():
            raise ValueError("indirect platform marker")
        if reserved.is_file() and read(reserved) != dict(case=case, snapshot=snapshot,
                                                        platform_audit=self.lock["platform_audit"],
                                                        admission=digest(self.panel/"admitted.json")):
            raise ValueError("altered platform reservation")
        if terminal.is_file():
            receipt = read(terminal)
            if (not reserved.is_file() or receipt["dir"] != str(case_path)
                    or legacy._sha256_json(receipt) != legacy._sha256_json(
                        legacy.verify_platform_receipt(case_path, self.lock, case, expected_snap=snapshot))):
                raise ValueError("platform receipt changed")
            return receipt
        prior = reserved.is_file() or case_path.exists()
        if prior and (not reserved.is_file() or not (case_path / "native.json").is_file()):
            raise ValueError("unfinished platform delivery requires reconciliation")
        if not prior and offline:
            return None
        self.reconcile(done)
        if not prior:
            if self.grant is None:
                self.authorize(run=True)
            self.before_request("new_slot")
        needs_lane = lane is None and not (case_path / "replay.json").is_file()
        with (development_lane() if needs_lane else nullcontext(lane)) as fd:
            receipt = legacy._run_platform_case(self.panel, self.lock, case, expected_snap=snapshot,
                                                runtime_root=ROOT, replay_only=prior, lane=fd, owner=self.owner)
        save_new(terminal, receipt)
        return receipt

    def reconcile(self, done):
        history, pending = ledger_state(self.ledger)
        charged = [e["attempt_id"] for v in history.values() for e in v[2::3]]
        if pending or charged != [a for r in done if r["kind"] == "libero" for a in r["attempts"]]:
            raise ValueError("unresolved, orphaned or unmatched delivery")
        return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("preflight", "run", "reconcile"))
    parser.add_argument("registration", type=Path)
    parser.add_argument("exposure", type=Path)
    opts = parser.parse_args()
    supervisor = Panel(opts.registration.resolve(), opts.exposure.resolve())
    with supervisor.exclusive():
        result = (supervisor.preflight() if opts.operation == "preflight"
                  else supervisor.run(offline=opts.operation == "reconcile"))
        print(json.dumps(result, ensure_ascii=False))
