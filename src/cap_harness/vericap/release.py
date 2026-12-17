"""Freeze and exchange simulation-only manifests with independent receipts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
import fcntl
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from cap_harness.validation.evaluators.contact_score import score_contact_settlement

from .evidence import (
    CHECKER_VERSION,
    DAG_CHECKER,
    DAG_PROTOCOL,
    DECISION_PROTOCOLS,
    LEGACY_DAG_CHECKER,
    PLACER_VERSION,
    SCHEMA_VERSION,
)

STRATEGIES = ("forelook", "direct_tau", "outcome_reuse")
IMPLEMENTATIONS = {"old": "top-grasp-v1", "new": "top-grasp-v3"}
PERMISSIONS = ("task_development", "tested_domain", "default")
STAGE_PROFILES = {
    "rail_precision": 28, "rail_guarded": 28,
    "nested_base": 63, "nested_slow": 63, "nested_soft": 63, "nested_seat": 63,
    "drawer_lift": 8, "drawer_both": 8,
    "view_precision": 28, "view_guarded": 28,
    "drawer_lower": 8, "precision_close": 28, "guarded_close": 28, "nest_align": 63,
    "withdraw_check": 28, "withdraw_track": 28,
    "nested_grip": 63, "nested_lift": 63, "nested_lower": 63,
    "fixed36": 40, "pan_grip": 40, "entry_track": 40, "pan_both": 40,
}
PAIRED_PROFILES = frozenset({"paired_00", "paired_01", "paired_10", "paired_11", "regrasp", "landing", *STAGE_PROFILES})
CONTACT_SCORING_PROTOCOL = "vericap-contact-settle-v1"
INDEPENDENT_PROTOCOLS = frozenset({
    DAG_PROTOCOL, "stage-dag-v1", "stage3-contact-v1", "stage4-contact-v1",
    "stage4-contact-v2", "vericap-open-v1", "vericap-open-v2", "vericap-open-v3", CONTACT_SCORING_PROTOCOL,
})
TECHNICAL_TERMINATIONS = frozenset({"harness_error", "provider_error", "user_interrupt"})
PICK_PLACE_PROTOCOLS = ("pick-place-v1", "pick-place-v2", "pick-place-v3")
SCORE_STATES = ("true", "false", "unknown", "technical_missing", "not_started")


def receipt_bool(value: object) -> bool | None:
    """Return a label only when the receipt contains an actual Boolean."""
    return value if type(value) is bool else None


def is_technical_receipt(receipt: Mapping, outcome: Mapping, audit: Mapping | None = None) -> bool:
    failure = receipt.get("failure")
    reason = outcome.get("termination_reason")
    return (
        (isinstance(reason, str) and reason in TECHNICAL_TERMINATIONS)
        or (isinstance(failure, Mapping) and failure.get("category") == "infrastructure")
        or bool(audit and audit.get("evaluator_errors"))
    )


@dataclass(frozen=True)
class ReceiptScore:
    protocol: str | None
    verdict: bool | None = None
    technical_missing: bool = False
    issue: str | None = None
    started: bool = True

    @property
    def status(self) -> str:
        if not self.started:
            return "not_started"
        if self.technical_missing:
            return "technical_missing"
        if self.verdict is None:
            return "unknown"
        return "true" if self.verdict else "false"

    def fields(self) -> dict:
        return {
            "scoring_protocol": self.protocol,
            "independent_success": self.verdict,
            "score_status": self.status,
            "technical_missing": self.technical_missing,
            "score_issue": self.issue,
        }


def count_score_states(states: Iterable[str]) -> dict[str, int]:
    counts = Counter(states)
    return {state: counts[state] for state in SCORE_STATES}


def _score_contact_receipt(audit, *, declaration, strategy_steps, scoring_steps) -> ReceiptScore:
    protocol = CONTACT_SCORING_PROTOCOL
    if not isinstance(declaration, Mapping) or not declaration:
        return ReceiptScore(protocol, issue="missing or invalid contact audit declaration")
    try:
        score = score_contact_settlement(
            audit, strategy_steps=strategy_steps, scoring_steps=scoring_steps, declaration=declaration,
        )
    except ValueError as exc:
        return ReceiptScore(protocol, issue=str(exc))
    settlement = audit.get("settlement")
    if score.terminal is None and isinstance(settlement, Mapping):
        if settlement.get("status") in ("observation_missing", "native_step_failed"):
            return ReceiptScore(protocol, technical_missing=True, issue="technical settlement interruption")
    return ReceiptScore(protocol, score.terminal)


def score_external_receipt(
    path: Path, *, declaration: Mapping | None, started: bool,
) -> tuple[ReceiptScore, Mapping | None]:
    """Score an offline contact-settlement receipt and return its audit for pairing."""
    protocol = CONTACT_SCORING_PROTOCOL
    if not started:
        return ReceiptScore(protocol, started=False), None
    record = _read_scoring_file(path)
    if not record:
        return ReceiptScore(protocol, technical_missing=True, issue="missing or invalid independent receipt"), None
    audit = record.get("audit", record)
    if not isinstance(audit, Mapping) or not audit:
        return ReceiptScore(protocol, technical_missing=True, issue="invalid independent audit"), None
    if is_technical_receipt({}, {"termination_reason": record.get("termination", audit.get("termination"))}, audit):
        return ReceiptScore(protocol, technical_missing=True, issue="technical evaluation failure"), audit
    return _score_contact_receipt(
        audit, declaration=declaration, strategy_steps=record.get("strategy_steps", audit.get("strategy_steps")),
        scoring_steps=record.get("score_steps", record.get("settlement_steps", audit.get("settlement_steps"))),
    ), audit


def score_receipt(
    receipt: Mapping | None, audit: Mapping | None, outcome: Mapping, evaluator: Mapping | None = None,
    *, declaration: Mapping | None = None,
) -> ReceiptScore:
    """Read an evaluator result under the version declared in the available receipts."""
    public, independent = receipt or {}, audit or {}
    declarations = [
        value for value in (
            outcome.get("scoring_protocol"),
            public.get("scoring_protocol", public.get("protocol")),
            independent.get("scoring_protocol"),
        ) if value is not None
    ]
    protocol = declarations[0] if declarations else None
    if any(not isinstance(value, str) or value != protocol for value in declarations):
        return ReceiptScore(None, issue="conflicting or invalid scoring protocol declarations")
    if is_technical_receipt(public, outcome, evaluator) or is_technical_receipt(public, outcome, audit):
        return ReceiptScore(protocol, technical_missing=True, issue="technical evaluation failure")
    for item, name in ((receipt, "public VeriCaP"), (audit, "independent VeriCaP"), (evaluator, "evaluator")):
        if item is not None and not item:
            return ReceiptScore(protocol, issue=f"invalid {name} receipt")

    if protocol in INDEPENDENT_PROTOCOLS:
        if receipt is None or audit is None:
            missing = [name for name, item in (("public", receipt), ("independent", audit)) if item is None]
            return ReceiptScore(protocol, issue=f"missing {' and '.join(missing)} VeriCaP receipt")
        if protocol == CONTACT_SCORING_PROTOCOL:
            settlement = independent.get("settlement")
            if isinstance(settlement, Mapping):
                paired_fields = (
                    ("task_success", settlement, "native_at_policy_stop"),
                    ("strategy_native_at_stop", settlement, "native_at_policy_stop"),
                    ("scoring_native_final", independent, "native_success"),
                    ("scoring_status", settlement, "status"),
                    ("scoring_step_budget", settlement, "budget"),
                    ("scoring_native_first_success_step", settlement, "first_success_step"),
                )
                for outcome_key, evidence, audit_key in paired_fields:
                    if outcome_key in outcome and audit_key in evidence:
                        left, right = outcome[outcome_key], evidence[audit_key]
                        if type(left) is not type(right) or left != right:
                            return ReceiptScore(protocol, issue=f"{outcome_key} disagrees with independent receipt")
            score = _score_contact_receipt(
                independent, declaration=declaration, strategy_steps=outcome.get("strategy_steps_executed"),
                scoring_steps=outcome.get("scoring_steps_executed"),
            )
        else:
            score = ReceiptScore(protocol, receipt_bool(independent.get("protocol_success")))
        if not score.issue and "protocol_success" in outcome and outcome["protocol_success"] is not score.verdict:
            return ReceiptScore(protocol, issue="outcome protocol_success disagrees with independent score")
        return score

    if protocol is None and receipt is None and audit is None:
        verdict = receipt_bool(outcome.get("protocol_success"))
        if evaluator is not None and "protocol_success" in evaluator:
            if evaluator["protocol_success"] is not verdict:
                return ReceiptScore(None, issue="outcome protocol_success disagrees with evaluator receipt")
        return ReceiptScore(None, verdict)
    if protocol not in (None, *PICK_PLACE_PROTOCOLS):
        return ReceiptScore(protocol, issue="unsupported scoring protocol")
    caller = public.get("contract", public.get("caller"))
    if caller == "table":
        conditions = (
            receipt_bool(independent.get("placed")),
            receipt_bool(independent.get("episode_protected", independent.get("protected"))),
        )
        verdict = False if False in conditions else True if all(conditions) else None
        return ReceiptScore(protocol, verdict)
    if receipt is None:
        return ReceiptScore(protocol, issue="missing public VeriCaP receipt")
    return ReceiptScore(protocol, receipt_bool(outcome.get("task_success")) if protocol in PICK_PLACE_PROTOCOLS else None)


def evaluate_receipt(
    receipt: Mapping, audit: Mapping, outcome: Mapping, *, declaration: Mapping | None = None,
) -> bool | None:
    """Return the independent verdict for callers that only need its value."""
    return score_receipt(receipt, audit or None, outcome, declaration=declaration).verdict


@dataclass(frozen=True)
class Manifest:
    version: str
    scope: str
    strategy: str = "forelook"
    reference: str = "old"
    requested_mode: str | None = None
    permission: str = "task_development"
    checker: str | None = None
    placer: str | None = None
    schema_version: int = SCHEMA_VERSION
    old_implementation: str = IMPLEMENTATIONS["old"]
    new_implementation: str = IMPLEMENTATIONS["new"]
    min_support: int = 2
    pairs_file: str | None = None
    execution_profile: str = "stage2"
    diagnostic_handoff_pose: bool = False
    contact_arm: str | None = None
    contact_audit_file: str | None = None
    defer_images: bool = False
    open_evidence: bool = False
    open_skillset: str | None = None

    def __post_init__(self) -> None:
        supported_checker = (
            "rgbd-attachment-v3" if self.scope.startswith("libero-pro:") else CHECKER_VERSION
        )
        supported_placer = (
            "attachment-place-v3" if self.scope.startswith("libero-pro:") else PLACER_VERSION
        )
        if self.checker is None:
            object.__setattr__(self, "checker", supported_checker)
        if self.placer is None:
            object.__setattr__(self, "placer", supported_placer)
        if (
            not self.version or len(self.scope.split(":")) != 3 or self.strategy not in (*STRATEGIES, "reference")
            or self.reference not in IMPLEMENTATIONS or self.permission not in PERMISSIONS
            or self.requested_mode not in (None, *IMPLEMENTATIONS)
            or self.min_support < 1
            or self.execution_profile not in {"stage2", "stage3", "stage4", "adaptive", "measured", "fused", "coupled", *PAIRED_PROFILES}
            or (self.execution_profile in PAIRED_PROFILES and (
                self.permission != "task_development" or self.strategy != "reference"
                or self.scope not in {f"libero-pro:libero_90:{i}" for i in (8, 28, 40, 63)}
                or (self.execution_profile in STAGE_PROFILES
                    and self.scope != f"libero-pro:libero_90:{STAGE_PROFILES[self.execution_profile]}")
                or (self.execution_profile in {"regrasp", "landing"} and self.scope != "libero-pro:libero_90:63")
                or self.requested_mode is not None or self.pairs_file is not None
            ))
            or type(self.defer_images) is not bool
            or (self.defer_images and not self.scope.startswith("libero-pro:"))
            or type(self.open_evidence) is not bool
            or (self.open_evidence and self.contact_arm != "open")
            or (self.open_skillset is not None and (
                self.contact_arm != "open" or not isinstance(self.open_skillset, str) or not self.open_skillset
            ))
            or (self.execution_profile in {"stage3", "stage4", "adaptive", "measured", "fused", "coupled"} and self.permission != "task_development")
            or (self.diagnostic_handoff_pose and (
                self.execution_profile not in {"stage3", "stage4"} or self.scope != "libero-pro:libero_90:40"
            ))
            or bool(self.contact_arm) != bool(self.contact_audit_file)
            or (self.contact_arm is not None and (
                self.execution_profile not in {"stage3", "stage4"} or not self.scope.startswith("libero-pro:")
                or self.contact_arm not in {"A", "C", "B", "BC", "D", "alternate", "open", "open-geometry"}
            ))
        ):
            raise ValueError("invalid VeriCaP manifest")
        if (
            self.checker not in {supported_checker, DAG_CHECKER, LEGACY_DAG_CHECKER}
            or (self.placer, self.schema_version) != (supported_placer, SCHEMA_VERSION)
            or (self.old_implementation, self.new_implementation) != tuple(IMPLEMENTATIONS.values())
        ):
            raise ValueError("manifest incompatible with loaded implementation, checker or handoff")

    @classmethod
    def load(cls, path: Path) -> Manifest:
        return cls.from_record(read_json(path), path.parent)

    @classmethod
    def from_record(cls, record: dict, base: Path) -> Manifest:
        result = cls(**record)
        if result.pairs_file is not None:
            result = replace(result, pairs_file=str((base / result.pairs_file).resolve()))
        if result.contact_audit_file is not None:
            result = replace(result, contact_audit_file=str((base / result.contact_audit_file).resolve()))
        if result.open_skillset is not None:
            result = replace(result, open_skillset=str((base / result.open_skillset).resolve()))
        return result


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _read_scoring_file(path: Path) -> dict | None:
    try:
        value = read_json(path)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _scoring_files(root: Path) -> tuple[dict | None, dict | None, dict | None, dict | None]:
    return (
        _read_scoring_file(root / "source/vericap.json"),
        _read_scoring_file(root / "evaluation/vericap.json"),
        _read_scoring_file(root / "evaluation/protocol.json"),
        _read_scoring_file(root / "source/contact-audit.json"),
    )


def score_run_receipt(root: Path, outcome: Mapping | None = None) -> ReceiptScore:
    if outcome is None:
        outcome = _read_scoring_file(root / "outcome.json")
        if not outcome:
            return ReceiptScore(None, technical_missing=True, issue="missing or invalid outcome.json")
    public, independent, evaluator, declaration = _scoring_files(root)
    return score_receipt(public, independent, outcome, evaluator, declaration=declaration)


def native_prefix(root: Path, decision_step: int | None) -> list | None:
    trace = root / "episode/native-actions.jsonl"
    if decision_step is None or not trace.is_file():
        return None
    issued, observed = [], []
    for line in trace.read_text().splitlines():
        entry = json.loads(line)
        if entry["step"] > decision_step:
            break
        if entry["phase"] == "issued":
            issued.append(entry["action"])
        if entry["phase"] == "observation_ready":
            observed.append(entry["step"])
    return issued if observed == list(range(1, decision_step + 1)) and len(issued) == decision_step else None


def load_receipt(root: Path) -> dict:
    public, independent, evaluator, declaration = _scoring_files(root)
    outcome = read_json(root / "outcome.json")
    score = score_receipt(public, independent, outcome, evaluator, declaration=declaration)
    receipt = dict(public or {})
    audit = independent or {}
    if independent:
        receipt.update(audit=independent, layout=audit.get("layout"), decision_layout=audit.get("decision_layout"))
    receipt["native_terminal"] = receipt_bool(outcome.get("task_success"))
    receipt["program_ok"] = receipt_bool(outcome.get("program_ok"))
    receipt["protocol_success"] = receipt_bool(outcome.get("protocol_success"))
    receipt["technical_missing"] = score.technical_missing
    receipt["native_prefix"] = native_prefix(root, audit.get("decision_step"))
    receipt["evaluation_terminal"] = score.verdict
    if score.issue is not None:
        receipt["evaluation_issue"] = score.issue
    reset_path = root / "run.json"
    if reset_path.is_file():
        run = read_json(reset_path)
        capture = run["capture"]
        receipt["conditions"] = [
            run["init_mode"], capture["max_steps"], capture["camera_width"], capture["camera_height"],
        ]
    source = root / "source/program.py"
    if source.is_file():
        receipt["caller_source"] = source.read_text(encoding="utf-8")
    return receipt


def validate_confirmation(
    candidate: Manifest, development: dict, confirmations: list[dict], *, reference: Manifest,
) -> None:
    """Compare complete candidate and active policies at task-development scope."""
    if candidate.permission != "task_development" or candidate.requested_mode is not None:
        raise ValueError("confirmation only grants task-development activation")
    if not any(
        isinstance(pair, (list, tuple)) and len(pair) == 2
        and isinstance(pair[0], dict) and isinstance(pair[1], dict)
        and (pair[0].get("mode"), pair[1].get("mode")) == ("old", "new")
        and all(row.get("scope") == candidate.scope and row.get("protocol") in DECISION_PROTOCOLS
                and row.get("run_dir") and row.get("layout_id")
                and row.get("technical_missing") is not True for row in pair)
        and pair[0]["layout_id"] == pair[1]["layout_id"]
        for pair in development.get("pairs", ())
    ):
        raise ValueError("confirmation requires a complete registered development pair for this scope")
    by_version = {item["manifest"]["version"]: item for item in confirmations}
    if len(confirmations) != 2 or set(by_version) != {reference.version, candidate.version}:
        raise ValueError("confirmation needs one active-manifest and one candidate-manifest receipt")
    old, new = (by_version[manifest.version] for manifest in (reference, candidate))
    if old.get("mode") not in {"old", "new"} or new.get("mode") not in {"old", "new"} or old["mode"] == new["mode"]:
        raise ValueError("confirmation must exercise different dispatched modes")
    matching = ("scope", "layout", "decision_layout", "caller", "protocol", "conditions", "caller_source")
    if any(old.get(key) != new.get(key) for key in matching):
        raise ValueError("confirmation receipts do not share a layout, caller and decision point")
    if (old.get("audit") or {}).get("schema") != (new.get("audit") or {}).get("schema"):
        raise ValueError("confirmation must compare the same evaluation schema")
    if old.get("native_prefix") is None or new.get("native_prefix") != old["native_prefix"]:
        raise ValueError("confirmation needs a matched observed native-action prefix")
    if (
        old["scope"] != candidate.scope or not old["layout"] or not old["decision_layout"]
        or old["layout"] in development["layouts"] or old.get("protocol") not in DECISION_PROTOCOLS
    ):
        raise ValueError("confirmation must use the current protocol and an independent layout")
    for expected, item in ((reference, old), (candidate, new)):
        if Manifest(**item["manifest"]) != expected:
            raise ValueError("confirmation disagrees with a frozen manifest or forced the mode")
        if item.get("origin") == "constructed_probe":
            raise ValueError("injected diagnostics cannot confirm a release")
        audit = item.get("audit") or {}
        if item["protocol"] == DAG_PROTOCOL:
            checks = (item.get("terminal"), item.get("holding"), audit.get("holding"),
                      audit.get("protocol_success"), audit.get("stage_protected"))
        else:
            checks = (item.get("holding"), item.get("placed"), audit.get("lifted"), audit.get("placed"))
        if (
            item.get("evaluation_terminal") is not True
            or item.get("program_ok") is not True
            or item.get("stage_protected") is not True or item.get("episode_protected") is not True
            or any(value is not True for value in checks) or item.get("handoff") is None
            or audit.get("episode_protected") is not True
        ):
            raise ValueError("confirmation contains a failed or unknown required outcome")


def features_compatible(source: dict | None, requested: dict) -> bool:
    if source is None:
        return False
    categorical = set(source) | set(requested)
    categorical.discard("width_m")
    if any(source.get(key) != requested.get(key) for key in categorical):
        return False
    old_width, new_width = source.get("width_m"), requested.get("width_m")
    if old_width is None or new_width is None:
        return old_width is new_width
    return abs(old_width - new_width) <= 0.008


def matching_pairs(
    pool: dict, scope: str, features: dict, caller: str, *, direct: bool, requirement=None, protocol=None,
) -> list:
    """Count each physical layout once for a given public query."""
    matches = {}
    for old, new in pool.get("pairs", []):
        if old["scope"] != scope or any(
            (protocol is not None and row.get("protocol") != protocol)
            or not features_compatible(row.get("features"), features)
            or (requirement is not None and requirement.protect and (
                row.get("protected_role") != requirement.protected_role
                or row.get("protection_window") != requirement.protection_window
            ))
            for row in (old, new)
        ):
            continue
        same_caller = old["caller"] == caller
        if direct and not same_caller:
            continue
        layout = old["layout_id"] if "layout_id" in old else tuple(old["layout"])
        if layout not in matches or same_caller:
            matches[layout] = (old, new)
    return list(matches.values())


class ReleaseStore:
    """Atomic local pointer and development-scoped publication records."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def active(self) -> Manifest:
        state = read_json(self.path)
        version = state["active"]
        if version is None or version in state["revoked"]:
            raise ValueError("release store has no eligible active manifest")
        return Manifest.from_record(state["manifests"][version], self.path.parent)

    def update(
        self, action: str, *, manifest: Manifest | None = None,
        development: Path | None = None, confirmation: tuple[Path, ...] = (),
        version: str | None = None,
        checker: str | None = None,
    ) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if action == "initialize":
                if self.path.exists() or manifest is None:
                    raise ValueError("initialize needs an unused store and an anchor")
                if manifest.reference != "old" or manifest.requested_mode is not None:
                    raise ValueError("anchor must use the in-use implementation")
                if manifest.strategy != "reference" or manifest.permission != "task_development":
                    raise ValueError("phase 1 anchor must pin the task-development reference")
                state = {
                    "active": manifest.version, "anchor": manifest.version,
                    "manifests": {manifest.version: asdict(manifest)},
                    "revoked": [], "evidence": {}, "previous": None,
                }
            else:
                state = read_json(self.path)
                if action == "publish":
                    if manifest is None or development is None or manifest.version in state["manifests"]:
                        raise ValueError("publish needs a new manifest and development receipts")
                    if manifest.scope != state["manifests"][state["anchor"]]["scope"]:
                        raise ValueError("manifest scope differs from this release store")
                    reference = self.active()
                    paired_evidence = read_json(development)
                    validate_confirmation(
                        manifest, paired_evidence, [load_receipt(path) for path in confirmation],
                        reference=reference,
                    )
                    if manifest.pairs_file is not None:
                        pool = read_json(Path(manifest.pairs_file))
                        if any(pool.get(key) != paired_evidence.get(key) for key in ("pairs", "layouts")):
                            raise ValueError("published pool must use the registered development pairs and layouts")
                        pool_path = self.path.parent / f"{self.path.stem}-pool-{len(state['manifests'])}.json"
                        atomic_json(pool_path, pool)
                        manifest = replace(manifest, pairs_file=str(pool_path.resolve()))
                    state["manifests"][manifest.version] = asdict(manifest)
                    state["evidence"][manifest.version] = {
                        "reference": reference.version,
                        "development": str(development.resolve()),
                        "confirmations": [str(path.resolve()) for path in confirmation],
                    }
                    state["previous"], state["active"] = state["active"], manifest.version
                elif action == "activate":
                    if version not in state["manifests"] or version in state["revoked"]:
                        raise ValueError("version is unavailable or revoked")
                    if version != state["active"]:
                        state["previous"], state["active"] = state["active"], version
                elif action == "revoke-by-checker":
                    versions = [
                        key for key, record in state["manifests"].items() if record["checker"] == checker
                    ]
                    if not versions:
                        raise ValueError("checker has no registered manifests")
                    state["revoked"] = list(dict.fromkeys((*state["revoked"], *versions)))
                    if state["active"] in versions:
                        state["active"] = next((
                            key for key in (state["previous"], state["anchor"])
                            if key is not None and key not in state["revoked"]
                        ), None)
                        state["previous"] = None
                elif action in {"rollback", "revoke"}:
                    if action == "revoke":
                        version = version or state["active"]
                        if version == state["anchor"] or version not in state["manifests"]:
                            raise ValueError("only a known candidate may be revoked")
                        if version not in state["revoked"]:
                            state["revoked"].append(version)
                    if action == "rollback" or version == state["active"]:
                        target = state["previous"]
                        if target is None or target in state["revoked"]:
                            anchor = state["anchor"]
                            target = anchor if anchor not in state["revoked"] else None
                        state["active"], state["previous"] = target, None
                else:
                    raise ValueError(f"unknown release operation: {action}")
            atomic_json(self.path, state)
        return state
