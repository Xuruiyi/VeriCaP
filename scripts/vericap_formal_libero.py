"""Read-only projection of admitted LIBERO receipts onto the formal roster."""

from pathlib import Path

from vericap_aspire_worker import HEIGHT, WIDTH, Episode
from vericap_astra_subscription import ACTOR, CHANNEL, ledger_state
from vericap_formal_results import Outcome
from vericap_formal_roster import state_count

from cap_harness.validation.common_replay import PROTOCOL, score_common_receipt
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.validation.evaluators.contact_score import conjunction
from cap_harness.validation.evaluators.support_impulse import review_support
from cap_harness.vericap.programs.author_ledger import _strict_json_line
from cap_harness.vericap.programs.expansion import content_id
from cap_harness.vericap.programs.recovery_audit import verify_slot_identity


def bind_saved(position, admission):
    """Reconstruct worker inputs from the evaluated language, episode and stable reset."""
    ep = Episode(**admission["episode"])
    scope = ep.scope
    i = position["saved_index"]
    task = position["task"]
    if task.startswith("Environment/"):
        if (position["binding"] != "verified_official_pair"
                or admission.get("pair_id") != position["pair_id"]
                or admission.get("state_id") != position["state_id"]
                or admission.get("scope") != scope or position["scope"] != scope
                or admission["bddl_id"] != position["bddl_id"]
                or admission["declaration_id"] != position["declaration_id"]
                or content_id(admission["language"]) != position["language_id"]
                or task != admission.get("task")
                or ep.task_id != int(task.rsplit("/", 1)[-1])):
            raise ValueError("missing official Environment binding")
    elif position["binding"] != "registered" or task != scope:
        raise ValueError("different saved task or incompatible backend")
    panel = "cross_task" if ep.suite == "libero_90" else "reliability"
    if (position["panel"] != panel or position["slot"] != f"{panel}/{task}/{i}"
            or admission["slot"] != position["slot"] or ep.benchmark != "libero-pro"
            or type(ep.task_id) is not int or ep.task_id < 0 or not ep.suite.isidentifier()
            or type(i) is not int or i not in range(5) or type(admission["saved_index"]) is not int
            or admission["saved_index"] != i or type(ep.seed) is not int or type(position["seed"]) is not int
            or ep.seed != position["seed"] or ep.seed != i+1 or ep.init_mode != "saved"
            or ep.identity() != admission["episode"] or ep.max_steps != 2200 or ep.camera != "agentview"
            or (ep.width, ep.height) != (WIDTH, HEIGHT)
            or type(admission["index"]) is not int or admission["index"] < 0
            or any(type(admission[k]) is not str or not admission[k].strip()
                   for k in ("language", "expected_initial", "declaration_id", "state_id", "bddl_id"))):
        raise ValueError("wrong formal saved-state or instruction binding")
    return dict(case=f"eval_{admission['index']:04d}", index=admission["index"], slot=i,
                episode=ep.identity(), saved_index=i, instruction=admission["language"],
                expected_initial=admission["expected_initial"], planner="v5-astra", arm="model")


def bind_saved_panel(positions, admissions, *, version, registration):
    """Construct a one-to-one saved-worker plan in the frozen LIBERO order."""
    if not positions or not all(type(x) is str and x.strip() for x in (version, registration)):
        raise ValueError("missing frozen saved panel identity")
    rows = []
    tasks = {}
    directories = {}
    counts = {}
    for position, admission in zip(positions, admissions, strict=True):
        if admission["version"] != version or admission["registration"] != registration:
            raise ValueError("mixed saved-state registrations")
        row = bind_saved(position, admission)
        task = position["task"]
        identity = (row["case"], row["instruction"], admission["bddl_id"], admission["declaration_id"])
        if (directories.setdefault(row["case"], task) != task or tasks.setdefault(task, identity) != identity
                or row["slot"] != counts.get(task, 0) or (row["slot"] and rows[-1]["case"] != row["case"])):
            raise ValueError("aliased task directory or inconsistent saved group")
        counts[task] = row["slot"] + 1
        rows.append(row)
    if any(n != 5 and not (n == 3 and state_count(task) == 3 and task.startswith(
            ("libero-pro:libero_", "Environment/"))) for task, n in counts.items()):
        raise ValueError("incomplete or repeated saved group")
    return rows


def _read(path):
    if not path.is_file() or path.absolute() != path.resolve():
        raise ValueError("missing or indirect evidence")
    return _strict_json_line(path.read_bytes())


def plan_path(panel, plan, row):
    """An immutable saved-state plan per admitted group, sharing a single journal."""
    if "saved_group" not in plan:
        return panel / "plan.json"
    index = plan["saved_group"]
    width = plan.get("saved_count", 5)
    if (type(index) is not int or not 0 <= index < 250 or index != row["index"]
            or type(width) is not int or width not in (3, 5) or len(plan["rows"]) != width or any(r["index"] != index for r in plan["rows"])
            or [r["slot"] for r in plan["rows"]] != list(range(width))):
        raise ValueError("wrong formal group plan")
    return panel / "plans" / f"{index:04d}.json"


def physical_fields(native, score):
    """Recalculate the primary physical result. Impulse is a separate diagnostic."""
    steps = native["steps"]
    status = native["program"]
    if (score["scoring_protocol"] != PROTOCOL or status != score["program_status"]
            or type(steps) is not int or not 0 <= steps <= 2200 or native["error"]
            or score.get("technical_missing") is not False or type(status) is not str
            or not status or status == "not_started"
            or any(type(score[k]) is not int or score[k] != steps for k in ("strategy_steps","replay_steps"))
            or type(score["scoring_steps"]) is not int or score["scoring_steps"] != (10 if steps else 0)):
        raise ValueError("unsettled formal trajectory or invalid timing")
    verdict = score_common_receipt(score)
    if any(content_id(score[k]) != content_id(v) for k, v in verdict.items()):
        raise ValueError("cached terminal differs from raw replay")
    if not steps:
        if score.get("zero_actions") is not True or score["replay_status"] != "unknown":
            raise ValueError("unexplained zero-control result")
        return dict(steps=0, program=status=="ok", independent=None, protection=None,
                    native=score.get("strategy_native_at_stop"), support_diagnostic=None, reason="zero_actions")
    if score["replay_status"] != "complete" or score.get("zero_actions"):
        raise ValueError("missing independent replay")
    protected = conjunction(r["satisfied"] for r in verdict["protection"].values())
    reason = ""
    if protected is not True:
        reason = "protection_lost" if protected is False else "protection_unknown"
    elif verdict["independent_success"] is not True:
        for label, values in (
            ("release", verdict["released"]), ("support", verdict["allowed_support"]),
            ("physical", verdict["physical_obligations"]),
            ("native_window", {"stable":verdict["native_stable_at_stop_and_ten_ticks"]}),
        ):
            if any(x is not True for x in values.values()):
                reason = label
                break
        reason = reason or "independent_unknown"
    return dict(steps=steps, program=status=="ok", independent=verdict["independent_success"],
                protection=protected, native=verdict["strategy_native_at_stop"],
                support_diagnostic=review_support(score), reason=reason)


def _settled_requests(ledger, opportunity, registration):
    history, active = ledger_state(ledger)
    if active is not None and active["opportunity"] == opportunity:
        raise ValueError("unsettled request in formal receipt")
    found = [(turn, values[-1]) for (slot, turn), values in history.items() if slot == opportunity]
    if (not 1 <= len(found) <= 3
            or any(type(turn) is not int or turn != index or last["phase"] != "finished"
                   or last["status"] != "succeeded" or last["registration"] != registration
                   for index, (turn,last) in enumerate(found))):
        raise ValueError("unregistered turn, opportunity or request count")
    attempts = tuple(r["attempt_id"] for (slot, _), values in history.items()
                     if slot == opportunity for r in values[2::3])
    if not len(found) <= len(attempts) <= 3 or len(set(attempts)) != len(attempts):
        raise ValueError("unregistered formal request count")
    return attempts


def rebuild_libero(panel, plan, position, admission):
    """Given a verified frozen plan and admission, rebuild one FormalJournal triple."""
    row = bind_saved(position, admission)
    panel = Path(panel)
    ledger = panel / "subscription.jsonl"
    if (panel.resolve() != panel or plan["stage"] != "7-formal" or plan["identity_version"] != 3
            or plan["planner"] != "v5-astra" or plan["channel"] != CHANNEL or plan["author_settings"] != ACTOR
            or not plan.get("cli_version") or not plan.get("snapshot_sha256") or plan["ledger"] != str(ledger)
            or not ledger.is_file() or ledger.resolve() != ledger
            or plan["registration_sha256"] != admission["registration"]
            or plan["snapshot_sha256"] != admission["version"]
            or content_id([r for r in plan["rows"] if r["case"] == row["case"] and r["slot"] == row["slot"]])
            != content_id([row])
            or content_id(_read(plan_path(panel, plan, row))) != content_id(plan)):
        raise ValueError("unverified registration, ledger or formal plan")
    folder = panel / row["case"] / f"{row['slot']:04d}"
    scope = Episode(**row["episode"]).scope
    declaration = common_declaration(scope)
    if content_id(declaration) != admission["declaration_id"]:
        raise ValueError("unregistered declaration")
    verified = verify_slot_identity(folder, row, plan=plan, batch_dir=panel,
                                    require_complete=True, verify_existing_row=True)
    score = _read(folder / "score.json")
    native = _read(folder / "native.json")
    request = _read(folder / "request.json")
    if (verified.get("verified") is not True or verified["scope"] != scope or verified["planner"] != row["planner"]
            or content_id(score["declaration"]) != admission["declaration_id"]
            or request["author_settings"] != ACTOR or native["keyframes_only"] is not False):
        raise ValueError("unbound terminal or development recording")
    ids = _settled_requests(ledger, str(folder.relative_to(panel)), admission["registration"])
    result = Outcome(position["slot"], plan["snapshot_sha256"], "terminal", identity=True, evidence=True,
                     requests=ids, **physical_fields(native, score))
    admitted = content_id(admission)
    proof = content_id(dict(admission=admitted, receipt=score["receipt_sha256"],
                            native=native["evidence_sha256"], requests=ids))
    return result, proof, admitted
