"""Fresh instruction-only policy child. No simulator, identifier, reward or seed on the wire."""

import json
from multiprocessing.connection import Connection
from pathlib import Path
import sys
import time
import traceback
import uuid

from PIL import Image
from vericap_libero40_policy import connected_robot

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.libero40.motion import BudgetReached
from cap_harness.vericap.programs.execution import solve
from cap_harness.vericap.programs.program import InvalidProgram, grammar


def propose(request, frame):
    """Exchange with the session model through an anonymous public request directory."""
    folder = Path("validation-artifacts/vericap-programs/exchange") / uuid.uuid4().hex
    folder.mkdir(parents=True)
    Image.fromarray(frame.rgb).save(folder / "view.png")
    atomic_json(folder / "request.json", request)
    response = folder / "reply.py"
    deadline = time.monotonic() + 300
    while not response.is_file():
        if time.monotonic() >= deadline:
            atomic_json(folder / "timeout.json", {"timed_out": True})
            raise TimeoutError("model reply missing")
        time.sleep(0.2)
    # Only literal skill calls survive compilation. Model text is never exec'd.
    return response.read_text(encoding="utf-8").strip()


def offline(request, frame):
    if request["reason"] and "observe_again()" in request["prompt"]:
        return "observe_again()"
    try:
        return grammar(request["instruction"])
    except InvalidProgram:
        return "unsupported()"


def rule_author(request, _frame):
    from cap_harness.vericap.programs.relations import reference

    if "Continue only" in request["prompt"]:
        return 'rescan("base","5")'
    try:
        return reference(request["instruction"])
    except InvalidProgram:
        return "unsupported()"


def main(channel, mode, instruction, budget, author_options="{}"):
    try:
        if mode.startswith("v5"):
            from cap_harness.vericap.programs.thin_live import Live

            bot = connected_robot(channel, max_steps=int(budget), robot_type=Live)
        else:
            bot = connected_robot(channel, max_steps=int(budget))
        if mode.startswith("v5"):
            from cap_harness.vericap.programs.author_backend import create_author_backend
            from cap_harness.vericap.programs.lesson import RimRule
            from cap_harness.vericap.programs.solver_v5 import solve_v5

            require_explicit_park = False
            allow_model_recovery = True
            defer_rim_clearance = False
            defer_pkg_clearance = False
            landing_mode = "cond"
            # F v7 found no paired gain. Keep the experimental variants explicit.
            successor_lookahead = False
            ranking_mode = "current_only"
            # Explicit comparisons must use the requested policy on every call.
            rank_whole_layout = "+rank=" not in mode and "+lookahead=" not in mode
            local_only = mode == "v5+local-only"
            clean_mode = "v5" if local_only else mode
            if "+explicit-park" in clean_mode:
                require_explicit_park = True
                clean_mode = clean_mode.replace("+explicit-park", "")
            if "+no-recovery" in clean_mode:
                allow_model_recovery = False
                clean_mode = clean_mode.replace("+no-recovery", "")
            if "+backtrack-rim" in clean_mode:
                defer_rim_clearance = True
                clean_mode = clean_mode.replace("+backtrack-rim", "")
            if "+backtrack-pkg" in clean_mode:
                defer_pkg_clearance = True
                clean_mode = clean_mode.replace("+backtrack-pkg", "")
            if "+lookahead=off" in clean_mode:
                successor_lookahead = False
                ranking_mode = "current_only"
                clean_mode = clean_mode.replace("+lookahead=off", "")
            if "+lookahead=on" in clean_mode:
                successor_lookahead = True
                ranking_mode = "successor_aware"
                clean_mode = clean_mode.replace("+lookahead=on", "")
            for rm in ("fixed_baseline", "current_only", "successor_aware"):
                tag = f"+rank={rm}"
                if tag in clean_mode:
                    ranking_mode = rm
                    successor_lookahead = rm == "successor_aware"
                    clean_mode = clean_mode.replace(tag, "")
            for lm in ("lock_source", "lock_fixed90", "lock_cond", "source", "fixed90", "cond"):
                tag = f"+land={lm}"
                if tag in clean_mode:
                    landing_mode = lm
                    clean_mode = clean_mode.replace(tag, "")
            lesson = None
            if "+rim=" in clean_mode:
                clean_mode, rule_json = clean_mode.split("+rim=", 1)
                lesson = RimRule.load(rule_json)
                bot.event("library", version=lesson.version, rule=lesson.export())
            options = json.loads(author_options)
            if clean_mode == "v5-astra" and options.get("channel") == "codex_subscription":
                from vericap_astra_subscription import ACTOR, CHANNEL, PolicyBridge

                if options != dict(ACTOR, channel=CHANNEL):
                    raise ValueError("subscription settings conflict")
                backend = PolicyBridge(channel)
            elif clean_mode in ("v5-codex", "v5-codex-recovery"):
                from vericap_author_quota import quota_check
                from vericap_codex_author import CodexAuthor

                # Live development is governed by the registered episode allowance
                # and the subscription window. Legacy ledgers keep their old cap.
                backend = CodexAuthor(recovery_only=clean_mode.endswith("-recovery"),
                                      before_submission=lambda: quota_check(reserve_seconds=60, phase="submit"), recovery_limit=None)
            elif clean_mode in ("v5-agy", "v5-agy-recovery"):
                import hashlib
                import os

                from vericap_author_quota import agy_quota_check

                from cap_harness.vericap.programs.author_ledger import (
                    CLOSED_R7_LEDGER_SHA256,
                    HISTORICAL_UNKNOWN_REQUESTS,
                    R6_SUPP_LEDGER_SHA256,
                    STOPPED_R8_LEDGER_SHA256,
                    STOPPED_R11_LEDGER_REL,
                    STOPPED_R11_LEDGER_SHA256,
                )

                ledger_path = options.get("attempt_log_path") or os.environ.get("VERICAP_AGY_LEDGER")
                if not ledger_path:
                    raise RuntimeError("missing active agy ledger")
                cache_env = os.environ.get("VERICAP_AGY_QUOTA_CACHE")
                cache_path = Path(cache_env) if cache_env else Path(ledger_path).with_name("quota-status.json")
                hist_env = os.environ.get("VERICAP_HISTORICAL_LEDGERS")
                if hist_env is not None:
                    if not hist_env.strip():
                        raise RuntimeError("empty VERICAP_HISTORICAL_LEDGERS")
                    hist_ledgers = tuple(Path(p) for p in hist_env.split(os.pathsep) if p.strip())
                else:
                    # Anchor to repository root (parents[1] from scripts/ or parents[4] from snapshot code/scripts/).
                    here = Path(__file__).resolve()
                    repo_root = next(
                        (p for p in here.parents if (p / "results/vericap-stage5-r6-supplement/attempts.jsonl").is_file()),
                        None,
                    )
                    if repo_root is None:
                        raise RuntimeError("missing repository root for sealed historical ledgers (set VERICAP_HISTORICAL_LEDGERS)")
                    hist_ledgers = tuple(
                        dict.fromkeys(repo_root / e.ledger_relpath for e in HISTORICAL_UNKNOWN_REQUESTS)
                    ) + (repo_root / STOPPED_R11_LEDGER_REL,)
                missing_hist = [str(p) for p in hist_ledgers if not p.is_file()]
                if not hist_ledgers or missing_hist:
                    raise RuntimeError(f"missing sealed historical ledger(s): {missing_hist or 'none'}")
                required_shas = {
                    R6_SUPP_LEDGER_SHA256,
                    CLOSED_R7_LEDGER_SHA256,
                    STOPPED_R8_LEDGER_SHA256,
                    STOPPED_R11_LEDGER_SHA256,
                }
                present_shas = {hashlib.sha256(p.read_bytes()).hexdigest() for p in hist_ledgers}
                missing_shas = sorted(required_shas - present_shas)
                if missing_shas:
                    raise RuntimeError(f"missing sealed historical ledger digest(s): {missing_shas}")
                cap_env = os.environ.get("VERICAP_AGY_MAX_ATTEMPTS")
                ceiling = 2 if clean_mode.endswith("-recovery") else 3
                limit = int(cap_env) if cap_env is not None else ceiling
                if not 0 < limit <= ceiling:
                    raise ValueError("invalid agy slot allowance")
                merged_opts = {
                    **options,
                    "kind": clean_mode,
                    "attempt_log_path": ledger_path,
                    "extra_ledgers": hist_ledgers,
                    "recovery_only": clean_mode.endswith("-recovery"),
                    "max_attempts": min(limit, options.get("max_attempts", ceiling)),
                    "before_submission": lambda: agy_quota_check(
                        reserve_percent=1.0,
                        min_free_gib=30.0,
                        phase="submit",
                        cache_path=cache_path,
                    ),
                }
                backend = create_author_backend(merged_opts)
            else:
                backend = create_author_backend({**options, "kind": clean_mode} if options else clean_mode)
            done = solve_v5(
                bot,
                instruction,
                backend,
                lesson=lesson,
                require_explicit_park=require_explicit_park,
                allow_model_recovery=allow_model_recovery,
                defer_rim_clearance_to_backtrack=defer_rim_clearance,
                defer_package_clearance_to_backtrack=defer_pkg_clearance,
                landing_mode=landing_mode,
                successor_lookahead=successor_lookahead,
                ranking_mode=ranking_mode,
                rank_whole_layout=rank_whole_layout,
                local_only=local_only,
            )
        elif mode.startswith("shared"):
            from cap_harness.vericap.programs import shared
            from cap_harness.vericap.programs.lesson import RimRule

            lesson = None
            if mode.startswith("shared-rim="):
                lesson = RimRule.load(mode.split("=", 1)[1])
                bot.event("library", version=lesson.version, rule=lesson.export())
            done = shared.solve(
                bot,
                instruction,
                propose if mode == "shared-exchange" else rule_author,
                lesson=lesson,
            )
        else:
            author = {"grammar": offline, "exchange": propose}[mode]
            done = solve(bot, instruction, author)
        channel.send(("end", "ok" if done else "blocked", None))
    except BudgetReached:
        channel.send(("end", "step_limit", None))
    except Exception:
        channel.send(("end", "error", traceback.format_exc()))


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe:
        main(pipe, *sys.argv[2:])
