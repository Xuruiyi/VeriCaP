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
            successor_lookahead = True
            clean_mode = mode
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
                clean_mode = clean_mode.replace("+lookahead=off", "")
            if "+lookahead=on" in clean_mode:
                successor_lookahead = True
                clean_mode = clean_mode.replace("+lookahead=on", "")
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
            if clean_mode in ("v5-codex", "v5-codex-recovery"):
                from vericap_author_quota import quota
                from vericap_codex_author import CodexAuthor

                # Live development is governed by the registered episode allowance
                # and the subscription window. Legacy ledgers keep their old cap.
                backend = CodexAuthor(recovery_only=clean_mode.endswith("-recovery"),
                                      before_submission=lambda: quota(reserve_seconds=0), recovery_limit=None)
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
