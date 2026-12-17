"""Frozen stage interventions with paired replay, explicit holds and source-only transfer."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path

from vericap_adaptive import Adaptive
from vericap_aspire_compare import git
from vericap_confirm import digest, verify_services
from vericap_familiar import anchors, newly_lost, run_one
from vericap_panel import immutable, read

from cap_harness.vericap.learning import screening_keys
from cap_harness.vericap.mechanisms import DIAGNOSTICS, TRANSFER, choose, learn_entry


def freeze(panel):
    root = panel.root
    if panel.plan.get("protocol") != "familiar-mechanisms-v2" or git(
        panel.checkout, "status", "--porcelain"
    ):
        raise ValueError("need a clean experimental checkout and v2 plan")
    host = panel.verify_runtime()
    tasks = {}
    for name, t in panel.tasks.items():
        panel.prepare(name, verify_only=True)
        bindings = {}
        for arm in t["arms"]:
            spec = panel.bind_version(name, arm)
            flags = spec["flags"]
            bindings[arm] = dict(
                **spec, source=digest(Path(spec["policy"])), manifest=digest(Path(flags[1]))
            )
        if len(bindings) != len(t["arms"]):
            raise ValueError("duplicate arm")
        tasks[name] = dict(
            host=host,
            bindings=bindings,
            screen=t["screen"],
            validation=t["validation"],
            layouts=digest(panel.run_root / name / "frame/layouts.json"),
        )
    files = [
        "registration.json",
        "launch",
        "config.yaml",
        "restart.py",
        "sam_recovery.py",
        "library/skills.json",
    ]
    files.extend("library/" + x["source"] for x in read(root / "library/skills.json").values())
    locked = dict(host=host, tasks=tasks, files={f: digest(root / f) for f in files})
    immutable(root / "development-lock.json", locked)
    return locked


def execute(panel, lock, plan, split, workers):
    if not 1 <= workers <= panel.plan["limits"]["workers"]:
        raise ValueError("outside registered concurrency")
    schedules = list(plan)
    output = {t: {arm: [] for arm in plan[t]["versions"]} for t in plan}
    pending = {}
    holds = {t: {} for t in plan}
    cursor = 0

    def available(t):
        occupied = {(task, v) for task, v, _ in pending.values()}
        versions = plan[t]["versions"]
        keys = plan[t]["keys"]
        base = output[t][versions[0]]
        choices = []
        for i, v in enumerate(versions):
            pos = len(output[t][v])
            if pos >= len(keys) or v in holds[t] or (t, v) in occupied:
                continue
            if i and pos >= len(base):
                continue
            choices.append((pos, (i - pos) % len(versions), v))
        if choices:
            idx, _, arm = min(choices)
            return t, arm, keys[idx]
        return None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        while True:
            while len(pending) < workers:
                for offset in range(len(schedules)):
                    job = available(schedules[(cursor + offset) % len(schedules)])
                    if job:
                        break
                else:
                    break
                cursor = (cursor + offset + 1) % len(schedules)
                name, arm, key = job
                pending[
                    executor.submit(
                        run_one, panel, lock["tasks"][name], name, arm, key, split=split
                    )
                ] = job
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                name, arm, key = pending.pop(future)
                row = future.result()
                if (
                    name in DIAGNOSTICS
                    and len(row["common"]["contact_samples"]) != row["steps"] + 11
                ):
                    raise ValueError("incomplete contact diagnostics")
                base = plan[name]["versions"][0]
                rows = output[name][arm]
                if arm != base and (
                    newly_lost(output[name][base][len(rows)], row) or not anchors(row)["agreement"]
                ):
                    holds[name][arm] = key
                    print("PROTECTION HOLD", name, arm, key, flush=True)
                rows.append(row)
    immutable(panel.root / (split + "-holds.json"), holds)
    return output


def development_plan(panel):
    return {n: dict(versions=t["arms"], keys=screening_keys(t)) for n, t in panel.tasks.items()}


def verify(panel, lock, plan, split):
    holds = read(panel.root / (split + "-holds.json"))
    expected = set()
    matrix = {}
    for name, cell in plan.items():
        matrix[name] = {}
        observed = {}
        for v in cell["versions"]:
            keys = cell["keys"]
            if v in holds[name]:
                keys = keys[: keys.index(holds[name][v]) + 1]
            entries = []
            for i, key in enumerate(keys):
                folder = panel.dev / name / v / split / str(key)
                expected.add(folder)
                row = run_one(
                    panel, lock["tasks"][name], name, v, key, split=split, verify_only=True
                )
                if (
                    name in DIAGNOSTICS
                    and len(row["common"]["contact_samples"]) != row["steps"] + 11
                ):
                    raise ValueError("invalid contact trace")
                base = cell["versions"][0]
                if v != base:
                    ref = matrix[name][base][i]
                    reviewed = read(Path(ref["independent_receipt"]).with_name("process.json"))[
                        "finished_utc"
                    ]
                    if reviewed > row["started_utc"]:
                        raise ValueError("treatment started before baseline was reviewed")
                    if newly_lost(ref, row) or not anchors(row)["agreement"]:
                        observed.setdefault(v, key)
                entries.append(row)
            matrix[name][v] = entries
        if observed != holds[name]:
            raise ValueError("changed hold or post-hold launch")
    for pattern in ("row.json", "native/process-start.json", "review/process-start.json"):
        actual = {f.parents[pattern.count("/")] for f in panel.dev.glob(f"*/*/{split}/*/{pattern}")}
        if actual != expected:
            raise ValueError("unexpected or missing cells")
    return matrix


def screen(panel, matrix):
    result = {}
    for name, t in panel.tasks.items():
        pool = matrix[name]
        if any(len(rows) != len(screening_keys(t)) for rows in pool.values()) or any(
            not anchors(r)["agreement"] for rows in pool.values() for r in rows
        ):
            result[name] = dict(finalist=None, status="incomplete_or_window_change")
        else:
            result[name] = choose(t, pool)
    lessons = {}
    for name, intervention in TRANSFER.items():
        task = panel.tasks[name]
        base = task["arms"][0]
        old, new = matrix[name][base], matrix[name][intervention]
        if len(old) != len(new) or len(old) != len(screening_keys(task)):
            raise ValueError("incomplete transfer contrast")
        lessons[name] = learn_entry(old, new)
    sealed = dict(selection=result, entry_lessons=lessons)
    immutable(panel.root / "selection.json", sealed)
    return sealed


def validation_plan(panel, selection):
    approval = read(panel.root / "review.json")
    if (
        approval["purpose"] != "exploratory_validation"
        or not approval["agreed"]
        or approval["development"] != digest(panel.root / "development-lock.json")
        or approval["selection"] != digest(panel.root / "selection.json")
    ):
        raise ValueError("not reviewed")
    tasks = {}
    for name, decision in selection["selection"].items():
        task = panel.tasks[name]
        versions = [task["arms"][0]]
        if decision["finalist"]:
            versions.append(decision["finalist"])
        lesson = None
        if name in TRANSFER:
            source = next(n for n in TRANSFER if n != name)
            enabled = selection["entry_lessons"][source]["enabled"]
            if TRANSFER[name] not in versions:
                versions.append(TRANSFER[name])
            lesson = dict(source=source, choice=TRANSFER[name] if enabled else versions[0])
        if len(versions) > 1:
            tasks[name] = dict(versions=versions, keys=task["validation"], transfer=lesson)
    if tasks != approval["tasks"]:
        raise ValueError("changed reviewed roster")
    if sum(len(t["versions"]) * len(t["keys"]) for t in tasks.values()) > 44:
        raise ValueError("outside validation allocation")
    immutable(
        panel.root / "validation-lock.json",
        dict(tasks=tasks, review=digest(panel.root / "review.json")),
    )
    for name, t in tasks.items():
        immutable(panel.dev / name / "finalists.json", t["versions"])
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=["freeze", "development", "screen"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    panel = Adaptive(args.root)
    with panel.lock():
        lock = freeze(panel)
        plan = development_plan(panel)
        if args.phase == "freeze":
            print(plan)
            return
        if args.phase == "development":
            if (panel.root / "selection.json").exists():
                raise ValueError("development is closed")
            verify_services(panel.root)
            execute(panel, lock, plan, "development", args.workers)
        selection = screen(panel, verify(panel, lock, plan, "development"))
        print(json.dumps(selection), flush=True)


if __name__ == "__main__":
    main()
