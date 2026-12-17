"""Paired five-task simulation. Seal both portfolios before opening the first holdout."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from vericap_adaptive import Adaptive
from vericap_aspire_compare import git, now
from vericap_confirm import digest, verify_services
from vericap_familiar import anchors, verify_cell
from vericap_mechanism_pilot import execute, verify
from vericap_panel import effective_receipt, immutable, read

from cap_harness.vericap.learning import first_change, screening_keys, verdict
from cap_harness.vericap.mechanisms import (
    DIAGNOSTICS,
    eligible_pair,
    learn_pan_controls,
    split_layouts,
)
from cap_harness.vericap.release import PAIRED_PROFILES

TASKS = ("libero_90-8", "libero_90-28", "libero_90-40", "libero_90-63", "libero_goal-2")
ARMS = ("a", "b")


def fit_history(panel):
    source = panel.root.parent / "vericap-mechanisms-20261216"
    task = "libero_90-40"
    spec = read(source / "development-lock.json")["tasks"][task]
    keys = spec["screen"]["ordinary"] + spec["screen"]["stress"]
    pool, files = {}, {}
    for version in ("paired_00", "pan_grip", "entry_track", "pan_both"):
        pool[version] = []
        for key in keys:
            path = source / "study" / task / version / "development" / str(key) / "row.json"
            row = effective_receipt(source, path.parent, read(path))
            old = spec["bindings"][version]
            if row["registered_program"] != {k: old[k] for k in ("policy", "flags")} or row[
                "common"
            ] != read(Path(row["independent_receipt"])):
                raise ValueError("changed training trajectory")
            files[str(path.relative_to(source))] = digest(path)
            pool[version].append(row)
    lesson = learn_pan_controls(pool, keys)
    immutable(panel.root / "lesson.json", dict(**lesson, source=source.name, receipts=files))
    return lesson["choice"]


def schedule(roster, keys):
    if set(keys) != set(TASKS) or set(roster) != set(ARMS):
        raise ValueError("need both five-task portfolios")
    for programs in roster.values():
        if set(programs) != set(TASKS):
            raise ValueError("missing or additional task")
    for name in TASKS:
        if len(keys[name]) != 10 or len(set(keys[name])) != 10:
            raise ValueError("need ten distinct layouts for each task")
    return [
        (arm, task, roster[arm][task], keys[task][i])
        for i in range(10)
        for j, task in enumerate(TASKS)
        for arm in (ARMS if (i + j) % 2 == 0 else ARMS[::-1])
    ]


def bind(panel, name, versions):
    result = {}
    for v in dict.fromkeys(versions):
        if not (v in PAIRED_PROFILES if name != "libero_goal-2" else v == "parent"):
            raise ValueError("only managed stages or the frozen bottle program")
        spec = panel.bind_version(name, v)
        manifest = Path(spec["flags"][1])
        result[v] = dict(**spec, source=digest(Path(spec["policy"])), manifest=digest(manifest))
        if spec["flags"][0] == "--vericap-open-library":
            result[v]["skills"] = {
                e["source"]: digest(manifest.parent / e["source"]) for e in read(manifest).values()
            }
    return result


def prepare(panel, *, final=False, appendix=None):
    if (
        panel.plan.get("protocol") != "familiar-dual-v3"
        or tuple(panel.tasks) != TASKS
        or git(panel.checkout, "status", "--porcelain")
    ):
        raise ValueError("expected clean dual familiar checkout")
    root = panel.root
    host = panel.verify_runtime()
    files = [
        "registration.json",
        "pilot.json",
        "launch",
        "config.yaml",
        "restart.py",
        "sam_recovery.py",
        "lesson.json",
    ]
    pilot = read(root / "pilot.json")
    if set(pilot) != set(TASKS[:-1]):
        raise ValueError("development interventions missing")
    lesson = fit_history(panel)
    if pilot["libero_90-40"] != list(dict.fromkeys(["paired_00", "pan_both", lesson, "fixed36"])):
        raise ValueError("missing fixed or history-selected contrast")
    if final:
        files += [
            "development-lock.json",
            "development-holds.json",
            "screen.json",
            "portfolios.json",
        ]
        choices = read(root / "portfolios.json")
        if (choices["model"], choices["effort"], choices["commit"], choices["screen"]) != (
            "gpt-6.3-astra",
            "high",
            host,
            digest(root / "screen.json"),
        ):
            raise ValueError("the high author's portfolio is stale")
        roster = choices["portfolios"]
        allowed = read(root / "screen.json")
        if appendix is not None:
            files += ["high-plan.md", "revision-launch", "view-lock.json", "view-screen.json"]
            if (choices["appendix"] != digest(root / "view-screen.json")
                    or appendix != read(root / "view-screen.json")):
                raise ValueError("stale supplemental decision")
            allowed["libero_90-28"]["admissible"].extend(appendix["admissible"])
        if roster["a"] == roster["b"]:
            raise ValueError("two distinct portfolios required")
    packages, plan, keys = {}, {}, {}
    for name, task in panel.tasks.items():
        panel.prepare(name, verify_only=True)
        path = panel.run_root / name / "frame/layouts.json"
        layouts = read(path)["entries"]
        n = len(task["development"])
        if (
            task["validation"]
            or any(e["goal"] for e in layouts)
            or [e["seed"] for e in layouts[n:]] != task["candidates"]
        ):
            raise ValueError("unexpected layout partition")
        keys[name] = read(panel.run_root / name / "keys.json")["keys"]
        if n:
            task["screen"] = split_layouts(name, task, layouts[:n])
            variants = pilot[name]
            if (
                variants[0] != "paired_00"
                or len(set(variants)) != len(variants)
                or len(variants) < 2
            ):
                raise ValueError("invalid reference or duplicate intervention")
            plan[name] = dict(versions=variants, keys=screening_keys(task))
        else:
            variants = ["parent"]
        if final:
            variants = [roster[arm][name] for arm in ARMS]
            if n and not set(variants) <= set(allowed[name]["admissible"]):
                raise ValueError("portfolio contains ineligible intervention")
        packages[name] = dict(host=host, layouts=digest(path), bindings=bind(panel, name, variants))
    if sum(len(t["keys"]) * len(t["versions"]) for t in plan.values()) > 60:
        raise ValueError("pilot budget exceeded")
    lock = dict(host=host, tasks=packages, files={f: digest(root / f) for f in files})
    if final:
        jobs = schedule(roster, keys)
        lock.update(portfolios=roster, keys=keys, order=[list(job) for job in jobs])
        immutable(root / "test-lock.json", lock)
        return lock, jobs
    lock["plan"] = plan
    immutable(root / "development-lock.json", lock)
    return lock, plan


def assess(pool, keys):
    """A stopped sibling cannot promote or disqualify a complete, independent candidate."""
    base = pool["paired_00"]
    if [r["seed"] for r in base] != keys:
        raise ValueError("missing paired reference")
    result = {"admissible": ["paired_00"], "details": {}}
    for arm, rows in pool.items():
        complete = [r["seed"] for r in rows] == keys
        gains, harms, forks, failed_checks = [], [], [], []
        for old, new in zip(base, rows, strict=False):
            key = old["seed"]
            if new["seed"] != key or verdict(old) is None or verdict(new) is None:
                raise ValueError("indeterminate or misaligned pair")
            change = first_change(old, new)
            if change["kind"] not in ("issued", "identical", "ended"):
                raise ValueError("different initial or pre-intervention states")
            if change["kind"] != "identical":
                forks.append(key)
            if not verdict(old) and verdict(new):
                gains.append(key)
            if verdict(old) and not verdict(new):
                harms.append(key)
            if not (
                eligible_pair(old, new) and anchors(old)["agreement"] and anchors(new)["agreement"]
            ):
                failed_checks.append(key)
        usable = complete and not failed_checks and not harms
        if usable and arm != "paired_00" and forks:
            result["admissible"].append(arm)
        result["details"][arm] = dict(
            complete=complete,
            passed=sum(verdict(r) for r in rows),
            n=len(rows),
            gains=gains,
            harms=harms,
            changes=forks,
            failed_checks=failed_checks,
            strict_gain=bool(usable and gains and set(gains) <= set(forks)),
        )
    return result


def screen(panel, lock, plan):
    matrix = verify(panel, lock, plan, "development")
    decision = {name: assess(pool, plan[name]["keys"]) for name, pool in matrix.items()}
    immutable(panel.root / "screen.json", decision)
    return decision


def check_files(spec):
    manifest = Path(spec["flags"][1])
    if (
        digest(spec["policy"]) != spec["source"]
        or digest(manifest) != spec["manifest"]
        or any(digest(manifest.parent / k) != v for k, v in spec.get("skills", {}).items())
    ):
        raise ValueError("changed test program or bound library")


def confirm(panel, lock, job, *, verify_only=False):
    arm, name, v, key = job
    package = lock["tasks"][name]
    spec = package["bindings"][v]
    check_files(spec)
    folder = panel.dev / name / v / ("test-" + arm) / str(key)
    file = folder / "row.json"
    row = effective_receipt(panel.root, folder, read(file)) if file.exists() else None
    if not row or row["status"] == "technical_missing":
        if verify_only:
            raise ValueError("test cell missing")
        verify_services(panel.root)
        row = panel.trial(name, spec, key, folder)
        print(now(), arm, name, key, v, row["steps"], verdict(row), flush=True)
    verify_cell(panel, package, name, v, key, file, row, verify_only=verify_only, allow_inert=True)
    if row["steps"] and name in DIAGNOSTICS and len(row["common"]["contact_samples"]) != row["steps"] + 11:
        raise ValueError("incomplete replay diagnostics")
    return folder, row


def dispatch(panel, lock, jobs, workers):
    jobs = iter(jobs)
    pending = set()
    with ThreadPoolExecutor(workers) as pool:
        while True:
            while len(pending) < workers and not (panel.root / "paused").exists():
                job = next(jobs, None)
                if job is None:
                    break
                pending.add(pool.submit(confirm, panel, lock, job))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                f.result()


def check(panel, lock, jobs):
    expected, rows = set(), {}
    for job in jobs:
        folder, r = confirm(panel, lock, job, verify_only=True)
        expected.add(folder)
        arm, name, _, seed = job
        rows[arm, name, seed] = r
    for pattern in ("row.json", "native/process-start.json", "review/process-start.json"):
        actual = {p.parents[pattern.count("/")] for p in panel.dev.glob(f"*/*/test-*/*/{pattern}")}
        if len(expected) != 100 or actual != expected:
            raise ValueError("missing or extra test cell")
    pairs = []
    for name in TASKS:
        for seed in lock["keys"][name]:
            a, b = (rows[arm, name, seed] for arm in ARMS)
            fork = first_change(a, b)
            if fork["kind"] not in ("identical", "ended", "issued", "zero_actions"):
                raise ValueError("unpaired control traces")
            same = lock["portfolios"]["a"][name] == lock["portfolios"]["b"][name]
            pairs.append(
                dict(
                    task=name, seed=seed, a=verdict(a), b=verdict(b), change=fork, same_profile=same
                )
            )
    immutable(panel.root / "paired-results.json", pairs)
    print({arm: sum(x[arm] is True for x in pairs) for arm in ARMS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=["freeze", "development", "screen", "seal", "test", "check"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    panel = Adaptive(args.root)
    if (panel.root / "view-lock.json").exists():
        raise ValueError("use vericap_familiar_view for a registered perception extension")
    if not 1 <= args.workers <= panel.plan["limits"]["workers"]:
        raise ValueError("invalid workers")
    with panel.lock():
        final = args.phase in ("seal", "test", "check")
        if final and not (panel.root / "test-lock.json").exists():
            if args.phase != "seal":
                raise ValueError("seal both portfolios first")
            prior, matrix = prepare(panel)
            screen(panel, prior, matrix)
        if not final and (panel.root / "test-lock.json").exists():
            raise ValueError("development closed")
        lock, plan = prepare(panel, final=final)
        if args.phase in ("freeze", "seal"):
            print(lock["host"], args.phase, len(plan))
            return
        if final:
            if args.phase == "test":
                dispatch(panel, lock, plan, args.workers)
            check(panel, lock, plan)
            return
        if args.phase == "development":
            if (panel.root / "screen.json").exists():
                raise ValueError("development closed")
            verify_services(panel.root)
            execute(panel, lock, plan, "development", args.workers)
        print(screen(panel, lock, plan))


if __name__ == "__main__":
    main()
