"""Registered contact study with historical controls and a fresh familiar holdout."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vericap_adaptive import Adaptive
from vericap_aspire_compare import git, now
from vericap_confirm import digest, verify_services
from vericap_familiar import anchors, newly_lost, verify_cell
from vericap_familiar_dual import TASKS, bind, check_files, confirm, dispatch
from vericap_familiar_view import triggered
from vericap_panel import effective_receipt, immutable, read

from cap_harness.vericap.learning import first_change, read_control, verdict
from cap_harness.vericap.mechanisms import (
    DIAGNOSTICS,
    eligible_pair,
    events,
    transfer_switch,
    withdrawal,
)

DRAWER, RAIL, PAN, TRAY, BOTTLE = TASKS
PILOT = {
    RAIL: ["paired_00", "rail_precision", "rail_guarded"],
    TRAY: ["nested_lift", "nested_base", "nested_slow", "nested_soft"],
    DRAWER: ["paired_00", "drawer_lift", "drawer_both", "paired_01"],
    PAN: ["paired_00", "entry_track", "pan_both", "fixed36"],
    BOTTLE: ["parent"],
}


def saved(root, task, arm, phase, key, lock):
    folder = root / "study" / task / arm / phase / str(key)
    row = effective_receipt(root, folder, read(folder / "row.json"))
    spec = lock["tasks"][task]["bindings"][arm]
    host = read(Path(row["native_run"]) / "source/provenance.json")["harness_git"]
    if (
        row["registered_program"] != {k: spec[k] for k in ("policy", "flags")}
        or host["dirty"]
        or host["commit"] != lock["host"]
        or digest(Path(row["native_run"]) / "source/program.py") != spec["source"]
        or digest(spec["flags"][1]) != spec["manifest"]
        or row["common"] != read(Path(row["independent_receipt"]))
        or (row["task"], row["seed"]) != (task, key)
        or verdict(row) is None
    ):
        raise ValueError("unverified historical control")
    return row


def fit(root):
    """Freeze the phase choices from other callers' development only."""
    source = root.parent / "vericap-mechanisms-20261216"
    lock = read(source / "development-lock.json")
    holds = read(source / "development-holds.json")

    def learn(target, task, off, on, segment):
        screen = lock["tasks"][task]["screen"]
        keys = screen["ordinary"] + screen["stress"]
        n = keys.index(holds[task][on]) + 1 if on in holds[task] else len(keys)
        pairs = [
            tuple(saved(source, task, arm, "development", k, lock) for arm in (off, on))
            for k in keys[:n]
        ]
        return transfer_switch(target, task, segment, pairs, expected=keys)

    lesson = {}
    for target, first, second, choices in (
        (
            PAN,
            learn(PAN, TRAY, "paired_00", "nested_grip", "nested_grip"),
            learn(PAN, "libero_90-74", "book_off", "book_on", "entry"),
            ("paired_00", "entry_track", "pan_grip", "pan_both"),
        ),
        (
            DRAWER,
            learn(DRAWER, TRAY, "paired_00", "nested_lift", "nested_lift"),
            learn(DRAWER, TRAY, "paired_00", "nested_lower", "nested_lower"),
            ("paired_00", "drawer_lower", "drawer_lift", "drawer_both"),
        ),
    ):
        choice = choices[2 * first["enabled"] + second["enabled"]]
        if choice not in PILOT[target]:
            raise ValueError("missing transfer comparator")
        lesson[target] = dict(choice=choice, switches=[first, second], source_host=lock["host"])
    immutable(root / "lesson.json", lesson)
    return lesson


def historical(panel):
    prior = panel.root.parent / "vericap-dual-20261216"
    refs = {}
    for task in (RAIL, TRAY):
        for key in panel.tasks[task]["regressions"]:
            is_dev = key in read(prior / "registration.json")["tasks"][task]["development"]
            lock = read(prior / ("development-lock.json" if is_dev else "test-lock.json"))
            refs[task, key] = saved(
                prior, task, PILOT[task][0], "development" if is_dev else "test-b", key, lock
            )
            if task == RAIL and is_dev and not triggered(refs[task, key]):
                for child, parent in (
                    ("rail_precision", "precision_close"),
                    ("rail_guarded", "guarded_close"),
                ):
                    row = saved(prior, task, parent, "development", key, lock)
                    if triggered(row):
                        raise ValueError("the historical parent needed a new observation")
                    refs[child, key] = row
    return refs


def freeze(panel, refs):
    root = panel.root
    if (
        panel.plan["protocol"] != "familiar-contact-v4"
        or tuple(panel.tasks) != TASKS
        or git(panel.checkout, "status", "--porcelain")
    ):
        raise ValueError("need a clean registered study")
    host = panel.verify_runtime()
    fit(root)
    tasks = {}
    budget = 0
    for task, spec in panel.tasks.items():
        panel.prepare(task, verify_only=True)
        frame = panel.run_root / task / "frame/layouts.json"
        if (
            any(x["goal"] for x in read(frame)["entries"])
            or spec["validation"]
            or not set(spec["regressions"]) <= set(spec["development"])
        ):
            raise ValueError("invalid layout split")
        tasks[task] = dict(
            host=host,
            layouts=digest(frame),
            bindings=bind(panel, task, PILOT[task]),
            keys=read(panel.run_root / task / "keys.json")["keys"],
            development=spec["development"],
        )
        budget += len(spec["development"]) * len(PILOT[task])
    budget -= len(refs)
    if budget > 90:
        raise ValueError("development budget exceeded")
    files = [
        "registration.json",
        "launch",
        "config.yaml",
        "restart.py",
        "sam_recovery.py",
        "lesson.json",
    ]
    lock = dict(
        host=host,
        tasks=tasks,
        budget=budget,
        files={f: digest(root / f) for f in files},
        references={
            f"{t}/{k}": dict(path=r["independent_receipt"], digest=digest(r["independent_receipt"]))
            for (t, k), r in refs.items()
        },
    )
    immutable(root / "development-lock.json", lock)
    return lock


def cell(panel, lock, t, v, key, verify, *, phase="development"):
    package = lock["tasks"][t]
    spec = package["bindings"][v]
    check_files(spec)
    folder = panel.dev / t / v / phase / str(key)
    path = folder / "row.json"
    row = effective_receipt(panel.root, folder, read(path)) if path.exists() else None
    if not row or row["status"] == "technical_missing":
        if verify or (panel.root / "paused").exists():
            raise ValueError(f"development incomplete at {folder}")
        verify_services(panel.root)
        row = panel.trial(t, spec, key, folder)
        print(now(), t, v, key, row["steps"], verdict(row), flush=True)
    verify_cell(panel, package, t, v, key, path, row, verify_only=verify, allow_inert=True)
    if (
        row["steps"]
        and t in DIAGNOSTICS
        and len(row["common"]["contact_samples"]) != row["steps"] + 11
    ):
        raise ValueError("incomplete diagnostic trace")
    return row


def drawer_clear(row):
    moves = [m for m in events(row) if m["event"] == "motion"]
    if len(moves) < 2:
        return False
    approach = row["common"]["contact_samples"][: moves[1]["step"] + 1]
    return (
        not any(
            s["hand_drawer"] or abs(s["drawer_m"] - approach[0]["drawer_m"]) > 0.001
            for s in approach
        )
        and withdrawal(row)["exited"]
        and not withdrawal(row)["already_closed"]
    )


def assess_pair(old, new):
    if verdict(old) is None:
        raise ValueError("indeterminate reference")
    if verdict(new) is None:
        return dict(change="abstain", passing=False, hold=True)
    diff = first_change(old, new)
    if diff["kind"] not in ("issued", "ended", "identical"):
        raise ValueError("initial or returned states diverged")
    hold = newly_lost(old, new) or not anchors(new)["agreement"]
    clear = drawer_clear(new) if new["task"] == RAIL else None
    ok = not hold and anchors(old)["agreement"] and eligible_pair(old, new) and clear is not False
    if (
        diff["kind"] == "ended"
        and clear
        and old["steps"] < new["steps"]
        and diff["tick"] == old["steps"] + 1
    ):
        actions, _ = read_control(new)
        pushes = withdrawal(new)["pushes"]
        end = next(
            (
                e["step"]
                for e in events(new)
                if e["event"] == "motion"
                and e["start_step"] in pushes
                and e["completion"] != "failed"
            ),
            None,
        )
        if (
            len(pushes) == 1
            and end is not None
            and pushes[0] >= old["steps"]
            and any(any(abs(x) > 1e-6 for x in u[:7]) for u in actions[pushes[0] : end])
        ):
            diff["kind"] = "appended"
    return dict(change=diff["kind"], tick=diff.get("tick"), passing=ok, hold=hold, clear=clear)


def develop(panel, lock, refs, workers, verify):
    expected = set()
    matrix = {t: {} for t in PILOT}

    def run(t, v):
        keys = lock["tasks"][t]["development"]
        base = PILOT[t][0]
        rows, checks = [], []
        for i, key in enumerate(keys):
            if (v, key) in refs:
                row = refs[v, key]
            else:
                expected.add(panel.dev / t / v / "development" / str(key))
                row = cell(panel, lock, t, v, key, verify)
            rows.append(row)
            if v != base:
                old = matrix[t][base][i]
                if (
                    read(Path(old["independent_receipt"]).with_name("process.json"))["finished_utc"]
                    > row["started_utc"]
                ):
                    raise ValueError("candidate preceded its reference")
                check = assess_pair(old, row)
                checks.append(check)
                if check["hold"]:
                    print("HOLD", t, v, key, flush=True)
                    break
        matrix[t][v] = rows
        return checks

    details = {}
    with ThreadPoolExecutor(workers) as pool:
        # Local references can execute independently. Changed candidates stay in key order.
        jobs = {
            (t, k): pool.submit(cell, panel, lock, t, vs[0], k, verify)
            for t, vs in PILOT.items()
            for k in panel.tasks[t]["development"]
            if (t, k) not in refs
        }
        for (t, k), job in jobs.items():
            job.result()
            expected.add(panel.dev / t / PILOT[t][0] / "development" / str(k))
        for t, vs in PILOT.items():
            matrix[t][vs[0]] = [
                refs[t, k] if (t, k) in refs else jobs[t, k].result()
                for k in panel.tasks[t]["development"]
            ]
        pilots = {(t, v): pool.submit(run, t, v) for t, vs in PILOT.items() for v in vs[1:]}
        for job, future in pilots.items():
            details[job] = future.result()

    inventory(panel, expected, "development")
    report = {}
    for t, vs in PILOT.items():
        base = matrix[t][vs[0]]
        report[t] = dict(admissible=[vs[0]], details={})
        for v in vs:
            rows = matrix[t][v]
            checks = details.get((t, v), [])
            pairs = list(zip(base, rows, strict=False))
            rescued = [x["seed"] for x, y in pairs if not verdict(x) and verdict(y)]
            harm = [x["seed"] for x, y in pairs if verdict(x) and verdict(y) is False]
            forks = [
                x["seed"] for x, c in zip(rows, checks, strict=False) if c["change"] == "issued"
            ]
            extra = [
                x["seed"] for x, c in zip(rows, checks, strict=False) if c["change"] == "appended"
            ]
            if (
                len(rows) == len(base)
                and all(c["passing"] for c in checks)
                and not harm
                and (forks or extra)
                and set(rescued) <= set(forks + extra)
            ):
                report[t]["admissible"].append(v)
            report[t]["details"][v] = dict(
                n=len(rows),
                unknown=[r["seed"] for r in rows if verdict(r) is None],
                passed=sum(verdict(x) is True for x in rows),
                steps=sum(x["steps"] for x in rows),
                rescues=rescued,
                harm=harm,
                issued=forks,
                appended=extra,
                inherited=[
                    r["seed"]
                    for r in rows
                    if (v, r["seed"]) in refs or (v == vs[0] and (t, r["seed"]) in refs)
                ],
                checks=checks,
            )
    immutable(panel.root / "screen.json", report)
    return report


def inventory(panel, expected, phase):
    for pattern in ("row.json", "native/process-start.json", "review/process-start.json"):
        actual = {p.parents[pattern.count("/")] for p in panel.dev.glob(f"*/*/{phase}/*/{pattern}")}
        if actual != expected:
            raise ValueError("missing or additional positions")


def schedule(roster, packages):
    arms = list(roster)
    if (
        not 1 <= len(arms) <= 3
        or arms != list("abc"[: len(arms)])
        or any(set(p) != set(TASKS) for p in roster.values())
        or len({tuple(p[t] for t in TASKS) for p in roster.values()}) != len(arms)
    ):
        raise ValueError("one to three distinct complete portfolios required")
    if any(len(p["keys"]) != 10 or len(set(p["keys"])) != 10 for p in packages.values()):
        raise ValueError("ten distinct keys per task required")
    return [
        [
            arms[(i + j + h) % len(arms)],
            t,
            roster[arms[(i + j + h) % len(arms)]][t],
            packages[t]["keys"][i],
        ]
        for i in range(10)
        for j, t in enumerate(TASKS)
        for h in range(len(arms))
    ]


def seal(panel, lock, *, appendix=None):
    root = panel.root
    choices = read(root / "portfolios.json")
    if (choices["model"], choices["effort"], choices["commit"], choices["screen"]) != (
        "gpt-6.3-astra",
        "high",
        lock["host"],
        digest(root / "screen.json"),
    ):
        raise ValueError("stale selection or wrong author")
    roster = choices["portfolios"]
    jobs = schedule(roster, lock["tasks"])
    screen = read(root / "screen.json")
    extra = {}
    if appendix is not None:
        extra = {
            f: digest(root / f) for f in ("addon-lock.json", "addon-screen.json", "high-addon.md")
        }
        if choices["appendix"] != extra["addon-screen.json"] or appendix != read(
            root / "addon-screen.json"
        ):
            raise ValueError("stale extension")
        screen[TRAY]["admissible"].extend(appendix["admissible"])
    if any(v not in screen[t]["admissible"] for _, t, v, _ in jobs):
        raise ValueError("unqualified program")
    final = dict(
        **lock,
        portfolios=roster,
        order=jobs,
        inputs={
            f: digest(root / f)
            for f in ("development-lock.json", "screen.json", "portfolios.json", "high-plan.md")
        }
        | extra,
    )
    immutable(root / "test-lock.json", final)
    return final


def check(panel, lock):
    rows = {}
    expected = set()
    for job in lock["order"]:
        folder, row = confirm(panel, lock, job, verify_only=True)
        expected.add(folder)
        arm, task, v, key = job
        rows[arm, task, key] = row
    inventory(panel, expected, "test-*")
    output = []
    for (arm, t, k), r in rows.items():
        change = first_change(rows["a", t, k], r) if arm != "a" else None
        if change and change["kind"] not in ("issued", "identical", "ended", "zero_actions"):
            raise ValueError("unmatched comparison")
        output.append(
            dict(arm=arm, task=t, seed=k, passed=verdict(r), change=change, steps=r["steps"])
        )
    immutable(panel.root / "results.json", output)
    print(
        {a: sum(r["passed"] is True and r["arm"] == a for r in output) for a in lock["portfolios"]}
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "phase", choices=("freeze", "development", "screen", "seal", "test", "check")
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    panel = Adaptive(args.root)
    if not 1 <= args.workers <= panel.plan["limits"]["workers"]:
        raise ValueError("worker limit")
    root = panel.root
    if (root / "addon.json").exists():
        raise ValueError("use the registered release extension")
    with panel.lock():
        if args.phase != "freeze" and not (root / "development-lock.json").exists():
            raise ValueError("freeze development first")
        refs = historical(panel)
        lock = freeze(panel, refs)
        if args.phase == "freeze":
            print(lock["host"], lock["budget"])
            return
        if args.phase in ("development", "screen", "seal"):
            if args.phase == "development" and (
                (root / "screen.json").exists() or (root / "test-lock.json").exists()
            ):
                raise ValueError("development closed")
            report = develop(panel, lock, refs, args.workers, args.phase != "development")
            print({t: x["admissible"] for t, x in report.items()})
            if args.phase != "seal":
                return
        elif not (root / "test-lock.json").exists():
            raise ValueError("seal all portfolios first")
        final = seal(panel, lock)
        if args.phase == "seal":
            print("sealed", len(final["order"]))
            return
        if args.phase == "test":
            dispatch(panel, final, final["order"], args.workers)
        check(panel, final)


if __name__ == "__main__":
    main()
