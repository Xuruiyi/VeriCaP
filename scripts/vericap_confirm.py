"""Seal one program per task, dispatch once per registered layout and account for every slot."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
from hashlib import sha256
import os
from pathlib import Path

from vericap_aspire_author import read, save
from vericap_aspire_batch import run_cost
from vericap_aspire_compare import TimeLedger, git, now
from vericap_panel import Experiment, effective_receipt, immutable
from vericap_snapshot import validate_package

from cap_harness.validation.common_replay import score_common_receipt
from cap_harness.vericap.learning import require_partitions, verdict, viable


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def verify_package(root):
    paths = set(git(root, "ls-files").splitlines())
    if git(root, "status", "--porcelain"):
        raise ValueError("dirty candidate")
    validate_package(root, paths)


def select_for_panel(panel, name):
    """Partial witnesses are allowed only for an otherwise entirely inert diagnostic program."""
    folder = panel.dev / name
    primary = read(folder / "decision.json")
    supplement = read(panel.root / "supplemental-plan.json")
    if name not in supplement["tasks"]:
        return primary, "original_selection"
    result = read(folder / "geometry-result.json")
    if result["selected"] == "geometry":
        return read(folder / "geometry-decision.json"), "independent_gain"
    if result["status"] != "evaluated":
        return primary, "unchanged"
    checks = supplement["check"]
    parents = [
        read(folder / "parent" / phase / str(key) / "row.json")
        for phase, keys in (("development", supplement["fit"]), ("verification", checks))
        for key in keys
    ]
    if not all(r["status"] == "zero_actions" and r["steps"] == 0 for r in parents):
        return primary, "unchanged"
    anchored = False
    for key in checks:
        check = folder / "geometry/verification" / str(key)
        witness = check / "lift-witness.json"
        if not viable(read(check / "row.json")) or not witness.exists():
            return primary, "no_independent_witness"
        sample = read(witness)
        if (sample["task"], sample["seed"]) != (name, key):
            raise ValueError("unmatched lift witness")
        anchored |= (
            sample["lift_witness"] is True
            and sample["consecutive_bilateral_ticks"] >= 5
            and sample["peak_lift_under_bilateral_m"] >= 0.035
        )
    if not anchored:
        return primary, "no_lift"
    source = folder / "geometry/policy.py"
    return dict(
        name="geometry", policy=str(source), flags=panel.flags(name, source.read_text())
    ), "diagnostic_lift_only"


def make_lock(panel):
    verify_package(panel.checkout)
    version = panel.verify_runtime()
    review = read(panel.root / "review.json")
    if not (panel.root / "mechanisms.json").exists():
        raise ValueError("development mechanisms not finalized")
    if review.get("cleared_commit") != version:
        raise ValueError("independent review and final revision must be reconciled")
    records = {}
    totals = Counter()
    for name, t in panel.tasks.items():
        panel.prepare(name, verify_only=True)
        item = read(panel.run_root / name / "keys.json")
        path = Path(item["frame"]) / "layouts.json"
        keys = item["keys"]
        require_partitions(t["public_seed"], t["development"], t["validation"], keys)
        if len(keys) != 10 or not set(keys) <= set(t["candidates"]):
            raise ValueError("confirmation keys differ from registration")
        candidate, rationale = select_for_panel(panel, name)
        source = Path(candidate["policy"])
        if not source.is_file() or candidate["flags"] != panel.flags(name, source.read_text()):
            raise ValueError("binding changed")
        if candidate["flags"][0] == "--vericap-open-library":
            base = panel.dev / name / candidate["name"]
            if source != base / "policy.py" or read(base / "compile.json")["status"] != "accepted":
                raise ValueError("program was not statically accepted")
            if source.read_text().strip() != (base / "input.py").read_text().strip():
                raise ValueError("source mismatch")
        elif source.read_bytes() != (panel.inputs / name / "parent.py").read_bytes():
            raise ValueError("wave0 program mismatch")
        records[name] = dict(
            candidate=candidate,
            rationale=rationale,
            program_digest=digest(source),
            keys=keys,
            layout_digest=digest(path),
            panel=t["panel"],
        )
        totals[t["panel"]] += len(keys)
    if totals != {"familiar": 50, "unfamiliar": 50, "cross": 50}:
        raise ValueError("missing panel")
    return dict(
        candidate=version,
        protocols={
            f: digest(panel.root / f)
            for f in (
                "study-plan.json",
                "supplemental-plan.json",
                "blind-protocol.json",
                "lift-rule.json",
                "mechanisms.json",
            )
        },
        registration=digest(panel.root / "registration.json"),
        review=digest(panel.root / "review.json"),
        tasks=records,
        panels=totals,
    )


def verify_services(root):
    status = read(root / "services/status.json")
    if status["status"] != "ready":
        raise RuntimeError("provider not ready")
    for pid in (status["supervisor"], *status["pids"].values()):
        os.kill(pid, 0)


def separate_costs(panel):
    """Charge preparation once, including technical originals and public diagnostics."""
    ledger = TimeLedger(panel.root)
    probes = [read(p) for p in panel.root.glob("public-probes/*/receipt.json")]
    lifts = [read(p) for p in panel.dev.glob("*/geometry/verification/*/lift-witness.json")]
    layouts = [read(panel.run_root / name / "frame/layouts.json") for name in panel.tasks]
    workers = {name: ledger.cost(panel.run_root / name / "frame") for name in panel.tasks}
    for cost in workers.values():
        cost["native_ticks"].pop("public_reset", None)
    return dict(
        study=run_cost(panel.dev),
        confirmation=run_cost(panel.run_root, subdirectory="confirm"),
        preparation=dict(
            layout_resets=sum(x["reset_count"] for x in layouts),
            layout_ticks=sum(x["reset_ticks"] for x in layouts),
            public_probe_resets=len(probes),
            public_probe_ticks=sum(x["reset_ticks"] for x in probes),
            lift_resets=len(lifts),
            lift_ticks=sum(x["reset_ticks"] for x in lifts),
            forward_samples=sum(x["forward_samples"] for x in lifts),
            layout_workers=workers,
        ),
    )


def collect(panel, final=False):
    lock = read(panel.root / "confirmation.json")
    rows = []
    groups = defaultdict(Counter)
    for name, t in lock["tasks"].items():
        for seed in t["keys"]:
            folder = panel.run_root / name / "confirm" / f"key-{seed}" / "vericap"
            f = folder / "row.json"
            r = effective_receipt(panel.root, folder, read(f)) if f.is_file() else {}
            stat = r.get("status", "pending")
            if r and (
                r["task"] != name
                or r["seed"] != seed
                or r["registered_program"] != {k: t["candidate"][k] for k in ("policy", "flags")}
            ):
                raise ValueError("wrong receipt identity")
            outcome = verdict(r)
            common = r.get("common", {})
            if final and r.get("started"):
                run = Path(r["native_run"])
                if digest(run / "source/program.py") != t["program_digest"]:
                    raise ValueError(f"wrong program at {run}")
                score_file = Path(r["independent_receipt"])
                if (
                    score_file.name != "common-score.json"
                    or score_file.parent.parent != folder
                    or read(score_file) != common
                ):
                    raise ValueError("wrong independent score record")
                expected = panel.tasks[name]["episode"] | {"seed": seed}
                if (
                    common["native_run"] != str(run)
                    or common["episode"] != expected
                    or common["strategy_steps"] != r["steps"]
                    or common["strategy_native_at_stop"] is not r["native_stop"]
                    or common["strategy_native_first_success_step"] != r["native_first_step"]
                ):
                    raise ValueError("inconsistent episode, native stop or first hit")
                derived = score_common_receipt(common)
                if any(common.get(k) != v for k, v in derived.items()):
                    raise ValueError("independent verdict mismatch")
            if r.get("steps"):
                if not (
                    r.get("registered_reset_matches")
                    and common.get("initial_layout_matches")
                    and common.get("replay_steps") == r["steps"]
                    and common.get("scoring_steps") == 10
                    and (outcome is None or type(outcome) is bool)
                    and common.get("scoring_protocol") == "vericap-common-ten-v2"
                ):
                    if final:
                        raise ValueError(f"missing physical evidence at {f}")
            row = dict(
                panel=t["panel"],
                task=name,
                seed=seed,
                program=t["candidate"]["name"],
                status=stat,
                steps=r.get("steps", 0),
                first=r.get("native_first_step"),
                stop=r.get("native_stop"),
                stable=common.get("native_stable_at_stop_and_ten_ticks"),
                independent=outcome,
                skill_calls=len(r.get("library", {}).get("calls", [])),
                protection_lost=sum(
                    v["satisfied"] is False for v in common.get("protection", {}).values()
                ),
                receipt=str(f.relative_to(panel.root)),
                recovered=bool(r.get("technical_recovery")),
            )
            rows.append(row)
            for group in (t["panel"], name, "all"):
                groups[group].update(
                    slots=1,
                    settled=int(stat in ("complete", "zero_actions")),
                    started=int(r.get("started", False)),
                    moved=int(row["steps"] > 0),
                    steps=row["steps"],
                    first=int(row["first"] is not None),
                    stop=int(row["stop"] is True),
                    stable=int(row["stable"] is True),
                    judged=int(type(outcome) is bool),
                    success=int(outcome is True),
                    protection_lost=row["protection_lost"],
                    skill_calls=row["skill_calls"],
                )
    if final and groups["all"]["settled"] != 150:
        raise ValueError("incomplete first receipts")
    summary = dict(time=now(), candidate=lock["candidate"], counts=groups, complete=final)
    if final:
        summary["cost"] = separate_costs(panel)
        with (panel.root / "per-slot.csv").open("w") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    save(panel.root / ("results.json" if final else "progress.json"), summary)
    if final:
        (panel.root / "progress.json").unlink(missing_ok=True)
    return groups


def dispatch(panel, workers, *, lock_builder=None):
    lock_builder = lock_builder or make_lock
    lock = read(panel.root / "confirmation.json")
    if lock_builder(panel) != lock:
        raise ValueError("confirmation lock changed")
    # Round-robin by task and seed, no observation-dependent scheduling.
    pending = []
    for idx in range(10):
        for name, t in lock["tasks"].items():
            seed = t["keys"][idx]
            folder = panel.run_root / name / "confirm" / f"key-{seed}" / "vericap"
            pending.append((name, t["candidate"], seed, folder))

    def run(job):
        if (panel.root / "paused").exists():
            return None
        verify_services(panel.root)
        if digest(job[1]["policy"]) != lock["tasks"][job[0]]["program_digest"]:
            raise ValueError("program changed after freeze")
        for path, expected in lock["tasks"][job[0]].get("binding_digests", {}).items():
            if digest(path) != expected:
                raise ValueError("bound dependency changed after freeze")
        return panel.trial(*job)

    done = 0
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(run, pending.pop(0)) for _ in range(workers)}
        while jobs:
            future = next(as_completed(jobs))
            jobs.remove(future)
            try:
                r = future.result()
            except Exception:
                (panel.root / "paused").touch()
                raise
            if r is None:
                continue
            done += 1
            print(
                now(), done, r["task"], r["seed"], r["status"], r["steps"], verdict(r), flush=True
            )
            if done % 5 == 0:
                collect(panel)
            if pending and not (panel.root / "paused").exists():
                jobs.add(pool.submit(run, pending.pop(0)))
    if done == 150 and lock_builder(panel) == lock:
        print(collect(panel, True)["all"], flush=True)
    else:
        print(collect(panel)["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["freeze", "confirm", "report"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    panel = Experiment(args.root)
    if not 1 <= args.workers <= panel.plan["limits"]["workers"]:
        raise ValueError("worker limit")
    with (panel.root / "studies.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "freeze":
            immutable(panel.root / "confirmation.json", make_lock(panel))
        elif args.phase == "confirm":
            dispatch(panel, args.workers)
        else:
            print(collect(panel, True)["all"])
