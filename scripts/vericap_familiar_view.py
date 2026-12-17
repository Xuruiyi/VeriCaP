"""Pre-motion handle reacquisition on the two remaining pilot positions."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from vericap_adaptive import Adaptive
from vericap_aspire_compare import git
from vericap_confirm import digest, verify_services
from vericap_familiar import verify_cell
from vericap_familiar_dual import assess, bind, check, dispatch, prepare
from vericap_panel import effective_receipt, immutable, read

from cap_harness.vericap.continuation import initial_handle_visible
from cap_harness.vericap.learning import first_change, verdict
from cap_harness.vericap.mechanisms import eligible_pair, events

TASK = "libero_90-28"
PARENTS = {"view_precision": "precision_close", "view_guarded": "guarded_close"}


def triggered(row):
    first = next(
        (e for e in events(row) if e["event"] == "observed" and e["role"] == "handle"), None
    )
    if not first or first["step"] != 0:
        raise ValueError("no initial observation for reuse")
    return not initial_handle_visible(first["bounds_m"], first["points"])


def original(panel, version, key):
    folder = panel.dev / TASK / version / "development" / str(key)
    return effective_receipt(panel.root, folder, read(folder / "row.json"))


def freeze(panel):
    root = panel.root
    prior = read(root / "development-lock.json")
    host = panel.verify_runtime()
    if (
        panel.plan["protocol"] != "familiar-dual-v3"
        or git(panel.checkout, "status", "--porcelain")
        or git(panel.checkout, "rev-parse", "HEAD^") != prior["host"]
        or git(root / "work", "rev-parse", "HEAD") != prior["host"]
        or git(root / "work", "status", "--porcelain")
    ):
        raise ValueError("unexpected development or extension build")
    if any(digest(root / p) != d for p, d in prior["files"].items()):
        raise ValueError("original development inputs changed")
    if sum(len(v["keys"]) * len(v["versions"]) for v in prior["plan"].values()) + len(PARENTS) > 60:
        raise ValueError("no remaining pilot allocation")
    if (
        any((root / "study").glob("*/*/test-*/*/native/process-start.json"))
        and not (root / "test-lock.json").is_file()
    ):
        raise ValueError("test started before seal")
    keys = prior["plan"][TASK]["keys"]
    package = prior["tasks"][TASK]
    panel.prepare(TASK, verify_only=True)
    if digest(panel.run_root / TASK / "frame/layouts.json") != package["layouts"]:
        raise ValueError("changed reset set")
    records = {}
    for v in ("paired_00", *PARENTS.values()):
        fork = []
        for key in keys:
            path = panel.dev / TASK / v / "development" / str(key) / "row.json"
            row = original(panel, v, key)
            verify_cell(panel, package, TASK, v, key, path, row, verify_only=True)
            if triggered(row):
                fork.append(key)
            records[str(path.relative_to(root))] = digest(path)
        if fork != [101107]:
            raise ValueError("unexpected public gate activation")
    lock = dict(
        host=host,
        keys=keys,
        trigger=fork[0],
        parents=PARENTS,
        originals=records,
        files={
            p: digest(root / p)
            for p in ["high-plan.md", "development-lock.json", "revision-launch"]
        },
        bindings=bind(panel, TASK, PARENTS),
    )
    immutable(root / "view-lock.json", lock)
    return lock


def supplement(panel, lock, *, run=False):
    key = lock["trigger"]

    def cell(v):
        folder = panel.dev / TASK / v / "extension" / str(key)
        path = folder / "row.json"
        if run and not path.exists():
            verify_services(panel.root)
            panel.trial(TASK, lock["bindings"][v], key, folder)
        row = effective_receipt(panel.root, folder, read(path))
        verify_cell(panel, lock, TASK, v, key, path, row, verify_only=not run, allow_inert=True)
        if row["steps"] and len(row["common"]["contact_samples"]) != row["steps"] + 11:
            raise ValueError("incomplete contacts")
        return row

    with ThreadPoolExecutor(2) as pool:
        new = dict(zip(PARENTS, pool.map(cell, PARENTS), strict=True))
    expected = {panel.dev / TASK / v / "extension" / str(key) for v in PARENTS}
    if {
        p.parent.parent for p in panel.dev.glob("*/*/extension/*/native/process-start.json")
    } != expected:
        raise ValueError("unexpected additional position")
    keys = lock["keys"]
    base = [original(panel, "paired_00", k) for k in keys]
    result = dict(
        admissible=[],
        details={},
        parents=PARENTS,
        key=key,
        referenced=[k for k in keys if k != key],
    )
    for v, parent in PARENTS.items():
        row = new[v]
        if row["status"] == "zero_actions":
            result["details"][v] = dict(complete=False, reason="zero_actions")
            continue
        old = original(panel, parent, key)
        activation = [e for e in events(row) if e["event"] == "handle_reacquired"]
        if (
            len(activation) != 1
            or activation[0]["step"] != 0
            or not triggered(row)
            or activation[0]["contact_reference_m"] is None
        ):
            raise ValueError("changed gate")
        rows = [row if k == key else original(panel, parent, k) for k in keys]
        evidence = assess({"paired_00": base, v: rows}, keys)
        detail = evidence["details"][v]
        fork = first_change(old, row)
        detail.update(
            steps=sum(r["steps"] for r in rows),
            parent_change=fork,
            parent_pass=verdict(old),
            new_pass=verdict(row),
            activation=activation[0],
        )
        result["details"][v] = detail
        if (
            v in evidence["admissible"]
            and detail["strict_gain"]
            and fork["kind"] == "issued"
            and eligible_pair(old, row)
        ):
            result["admissible"].append(v)
    immutable(panel.root / "view-screen.json", result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=["freeze", "repair", "seal", "test", "check"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    panel = Adaptive(args.root)
    if not 1 <= args.workers <= panel.plan["limits"]["workers"]:
        raise ValueError("invalid workers")
    final = args.phase in ("seal", "test", "check")
    sealed = (panel.root / "test-lock.json").exists()
    if sealed and not final:
        raise ValueError("development closed")
    if final and not sealed:
        if args.phase != "seal":
            raise ValueError("seal both portfolios first")
        subprocess.run(
            ["bash", panel.root / "launch", "vericap_familiar_dual", "screen"], check=True
        )
    with panel.lock():
        lock = freeze(panel)
        if args.phase == "freeze":
            print(lock["host"], lock["trigger"])
            return
        decision = supplement(panel, lock, run=args.phase == "repair")
        if not final:
            print(decision)
            return
        final_lock, jobs = prepare(panel, final=True, appendix=decision)
        if args.phase == "seal":
            print(final_lock["host"], len(jobs))
            return
        if args.phase == "test":
            dispatch(panel, final_lock, jobs, args.workers)
        check(panel, final_lock, jobs)


if __name__ == "__main__":
    main()
