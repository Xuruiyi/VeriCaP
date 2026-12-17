"""Run and assess the registered Wave 0 panel on a frozen checkout."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np

import cap_harness
from cap_harness.artifacts import atomic_json
from cap_harness.contracts import Pose
from cap_harness.geometry import pose_to_matrix
from cap_harness.vericap.__main__ import collect_pairs, compare
from cap_harness.vericap.calibration import calibrate
from cap_harness.vericap.evidence import DAG_CHECKER
from cap_harness.vericap.release import Manifest, ReleaseStore, load_receipt, read_json

BASELINE = Path("validation-artifacts/vericap-stage2a/stage2a-closeout.json")
KEY_FIELDS = ("benchmark", "suite", "task_id", "init_mode", "seed")
MIN_SUCCESSES = {
    ("libero_goal", 2, "seeded"): 4, ("libero_goal", 2, "saved"): 3,
    ("libero_90", 8, "seeded"): 3, ("libero_90", 28, "seeded"): 1,
    ("libero_90", 40, "seeded"): 2, ("libero_90", 41, "seeded"): 2,
    ("libero_90", 63, "seeded"): 3, ("libero_90", 64, "seeded"): 3,
    ("pick_place_single", 0, "saved"): 3, ("pick_place_single", 1, "saved"): 3,
}


def key(row):
    return tuple(row[field] for field in KEY_FIELDS)


def registered():
    before = read_json(BASELINE)["after"]["runs"]
    return {key(row): row for row in before if "online_terminal" in row}, before


def panel_runs(root):
    runs = {}
    for outcome in sorted((root / "panel").rglob("outcome.json")):
        run = outcome.parent
        cfg = read_json(run / "run.json")
        identity = key(cfg)
        if identity in runs:
            raise ValueError(f"duplicate panel key {identity}: {run}")
        runs[identity] = run
    return runs


def bind_version(root):
    source = Path(cap_harness.__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(
        ["git", "-C", str(source), "diff", "--quiet", "HEAD", "--", "src", "scripts", "examples", "configs"],
        check=True,
    )
    specification = root / "panel-version.json"
    if specification.exists() and read_json(specification)["commit"] != commit:
        raise ValueError("panel is already bound to a different commit")
    if not specification.exists():
        atomic_json(specification, {"commit": commit, "baseline": str(BASELINE)})
    return commit


def simulate(env, arguments):
    subprocess.run(
        ["bash", "-c", 'source scripts/vericap_env.sh "$1" && shift && exec cap-harness run-batch "$@"',
         "vericap-stage2a-patch", env, *arguments],
        check=True,
    )


def run_panel(root, workers):
    bind_version(root)
    baseline, _ = registered()
    existing = panel_runs(root)
    groups = defaultdict(list)
    for identity, before in sorted(baseline.items()):
        if identity not in existing:
            capture = read_json(Path(before["run"]) / "run.json")["capture"]
            groups[identity[:-1] + (capture["max_steps"], capture["camera_width"], capture["camera_height"])].append(
                identity[-1],
            )
    for (benchmark, suite, task, reset, steps, width, height), seeds in groups.items():
        if shutil.disk_usage(root).free < 30 * 2**30:
            raise ValueError("workspace is below the registered 30 GiB water mark")
        env = "libero" if benchmark == "libero-pro" else "robosuite"
        scope = f"{benchmark}-{suite}-{task}"
        simulate(env, [
            "--benchmark", benchmark, "--suite", suite, "--task-id", str(task),
            "--seeds", *map(str, seeds), "--workers", str(workers), "--init-mode", reset,
            "--program", "examples/vericap/stage2a_contract.py",
            "--vericap-manifest", f"configs/vericap/{scope}-development.json",
            "--output-root", str(root / "panel" / f"{scope}-{reset}"),
            "--max-steps", str(steps), "--camera-width", str(width), "--camera-height", str(height),
            "--no-videos", "--capture-profile", "slim_eval",
        ])


def bridge(root, workers):
    commit = bind_version(root)
    evidence = root / "bridge"
    scope = "libero-pro:libero_90:8"
    registered_seeds = {"training": tuple(range(11, 17)), "validation": tuple(range(21, 25)), "confirmation": (31,)}
    natural = Path("examples/vericap/stage2a_contract.py")
    bounded = evidence / "bounded.py"
    bounded.parent.mkdir(parents=True, exist_ok=True)
    bounded.write_text('result = vericap_run("bounded")\n', encoding="utf-8")

    def run_partition(label, manifest, program, seeds):
        folder = evidence / label
        manifest_path = evidence / f"{label.replace('/', '-')}.json"
        atomic_json(manifest_path, manifest)
        runs = {read_json(p.parent / "run.json")["seed"]: p.parent for p in folder.rglob("outcome.json")}
        pending = sorted(set(seeds) - runs.keys())
        if pending:
            simulate("libero", [
                "--benchmark", "libero-pro", "--suite", "libero_90", "--task-id", "8",
                "--seeds", *map(str, pending), "--workers", str(workers), "--init-mode", "seeded",
                "--program", str(program), "--vericap-manifest", str(manifest_path),
                "--output-root", str(folder), "--max-steps", "2200", "--no-videos",
            ])
        result = sorted(p.parent for p in folder.rglob("outcome.json"))
        if len(result) != len(seeds) or any(
            read_json(path / "source/provenance.json")["harness_git"]["commit"] != commit for path in result
        ):
            raise ValueError(f"invalid bridge registration for {label}")
        return result

    pools = {}
    for partition, program in (("training", natural), ("validation", bounded)):
        receipts = []
        for mode in ("old", "new"):
            receipts.extend(run_partition(
                f"{partition}/{mode}",
                {"version": "drawer-pair-v1", "scope": scope, "checker": DAG_CHECKER, "strategy": "reference",
                 "requested_mode": mode},
                program, registered_seeds[partition],
            ))
        pools[partition] = collect_pairs(receipts)
        atomic_json(evidence / f"{partition}-pairs.json", pools[partition])
    pool = calibrate(pools["training"], pools["validation"], min_layouts=3, max_false_acceptance=.10)
    pool_path = evidence / "calibrated-pool.json"
    atomic_json(pool_path, pool)
    anchor = {"version": "drawer-anchor-v1", "scope": scope, "checker": DAG_CHECKER, "strategy": "reference"}
    candidate = {
        "version": "drawer-candidate-v1", "scope": scope, "checker": DAG_CHECKER, "strategy": "outcome_reuse",
        "pairs_file": str(pool_path.resolve()), "min_support": 3,
    }
    confirmation = [
        run_partition(f"confirmation/{label}", manifest, bounded, registered_seeds["confirmation"])[0]
        for label, manifest in (("anchor", anchor), ("candidate", candidate))
    ]
    comparison = compare(pool, confirmation[1])
    report = {"commit": commit, "registered_seeds": registered_seeds, "compare": comparison,
              "confirmation": [str(path) for path in confirmation], "published": False}
    report_path = evidence / "bridge-closeout.json"
    atomic_json(report_path, report)
    store_path = evidence / "release-store.json"
    store = ReleaseStore(store_path)
    state = read_json(store_path) if store_path.exists() else store.update("initialize", manifest=Manifest(**anchor))
    if candidate["version"] not in state["manifests"]:
        state = store.update("publish", manifest=Manifest(**candidate), development=evidence / "training-pairs.json",
                             confirmation=tuple(confirmation))
    if candidate["version"] not in state["revoked"]:
        if state["active"] == candidate["version"]:
            state = store.update("rollback")
        if state["active"] != anchor["version"]:
            raise ValueError("DAG rollback did not restore the development anchor")
        store.update("activate", version=candidate["version"])
        state = store.update("revoke-by-checker", checker=DAG_CHECKER)
    report.update(published=True, rolled_back=anchor["version"], revoked=state["revoked"],
                  active_after_revocation=state["active"])
    atomic_json(report_path, report)
    return report


def attachment_errors(receipt):
    samples = receipt["audit"].get("attachment_samples", {})
    rows = []
    for handoff in receipt["handoffs"]:
        local_pose = handoff["object_in_eef"]
        if local_pose is None:
            continue
        sample = next((row for name, row in samples.items()
                       if name.startswith("grasp:") and row["step"] == handoff["step"]), None)
        if sample is None or sample["holding"] is not True:
            continue
        estimate = pose_to_matrix(Pose(**local_pose))
        actual = np.asarray(sample["object_in_eef"])
        rows.append({
            "step": handoff["step"],
            "translation_m": float(np.linalg.norm(estimate[:3, 3] - actual[:3, 3])),
            "axis_deg": float(np.rad2deg(np.arccos(np.clip(abs(estimate[:3, 2] @ actual[:3, 2]), 0., 1.)))),
        })
    return rows


def six_cell(rows, field):
    matrix = {column: dict.fromkeys(("true", "false", "unknown"), 0) for column in ("positive", "negative")}
    unavailable = 0
    for row in rows:
        native, online = row[field], row["online_terminal"]
        if native is None:
            unavailable += 1
        else:
            matrix["positive" if native else "negative"]["unknown" if online is None else str(online).lower()] += 1
    return {"matrix": matrix, "label_unavailable": unavailable}


def summarize(root):
    baseline, before = registered()
    commit = read_json(root / "panel-version.json")["commit"]
    runs = panel_runs(root)
    rows, missing = [], sorted(baseline.keys() - runs.keys())
    if runs.keys() - baseline.keys():
        raise ValueError("unregistered key in the Wave 0 panel")
    for identity, run in sorted(runs.items()):
        version = read_json(run / "source/provenance.json")["harness_git"]["commit"]
        if version != commit:
            raise ValueError(f"panel commit mismatch: {run}")
        online = run / "source/vericap.json"
        if not online.is_file():
            missing.append(identity)
            continue
        receipt = load_receipt(run)
        outcome = read_json(run / "outcome.json")
        audit = receipt["audit"]
        rows.append({
            **dict(zip(KEY_FIELDS, identity, strict=True)), "run": str(run),
            "native_success": None if receipt["technical_missing"] else receipt["native_terminal"],
            "protocol_success": None if receipt["technical_missing"] else receipt["protocol_success"],
            "online_terminal": receipt["terminal"], "failure": receipt.get("failure"),
            "audit_protected": audit["protected_relations"], "online_relations": receipt["relations"],
            "duration_s": outcome["wall_duration_s"], "ticks": outcome["steps_executed"],
            "bytes": sum(p.stat().st_size for p in run.rglob("*") if p.is_file()),
            "se3_errors": attachment_errors(receipt),
        })
    native = six_cell(rows, "native_success")
    protocol = six_cell(rows, "protocol_success")
    positives, negatives = native["matrix"]["positive"], native["matrix"]["negative"]
    independent_negatives = protocol["matrix"]["negative"]
    counts = Counter((row["suite"], row["task_id"], row["init_mode"])
                     for row in rows if row["native_success"] is True)
    confirm = positives["true"] / sum(positives.values()) if sum(positives.values()) else 0.
    legacy_tasks = {29, 32, 35, 37}
    drawer = [row for row in rows if row["suite"] == "libero_90" and row["task_id"] == 8]
    closed = [row for row in rows if row["suite"] == "libero_90" and row["task_id"] == 28]
    gate = {
        "registered_coverage": len(rows) == len(baseline) and not native["label_unavailable"],
        "cohort_success": all(counts[case] >= minimum for case, minimum in MIN_SUCCESSES.items()),
        "zero_false_positive": negatives["true"] == independent_negatives["true"] == 0,
        "success_confirmation": confirm >= .8,
        "observed_failures": bool(negatives["false"]) or not sum(negatives.values()),
        "drawer_protection": len(drawer) == 3 and all(
            row["online_relations"].get("open_drawer", {}).get("verdict") is True for row in drawer
        ),
        "closed_drawer_online": len(closed) == 1 and closed[0]["online_terminal"] is True,
    }
    report = {
        "schema": "vericap-stage2a-patch/1", "commit": commit, "baseline": str(BASELINE),
        "registered": len(baseline), "missing": missing, "panel_gate": gate, "panel_passed": all(gate.values()),
        "confirmation_rate": confirm, "native": native, "independent": protocol,
        "legacy_unmanaged": [row for row in before if row["suite"] == "libero_90" and row["task_id"] in legacy_tasks],
        "cohorts": [{"suite": suite, "task_id": task, "mode": reset, "native_successes": counts[suite, task, reset],
                     "minimum": minimum} for (suite, task, reset), minimum in MIN_SUCCESSES.items()],
        "median_wall_s": statistics.median(row["duration_s"] for row in rows) if rows else None,
        "median_bytes": statistics.median(row["bytes"] for row in rows) if rows else None,
        "free_gib": shutil.disk_usage(root).free / 2**30, "runs": rows,
    }
    path = root / "stage2a-patch-closeout.json"
    atomic_json(path, report)
    print(path, gate)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summarize", "bridge"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.action == "bridge":
        bridge(args.root, args.workers)
        return
    if args.action == "run":
        run_panel(args.root, args.workers)
    summarize(args.root)


if __name__ == "__main__":
    main()
