"""Run disjoint development folds and report evidence for the Stage 2B decisions."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import statistics

import numpy as np
from vericap_stage2a_patch import bind_version, simulate

from cap_harness.artifacts import atomic_json
from cap_harness.validation.evaluators.vericap import audit_declaration
from cap_harness.vericap.__main__ import collect_pairs, compare
from cap_harness.vericap.calibration import calibrate, calibration_support
from cap_harness.vericap.evidence import DAG_CHECKER, Requirement, paired_statistics
from cap_harness.vericap.release import STRATEGIES, load_receipt, read_json


@dataclass(frozen=True)
class Case:
    name: str
    benchmark: str
    suite: str
    task: int
    callers: tuple[str, str]
    max_steps: int

    @property
    def scope(self):
        return f"{self.benchmark}:{self.suite}:{self.task}"


DRAWER = Case("budget", "libero-pro", "libero_90", 8, ("natural", "tight"), 2200)
CASES = (
    DRAWER,
    Case("geometry", "libero-pro", "libero_90", 40, ("natural", "on_shelf"), 2200),
    Case("protection", "robosuite", "cube_stack", 0, ("support", "table"), 1300),
)
TRAIN = tuple(range(101, 107))
CALIBRATE = tuple(range(121, 125))
HELD_OUT = tuple(range(141, 149))


def rollout(root, case, caller, label, manifest, seeds, workers, commit, *, source=None, capture="slim_eval",
            init_mode=None):
    experiment = root / case.name
    experiment.mkdir(parents=True, exist_ok=True)
    program = experiment / f"{caller}-{label}.py"
    source = source or (
        f'result = vericap_run("{caller}")\n' if case.benchmark == "libero-pro"
        else f'grasp = vericap_grasp("{caller}")\nresult = vericap_place("{caller}") if grasp["ok"] else grasp\n'
    )
    program.write_text(source, encoding="utf-8")
    manifest_file = experiment / f"{caller}-{label}.json"
    atomic_json(manifest_file, {"scope": case.scope, **manifest})
    destination = experiment / caller / label
    seen = {}
    for item in destination.rglob("outcome.json"):
        seed = read_json(item.parent / "run.json")["seed"]
        if seed in seen or seed not in seeds:
            raise ValueError(f"duplicate or unregistered seed in {destination}")
        seen[seed] = item.parent
    missing = sorted(set(seeds) - seen.keys())
    if missing:
        if shutil.disk_usage(root).free < 30 * 2**30:
            raise ValueError("available space fell below 30 GiB")
        libero = case.benchmark == "libero-pro"
        simulate("libero" if libero else "robosuite", [
            "--benchmark", case.benchmark, "--suite", case.suite, "--task-id", str(case.task),
            "--seeds", *map(str, missing), "--workers", str(workers),
            "--init-mode", init_mode or ("seeded" if libero else "saved"),
            "--max-steps", str(case.max_steps), "--program", str(program), "--vericap-manifest", str(manifest_file),
            "--output-root", str(destination), "--no-videos", "--capture-profile", capture,
        ])
    paths = sorted(p.parent for p in destination.rglob("outcome.json"))
    if len(paths) != len(seeds) or any(
        read_json(path / "source/provenance.json")["harness_git"]["commit"] != commit for path in paths
    ):
        raise ValueError(f"mismatched checkout or denominator in {destination}")
    return paths


def probes(root, workers, commit):
    bowl = Case("wrong-object", "libero-pro", "libero_90", 63, ("natural", "natural"), 2200)
    protected = Case("protected-object", "robosuite", "cube_stack", 0, ("support", "support"), 1300)
    expected = {
        "empty_grasp": (DRAWER, "natural", False, 'probe_stage="pick_for_clearance"'),
        "wrong_object": (bowl, "natural", False, 'probe_stage="lift_upper", probe_role="lower"'),
        "premature_release": (DRAWER, "natural", False, 'probe_stage="put_in_drawer"'),
        "occluded_placement": (DRAWER, "natural", True, 'probe_stage="put_in_drawer"'),
        "already_satisfied": (DRAWER, "natural", True, 'probe_stage="put_in_drawer"'),
        "protected_object": (protected, "support", False, None),
    }
    results = {}
    for label, (case, caller, truth, arguments) in expected.items():
        source = (
            f'result = vericap_run("{caller}", probe="{label}", {arguments})\n' if arguments
            else Path("examples/vericap/knock_protection.py").read_text(encoding="utf-8")
        )
        path = rollout(
            root / "probes", case, caller, label, {"version": f"probe-{label}", "strategy": "reference"},
            (1,), workers, commit, source=source, capture="full",
        )[0]
        run = load_receipt(path)
        actual = run.get("audit", {}).get("protocol_success")
        if label == "protected_object":
            actual = run.get("audit", {}).get("episode_protected")
        if label == "already_satisfied" and not any(
            item["boundary"] == "probe_start" and bool(item["native_relations"])
            and all(item["native_relations"].values())
            for item in run.get("audit", {}).get("boundaries", ())
        ):
            actual = None
        valid = actual is truth
        if label == "empty_grasp":
            valid &= any(item["event"] == "holding" and item["verdict"] is False for item in run["stages"])
        if label == "wrong_object":
            valid &= any(
                sample["holding"] is False for key, sample in run["audit"]["attachment_samples"].items()
                if key.startswith("grasp:")
            )
        if label == "occluded_placement":
            valid &= run["terminal"] is None
        if label == "already_satisfied":
            valid &= run["terminal"] is True
        if truth is False:
            valid &= run["terminal"] is not True
        results[label] = {"run": str(path), "audit": actual, "online": run["terminal"], "valid": valid}
        atomic_json(root / "checker-probes.json", results)
    return results


def paired(root, case, callers, seeds, workers, commit):
    rows = {}
    path = root / case.name / "pairs.json"
    for caller in callers:
        receipts = []
        for mode in ("old", "new"):
            manifest = {"version": f"{case.name}-paired-v1", "requested_mode": mode, "strategy": "reference"}
            if case.benchmark == "libero-pro":
                manifest["checker"] = DAG_CHECKER
            receipts.extend(rollout(root, case, caller, mode, manifest, seeds, workers, commit))
        rows[caller] = receipts
    pool = collect_pairs([run for receipts in rows.values() for run in receipts])
    atomic_json(path, pool)
    return pool, rows


def wave2(root, workers, commit):
    result = {}
    for case in CASES:
        pool, runs = paired(root / "training", case, case.callers, TRAIN, workers, commit)
        cohorts = {}
        for caller, paths in runs.items():
            records = [load_receipt(p) for p in paths]
            pairs = [pair for pair in pool["pairs"] if pair[0]["caller"] == caller]
            observation = next((r for r in records if r["requirement"] and r["features"]), None)
            stats = (
                paired_statistics(pairs, Requirement(**observation["requirement"])) if observation else None
            )
            cohorts[caller] = {
                "registered_layouts": len(TRAIN), "paired_layouts": len(pairs), "statistics": stats,
                "unpaired_layouts": len(TRAIN) - len(pairs),
                "flip_rate_itt": sum(stats["terminal_cells"][key] for key in ("01", "10")) / len(TRAIN)
                if stats is not None else None,
                "protection_lost": sum(r.get("audit", {}).get("episode_protected") is False for r in records),
                "protection_unknown": sum(r.get("audit", {}).get("episode_protected") is None for r in records),
                "comparisons": [compare(pool, p) for p, row in zip(paths, records, strict=True)
                                if row.get("requirement") is not None and row.get("preflight")],
                "runs": [str(p) for p in paths],
            }
        result[case.name] = cohorts
        atomic_json(root / "mechanism-pairs.json", result)
    return result


def wave3(root, training_source, workers, commit):
    training = read_json(training_source / "training" / DRAWER.name / "pairs.json")
    validation, _ = paired(root / "calibration", DRAWER, ("tight",), CALIBRATE, workers, commit)
    fitted = calibrate(training, validation, min_layouts=3, max_false_acceptance=.10)
    pool = root / "calibrated-pool.json"
    atomic_json(pool, fitted)
    scans = {}
    layouts = {}
    for strategy in STRATEGIES:
        paths = rollout(
            root / "held-out", DRAWER, "held_out", strategy,
            {"checker": DAG_CHECKER, "version": f"held-out-{strategy}-v1", "strategy": strategy,
             "pairs_file": str(pool.resolve()), "min_support": 3},
            HELD_OUT, workers, commit,
        )
        for path in paths:
            row = load_receipt(path)
            seed = read_json(path / "run.json")["seed"]
            if seed in layouts and layouts[seed] != (row["layout"], row["decision_layout"], row["native_prefix"]):
                raise ValueError(f"held-out native prefix differs for seed {seed}")
            layouts[seed] = (row["layout"], row["decision_layout"], row["native_prefix"])
            scans.setdefault(seed, {})[strategy] = {
                "mode": row["mode"], "terminal": row["evaluation_terminal"], "online_terminal": row["terminal"],
                "ticks": read_json(path / "outcome.json")["steps_executed"], "run": str(path),
            }
    dev_layouts = {tuple(layout) for layout in (*training["layouts"], *validation["layouts"])}
    if dev_layouts & {tuple(layout) for layout, _, _ in layouts.values()}:
        raise ValueError("held-out layout already used in development")
    for row in scans.values():
        path = Path(row["forelook"]["run"])
        receipt = load_receipt(path)
        if receipt.get("requirement") is None:
            continue
        row["zero_new_runs"] = compare(fitted, path)
        query = Requirement(**(receipt["requirement"] | {"handoff_kind": "se3"}))
        row["unsupported_query"] = calibration_support(fitted, receipt["scope"], receipt["caller"],
                                                      receipt["features"], query, protocol=receipt["protocol"])
    result = {"seeded_test": HELD_OUT, "calibration": fitted["calibration"], "rows": scans}
    atomic_json(root / "heldout-contract-transfer.json", result)
    return result


def cell_set():
    return {
        "positive": dict.fromkeys(("true", "false", "unknown"), 0),
        "negative": dict.fromkeys(("true", "false", "unknown"), 0),
        "label_unavailable": 0,
    }


def add_label(cells, truth, online):
    if truth is None:
        cells["label_unavailable"] += 1
        return
    cells["positive" if truth else "negative"]["unknown" if online is None else str(online).lower()] += 1


def checker(root, wave0, archived_probes, training_source, replay_files):
    matrices = {origin: {label: cell_set() for label in ("holding", "placed", "articulated", "preserved", "terminal")}
                for origin in ("natural", "constructed_contract", "constructed_probe")}
    replays = {}
    for file in replay_files:
        for line in file.read_text(encoding="utf-8").splitlines():
            replay = json.loads(line)
            if replay["max_joint_error_rad"] > 1e-6 or replay["audit"]["schema"] not in {4, 5}:
                raise ValueError(f"incompatible attachment replay: {replay['run']}")
            replays[Path(replay["run"]).resolve()] = replay["audit"]["attachment_samples"]
    registries = (wave0 / "panel", training_source / "training", archived_probes / "probes", root / "held-out")
    for registry in registries:
        for path in sorted(registry.rglob("source/vericap.json")):
            row = load_receipt(path.parents[1])
            audit = row.get("audit", {})
            natural = row.get("origin", "native") == "native"
            matrix = matrices["natural" if natural else row["origin"]]
            target = audit.get("protocol_success") if row.get("protocol") != "pick-place-v3" else row["evaluation_terminal"]
            add_label(matrix["terminal"], target, row["terminal"])
            if row.get("protocol") == "pick-place-v3":
                for metric in ("holding", "placed"):
                    add_label(matrix[metric], audit.get(metric), row.get(metric))
                add_label(matrix["preserved"], audit.get("episode_protected"), row.get("episode_protected"))
                continue
            configuration = audit_declaration(row["scope"])["audit"]
            labels = configuration.get("stage_relations", {})
            samples_by_boundary = replays.get(path.parents[1].resolve())
            if samples_by_boundary is None:
                if audit.get("schema") not in {4, 5}:
                    raise ValueError(f"missing independent attachment replay for {path.parents[1]}")
                samples_by_boundary = audit.get("attachment_samples", {})
            stage_at_tick = None
            verdicts = set()
            for event in row["stages"]:
                kind = event["event"]
                if kind == "stage_started":
                    stage_at_tick = event["stage"]
                if kind in {"holding", "placement_witness", "articulated"}:
                    identity = (kind, event["step"], stage_at_tick)
                    if identity in verdicts:
                        continue
                    verdicts.add(identity)
                if kind == "holding":
                    samples = [sample for key, sample in samples_by_boundary.items()
                               if key.startswith("grasp:") and sample["step"] == event["step"]]
                    add_label(matrix["holding"], samples[0]["holding"] if samples else None, event["verdict"])
                if kind in {"placement_witness", "articulated"}:
                    bounds = [b for b in audit.get("boundaries", ())
                              if b["boundary"] == f"stage_end:{stage_at_tick}"]
                    current = bounds[-1]["native_relations"] if bounds else audit.get("relations", {})
                    label = "placed" if kind == "placement_witness" else "articulated"
                    add_label(matrix[label], current.get(labels.get(stage_at_tick)), event["verdict"])
            if audit.get("protected_relations"):
                outcomes = list(audit["protected_relations"].values())
                truth = False if False in outcomes else True if all(outcomes) else None
                protected = [e for e in row["stages"] if e["event"] == "preserved"]
                final_step = read_json(path.parents[1] / "outcome.json")["steps_executed"]
                fresh = any(event["step"] == final_step for event in protected)
                observed = (
                    False if any(event["verdict"] is False for event in protected)
                    else True if fresh and all(event["verdict"] is True for event in protected) else None
                )
                add_label(matrix["preserved"], truth, observed)
    for metrics in matrices.values():
        for cells in metrics.values():
            positive, negative = cells["positive"], cells["negative"]
            labelled = sum(positive.values()) + sum(negative.values())
            resolved = labelled - positive["unknown"] - negative["unknown"]
            cells["coverage"] = resolved / labelled if labelled else None
            cells["false_positive_rate_given_resolved"] = (
                negative["true"] / (negative["true"] + negative["false"])
                if negative["true"] + negative["false"] else None
            )
    atomic_json(root / "checker-six-cell.json", matrices)
    return matrices


def wave4(root, commit, probe_source, training_source):
    hypotheses = read_json(training_source / "mechanism-pairs.json")
    transfer = read_json(root / "heldout-contract-transfer.json")["rows"]
    paired_test = [(record["forelook"]["terminal"], record["outcome_reuse"]["terminal"]) for record in transfer.values()]
    known = [(a, b) for a, b in paired_test if a is not None and b is not None]
    q = sum(a != b for a, b in known) / len(known) if known else None
    delta = sum(b - a for a, b in known) / len(known) if known else None
    familiar = []
    for case in CASES:
        pool = read_json(training_source / "training" / case.name / "pairs.json")
        selected = [
            (a["evaluation_terminal"] is not False, b["evaluation_terminal"] is True)
            for a, b in pool["pairs"] if a["caller"] == case.callers[0]
        ]
        missing = len(TRAIN) - len(selected)
        familiar.append(selected + [(True, False)] * missing)
    empirical = joint_sizing(familiar, [(a is not False, b is True) for a, b in paired_test])
    resource = defaultdict(list)
    paths = (
        set(root.rglob("outcome.json")) | set((probe_source / "probes").rglob("outcome.json"))
        | set((training_source / "training").rglob("outcome.json"))
    )
    for path in sorted(paths):
        run = read_json(path)
        profile = read_json(path.parent / "run.json")["capture"]["profile"]
        resource[profile].append(
            (run["wall_duration_s"], sum(p.stat().st_size for p in path.parent.rglob("*") if p.is_file())),
        )
    gpu_peaks = {}
    gpu_files = sorted({folder / "gpu.csv" for folder in (root, training_source, probe_source)})
    gpu_files = [path for path in gpu_files if path.is_file()]
    for gpu_samples in gpu_files:
        with gpu_samples.open(newline="", encoding="utf-8") as rows:
            for _, gpu_column, memory, _ in csv.reader(rows):
                index = gpu_column.strip()
                if not index.isdigit():
                    continue
                gpu_peaks[index] = max(gpu_peaks.get(index, 0), int(memory.strip().split()[0]))
    reuse_supported = sum(
        record.get("zero_new_runs", {}).get("calibration", {}).get("eligible") is True
        for record in transfer.values()
    )
    report = {
        "commit": commit, "hypotheses": hypotheses, "test_layouts": len(paired_test),
        "both_labelled": len(known), "flip_rate": q, "paired_difference": delta,
        "policy_successes": {
            strategy: sum(record[strategy]["terminal"] is True for record in transfer.values())
            for strategy in STRATEGIES
        },
        "reuse_calibration_eligible": reuse_supported,
        "release_recommendation": (
            "test_reuse_against_forelook_in_confirmation"
            if reuse_supported and delta is not None and delta > .05 else "retain_forelook_as_reference"
        ),
        "sizing": {
            "H": .90, "delta": .03, "gamma": .05,
            "sensitivity_pairs_at_zero_true_difference": {
                str(rate): int(np.ceil(6.19 * rate / .03**2)) for rate in (.05, .10, .20)
            },
            "joint_empirical": empirical,
            "recommended_per_familiar_stratum_and_heldout": next(
                (int(n) for n, value in empirical.items() if value >= .8), None,
            ),
            "protection_population_sized": False,
        },
        "resource": {
            "space_over_floor_gib": shutil.disk_usage(root).free / 2**30 - 30,
            "gpu_sampled_peak_mib": gpu_peaks,
            "gpu_samples": list(map(str, gpu_files)),
            "profiles": {
                profile: {"runs": len(rows), "wall_mean_s": statistics.mean(t for t, _ in rows),
                          "wall_p95_s": float(np.quantile([t for t, _ in rows], .95)),
                          "bytes": sum(size for _, size in rows)}
                for profile, rows in resource.items() if rows
            },
        },
    }
    atomic_json(root / "stage2b-summary.json", report)
    return report


def joint_sizing(familiar, heldout):
    """Resample intact paired outcomes within the registered familiar strata."""
    rng = np.random.default_rng(20261209)
    trials = 3000
    cells = np.asarray(((0., 0.), (0., 1.), (1., 0.), (1., 1.)))

    def draw(rows, n):
        counts = np.bincount([2 * int(a) + int(b) for a, b in rows], minlength=4)
        return rng.multinomial(n, counts / len(rows), size=trials)

    def lower(counts, values):
        n = counts.sum(axis=1)
        mean = counts @ values / n
        variance = np.maximum(counts @ np.square(values) / n - mean**2, 1 / n)
        return mean - 1.644854 * np.sqrt(variance / n)

    results = {}
    difference = cells[:, 1] - cells[:, 0]
    for n in (64, 128, 256, 512, 1024, 2048):
        keep = sum(draw(rows, n) for rows in familiar)
        transfer = draw(heldout, n)
        successes = (
            (lower(keep, cells[:, 1]) >= .90) & (lower(keep, difference) > -.03)
            & (lower(transfer, difference) > .05)
        )
        results[str(n)] = float(np.mean(successes))
    return results


def recheck_protection(root, wave0, workers, commit):
    state = read_json(wave0 / "bridge/release-store.json")
    prior_revoked = state["active"] is None and all(
        manifest["checker"] != DAG_CHECKER and version in state["revoked"]
        for version, manifest in state["manifests"].items()
    )
    paths = rollout(
        root / "recheck", DRAWER, "tight", "old",
        {"checker": DAG_CHECKER, "version": "fresh-protection-v2", "strategy": "reference",
         "requested_mode": "old"},
        (106, 161, 162), workers, commit,
    )
    rows = {}
    for path in paths:
        outcome = load_receipt(path)
        seed = read_json(path / "run.json")["seed"]
        rows[seed] = {"online": outcome["episode_protected"], "audit": outcome["audit"]["episode_protected"],
                      "failure": outcome.get("failure"), "run": str(path)}
    reproduced = rows[106]["audit"] is False and rows[106]["online"] is not True
    passed = prior_revoked and reproduced and all(
        row["audit"] is not False or row["online"] is not True for row in rows.values()
    )
    report = {"prior_checker_revoked": prior_revoked, "passed": passed, "rows": rows}
    atomic_json(root / "protection-recheck.json", report)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probes", "mechanism", "recheck", "transfer", "checker", "summary"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--wave0", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--archived-probes", type=Path)
    parser.add_argument("--training-source", type=Path)
    parser.add_argument("--replay", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not read_json(args.wave0 / "stage2a-patch-closeout.json")["panel_passed"]:
        parser.error("the frozen Wave 0 panel has not passed")
    if not read_json(args.wave0 / "bridge/bridge-closeout.json")["published"]:
        parser.error("the Wave 0 DAG release has not passed")
    commit = (
        read_json(args.root / "panel-version.json")["commit"] if args.phase == "summary" else bind_version(args.root)
    )
    probe_source = args.archived_probes or args.root
    training_source = args.training_source or args.root
    if args.phase == "probes":
        probes(args.root, args.workers, commit)
    if args.phase == "mechanism":
        probe_rows = read_json(probe_source / "checker-probes.json")
        if len(probe_rows) != 6 or not all(row["valid"] for row in probe_rows.values()):
            parser.error("a registered checker probe needs diagnosis")
        wave2(args.root, args.workers, commit)
    if args.phase == "transfer":
        if args.training_source and not read_json(args.root / "protection-recheck.json")["passed"]:
            parser.error("the protection timing recheck has not passed")
        wave3(args.root, training_source, args.workers, commit)
    if args.phase == "recheck" and not recheck_protection(args.root, args.wave0, args.workers, commit):
        parser.error("the protection timing recheck has not passed")
    if args.phase == "checker":
        matrices = checker(args.root, args.wave0, probe_source, training_source, args.replay)
        if any(cells["negative"]["true"] for metrics in matrices.values() for cells in metrics.values()):
            parser.error("online false positives require checker review")
    if args.phase == "summary":
        wave4(args.root, commit, probe_source, training_source)


if __name__ == "__main__":
    main()
