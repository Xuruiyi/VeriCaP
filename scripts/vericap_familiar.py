"""Paired familiar LIBERO research. Run in the private, frozen simulation checkout."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from vericap_adaptive import Adaptive
from vericap_aspire_compare import git
from vericap_confirm import digest, verify_services
from vericap_panel import effective_receipt, immutable, read
from vericap_video_audit import audit

from cap_harness.validation.common_replay import score_common_receipt
from cap_harness.validation.evaluators.common_physics import common_stage_shadow
from cap_harness.vericap.familiar import (
    ARMS,
    DIAGNOSTICS,
    TASKS,
    partition,
    restore_screen,
    screen_pool,
)
from cap_harness.vericap.learning import first_change, screening_keys, verdict


def seal(panel, name):
    task = panel.tasks[name]
    panel.prepare(name, verify_only=True)
    frame = panel.run_root / name / "frame/layouts.json"
    layouts = {x["seed"]: x for x in read(frame)["entries"]}
    screen = partition(name, task, layouts)
    task["screen"] = screen
    arms = (*ARMS, *DIAGNOSTICS) if name == "libero_90-63" else ARMS
    bindings = {}
    for version in ("parent", *arms):
        spec = panel.bind_version(name, version)
        bindings[version] = dict(**spec, source=digest(Path(spec["policy"])))
        if version != "parent":
            bindings[version]["manifest"] = digest(Path(spec["flags"][1]))
    package = dict(
        host=panel.verify_runtime(),
        registration=digest(panel.root / "registration.json"),
        tools={f: digest(panel.root / f) for f in ("providers.py", "sam_offload.py", "launch")},
        layouts=digest(frame),
        screen=screen,
        bindings=bindings,
        validation=task["validation"],
        confirmation=read(panel.run_root / name / "keys.json")["keys"],
    )
    immutable(panel.root / "locks" / (name + ".json"), package)
    return package


def run_one(panel, package, name, version, key, *, verify_only=False, split="development"):
    if split == "validation":
        selected = read(panel.root / "validation-lock.json")["tasks"][name]
        if key not in selected["keys"] or version not in selected["versions"]:
            raise ValueError("outside frozen validation")
    elif split != "development" or key not in screening_keys(panel.tasks[name]):
        raise ValueError("development key outside registered screen")
    file = panel.dev / name / version / split / str(key) / "row.json"
    row = effective_receipt(panel.root, file.parent, read(file)) if file.exists() else None
    if not row or row["status"] == "technical_missing":
        if verify_only:
            raise ValueError("cannot screen an incomplete matrix")
        (row,) = panel.develop(name, version, split, [key])
    return verify_cell(panel, package, name, version, key, file, row, verify_only=verify_only)


def verify_cell(panel, package, name, version, key, file, row, *, verify_only, allow_inert=False):
    """Check a completed execution, including the exact controller and replay binding."""
    spec = package["bindings"][version]
    run = Path(row["native_run"])
    host = read(run / "source/provenance.json")["harness_git"]
    if (
        host["dirty"]
        or host["commit"] != package["host"]
        or digest(run / "source/program.py") != spec["source"]
    ):
        raise ValueError("wrong program or host")
    if row["registered_program"] != {k: spec[k] for k in ("policy", "flags")}:
        raise ValueError("unexpected execution binding")
    journal = Path(row["native_journal"])
    native = read(journal.with_name("receipt.json"))
    binding = {"--wave0-checkout": "vericap_wave0_checkout", "--vericap-manifest": "vericap_manifest",
               "--vericap-open-library": "vericap_open_library"}[spec["flags"][0]]
    expected_dir = file.parent / ("native-recovery" if row.get("recovered") else "native")
    if (
        native["tool_profile"] != "legacy"
        or (row["task"], row["seed"]) != (name, key)
        or native["bindings"][binding] != spec["flags"][1]
        or native["run"] != str(run)
        or journal != expected_dir / "native.jsonl"
        or not run.is_relative_to(expected_dir / "runs")
        or native["episode"] != dict(panel.tasks[name]["episode"], seed=key)
    ):
        raise ValueError("wrong task, seed or tool profile")
    if binding != "vericap_wave0_checkout" and digest(Path(spec["flags"][1])) != spec["manifest"]:
        raise ValueError("treatment binding changed")
    if binding == "vericap_manifest" and (
        read(run / "source/vericap.json")["manifest"]["execution_profile"] != version
    ):
        raise ValueError("wrong treatment executed")
    score = read(Path(row["independent_receipt"]))
    inert = (allow_inert and row["status"] == "zero_actions" and row["steps"] == 0
             and score.get("zero_actions") is True and score["replay_status"] == "unknown"
             and score.get("independent_success") is None)
    if (
        Path(row["independent_receipt"]).parent.parent != file.parent
        or score != row["common"]
        or score["native_run"] != str(run)
        or score["episode"] != native["episode"]
        or score["strategy_native_first_success_step"] != row.get("native_first_step")
        or score["strategy_native_at_stop"] is not row["native_stop"]
        or (not inert and (
            verdict(row) is None
            or score["scoring_steps"] != 10
            or score["replay_steps"] != row["steps"]
            or any(score.get(k) != v for k, v in score_common_receipt(score).items())
        ))
    ):
        raise ValueError("missing or inconsistent independent score")
    if verify_only and not (panel.root / "video-audit" / file.relative_to(panel.root)).is_file():
        raise ValueError("unverified recording")
    audit(panel.root, file)
    return row


def anchors(row):
    """Report agreement without using an alternative window to replace a verdict."""
    c = row["common"]
    shadow = common_stage_shadow(c)
    return {
        "primary": c["protection"],
        "shadow": shadow,
        "agreement": all(
            s["satisfied"] is c["protection"][k]["satisfied"] for k, s in shadow.items()
        ),
    }


def check_pair(a, b):
    diff = first_change(a, b)
    fields = (
        "released",
        "allowed_support",
        "physical_obligations",
        "native_stable_at_stop_and_ten_ticks",
        "independent_success",
    )
    same = all(a["common"][f] == b["common"][f] for f in fields)
    windows = [anchors(r) for r in (a, b)]
    ok = diff["kind"] == "identical" and same and all(w["agreement"] for w in windows)
    return dict(key=a["seed"], difference=diff, physical_agreement=same, windows=windows, ok=ok)


def handoff(panel, name):
    """Rebuild the enrolled candidates from terminal records. Do not open a holdout."""
    lock = read(panel.root / "development-lock.json")
    package = lock["tasks"][name]
    frame = panel.run_root / name / "frame/layouts.json"
    if (
        package != read(panel.root / "locks" / (name + ".json"))
        or digest(panel.root / "registration.json") != package["registration"]
        or digest(frame) != package["layouts"]
        or any(digest(panel.root / path) != value for path, value in lock["ops"].items())
    ):
        raise ValueError("pilot binding changed")
    layouts = {x["seed"]: x for x in read(frame)["entries"]}
    task = restore_screen(name, panel.tasks[name], layouts, package)
    panel.tasks[name] = task
    keys = screening_keys(task)
    evidence = panel.root / "evidence" / name
    holds = read(evidence / "holds.json")
    matrix = {}
    expected = set()
    changed = []
    for arm in package["bindings"]:
        subset = keys[:2] if arm == "parent" else keys
        if arm in holds:
            subset = subset[: subset.index(holds[arm]) + 1]
        rows = [run_one(panel, package, name, arm, k, verify_only=True) for k in subset]
        matrix[arm] = rows
        expected.update((arm, str(k)) for k in subset)
        changed.extend((arm, r["seed"]) for r in rows if not anchors(r)["agreement"])
    actual = {
        (f.parents[2].name, f.parent.name)
        for f in (panel.dev / name).glob("*/development/*/row.json")
    }
    if expected != actual:
        raise ValueError("incomplete or additional development cells")
    pairs = [check_pair(a, b) for a, b in zip(matrix["parent"], matrix[ARMS[0]][:2], strict=True)]
    if not all(pair["ok"] for pair in pairs) or read(evidence / "parity.json") != {
        "pairs": pairs,
        "ok": True,
    }:
        raise ValueError("invalid parity evidence")
    actual_holds = {}
    for arm, rows in matrix.items():
        if arm in ("parent", ARMS[0]):
            continue
        for i, row in enumerate(rows):
            if newly_lost(matrix[ARMS[0]][i], row) or not anchors(row)["agreement"]:
                actual_holds[arm] = row["seed"]
                break
    if holds != actual_holds:
        raise ValueError("hold report differs from primary or common protection")
    if holds or changed:
        return dict(status="blocked", finalist=None, holds=holds, changed=changed)
    result = screen_pool(task, {arm: matrix[arm] for arm in ARMS})
    if result != read(evidence / "screen.json"):
        raise ValueError("unverified screen decision")
    return result


def newly_lost(reference, row):
    for kind in ("primary", "shadow"):
        base = anchors(reference)[kind]
        compared = anchors(row)[kind]
        if set(base) != set(compared) or any(
            base[n]["satisfied"] is True and compared[n]["satisfied"] is not True for n in base
        ):
            return True
    return False


def pilot(panel, name, phase, workers):
    package = seal(panel, name)
    task = panel.tasks[name]
    keys = screening_keys(task)
    report = panel.root / "evidence" / name
    parity = report / "parity.json"

    def run(job):
        ver, key = job
        return run_one(panel, package, name, ver, key)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        if phase == "parity":
            if parity.exists():
                print(name, read(parity)["ok"], flush=True)
                return
            jobs = [(v, k) for k in keys[:2] for v in ("parent", ARMS[0])]
            rows = list(executor.map(run, jobs))
            comparisons = [check_pair(rows[j], rows[j + 1]) for j in (0, 2)]
            result = dict(pairs=comparisons, ok=all(x["ok"] for x in comparisons))
            immutable(parity, result)
            print(name, "parity", result["ok"], flush=True)
            return
        if not read(parity)["ok"]:
            raise ValueError("paired base differs from historical controls")
        if phase == "development":
            variants = list(package["bindings"])[2:]
            paused = {}
            for index, key in enumerate(keys):
                ref = run((ARMS[0], key))
                order = variants[index % len(variants) :] + variants[: index % len(variants)]
                jobs = [(v, key) for v in order if v not in paused]
                for (v, k), row in zip(jobs, executor.map(run, jobs), strict=True):
                    if newly_lost(ref, row) or not anchors(row)["agreement"]:
                        paused[v] = k
                        print(name, v, "paused after protection event", key, flush=True)
            immutable(report / "holds.json", paused)
            return
        holds = read(report / "holds.json")
        if holds:
            raise ValueError(f"resolve protection holds first: {holds}")
        records = {}
        for arm in ARMS:
            entries = []
            for k in keys:
                entries.append(run_one(panel, package, name, arm, k, verify_only=True))
            records[arm] = entries
        result = screen_pool(task, records)
        immutable(report / "screen.json", result)
        print(name, json.dumps(result), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=["parity", "development", "screen", "handoff"])
    ap.add_argument("names", nargs="+", choices=TASKS)
    ap.add_argument("--workers", default=2, type=int)
    args = ap.parse_args()
    panel = Adaptive(args.root)
    if args.phase == "handoff":
        if panel.plan.get("protocol") != "familiar-factorial-v1":
            raise ValueError("not a familiar pilot")
        print(json.dumps({n: handoff(panel, n) for n in args.names}, indent=2))
        return
    if (
        panel.plan.get("protocol") != "familiar-factorial-v1"
        or (panel.root / "confirmation.json").exists()
    ):
        raise ValueError("not an open familiar pilot")
    if (
        git(panel.checkout, "status", "--porcelain")
        or not 1 <= args.workers <= panel.plan["limits"]["workers"]
    ):
        raise ValueError("dirty host or worker count outside registration")
    if args.phase != "screen":
        verify_services(panel.root)
    with panel.lock():
        for name in args.names:
            pilot(panel, name, args.phase, args.workers)


if __name__ == "__main__":
    main()
