"""Frozen, development-only, once-per-wave launcher for the paired ranking experiment."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import os
from pathlib import Path
import shutil

import numpy as np
from vericap_formal_exposure import build
import vericap_program_pilot
from vericap_program_pilot import BASE, read, run
from vericap_selection import PREFIX, PRIVATE, ROOT, WAVES, check_exposure, require, verify, write
import vericap_stage5_preflight
from vericap_stage5_preflight import check_group, verify_reset

from cap_harness.vericap.programs import recovery_audit
from cap_harness.vericap.programs.exposure_index import prior_layout_samples
from cap_harness.vericap.programs.recovery_audit import (
    _sha256_json,
    compute_snapshot_digest,
    inspect_slot,
)

PREFLIGHT = BASE / (PREFIX + "_preflight")
LOCK = ROOT / "candidate.json"
GIB = 1024**3


def frozen():
    lock = read(LOCK)
    code = Path(__file__).resolve().parents[1]
    require(code == Path(lock["code_dir"]).resolve() and code.name == "code"
            and all(Path(m.__file__).resolve().is_relative_to(code)
                    for m in (vericap_program_pilot, vericap_stage5_preflight, recovery_audit))
            and lock["snapshot_sha256"] == compute_snapshot_digest(code)
            and lock["seal_sha256"] == read(ROOT / "seal.json")["seal_sha256"]
            and lock["study"] == PREFIX and lock["model_calls"] == 0,
            "run the exact frozen candidate and use its interpreter paths")
    return lock, verify()


def headroom():
    used = sum(p.stat().st_size for d in BASE.glob(PREFIX + "_*") for p in d.rglob("*") if p.is_file())
    free = shutil.disk_usage(BASE).free
    require(used < 40 * GIB and free >= 35 * GIB, "pause for archive space before the next wave")
    return dict(used_bytes=used, free_bytes=free)


def plan(folder, lock, material, rows):
    return dict(
        phase="dev", stage="5-selection", purpose=PREFIX + "_mechanism_only",
        version=folder.name, placement_version="seeded-clearance-v3", mujoco_version="3.4.0",
        identity_version=3, development_review="stage5-development-v1",
        fixture_policy="fixture-roles-1", delivery_policy="public-receipt-1",
        jobs=8, devices="EGL 0,1", model_limit=0, max_model_attempts=0, model_calls_allowed=0,
        planner="v5", dev_declarations_sha256=material["bundle"]["bundle_sha256"],
        snapshot_sha256=lock["snapshot_sha256"], seal_sha256=lock["seal_sha256"], rows=rows,
    )


def stage(folder, lock, material):
    folder.mkdir()
    shutil.copytree(lock["code_dir"], folder / "code")
    shutil.copytree(PRIVATE / "scenes", folder / "scenes")
    write(folder / "dev-declarations.json", material["bundle"])


def historical_vectors(exposure, seeds):
    """Include legacy files and new preflights. Unknown vectors stay unknown."""
    def coords(state):
        raw = (state.get("placement") or {}).get("sampled_qpos", state.get("sampled_qpos"))
        return dict(stable=state.get("qpos"), raw=raw)

    old = read(Path("results/vericap-stage5-r8/r8j/exposure.json"))
    require(not seeds.intersection(old["excluded_seeds"]), "legacy seed overlap")
    states, _ = prior_layout_samples(exposure, old)
    return [coords(s) for s in states]


def check_layouts(history, states):
    """Compare both raw and settled qpos against both historical forms and other callers."""
    groups = defaultdict(list)

    def add(values, *, check=False):
        require(isinstance(values, list) and len(values) > 9 and np.isfinite(values).all(),
                "invalid layout vector")
        v = np.array(values[9:])
        peers = groups[len(v)]
        if check and peers:
            require(not np.any(np.max(np.abs(np.asarray(peers) - v), axis=1) <= 1e-6),
                    "old or repeated physical layout")
        if not check:
            peers.append(v)

    for sample in history:
        for vector in sample.values():
            if vector is not None:
                add(vector)
    for primary, successor in states:
        require(primary == successor, "successor changed the initial state")
        vectors = [primary["qpos"], primary["placement"]["sampled_qpos"]]
        for vector in vectors:
            add(vector, check=True)
        for vector in vectors:
            add(vector)
    return dict(history=len(history), raw=sum(r["raw"] is not None for r in history),
                stable=sum(r["stable"] is not None for r in history), fresh=len(states), collisions=0)


def checks(material):
    return [dict(r, case=r["reset_check"], slot=0)
            for caller in material["callers"] for r in (caller["original"], caller["changed"])]


def admit(lock, material):
    initial_plan = plan(PREFLIGHT, lock, material, checks(material))
    require(read(PREFLIGHT / "design.json") == initial_plan, "reset design mismatch")
    states = {}
    for row in initial_plan["rows"]:
        key = row["case"]
        record = read(PREFLIGHT / "check" / key / "0000/initial.json")
        verify_reset(PREFLIGHT, initial_plan, dict(
            row, fixture_policy=record["fixture_policy"], fixture_roles=record["fixture_roles"],
            expected_initial=record["digest"],
        ))
        require(record["state"]["seed"] == row["episode"]["seed"], "different reset seed")
        states[key] = record
    pairs = [(states[f"O{i}"]["state"], states[f"S{i}"]["state"]) for i in range(8)]
    history = read(PREFLIGHT / "history.json")
    report = check_layouts(history, pairs)
    receipt = dict(checks_sha256=_sha256_json(states), history_sha256=_sha256_json(history),
                   snapshot_sha256=lock["snapshot_sha256"],
                   seal_sha256=lock["seal_sha256"], layout_check=report)
    return states, receipt


def preflight(lock, material):
    require(not PREFLIGHT.exists(), "preflight already attempted")
    reset = plan(PREFLIGHT, lock, material, checks(material))
    require(vericap_stage5_preflight._initial_panel(reset), "missing strict selection reference audit")
    archives = () if BASE == vericap_program_pilot.DEFAULT_BASE else (BASE,)
    inventory = build(archives) if archives else build()
    check_exposure(material["design"], inventory)
    history = historical_vectors(inventory, {s["seed"] for s in material["design"]})
    stage(PREFLIGHT, lock, material)
    write(PREFLIGHT / "history.json", history)
    write(PREFLIGHT / "inventory.json", {k: inventory[k] for k in
          ("coverage", "total_records", "with_lineage", "prior_missing")})
    results = check_group(PREFLIGHT, reset)
    require(len(results) == 16 and all(r["valid"] for r in results), "invalid reset, retain all attempts")
    _, receipt = admit(lock, material)
    write(PREFLIGHT / "admitted.json", receipt)
    print(receipt)


def wave_plan(lock, material, number, states):
    require(0 <= number < len(WAVES), "unknown wave")
    folder = BASE / f"{PREFIX}_g{number}"
    rows = deepcopy(material["groups"][number])
    for row in rows:
        rec = states[row["reset_check"]]
        row.update(expected_initial=rec["digest"], fixture_policy=rec["fixture_policy"],
                   fixture_roles=rec["fixture_roles"])
    return folder, plan(folder, lock, material, rows)


def check_wave(folder, expected):
    require(read(folder / "plan.json") == expected and
            compute_snapshot_digest(folder / "code") == expected["snapshot_sha256"], "wave identity")
    for row in expected["rows"]:
        verify_reset(folder, expected, row)
        rel = Path("check") / row["reset_check"] / "0000/initial.json"
        require(read(folder / rel) == read(PREFLIGHT / rel), "wave reset copy changed")


def start(lock, material, number, *, resume=False):
    from vericap_selection_score import audit_wave

    states, receipt = admit(lock, material)
    require(receipt == read(PREFLIGHT / "admitted.json"), "changed preflight evidence")
    for earlier in range(number):
        record = read(ROOT / f"wave_{earlier}.json")
        require(record["number"] == earlier and record["lock"] == lock and not record["problems"]
                and len(record["slots"]) == 8, "prior wave requires review")
    folder, expected = wave_plan(lock, material, number, states)
    target = ROOT / f"wave_{number}.json"
    require(not target.exists(), "wave already reconciled")
    if resume:
        for row in expected["rows"]:
            status = inspect_slot(folder / row["case"] / "0000", root=folder)
            require(status.status in ("unstarted", "needs_replay_only", "complete")
                    and not status.delivery_ambiguous, "unreconciled control prefix")
    else:
        stage(folder, lock, material)
        for name in {r["reset_check"] for r in expected["rows"]}:
            shutil.copytree(PREFLIGHT / "check" / name, folder / "check" / name)
        write(folder / "plan.json", expected)
    check_wave(folder, expected)
    # run() returns nonzero for an expected zero-action refusal. Require all
    # independent receipts below, including its exact trigger and control count.
    run(folder, expected, 8, resume=resume)
    report = audit_wave(folder, expected, lock, number)
    write(target, report)
    print("wave", number, "problems", report["problems"])
    require(not report["problems"], "pause for independent review")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "wave", "resume"))
    parser.add_argument("number", type=int, choices=range(len(WAVES)), nargs="?")
    args = parser.parse_args()
    lock, material = frozen()
    require(os.environ.get("MUJOCO_GL") == os.environ.get("PYOPENGL_PLATFORM") == "egl",
            "EGL environment required")
    print(headroom())
    if args.stage == "preflight":
        require(args.number is None, "unexpected wave")
        preflight(lock, material)
    else:
        require(args.number is not None, "missing wave")
        start(lock, material, args.number, resume=args.stage == "resume")


if __name__ == "__main__":
    main()
