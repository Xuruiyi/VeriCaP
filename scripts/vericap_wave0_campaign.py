"""Dispatch and reconcile the registered 64-cell Wave 0 compatibility panel."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

from cap_harness.artifacts import atomic_json
from cap_harness.validation.paired_scores import compare_registered_scores
from cap_harness.vericap.release import read_json

ROOT = Path(__file__).resolve().parents[1]
INSTALL = Path(os.environ.get("CAP_HARNESS_INSTALL_ROOT", ROOT)).resolve()


def cell_directory(registration, arm, index, attempt):
    return registration.parent / "wave0-runs" / arm / f"{index:02d}" / f"attempt-{attempt}"


def run_cell(registration, settings, arm, index, attempt):
    directory = cell_directory(registration, arm, index, attempt)
    cell = next(cell for cell in settings["cells"] if cell["index"] == index)
    benchmark = "libero" if cell["benchmark"] == "libero-pro" else "robosuite"
    python = INSTALL / f".venv-{benchmark}/bin/python"
    env = os.environ | {
        "PYTHONPATH": str(Path(settings["current_checkout"]) / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "LIBERO_CONFIG_PATH": str(INSTALL / ".libero"),
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "EGL_PLATFORM": "device",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    }
    exit_receipt = directory / "exit.json"
    independent = directory / "independent.json"
    if independent.is_file():
        return read_json(independent)
    if not exit_receipt.exists():
        if directory.exists():
            raise RuntimeError(f"retain and reconcile the unsettled launch at {directory}")
        subprocess.run(
            [str(python), str(ROOT / "scripts/vericap_wave0.py"), "run-cell",
             "--registration", str(registration), "--arm", arm, "--index", str(index),
             "--attempt", str(attempt)], cwd=ROOT, env=env, check=False, timeout=420,
        )
    execution = read_json(exit_receipt)
    runs = [Path(path) for path in execution["runs"]]
    if len(runs) != 1:
        row = {"score_status": "technical_missing", "technical_missing": True, "issue": "no unique run receipt"}
        atomic_json(independent, row)
        return row
    with (directory / "independent.log").open("x") as log:
        subprocess.run(
            [str(python), "-m", "cap_harness.validation.common_replay", "--run-dir", str(runs[0]),
             "--output", str(independent)], cwd=ROOT, env=env, stdout=log,
            stderr=subprocess.STDOUT, check=True, timeout=260,
        )
    return read_json(independent)


def pair_record(registration, settings, index):
    return {
        arm: run_cell(registration, settings, arm, index, 1)
        for arm in ("old", "current")
    }


def report(registration, settings):
    by_arm = {"old": {}, "current": {}}
    wall_s = {"strategy_dispatch": 0., "replay": 0.}
    steps = Counter()
    for arm, bucket in by_arm.items():
        for cell in settings["cells"]:
            index = cell["index"]
            parent = cell_directory(registration, arm, index, 1).parent
            for attempt in sorted(parent.glob("attempt-*")):
                launch = attempt / "exit.json"
                if launch.is_file():
                    wall_s["strategy_dispatch"] += read_json(launch)["wall_s"]
                score = attempt / "independent.json"
                if not score.is_file():
                    continue
                row = read_json(score)
                wall_s["replay"] += row.get("score_wall_s", 0.)
                for name in ("strategy_steps", "replay_steps", "scoring_steps", "reset_settlement_steps"):
                    steps[name] += row.get(name) or 0
                thin = {key: value for key, value in row.items() if key not in {
                    "endpoints", "strategy_native_trace", "protection_trace",
                }}
                if index not in bucket or bucket[index].get("technical_missing"):
                    bucket[index] = thin | {"assessed_receipt": str(score), "strategy_attempt": str(attempt)}
    keys = [cell["index"] for cell in settings["cells"]]
    aggregate = compare_registered_scores(keys, by_arm["old"], by_arm["current"])
    aggregate.update(strategy_slots=2 * len(keys), cost_seconds=wall_s, cost_steps=dict(steps))
    for row, cell in zip(aggregate["rows"], settings["cells"], strict=True):
        row["identity"] = {key: cell[key] for key in ("benchmark", "suite", "task_id", "init_mode", "seed")}
    atomic_json(registration.parent / "wave0-results.json", aggregate)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--indices", type=int, nargs="+")
    args = parser.parse_args()
    registration = args.registration.resolve()
    settings = read_json(registration)
    if not args.report_only:
        selected = args.indices or [cell["index"] for cell in settings["cells"]]
        start = monotonic()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, pair in zip(selected, pool.map(
                lambda index: pair_record(registration, settings, index), selected,
            ), strict=True):
                print(index, pair["old"]["score_status"], pair["current"]["score_status"], flush=True)
        print(f"Elapsed {monotonic() - start:.2f}s", flush=True)
    result = report(registration, settings)
    print(json.dumps({"scores": result["score_counts"], "cost_seconds": result["cost_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
