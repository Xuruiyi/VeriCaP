"""Register the original Wave 0 keys and run one requested compatibility cell."""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
INSTALL = Path(os.environ.get("CAP_HARNESS_INSTALL_ROOT", ROOT)).resolve()
PANEL = INSTALL / "validation-artifacts/vericap-stage2a-patch/v2/stage2a-patch-closeout.json"
KEY_FIELDS = ("benchmark", "suite", "task_id", "init_mode", "seed")
BENCHMARKS = {"libero-pro": ("libero", 2200), "robosuite": ("robosuite", 2000)}


def register(output_root, old_checkout, current_checkout):
    from cap_harness.artifacts import atomic_json
    from cap_harness.vericap.wave0 import (
        WAVE0_COMMIT,
        WAVE0_PROGRAM,
        wave0_checkout,
        wave0_manifest_path,
    )

    old_checkout = wave0_checkout(old_checkout)
    current_checkout = current_checkout.resolve()
    if current_checkout == old_checkout or not (current_checkout / "src/cap_harness/vericap/wave0.py").is_file():
        raise ValueError("current checkout must contain the current Wave 0 compatibility entry")
    panel = json.loads(PANEL.read_text())
    identities = [tuple(row[field] for field in KEY_FIELDS) for row in panel["runs"]]
    if panel["commit"] != WAVE0_COMMIT or len(set(identities)) != len(identities) or len(identities) != 32:
        raise ValueError("expected the original 32 distinct Wave 0 v2 keys")
    cells = []
    for index, (row, key) in enumerate(zip(panel["runs"], identities, strict=True), 1):
        historic = INSTALL / row["run"]
        run = json.loads((historic / "run.json").read_text())
        capture = run["capture"]
        scope = ":".join(map(str, key[:3]))
        manifest = wave0_manifest_path(old_checkout, scope)
        if (
            tuple(run[field] for field in KEY_FIELDS) != key
            or (capture["max_steps"], capture["camera_width"], capture["camera_height"])
            != (BENCHMARKS[key[0]][1], 800, 512)
            or (historic / "source/program.py").read_bytes() != (old_checkout / WAVE0_PROGRAM).read_bytes()
            or not manifest.is_file()
        ):
            raise ValueError(f"historical Wave 0 registration differs for {key}")
        cells.append({
            **dict(zip(KEY_FIELDS, key, strict=True)),
            "index": index,
            "max_steps": capture["max_steps"],
            "historical_run": str(historic),
            "program": str(old_checkout / WAVE0_PROGRAM),
            "manifest": str(manifest),
        })
    if sum(cell["benchmark"] == "robosuite" for cell in cells) != 6:
        raise ValueError("Wave 0 requires 26 LIBERO and six Robosuite keys")
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "wave0-registration.json"
    if path.exists():
        raise ValueError(f"registration already exists at {path}")
    atomic_json(path, {
        "historical_panel": str(PANEL),
        "old_checkout": str(old_checkout),
        "old_commit": WAVE0_COMMIT,
        "current_checkout": str(current_checkout),
        "current_base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=current_checkout, text=True,
        ).strip(),
        "pairing": {"old": "old_host_old_actions", "current": "current_host_old_actions"},
        "camera_width": 800,
        "camera_height": 512,
        "model_calls_per_cell": 0,
        "cells": cells,
    })
    return path


def run_cell(registration_path, arm, index, attempt):
    from cap_harness.artifacts import atomic_json

    registration = json.loads(registration_path.read_text())
    cell = next((cell for cell in registration["cells"] if cell["index"] == index), None)
    if cell is None or attempt < 1:
        raise ValueError("unknown registration index or invalid attempt")
    output = registration_path.resolve().parent / "wave0-runs" / arm / f"{index:02d}" / f"attempt-{attempt}"
    if shutil.disk_usage(registration_path.resolve().parent).free < 30 * 2**30:
        raise ValueError("workspace is below the registered 30 GiB water mark")
    checkout = Path(registration[f"{arm}_checkout"])
    environment, _ = BENCHMARKS[cell["benchmark"]]
    python = INSTALL / f".venv-{environment}/bin/python"
    command = [str(python)]
    if arm == "old":
        command.extend((str(Path(__file__).resolve()), "_old-run", str(checkout), cell["benchmark"]))
        binding = ("--vericap-manifest", cell["manifest"])
    else:
        command.extend(("-m", "cap_harness.cli"))
        binding = ("--vericap-wave0-checkout", registration["old_checkout"])
    command.extend((
        "run", "--benchmark", cell["benchmark"], "--suite", cell["suite"], "--task-id", str(cell["task_id"]),
        "--seed", str(cell["seed"]), "--init-mode", cell["init_mode"], "--max-steps", str(cell["max_steps"]),
        "--camera-width", str(registration["camera_width"]), "--camera-height", str(registration["camera_height"]),
        "--program", cell["program"], "--output-root", str(output), "--capture-profile", "slim_eval", "--no-videos",
        *binding,
    ))
    env = dict(os.environ, PYTHONPATH=str(checkout / "src"))
    env.setdefault("CAP_HARNESS_PROFILE", "rtx4090-dual")
    env.setdefault("CUDA_VISIBLE_DEVICES", env.get("CAP_HARNESS_SIM_GPU", "1"))
    env.setdefault("MUJOCO_EGL_DEVICE_ID", env.get("CAP_HARNESS_EGL_GPU", "1"))
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYOPENGL_PLATFORM", env["MUJOCO_GL"])
    if environment == "libero":
        env.setdefault("LIBERO_CONFIG_PATH", str(INSTALL / ".libero"))
        env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    if env["MUJOCO_GL"] == "egl":
        env.setdefault("EGL_PLATFORM", "device")
    output.mkdir(parents=True)
    runtime = {
        "checkout": str(checkout), "interpreter": str(python),
        "environment": {var: env[var] for var in (
            "CAP_HARNESS_PROFILE", "CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID", "MUJOCO_GL", "PYOPENGL_PLATFORM",
            "LIBERO_CONFIG_PATH", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "EGL_PLATFORM",
        ) if var in env},
    }
    atomic_json(output / "launch.json", {"cell": cell, "arm": arm, "attempt": attempt, "runtime": runtime})
    started = time.monotonic()
    try:
        with (output / "launcher.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT)
    except OSError as exc:
        atomic_json(output / "exit.json", {
            "exit_code": None, "wall_s": time.monotonic() - started, "runs": [], "error": str(exc),
        })
        raise
    run_files = sorted(output.rglob("run.json"))
    atomic_json(output / "exit.json", {
        "exit_code": result.returncode, "wall_s": time.monotonic() - started,
        "runs": [str(path.parent) for path in run_files],
    })
    return result.returncode


def _old_run(checkout, benchmark, arguments):
    """Observe the old simulator at the two replay boundaries in a single CLI run."""
    import numpy as np

    import cap_harness
    from cap_harness import run as runner
    from cap_harness.artifacts import atomic_json
    from cap_harness.cli import main

    if Path(cap_harness.__file__).resolve().parents[2] != checkout:
        raise ValueError("old host interpreter did not load the frozen checkout")
    if endpoint := os.environ.get("CAP_HARNESS_PYROKI_URL"):
        runner.PyRokiProvider = partial(runner.PyRokiProvider, base_url=endpoint)
    if benchmark == "libero-pro":
        host = runner
        adapter_name = "LiberoAdapter"
    else:
        from cap_harness.robosuite import adapter as host

        adapter_name = "RobosuiteAdapter"
    adapter_type = getattr(host, adapter_name)

    class ObservedAdapter(adapter_type):
        def _replay_state(self, phase):
            run_root = self._run_observer.root
            path = run_root / "evaluation/replay-state.json"
            record = json.loads(path.read_text()) if path.is_file() else {}
            try:
                host_env = self.native_env.env if benchmark == "libero-pro" else self.native_env
                state = host_env.sim.data
                record[phase] = {name: getattr(state, name).tolist() for name in ("qpos", "qvel")}
            except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                record[phase] = None
                record[f"{phase}_error"] = type(exc).__name__
            atomic_json(path, record)

        def reset(self, task_ref, seed):
            # Match the original batch worker's process-local seeds.
            random.seed(seed)
            np.random.seed(seed)
            observation = super().reset(task_ref, seed)
            self._replay_state("initial")
            return observation

        def close(self):
            try:
                self._replay_state("stop")
            finally:
                super().close()

    setattr(host, adapter_name, ObservedAdapter)
    return main(arguments)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_old-run"]:
        return _old_run(Path(argv[1]), argv[2], argv[3:])
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan = subparsers.add_parser("register")
    plan.add_argument("--output-root", type=Path, required=True)
    plan.add_argument("--old-checkout", type=Path, required=True)
    plan.add_argument("--current-checkout", type=Path, default=ROOT)
    run = subparsers.add_parser("run-cell")
    run.add_argument("--registration", type=Path, required=True)
    run.add_argument("--arm", choices=("old", "current"), required=True)
    run.add_argument("--index", type=int, required=True)
    run.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "register":
        print(register(args.output_root, args.old_checkout, args.current_checkout))
        return 0
    return run_cell(args.registration, args.arm, args.index, args.attempt)


if __name__ == "__main__":
    raise SystemExit(main())
