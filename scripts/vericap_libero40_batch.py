"""Crash-resumable execution of an immutable, pre-registered LIBERO 40 batch."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import traceback

from vericap_aspire_worker import Episode
from vericap_libero40_policy import family
from vericap_libero40_trial import BASE, interrupted_row, native, read, replay, summarize

from cap_harness.artifacts import atomic_json


def snapshot(root):
    """Copy the simulator host, evaluator and program sources before any motion."""
    bundle = root / "code"
    bundle.mkdir()
    source = Path("src/cap_harness")
    files = [
        p
        for p in source.rglob("*")
        if p.is_file() and p.suffix in {".py", ".json", ".yaml"} and "yam_real" not in p.parts
    ]
    files.extend(Path("scripts").glob("*.py"))
    files.extend([Path("results/libero40/tasks.json"), Path("scripts/vericap_libero40.sh")])
    hashes = {}
    for file in sorted(files):
        target = bundle / file
        target.parent.mkdir(parents=True, exist_ok=True)
        content = file.read_bytes()
        target.write_bytes(content)
        hashes[str(file)] = hashlib.sha256(content).hexdigest()
    atomic_json(root / "sources.json", hashes)
    return bundle


def verify(root):
    bundle = root / "code"
    hashes = read(root / "sources.json")
    for name, digest in hashes.items():
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"frozen source changed: {name}")
    return bundle


def register(root, stage, jobs, gpu, episodes, *, evidence=None, prepared=False):
    if not prepared:
        root.mkdir(parents=True, exist_ok=False)
        bundle = snapshot(root)
    else:
        bundle = verify(root)
    if (root / "plan.json").exists():
        raise FileExistsError("batch already registered")
    for index in episodes:
        module = bundle / "src/cap_harness/vericap/libero40" / (family(index) + ".py")
        if not module.is_file():
            raise ValueError(f"missing program for {index}: {module.name}")
        compile(module.read_bytes(), module.name, "exec")
    manifest = dict(
        stage=stage,
        jobs=jobs,
        gpu=gpu,
        started=time.time(),
        evidence=evidence,
        tasks=[
            dict(index=i, slots=[dict(slot=k, episode=ep.identity()) for k, ep in entries])
            for i, entries in episodes.items()
        ],
    )
    atomic_json(root / "plan.json", manifest)
    if stage in {"validation", "final"}:
        atomic_json(
            root / "lock.json",
            {
                name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                for name in ("plan.json", "sources.json")
            },
        )


def batch_path(stage, label):
    if not label or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,70}", label):
        raise ValueError("provide a unique, simple label")
    return BASE / stage / label


def launch(root):
    bundle = verify(root)
    plan = read(root / "plan.json")
    gpu = "0" if plan["gpu"] == "both" else str(plan["gpu"])
    env = dict(
        os.environ,
        MUJOCO_EGL_DEVICE_ID=gpu,
        CUDA_VISIBLE_DEVICES=gpu,
        CAP_HARNESS_VENDOR_ROOT=str(Path("third_party").resolve()),
        CAP_HARNESS_INSTALL_ROOT=str(Path.cwd()),
        PYTHONPATH=os.pathsep.join(str(bundle / folder) for folder in ("src", "scripts")),
    )
    cmd = [sys.executable, "-B", "-u", str(bundle / "scripts/vericap_libero40_batch.py"), str(root)]
    with (root / "host.log").open("a") as output:
        result = subprocess.run(cmd, env=env, stderr=output)
    if result.returncode:
        print((root / "host.log").read_text()[-3500:], file=sys.stderr)
        raise SystemExit(result.returncode)


def one(root, stage, task, entry, controllers, evaluators):
    index, slot = task["index"], entry["slot"]
    ep = Episode(**entry["episode"])
    folder = root / f"{index:02d}" / f"{slot:04d}"
    if (folder / "row.json").exists():
        return read(folder / "row.json")
    if (folder / "interruption.json").exists():
        return interrupted_row(folder, stage)
    if not folder.exists():
        controllers.submit(native, folder, index, ep, stage).result()
    elif not (folder / "native.json").exists():
        raise RuntimeError(f"incomplete native evidence; inspect before resumption: {folder}")
    if (folder / "score.json").exists():
        result = summarize(folder)
    else:
        result = evaluators.submit(replay, folder, index, ep, stage).result()
    row = dict(
        index=index,
        slot=slot,
        seed=ep.seed,
        scope=ep.scope,
        stage=stage,
        path=str(folder.relative_to(BASE)),
        **result,
    )
    atomic_json(folder / "row.json", row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def _select_device(device, rotation):
    if device == "both":
        with rotation.get_lock():
            device = rotation.value % 2
            rotation.value += 1
    os.environ.update(CUDA_VISIBLE_DEVICES=str(device), MUJOCO_EGL_DEVICE_ID=str(device))


def run_stream(stage, entries, execute):
    """A final slot is dispatched only after processing its predecessor's replay."""
    rows = []
    failed = 0
    for entry in entries:
        row = execute(entry)
        rows.append(row)
        if row["status"] == "technical_missing":
            raise RuntimeError(f"independent evidence missing for {row['path']}")
        if row["passed"] is not True:
            failed += 1
        if stage == "final" and failed == 3:
            break
    return rows


def _sample_gpu(root):
    """Event-driven hardware observations. Never block scoring on telemetry."""
    fields = ["index", "power.draw", "memory.used", "utilization.gpu", "temperature.gpu"]
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
            check=True,
            text=True,
            capture_output=True,
            timeout=5,
        )
        cards = [
            dict(zip(fields, map(float, line.split(",")), strict=True))
            for line in result.stdout.splitlines()
        ]
        stamp = dict(time=time.time(), gpus=cards)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        stamp = dict(time=time.time(), unavailable=str(exc))
    with (root / "telemetry.jsonl").open("a") as log:
        log.write(json.dumps(stamp) + "\n")


def run(root):
    verify(root)
    plan = read(root / "plan.json")
    stage, jobs = plan["stage"], plan["jobs"]
    if stage in ("validation", "final"):
        from vericap_libero40_gate import verify_plan

        verify_plan(root, plan)
    if (root / "summary.json").is_file():
        print("Already completed", root, flush=True)
        return
    sampling = threading.Lock()
    _sample_gpu(root)
    work = []
    for task in plan["tasks"]:
        # A final task owns a serial stream. No fourth failure or speculative slot.
        if stage == "final":
            work.append((task, task["slots"]))
        else:
            work.extend((task, [entry]) for entry in task["slots"])
    ctx = multiprocessing.get_context("spawn")

    def pool():
        return ProcessPoolExecutor(
            max_workers=jobs,
            mp_context=ctx,
            initializer=_select_device,
            initargs=(plan["gpu"], ctx.Value("i", 0)),
        )

    with (
        pool() as controllers,
        pool() as evaluators,
        ThreadPoolExecutor(max_workers=jobs) as streams,
    ):

        def series(pair):
            task, entries = pair

            def execute(entry):
                row = one(root, stage, task, entry, controllers, evaluators)
                if sampling.acquire(blocking=False):
                    try:
                        _sample_gpu(root)
                    finally:
                        sampling.release()
                return row

            return run_stream(stage, entries, execute)

        futures = [streams.submit(series, pair) for pair in work]
        rows, errors = [], []
        for future in futures:
            try:
                rows.extend(future.result())
            except Exception:
                errors.append(traceback.format_exc())
                print(errors[-1], file=sys.stderr, flush=True)
        report = dict(
            finished=time.time(),
            planned=sum(len(task["slots"]) for task in plan["tasks"]),
            completed=len(rows),
            passed=sum(row["passed"] for row in rows),
            losses=sum(bool(row["lost"]) for row in rows),
            programs=dict(Counter(row["program"] for row in rows)),
            errors=errors,
        )
        atomic_json(root / ("errors.json" if errors else "summary.json"), report)
        print(json.dumps({k: v for k, v in report.items() if k != "errors"}))
        if errors:
            raise SystemExit(1)
        _sample_gpu(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    with (args.root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root)
