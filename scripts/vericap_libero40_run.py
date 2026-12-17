#!/usr/bin/env python3
"""Launch one bounded, immediate simulation batch with a durable terminal receipt.

This is a foreground simulation from the worker's perspective. There is no
timer, registration with a service manager, background retry or recurring job.
The parent can monitor the work even if its original terminal was reclaimed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "validation-artifacts/libero40/jobs"
LAUNCH = ROOT / "scripts/vericap_libero40.sh"


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervise", type=int, help=argparse.SUPPRESS)
    parser.add_argument("mode", choices=["dev", "validate", "final", "resume", "prefix"])
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    argv = [args.mode, *args.arguments]
    if "--label" not in argv:
        parser.error("a registered batch label is required")
    if args.supervise is None:
        job = time.time_ns()
        path = JOBS / str(job)
        path.mkdir(parents=True)
        with (path / "output.log").open("xb") as output:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--supervise",
                    str(job),
                    *argv,
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        accepted = dict(job=job, supervisor_pid=process.pid, args=argv, accepted=time.time())
        save(path / "submitted.json", accepted)
        print(json.dumps(accepted))
        return
    path = JOBS / str(args.supervise)
    if not path.is_dir() or (path / "start.json").exists():
        raise ValueError("job destination missing or previously started")
    start = time.time()
    process = subprocess.Popen([str(LAUNCH), *argv], stdin=subprocess.DEVNULL, cwd=ROOT)
    save(
        path / "start.json",
        dict(start=start, pid=process.pid, supervisor_pid=os.getpid(), args=argv),
    )
    rc = process.wait()
    save(path / "terminal.json", dict(exit_code=rc, started=start, finished=time.time(), args=argv))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
