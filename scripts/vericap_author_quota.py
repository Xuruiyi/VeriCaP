"""Local, read-only subscription check. Never expose account data to the author."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys


def check_window(status, now):
    rate = status["rate_limits"]
    windows = [v for v in rate.values() if isinstance(v, dict) and v.get("window_minutes") == 10080]
    if len(windows) != 1:
        raise ValueError("weekly quota not identified")
    remaining = windows[0]["remaining_percent"]
    timestamp = rate.get("event_timestamp") or status["event_timestamp"]
    age = (now - datetime.fromisoformat(timestamp.replace("Z", "+00:00"))).total_seconds()
    if type(remaining) not in (int, float) or not 1 < remaining <= 100 or not -60 <= age <= 900:
        raise ValueError("weekly quota exhausted or observation stale")
    return dict(timestamp=timestamp, remaining=remaining, minutes=10080)


def quota():
    cli = Path.home() / ".codex/skills/codex-usage/scripts/context_limit_status.py"
    raw = json.loads(
        subprocess.check_output(
            [sys.executable, "-B", str(cli), "--format", "json"],
            timeout=45,
            stderr=subprocess.DEVNULL,
        )
    )
    result = check_window(raw, datetime.now(timezone.utc))
    free = shutil.disk_usage(Path.cwd()).free
    if free < 30 * 1024**3:
        raise ValueError("storage reserve")
    return dict(result, free=free)
