"""Local, read-only subscription check. Never expose account data to the author."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys


class QuotaUnavailable(ValueError):
    """Only fixed reason codes may leave the local quota check."""


def check_window(status, now, *, reserve_seconds=0):
    if not 0 <= reserve_seconds <= 900:
        raise ValueError("invalid freshness reserve")
    rate = status["rate_limits"]
    if not isinstance(rate, dict):
        raise QuotaUnavailable("invalid_window")
    windows = [v for v in rate.values() if isinstance(v, dict) and v.get("window_minutes") == 10080]
    if len(windows) != 1:
        raise QuotaUnavailable("weekly_window_missing_or_ambiguous")
    remaining = windows[0]["remaining_percent"]
    timestamp = rate.get("event_timestamp") or status["event_timestamp"]
    if type(remaining) not in (int, float) or not 0 <= remaining <= 100:
        raise QuotaUnavailable("invalid_remaining")
    if remaining <= 1:
        raise QuotaUnavailable("weekly_pause")
    if not isinstance(timestamp, str):
        raise QuotaUnavailable("invalid_timestamp")
    try:
        age = (now - datetime.fromisoformat(timestamp.replace("Z", "+00:00"))).total_seconds()
    except (ValueError, TypeError) as exc:
        raise QuotaUnavailable("invalid_timestamp") from exc
    if age < -60:
        raise QuotaUnavailable("future_timestamp")
    if age > 900 - reserve_seconds:
        raise QuotaUnavailable("stale_window" if age > 900 else "expiring_window")
    return dict(timestamp=timestamp, remaining=remaining, minutes=10080)


def _read_status():
    cli = Path.home() / ".codex/skills/codex-usage/scripts/context_limit_status.py"
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-B", str(cli), "--format", "json"],
            timeout=45,
            stderr=subprocess.DEVNULL,
        )
    )


def quota(*, reserve_seconds=60):
    """Re-read a local observation once before reserving. Never renew its timestamp."""
    try:
        result = check_window(_read_status(), datetime.now(timezone.utc), reserve_seconds=reserve_seconds)
    except QuotaUnavailable as exc:
        if str(exc) not in ("expiring_window", "stale_window"):
            raise
        result = check_window(_read_status(), datetime.now(timezone.utc), reserve_seconds=reserve_seconds)
    free = shutil.disk_usage(Path.cwd()).free
    if free < 30 * 1024**3:
        raise QuotaUnavailable("storage_reserve")
    return dict(result, free=free)
