"""Local, read-only subscription check. Never expose account data to the author."""

from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time


class QuotaUnavailable(ValueError):
    """Only fixed reason codes may leave the local quota check."""

    def __init__(self, reason: str, *, error_class: str | None = None):
        super().__init__(reason)
        self.reason_code = reason
        self.error_class = error_class or type(self).__name__


def check_window(status, now, *, reserve_seconds=0):
    if not isinstance(reserve_seconds, (int, float)) or not 0 <= reserve_seconds <= 900:
        raise ValueError("invalid freshness reserve")
    if not isinstance(status, dict) or "rate_limits" not in status:
        raise QuotaUnavailable("missing_rate_limits", error_class="SchemaError")
    rate = status["rate_limits"]
    if not isinstance(rate, dict):
        raise QuotaUnavailable("invalid_window", error_class="SchemaError")
    windows = [v for v in rate.values() if isinstance(v, dict) and v.get("window_minutes") == 10080]
    if len(windows) != 1:
        raise QuotaUnavailable("weekly_window_missing_or_ambiguous", error_class="SchemaError")
    remaining = windows[0].get("remaining_percent")
    timestamp = rate.get("event_timestamp") or status.get("event_timestamp")
    if type(remaining) not in (int, float) or not 0 <= remaining <= 100:
        raise QuotaUnavailable("invalid_remaining", error_class="SchemaError")
    if remaining <= 1:
        raise QuotaUnavailable("weekly_pause", error_class="QuotaThreshold")
    if remaining > 95:
        raise QuotaUnavailable("weekly_reset_stop", error_class="QuotaThreshold")
    if not isinstance(timestamp, str):
        raise QuotaUnavailable("invalid_timestamp", error_class="SchemaError")
    try:
        age = (now - datetime.fromisoformat(timestamp.replace("Z", "+00:00"))).total_seconds()
    except (ValueError, TypeError) as exc:
        raise QuotaUnavailable("invalid_timestamp", error_class=type(exc).__name__) from exc
    if age < -60:
        raise QuotaUnavailable("future_timestamp", error_class="ClockSkew")
    if age > 900 - reserve_seconds:
        raise QuotaUnavailable(
            "stale_window" if age > 900 else "expiring_window",
            error_class="FreshnessExpired",
        )
    return dict(
        timestamp=timestamp,
        remaining=remaining,
        minutes=10080,
        age_s=round(age, 3),
        reserve_seconds=reserve_seconds,
    )


def _read_status():
    cli = Path.home() / ".codex/skills/codex-usage/scripts/context_limit_status.py"
    try:
        raw = subprocess.check_output(
            [sys.executable, "-B", str(cli), "--format", "json"],
            timeout=45,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise QuotaUnavailable("status_timeout", error_class=type(exc).__name__) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise QuotaUnavailable("status_read_error", error_class=type(exc).__name__) from exc
    try:
        return json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise QuotaUnavailable("status_parse_error", error_class=type(exc).__name__) from exc


_AGY_USAGE_LINE_RE = re.compile(
    r"^(?P<group>Gemini\s+Models)\s+(?P<window>Weekly|Five\s+Hour)\s+Limit\s+Remaining\s+"
    r"(?P<pct>\d+(?:\.\d+)?)%(?:[ \t]+(?P<reset>.+))?$",
    re.ASCII,
)
_AGY_RESET_RE = re.compile(
    r"^(?:(?:\d{4})-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])[ T](?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?"
    r"(?:[ ]+[A-Z]{2,5}|Z|[+-]\d{2}:?\d{2})?"
    r"|(?:\d{1,2}d\s*)?(?:\d{1,2}h\s*)?(?:\d{1,2}m\s*)?(?:\d{1,2}s)?)$",
    re.ASCII,
)


_AGY_RESET_DATE_RE = re.compile(r"^(?P<ymd>\d{4}-\d{2}-\d{2})[ T]\d{2}:\d{2}(?::\d{2})?", re.ASCII)


def _validate_reset_calendar(reset: str) -> None:
    if not reset:
        return
    if not _AGY_RESET_RE.fullmatch(reset):
        raise QuotaUnavailable("agy_usage_invalid_reset", error_class="SchemaError")
    m = _AGY_RESET_DATE_RE.match(reset)
    if m is not None:
        try:
            datetime.strptime(m.group("ymd"), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise QuotaUnavailable("agy_usage_invalid_reset", error_class="SchemaError") from exc


def parse_agy_usage(text: str) -> dict:
    """Parse `agy usage` stdout strictly line-by-line for Gemini Models limits."""
    weekly: tuple[float, str] | None = None
    five_hour: tuple[float, str] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _AGY_USAGE_LINE_RE.fullmatch(line)
        if not m:
            if line.startswith("Gemini Models"):
                raise QuotaUnavailable("agy_usage_malformed_gemini_line", error_class="SchemaError")
            continue
        pct = float(m.group("pct"))
        if not (0.0 <= pct <= 100.0):
            raise QuotaUnavailable("agy_usage_invalid_percent", error_class="SchemaError")
        reset = (m.group("reset") or "").strip()
        _validate_reset_calendar(reset)
        win = re.sub(r"\s+", " ", m.group("window")).lower()
        if win == "weekly":
            if weekly is not None:
                raise QuotaUnavailable("agy_usage_ambiguous_window", error_class="SchemaError")
            weekly = (pct, reset)
        elif win == "five hour":
            if five_hour is not None:
                raise QuotaUnavailable("agy_usage_ambiguous_window", error_class="SchemaError")
            five_hour = (pct, reset)
    if weekly is None or five_hour is None:
        raise QuotaUnavailable("agy_usage_missing_gemini_window", error_class="SchemaError")
    return {
        "weekly_remaining_percent": weekly[0],
        "weekly_reset": weekly[1],
        "five_hour_remaining_percent": five_hour[0],
        "five_hour_reset": five_hour[1],
    }


def _read_agy_usage_live(
    *,
    retries: int | None = None,
    retry_delay_s: float = 2.0,
    retry_delays_s: tuple[float, ...] = (3.0, 8.0, 15.0, 25.0, 35.0),
) -> dict:
    delays = (
        tuple(float(retry_delay_s) for _ in range(max(0, retries - 1)))
        if retries is not None
        else tuple(float(d) for d in retry_delays_s)
    )
    total_attempts = len(delays) + 1
    last_exc: QuotaUnavailable | None = None
    for attempt in range(total_attempts):
        try:
            proc = subprocess.run(
                ["agy", "usage"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=45,
                text=True,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            last_exc = QuotaUnavailable("agy_usage_timeout", error_class=type(exc).__name__)
        except (OSError, subprocess.SubprocessError) as exc:
            last_exc = QuotaUnavailable("agy_usage_read_error", error_class=type(exc).__name__)
        else:
            if proc.returncode == 0:
                try:
                    return parse_agy_usage(proc.stdout)
                except QuotaUnavailable as exc:
                    if str(exc) != "agy_usage_missing_gemini_window":
                        raise
                    last_exc = exc
            else:
                last_exc = QuotaUnavailable("agy_usage_read_error", error_class="CalledProcessError")
        if attempt < len(delays) and delays[attempt] > 0:
            time.sleep(delays[attempt])
    assert last_exc is not None
    raise last_exc


def _valid_cached_quota(cached: object, now: datetime, max_age_s: float) -> dict | None:
    if not isinstance(cached, dict):
        return None
    ts = cached.get("checked_at")
    try:
        age = (now - datetime.fromisoformat(str(ts).replace("Z", "+00:00"))).total_seconds()
    except (ValueError, TypeError):
        return None
    if not (0 <= age <= max_age_s):
        return None
    if not all(
        type(cached.get(k)) in (int, float) and 10.0 < cached[k] <= 100.0
        for k in ("weekly_remaining_percent", "five_hour_remaining_percent")
    ):
        return None
    if not all(isinstance(cached.get(k), str) for k in ("weekly_reset", "five_hour_reset")):
        return None
    for k in ("weekly_reset", "five_hour_reset"):
        val = cached[k].strip()
        if val and not _AGY_RESET_RE.fullmatch(val):
            return None
    return {
        k: cached[k]
        for k in (
            "weekly_remaining_percent",
            "weekly_reset",
            "five_hour_remaining_percent",
            "five_hour_reset",
        )
    }


def agy_quota_check(
    *,
    reserve_percent: float = 1.0,
    min_free_gib: float = 30.0,
    phase: str = "reserve",
    cache_path: Path | None = None,
    max_age_s: float | None = None,
    extra_disk_paths: tuple[Path, ...] = (),
) -> dict:
    """Fail-closed Google subscription quota + disk guard for agy CLI submissions."""
    if phase not in ("reserve", "submit"):
        raise ValueError(f"invalid quota phase: {phase!r}")
    if not isinstance(reserve_percent, (int, float)) or not math.isfinite(reserve_percent) or not 0.0 <= reserve_percent <= 100.0:
        raise ValueError("invalid reserve percent")
    if not isinstance(min_free_gib, (int, float)) or not math.isfinite(min_free_gib) or min_free_gib < 0.0:
        raise ValueError("invalid min_free_gib")
    if cache_path is not None:
        if cache_path.is_symlink() or any(p.is_symlink() for p in (cache_path.parent, *cache_path.parent.parents)):
            raise QuotaUnavailable("quota_cache_symlink", error_class="SecurityError")
    effective_max_age_s = (0.0 if phase == "submit" else 120.0) if max_age_s is None else float(max_age_s)
    now = datetime.now(timezone.utc)
    info = None
    refreshed = False

    def _read_cache() -> dict | None:
        if cache_path is None or phase == "submit" or effective_max_age_s <= 0:
            return None
        if cache_path.is_symlink():
            raise QuotaUnavailable("quota_cache_symlink", error_class="SecurityError")
        if not cache_path.is_file():
            return None
        try:
            cached_obj = json.loads(cache_path.read_text(encoding="utf-8"))
            return _valid_cached_quota(cached_obj, now, effective_max_age_s)
        except (OSError, ValueError, TypeError, AttributeError):
            return None

    def _write_cache(live_info: dict, checked_at: datetime) -> None:
        if cache_path is None:
            return
        if cache_path.is_symlink():
            raise QuotaUnavailable("quota_cache_symlink", error_class="SecurityError")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({**live_info, "checked_at": checked_at.isoformat()}, ensure_ascii=False)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(cache_path.parent),
                prefix=f".{cache_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
                tmp_fh.write(payload)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
            os.replace(tmp_path, cache_path)
        except OSError:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def _with_lock(fn):
        if cache_path is None:
            return fn()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = cache_path.with_name(f".{cache_path.name}.lock")
        if lock_path.is_symlink():
            raise QuotaUnavailable("quota_cache_symlink", error_class="SecurityError")
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(lock_fd, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    # Hold flock only during cache reads/writes, never while sleeping on live retries.
    cached_info = _with_lock(_read_cache)
    if cached_info is not None:
        info, refreshed = cached_info, False
    else:
        live_info = _read_agy_usage_live()
        now = datetime.now(timezone.utc)
        _with_lock(lambda: _write_cache(live_info, now))
        info, refreshed = live_info, True
    if info["weekly_remaining_percent"] <= reserve_percent:
        raise QuotaUnavailable("weekly_pause", error_class="QuotaThreshold")
    if info["five_hour_remaining_percent"] <= reserve_percent:
        raise QuotaUnavailable("five_hour_pause", error_class="QuotaThreshold")
    disk_paths: list[Path] = [Path.home(), Path("/"), Path(tempfile.gettempdir())]
    if cache_path is not None:
        disk_paths.append(cache_path.parent if cache_path.parent.exists() else cache_path.parent.parent)
    for ep in extra_disk_paths:
        if ep is not None:
            disk_paths.append(ep if ep.exists() else ep.parent)
    free_by_mount: dict[str, int] = {}
    try:
        for tgt in disk_paths:
            real_tgt = tgt if tgt.exists() else Path.home()
            key = str(real_tgt.resolve())
            if key not in free_by_mount:
                free_by_mount[key] = shutil.disk_usage(real_tgt).free
        free = min(free_by_mount.values())
    except OSError as exc:
        raise QuotaUnavailable("storage_read_error", error_class=type(exc).__name__) from exc
    if free < min_free_gib * 1024**3:
        raise QuotaUnavailable("storage_reserve", error_class="LowDisk")
    return {
        **info,
        "phase": phase,
        "refreshed": refreshed,
        "free": free,
        "free_by_path": free_by_mount,
        "checked_at": now.isoformat(),
    }


def quota_check(*, reserve_seconds=60, phase="reserve"):
    """Re-read a local observation once before reserving or submitting. Never renew its timestamp."""
    if phase not in ("reserve", "submit"):
        raise ValueError(f"invalid quota phase: {phase!r}")
    refreshed = False
    try:
        result = check_window(_read_status(), datetime.now(timezone.utc), reserve_seconds=reserve_seconds)
    except QuotaUnavailable as exc:
        if str(exc) not in ("expiring_window", "stale_window"):
            raise
        refreshed = True
        result = check_window(_read_status(), datetime.now(timezone.utc), reserve_seconds=reserve_seconds)
    try:
        free = shutil.disk_usage(Path.home()).free
    except OSError as exc:
        raise QuotaUnavailable("storage_read_error", error_class=type(exc).__name__) from exc
    if free < 30 * 1024**3:
        raise QuotaUnavailable("storage_reserve", error_class="LowDisk")
    return dict(result, phase=phase, refreshed=refreshed, free=free)


def quota(*, reserve_seconds=60):
    """Backward-compatible wrapper around quota_check."""
    return quota_check(reserve_seconds=reserve_seconds, phase="reserve")


def subscription_windows(status, now):
    """Interpret the reported durations, even when a weekly limit is primary."""
    rate = status.get("rate_limits") if isinstance(status, dict) else None
    if not isinstance(rate, dict) or rate.get("limit_id") != "codex":
        raise QuotaUnavailable("missing_codex_limits")
    if rate.get("rate_limit_reached_type"):
        raise QuotaUnavailable("service_pause")
    observed = rate.get("event_timestamp") or status.get("event_timestamp")
    try:
        age = (now - datetime.fromisoformat(observed.replace("Z", "+00:00"))).total_seconds()
    except (AttributeError, TypeError, ValueError) as exc:
        raise QuotaUnavailable("invalid_timestamp") from exc
    if not -60 <= age <= 840:
        raise QuotaUnavailable("stale_window")
    windows = {}
    for key in ("primary_5h", "secondary_weekly"):
        window = rate.get(key)
        if window is None:
            continue
        if not isinstance(window, dict):
            raise QuotaUnavailable("invalid_window")
        minutes = window.get("window_minutes")
        remaining = window.get("remaining_percent")
        reset = window.get("resets_at")
        if (type(minutes) is not int or minutes <= 0 or minutes in windows
                or type(remaining) not in (int, float) or not 0 <= remaining <= 100
                or type(reset) is not int):
            raise QuotaUnavailable("invalid_window")
        if reset <= now.timestamp():
            raise QuotaUnavailable("stale_window")
        if remaining == 0:
            raise QuotaUnavailable("service_pause")
        windows[minutes] = {"remaining_percent": remaining, "resets_at": reset}
    if not windows:
        raise QuotaUnavailable("missing_codex_limits")
    return {"timestamp": observed, "by_minutes": {str(k): v for k, v in windows.items()}}


def subscription_check(*, phase):
    """R15. Read-only retries never count as submissions or renew a stale observation."""
    if phase not in {"reserve", "submit"}:
        raise ValueError("unknown phase")
    i = 0
    while True:
        try:
            status = subscription_windows(_read_status(), datetime.now(timezone.utc))
            return dict(status, phase=phase, reads=i + 1)
        except QuotaUnavailable as exc:
            i += 1
            if i == 3 or exc.reason_code not in {"status_timeout", "status_read_error",
                                                "status_parse_error", "stale_window"}:
                raise
