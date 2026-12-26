"""Summarize only this experiment's Codex counters. Do not export session text or paths."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path

FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "total_tokens")
START = "2026-12-17T05:18:41"


def counters(file, parent):
    with file.open() as stream:
        meta = json.loads(stream.readline()).get("payload", {})
        if meta.get("id") == parent:
            name = "/root"
        else:
            source = meta.get("source")
            if not isinstance(source, dict):
                return None
            sub = source.get("subagent", {}).get("thread_spawn", {})
            if sub.get("parent_thread_id") != parent:
                return None
            name = sub["agent_path"]
        calls, total, samples = 0, Counter(), []
        last = None
        for line in stream:
            if '"token_count"' not in line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            p = event.get("payload") or {}
            if p.get("type") != "token_count" or event["timestamp"] < START:
                continue
            stamp = event["timestamp"]
            usage = p.get("info") or {}
            now = usage.get("total_token_usage")
            if now and now != last:
                step = usage["last_token_usage"]
                total.update({k: step.get(k, 0) for k in FIELDS})
                calls += 1
                last = now
            limits = p.get("rate_limits") or {}
            for window in ("primary", "secondary"):
                entry = limits.get(window) or {}
                if limits.get("limit_id") == "codex" and entry.get("window_minutes") == 10080:
                    samples.append((stamp, 100.0 - entry["used_percent"], entry["resets_at"]))
        if not calls:
            return None
        return name, dict(usage_events=calls, **total), samples


def report():
    parent = os.environ.get("CODEX_THREAD_ID")
    if not parent:
        raise ValueError("use the current Codex thread for its own usage counters")
    sessions = Path(os.getenv("CODEX_HOME", Path.home() / ".codex")) / "sessions"
    actors, samples, total = {}, [], Counter()
    for day in ("17", "18"):
        for file in (sessions / "2026" / "12" / day).glob("rollout-*.jsonl"):
            result = counters(file, parent)
            if result:
                key, values, trace = result
                if key in actors:
                    raise ValueError("multiple usage ledgers for the same actor")
                actors[key] = values
                samples.extend(trace)
                total.update(values)
    if "/root" not in actors or not samples:
        raise ValueError("no current weekly counter")
    stamp, remaining, reset = max(samples)
    total["uncached_input_tokens"] = total["input_tokens"] - total["cached_input_tokens"]
    return dict(
        as_of=stamp,
        actor_usage=actors,
        totals=dict(total),
        cost=None,
        weekly=dict(
            initial_remaining_percent=min(samples)[1],
            remaining_percent=remaining,
            reset_unix=reset,
            pause_below_percent=35.0,
        ),
        note="Local usage events, including cached context; account quota is shared, not a cost estimate.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    usage = report()
    if args.save:
        path = Path("results/libero40/model-usage.json")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(usage, indent=2) + "\n")
        temp.replace(path)
    print(usage["as_of"], usage["weekly"]["remaining_percent"], usage["totals"])


if __name__ == "__main__":
    main()
