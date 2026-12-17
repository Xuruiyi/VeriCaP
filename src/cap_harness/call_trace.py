"""Read per-call payloads in both recorder formats."""

import json
from pathlib import Path
from typing import Any


def read_calls(run: Path) -> dict[str, dict[str, Any]]:
    """Return calls by their recorded names, preserving nested and incomplete calls."""
    trace = run / "trace"
    journal = trace / "calls.jsonl"
    calls: dict[str, dict[str, Any]] = {}
    if journal.is_file():
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                name = row.pop("call")
                calls.setdefault(name, {}).update(row)
        return calls

    folders = trace / "calls"
    if not folders.is_dir():
        raise FileNotFoundError(f"Missing call trace in {trace}. Restore archived runs first.")
    for folder in folders.glob("call-*"):
        calls[folder.name] = {
            file.stem: json.loads(file.read_text(encoding="utf-8"))
            for file in folder.glob("*.json")
            if file.stem in {"input", "output", "error"}
        }
    return calls
