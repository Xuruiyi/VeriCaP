"""Audit development pairs, reuse the pilot's receipt and action checks."""

import argparse
import json
from pathlib import Path

from vericap_program_report import audit, read


def report(folder):
    data = audit(folder)
    native_s = replay_s = 0.0
    for row in data["rows"]:
        path = folder / row["case"] / f"{row['slot']:04d}"
        native = read(path / "native.json")
        replay = read(path / "score.json")
        native_s += native["wall_s"]
        replay_s += replay["wall_s"]
        row.update(
            replay=replay["replay_steps"],
            settle=replay["scoring_steps"],
            reset_error=replay["initial_state_max_error"],
            gpu=read(path / "request.json")["gpu"],
        )
    author_file = folder / "author.json"
    author = read(author_file) if author_file.exists() else {}
    return dict(
        **data,
        model_calls=author.get(
            "fresh_generations", data["calls"] if "exchange" in data["planner"] else 0
        ),
        cached_deliveries=author.get("cached_deliveries", 0),
        native_s=round(native_s, 2),
        replay_s=round(replay_s, 2),
        bytes=sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(report(parser.parse_args().folder), indent=2))
