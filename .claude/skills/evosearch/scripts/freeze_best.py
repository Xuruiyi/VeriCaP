"""Seal an actual measured winner in this task, never a similarly named program."""

import argparse
import json
from pathlib import Path

from evosearch_eval import CANDIDATE_RE, existing_outcome, sha256_file, tabletop_settings


def freeze_best(root, search, benchmark, suite, task_id):
    spec = tabletop_settings(benchmark, root)
    parent = root / benchmark / suite / f"task_{task_id}" / "fix_code.py"
    candidates = []
    controls = None
    summaries = sorted(search.glob("iter_*/iter_summary.json"))
    round_dirs = {d for d in search.glob("iter_*") if d.is_dir()}
    if round_dirs != {p.parent for p in summaries}:
        raise ValueError("an entire iteration is missing its summary")
    manifest = search / "expected_rounds.json"
    if manifest.exists():
        expected = json.loads(manifest.read_text())
        if {d.name for d in round_dirs} != set(expected):
            raise ValueError("missing or unexpected registered iteration")
    for summary in summaries:
        s = json.loads(summary.read_text())
        if (s["benchmark"], s["suite"], s["task_id"], s["trial_seeds"], s["init_mode"]) != (
            benchmark,
            suite,
            task_id,
            spec["dev_seeds"],
            spec["init_mode"],
        ):
            raise ValueError("different evaluation scope")
        present = {p.parent.name for p in summary.parent.glob("candidate_*/code.py")}
        listed = [item["candidate"] for item in s["candidates"]]
        if manifest.exists() and set(expected[summary.parent.name]) != present:
            raise ValueError("incomplete registered candidate matrix")
        if not present or len(listed) != len(present) or set(listed) != present:
            raise ValueError("candidate set differs from full summary")
        for item in s["candidates"]:
            if not CANDIDATE_RE.fullmatch(item["candidate"]):
                raise ValueError("invalid candidate name")
            path = summary.parent / item["candidate"] / "code.py"
            identity = item["identity"]
            if (
                path.resolve() != Path(item["code_path"]).resolve()
                or sha256_file(path) != identity["code_sha256"]
            ):
                raise ValueError("candidate differs from executed code")
            settings = {k: v for k, v in identity.items() if k != "code_sha256"}
            if controls is None:
                controls = settings
            if settings != controls or settings["init_mode"] != spec["init_mode"]:
                raise ValueError("inconsistent execution settings")
            rows = item["trial_results"]
            if [row["seed"] for row in rows] != spec["dev_seeds"] or any(
                row["termination_reason"] == "missing_artifact" for row in rows
            ):
                raise ValueError("incomplete development matrix")
            if (
                identity.get("campaign"),
                identity.get("benchmark"),
                identity.get("suite"),
                identity.get("task_id"),
                identity.get("seeds"),
            ) != (str(root.resolve()), benchmark, suite, task_id, spec["dev_seeds"]):
                raise ValueError("wrong candidate campaign")
            for row in rows:
                result = existing_outcome(
                    path.parent / "eval", benchmark, suite, row["seed"], identity
                )
                if (
                    result is None
                    or Path(row["run_dir"]).resolve() != Path(result["_run_dir"]).resolve()
                    or row["task_success"] is not result["task_success"]
                    or row["error"] is not (not result["program_ok"])
                ):
                    raise ValueError("development receipt mismatch")
            original = path.read_bytes() == parent.read_bytes()
            score = sum(row["task_success"] is True for row in rows)
            candidates.append((score, original, -sum(bool(row["error"]) for row in rows), path))
    if not any(row[1] for row in candidates):
        raise ValueError("registered parent must compete")
    score, original, _, winner = max(candidates, key=lambda c: c[:3])
    target = search / "evosearch_best_code.py"
    record = dict(
        source=str(winner),
        parent_retained=original,
        passes=score,
        trials=len(spec["dev_seeds"]),
        settings=controls,
        code_sha256=sha256_file(winner),
    )
    meta = search / "winner.json"
    if target.exists() or meta.exists():
        if target.read_bytes() != winner.read_bytes() or json.loads(meta.read_text()) != record:
            raise ValueError("winner already sealed")
    else:
        with target.open("xb") as output:
            output.write(winner.read_bytes())
        with meta.open("x") as output:
            json.dump(record, output, indent=2)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run-root", "search", "benchmark", "suite", "task-id"):
        parser.add_argument(
            "--" + field,
            required=True,
            type=Path if field in ("run-root", "search") else int if field == "task-id" else str,
        )
    args = parser.parse_args()
    print(freeze_best(args.run_root, args.search, args.benchmark, args.suite, args.task_id))
