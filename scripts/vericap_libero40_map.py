"""Bind the forty LeRobot instructions to installed, unperturbed LIBERO suites.

Reads metadata and BDDL only. No environment reset or use of saved initial states.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


def _check_episode(path, row, task_index):
    from pyarrow.parquet import ParquetFile

    keys = ("episode_index", "frame_index", "task_index")
    with ParquetFile(path) as file:
        table = file.read(columns=keys, use_threads=False)
    if (table.num_rows != row["length"]
            or set(table["episode_index"].to_pylist()) != {row["episode_index"]}
            or set(table["task_index"].to_pylist()) != {task_index}
            or table["frame_index"].to_pylist() != list(range(row["length"]))):
        raise ValueError(f"episode task or frame indices differ from the manifest for {path}")


def metadata(dataset, *, parquet=False):
    meta = dataset / "meta"
    info = json.loads((meta / "info.json").read_text())
    tasks = {}
    for line in (meta / "tasks.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["task"] in tasks or row["task_index"] in tasks.values():
            raise ValueError("duplicate task in dataset")
        tasks[row["task"]] = row["task_index"]
    if info["total_tasks"] != 40 or sorted(tasks.values()) != list(range(40)):
        raise ValueError("expected task indices 0 through 39")
    counts, frames, episodes = Counter(), Counter(), set()
    for line in (meta / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        (task,) = row["tasks"]
        if task not in tasks or row["episode_index"] in episodes or row["length"] <= 0:
            raise ValueError(f"invalid episode {row['episode_index']}")
        path = dataset / info["data_path"].format(
            episode_chunk=row["episode_index"] // info["chunks_size"],
            episode_index=row["episode_index"],
        )
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"missing episode file {path}")
        if parquet:
            _check_episode(path, row, tasks[task])
        episodes.add(row["episode_index"])
        counts[task] += 1
        frames[task] += row["length"]
    if (set(counts) != set(tasks) or episodes != set(range(info["total_episodes"]))
            or sum(frames.values()) != info["total_frames"]):
        raise ValueError("episode metadata disagrees with info.json")
    return tasks, counts, frames


def build(dataset, *, parquet=False):
    from bddl.parsing import package_predicates, scan_tokens
    from libero.benchmark import get_benchmark

    from cap_harness.libero.registry import extract_language_from_bddl
    from cap_harness.validation.evaluators.common_declarations import common_declaration

    tasks, counts, frames = metadata(dataset, parquet=parquet)
    rows = []
    for suite in SUITES:
        bench = get_benchmark(suite)()
        if bench.n_tasks != 10:
            raise ValueError(f"expected ten tasks in {suite}")
        for task_id in range(bench.n_tasks):
            record = bench.get_task(task_id)
            path = Path(bench.get_task_bddl_file_path(task_id))
            task = record.language
            if path.parent.name != suite or path.stem != record.name or task not in tasks:
                raise ValueError(f"unexpected binding in {suite}:{task_id}")
            definition = scan_tokens(filename=str(path))
            (goal_form,) = [group[1] for group in definition[1:] if group[0] == ":goal"]
            goal = []
            package_predicates(goal_form, goal, "", "goals")
            scope = f"libero-pro:{suite}:{task_id}"
            declaration = common_declaration(scope)
            if goal != declaration["native_goal"]:
                raise ValueError(f"scoring declaration does not match BDDL for {scope}")
            (objects,) = [group[1:] for group in definition[1:] if group[0] == ":objects"]
            names = {name for name in objects if name.endswith(("_1", "_2"))}
            protected = {spec["object"] for spec in declaration["protect"].values() if "object" in spec}
            if not protected <= names or protected.intersection(declaration["released"]):
                raise ValueError(f"invalid distractors for {scope}")
            if "basket_1" in names and names - {"basket_1", *declaration["released"]} != protected:
                raise ValueError(f"unaccounted food candidate for {scope}")
            rows.append(dict(
                index=tasks[task], task=task, suite=suite, task_id=task_id,
                scope=scope, goal=goal,
                bddl=f"{suite}/{path.name}", language=extract_language_from_bddl(path),
                episodes=counts[task], frames=frames[task],
            ))
    rows.sort(key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(40)):
        raise ValueError("the installed benchmark is not a bijection with tasks.jsonl")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT.parent / "datasets/libero")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/libero40/tasks.json")
    parser.add_argument("--write", action="store_true", help="create a new manifest without overwriting")
    parser.add_argument("--parquet", action="store_true",
                        help="verify all episode, task and frame index columns using pyarrow")
    args = parser.parse_args()
    rows = build(args.dataset, parquet=args.parquet)
    if args.write:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("x") as stream:
            json.dump(rows, stream, indent=2)
            stream.write("\n")
    elif rows != json.loads(args.manifest.read_text()):
        parser.error("task manifest differs from the dataset or benchmark")
    print(f"{len(rows)} tasks, {sum(row['episodes'] for row in rows)} episodes, "
          f"{sum(row['frames'] for row in rows)} frames")


if __name__ == "__main__":
    main()
