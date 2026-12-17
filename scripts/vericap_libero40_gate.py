"""Fresh layout sampling, per-program qualification and one common final freeze."""

from __future__ import annotations

import ast
from collections import defaultdict
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time

from vericap_aspire_worker import Episode
from vericap_libero40_batch import batch_path, launch, register, snapshot, verify
from vericap_libero40_layouts import audit_layouts
from vericap_libero40_policy import family
from vericap_libero40_trial import BASE, interrupted_row, read

from cap_harness.artifacts import atomic_json
from cap_harness.validation.common_replay import common_declaration, score_common_receipt

COUNTS = {"validation": 10, "final": 20}
DOMAINS = {"validation": (300_000_000, 900_000_000), "final": (1_000_000_000, 1_900_000_000)}
LIBRARY = "src/cap_harness/vericap/libero40/"
WORKERS = {
    "scripts/vericap_libero40_batch.py",
    "scripts/vericap_libero40_policy.py",
    "scripts/vericap_libero40_trial.py",
    "scripts/vericap_libero40_layouts.py",
    "scripts/vericap_libero40.sh",
    "scripts/vericap_aspire_worker.py",
    "scripts/vericap_libero40_interrupted.py",
    "scripts/vericap_video_audit.py",
    "results/libero40/tasks.json",
}


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def environment():
    def git(repo, *args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    vendors = {}
    for name in ("LIBERO-PRO", "robosuite"):
        path = Path("third_party", name)
        if git(path, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"unrecorded simulator changes: {name}")
        vendors[name] = git(path, "rev-parse", "HEAD")
    versions = {
        p: importlib.metadata.version(p)
        for p in (
            "mujoco",
            "numpy",
            "scipy",
            "opencv-python-headless",
            "imageio",
            "imageio-ffmpeg",
        )
    }
    return dict(
        vendors=vendors,
        packages=versions,
        python=sys.version.split()[0],
        renderer="egl",
        controller="JOINT_POSITION",
        hz=20,
        reset=10,
        settle=10,
        max_steps=2200,
        cameras=["agentview", "robot0_eye_in_hand"],
        width=800,
        height=512,
        init_mode="seeded",
    )


def program_files(bundle, program):
    """Follow actual imports so edits to one family's geometry invalidate its callers."""
    allowed = {
        "__future__",
        "math",
        "dataclasses",
        "typing",
        "collections",
        "itertools",
        "numpy",
        "scipy",
        "cv2",
        "enum",
        "functools",
        "statistics",
    }
    allowed_tools = {
        "cap_harness.panda_tools": {"PANDA_HAND_TO_GRIP_M"},
        "cap_harness.progress": {"bounded_reference"},
    }
    pending = [program, "motion", "vision", "__init__"]
    files = set()
    while pending:
        name = pending.pop()
        path = LIBRARY + name + ".py"
        if path in files:
            continue
        files.add(path)
        tree = ast.parse((bundle / path).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1 and node.module and node.module.isidentifier():
                    pending.append(node.module)
                elif node.level or not node.module:
                    raise ValueError("unexpected relative policy import")
                elif node.module in allowed_tools:
                    if not {item.name for item in node.names} <= allowed_tools[node.module]:
                        raise ValueError("non-public helper in policy")
                elif node.module.split(".")[0] not in allowed:
                    raise ValueError(f"prohibited policy import: {node.module}")
            if isinstance(node, ast.Import) and any(
                n.name.split(".")[0] not in allowed for n in node.names
            ):
                raise ValueError(f"prohibited policy import in {path}")
            if isinstance(node, ast.Name) and node.id in {
                "open",
                "exec",
                "eval",
                "__import__",
                "globals",
                "locals",
                "seed",
                "adapter",
                "sim",
                "reward",
            }:
                raise ValueError(f"private or external name in {path}: {node.id}")
            if isinstance(node, ast.Attribute) and node.attr in {
                "native_env",
                "qpos",
                "qvel",
                "check_success",
                "reward",
                "seed",
                "load",
                "save",
                "loadtxt",
                "fromfile",
                "tofile",
                "imread",
                "imwrite",
                "VideoCapture",
                "__globals__",
                "__subclasses__",
            }:
                raise ValueError(f"private or external access in {path}: {node.attr}")
    return files


def identities(root, indices, runtime):
    files = read(root / "sources.json")
    tasks = read(root / "code/results/libero40/tasks.json")
    common = {
        key for key in files if key.startswith("src/") and not key.startswith(LIBRARY)
    } | WORKERS
    groups = {}
    keys = {}
    for i in indices:
        name = family(i)
        if name not in groups:
            used = common | program_files(root / "code", name)
            groups[name] = digest({k: files[k] for k in used})
        record = tasks[i]
        if (
            record["index"] != i
            or common_declaration(record["scope"])["native_goal"] != record["goal"]
        ):
            raise ValueError("task/evaluator mismatch")
        keys[str(i)] = digest((record, groups[name], runtime))
    return keys


def fresh_keys(stage, count, occupied):
    """Sample without replacement independently of every observed outcome."""
    low, high = DOMAINS[stage]
    if count < 1 or count > high - low - sum(low <= x < high for x in occupied):
        raise ValueError("invalid sample size")
    chosen = []
    while len(chosen) < count:
        key = low + secrets.randbelow(high - low)
        if key not in occupied:
            occupied.add(key)
            chosen.append(key)
    return chosen


def panels(stage, indices, tasks, base=BASE):
    occupied = set()
    for phase in COUNTS:
        for file in (base / phase).glob("*/plan.json"):
            occupied.update(
                entry["episode"]["seed"] for task in read(file)["tasks"] for entry in task["slots"]
            )
    return {
        i: [
            (slot, Episode(tasks[i]["task_id"], seed, suite=tasks[i]["suite"], max_steps=2200))
            for slot, seed in enumerate(fresh_keys(stage, COUNTS[stage], occupied))
        ]
        for i in indices
    }


def verify_plan(root, plan):
    stage = plan["stage"]
    if stage not in COUNTS or root.parent.name != stage:
        raise ValueError("unrecognized confirmation phase")
    lock = read(root / "lock.json")
    if set(lock) != {"plan.json", "sources.json"}:
        raise ValueError("incomplete lock")
    if any(hashlib.sha256((root / file).read_bytes()).hexdigest() != h for file, h in lock.items()):
        raise ValueError("registered plan or frozen sources changed")
    runtime = environment()
    indices = [t["index"] for t in plan["tasks"]]
    if not indices or len(indices) != len(set(indices)) or not set(indices) <= set(range(40)):
        raise ValueError("invalid task panel")
    evidence = plan["evidence"]
    if (
        runtime != evidence["environment"]
        or identities(root, indices, runtime) != evidence["identities"]
    ):
        raise ValueError("program or simulator differs from the registered identity")
    tasks = read(root / "code/results/libero40/tasks.json")
    low, high = DOMAINS[stage]
    seen = set()
    for task in plan["tasks"]:
        spec = tasks[task["index"]]
        if [x["slot"] for x in task["slots"]] != list(range(COUNTS[stage])):
            raise ValueError("wrong number or order of slots")
        for entry in task["slots"]:
            key = entry["episode"]["seed"]
            if type(key) is not int or not low <= key < high or key in seen:
                raise ValueError("repeated or out-of-domain key")
            seen.add(key)
            if (
                Episode(spec["task_id"], key, suite=spec["suite"], max_steps=2200).identity()
                != entry["episode"]
            ):
                raise ValueError("episode definition changed")
    if stage == "final":
        frozen = batch_path("frozen", root.name)
        release = read(frozen / "freeze.json")
        if (
            indices != list(range(40))
            or evidence["freeze"] != digest(release)
            or digest(read(root / "sources.json")) != release["sources"]
            or evidence["identities"] != release["identities"]
            or release["approved"] != list(range(40))
        ):
            raise ValueError("final panel is not the common qualified freeze")
        verify_chair(evidence["chair"], release)


def slot_evidence(root, task, entry):
    """Recompute the rubric from stored samples. Never trust cached success alone."""
    index, slot = task["index"], entry["slot"]
    folder = root / f"{index:02d}" / f"{slot:04d}"
    if (folder / "interruption.json").is_file():
        row = interrupted_row(folder, root.parent.name)
        if (
            row["seed"] != entry["episode"]["seed"]
            or row["slot"] != slot
            or row["index"] != index
            or read(folder / "request.json")["episode"] != entry["episode"]
            or (folder / "row.json").exists()
            or (folder / "native.json").exists()
        ):
            raise ValueError("inconsistent interruption evidence")
        return row
    row = read(folder / "row.json")
    receipt = read(folder / "score.json")
    source = read(folder / "native.json")
    request = read(folder / "request.json")
    videos = read(folder / "videos.json")
    scored = score_common_receipt(receipt)
    lost = {
        name: stage["first_lost"]
        for name, stage in scored.get("protection", {}).items()
        if stage["first_lost"] is not None
    }
    steps = source["steps"]
    success = scored["independent_success"] is True and source["program"] == "ok"
    if (
        request["episode"] != entry["episode"]
        or receipt["episode"] != entry["episode"]
        or request["pid"] == receipt["pid"]
        or row["stage"] != root.parent.name
        or request["stage"] != row["stage"]
        or row["index"] != index
        or row["slot"] != slot
        or row["seed"] != entry["episode"]["seed"]
        or row["steps"] != steps
        or row["scope"] != Episode(**entry["episode"]).scope
        or row["scope"] != receipt["declaration"]["scope"]
        or receipt["strategy_steps"] != steps
        or receipt["replay_steps"] != steps
        or row["status"] != receipt["replay_status"]
        or row["program"] != source["program"]
        or row["lost"] != lost
        or row["passed"] is not success
        or row["independent"] is not scored["independent_success"]
    ):
        raise ValueError(f"evidence mismatch for {folder}")
    if set(videos) != {"agentview", "robot0_eye_in_hand"} or any(
        v["frames"] != steps + 1
        or v["fps"] != 20
        or (folder / f"{name}.mp4").stat().st_size != v["bytes"]
        for name, v in videos.items()
    ):
        raise ValueError(f"video evidence mismatch for {folder}")
    if receipt["replay_status"] not in ("complete", "unknown") or (
        receipt["replay_status"] == "unknown" and steps != 0
    ):
        raise ValueError(f"missing physics verdict for {folder}")
    return row


def adjudicate(rows, stage):
    n = COUNTS[stage]
    if [r["slot"] for r in rows] != list(range(len(rows))) or len({r["seed"] for r in rows}) != len(
        rows
    ):
        raise ValueError("missing or repeated slots")
    if len({r["index"] for r in rows}) != 1 or any(r["stage"] != stage for r in rows):
        raise ValueError("mixed tasks or phases")
    passed = sum(r["passed"] is True for r in rows)
    lost = [{"slot": r["slot"], "guards": r["lost"]} for r in rows if r["lost"]]
    failures = [r["slot"] for r in rows if r["passed"] is not True]
    stop = stage == "final" and len(failures) >= 3
    if len(rows) > n or (stop and failures[2] + 1 != len(rows)) or (not stop and len(rows) != n):
        raise ValueError("incomplete denominator or execution past third failure")
    met = (
        passed >= 9 and not lost and all(r["status"] == "complete" for r in rows)
        if stage == "validation"
        else passed >= 18
    )
    return dict(
        index=rows[0]["index"],
        planned=n,
        executed=len(rows),
        passed=passed,
        failures=failures,
        lost=lost,
        stopped=stop,
        omitted=n - len(rows),
        qualified=met,
    )


def adjudicate_batch(root):
    plan = read(root / "plan.json")
    verify(root)
    verify_plan(root, plan)
    if not (root / "summary.json").exists():
        raise ValueError(f"incomplete batch: {root}")
    reports = []
    for task in plan["tasks"]:
        rows = [
            slot_evidence(root, task, slot)
            for slot in task["slots"]
            if (root / f"{task['index']:02d}" / f"{slot['slot']:04d}").is_dir()
        ]
        reports.append(adjudicate(rows, plan["stage"]))
    passed = sum(t["passed"] for t in reports)
    executed = sum(t["executed"] for t in reports)
    total = sum(t["planned"] for t in reports)
    qualified = all(t["qualified"] for t in reports)
    if plan["stage"] == "final":
        qualified &= total == 800 and passed >= 760
    summary = read(root / "summary.json")
    if (executed, total, passed) != (summary["completed"], summary["planned"], summary["passed"]):
        raise ValueError("batch and independent recount differ")
    report = dict(
        tasks=reports,
        passed=passed,
        planned=total,
        executed=executed,
        loss_slots=sum(len(t["lost"]) for t in reports),
        qualified=qualified,
        identities=plan["evidence"]["identities"],
        integrity=read(root / "lock.json"),
    )
    file = root / "adjudication.json"
    if file.exists() and read(file) != report:
        raise ValueError("original adjudication changed")
    if not file.exists():
        atomic_json(file, report)
    return report


def latest_validations(base=BASE):
    items = defaultdict(list)
    for file in (base / "validation").glob("*/plan.json"):
        plan = read(file)
        for task in plan["tasks"]:
            items[task["index"]].append(
                (plan["started"], file.parent, plan["evidence"]["identities"][str(task["index"])])
            )
    return {i: max(group) for i, group in items.items()}


def validate(label, indices, jobs, gpu):
    root = batch_path("validation", label)
    with (BASE / "registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root.mkdir(parents=True, exist_ok=False)
        snapshot(root)
        runtime = environment()
        keys = identities(root, indices, runtime)
        previous = latest_validations()
        repeated = [i for i in indices if i in previous and previous[i][2] == keys[str(i)]]
        if repeated:
            raise ValueError(f"reuse the existing validation of unchanged tasks: {repeated}")
        evidence = dict(identities=keys, environment=runtime, isolation=audit_layouts())
        tasks = read(root / "code/results/libero40/tasks.json")
        episodes = panels("validation", indices, tasks)
        register(root, "validation", jobs, gpu, episodes, evidence=evidence, prepared=True)
    launch(root)
    return adjudicate_batch(root)


def freeze(label):
    """Only a fully qualified release can be handed to the independent chair."""
    root = batch_path("frozen", label)
    latest = latest_validations()
    if set(latest) != set(range(40)):
        raise ValueError(f"not yet validated: {sorted(set(range(40)) - latest.keys())}")
    reports = {p: adjudicate_batch(p) for p in {entry[1] for entry in latest.values()}}
    qualified, bindings = [], {}
    for i, (_, p, key) in sorted(latest.items()):
        decision = next(t for t in reports[p]["tasks"] if t["index"] == i)
        if decision["qualified"]:
            qualified.append(i)
        bindings[str(i)] = dict(
            batch=p.name, identity=key, qualification=decision, lock=reports[p]["integrity"]
        )
    if qualified != list(range(40)):
        raise ValueError(f"not yet qualified: {sorted(set(range(40)) - set(qualified))}")
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    runtime = environment()
    keys = identities(root, range(40), runtime)
    changed = [i for i in range(40) if keys[str(i)] != bindings[str(i)]["identity"]]
    if changed:
        raise ValueError(f"regression validation required after changes to {changed}")
    release = dict(
        label=label,
        environment=runtime,
        identities=keys,
        validations=bindings,
        approved=qualified,
        sources=digest(read(root / "sources.json")),
        isolation=audit_layouts(),
        frozen_at=time.time(),
    )
    atomic_json(root / "freeze.json", release)
    return digest(release)


def verify_chair(chair, release):
    if (
        chair.get("model") != "gpt-6.3-astra"
        or chair.get("effort") != "high"
        or not chair.get("agent")
        or chair.get("freeze") != digest(release)
    ):
        raise ValueError("the requested GPT-6.3-Astra high chair must bind the common freeze")


def final(label, jobs, gpu):
    root, frozen = batch_path("final", label), batch_path("frozen", label)
    verify(frozen)
    release = read(frozen / "freeze.json")
    chair = read(frozen / "chair.json")
    verify_chair(chair, release)
    if (
        digest(read(frozen / "sources.json")) != release["sources"]
        or release["environment"] != environment()
    ):
        raise ValueError("frozen source or environment changed")
    with (BASE / "registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root.mkdir(parents=True, exist_ok=False)
        shutil.copytree(frozen / "code", root / "code")
        shutil.copyfile(frozen / "sources.json", root / "sources.json")
        evidence = dict(
            freeze=digest(release),
            chair=chair,
            environment=release["environment"],
            identities=release["identities"],
        )
        tasks = read(root / "code/results/libero40/tasks.json")
        episodes = panels("final", range(40), tasks)
        register(root, "final", jobs, gpu, episodes, evidence=evidence, prepared=True)
    launch(root)
    return adjudicate_batch(root)
