"""Build a read-only snapshot queue and test eligible updates on independent source layouts."""

import ast
from pathlib import Path
import sys

from vericap_adaptive import Adaptive
from vericap_panel import immutable, read
from vericap_release_panel import pool, shortlist

from cap_harness.vericap.course import ballots
from cap_harness.vericap.learning import screening_keys, verdict


def development_history(rows, *, library, requires=None, policy=None):
    """Infer possible and observed dependencies from development evidence only."""
    observed = set()
    declared = set(requires or ())
    for row in rows:
        if row.get("split", "development") != "development":
            raise ValueError("only development rows may drive backtransfer")
        observed.update(call["name"] for call in (row.get("library") or {}).get("calls", []))
    complete = requires is not None
    if policy is not None:
        tree = ast.parse(Path(policy).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "vericap_skill":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    declared.add(node.args[0].value)
                else:
                    complete = False
    labels = [verdict(row) for row in rows]
    rate = sum(labels) / len(labels) if labels and None not in labels else None
    return dict(library=library, requires=sorted(observed | declared), observed=sorted(observed),
                declared=sorted(declared), complete=complete, development_rate=rate,
                prior_win=True in labels)


def dependency_queue(history, previous, current, *, version):
    """Queue known matches, including old winners. Unknown never implies unaffected."""
    changes = {k for k in previous.keys() | current.keys() if previous.get(k) != current.get(k)}
    queue = dict(retry=[], protect=[], unknown=[], unaffected=[], changes=sorted(changes))
    for task, old in sorted(history.items()):
        if old["library"] == version:
            continue
        if changes.intersection(old["requires"]):
            if old["prior_win"]:
                queue["protect"].append(task)
            if old["development_rate"] is None:
                queue["unknown"].append(task)
            elif old["development_rate"] < 0.9:
                queue["retry"].append(task)
        elif old["complete"]:
            queue["unaffected"].append(task)
        else:
            queue["unknown"].append(task)
    return queue


def qualify(panel):
    if (panel.root / "confirmation.json").exists():
        raise ValueError("closed study")
    history = {}
    for task, spec in panel.tasks.items():
        if spec["panel"] == "unfamiliar":
            continue
        needs = None
        retrieval = panel.root / "actors" / task / "retrieval.json"
        if retrieval.exists():
            index = read(retrieval)
            needs = [item["skill"] for item in index["retrieved"]]
        paths = [
            panel.dev / task / "parent/development" / str(k) / "row.json"
            for k in screening_keys(spec)
        ]
        parents = [read(p) for p in paths if p.exists()]
        policy = panel.dev / task / "transfer/policy.py"
        history[task] = development_history(parents, library="source-1522731", requires=needs,
                                            policy=policy if policy.exists() else None)
        if history[task]["requires"] and (len(parents) != len(paths) or history[task]["development_rate"] is None):
            raise ValueError(f"missing parent screen for {task}")
    queue = dependency_queue(history, {}, read(panel.root / "library/skills.json"),
                             version="adaptive-proposal-1")
    ready = {}
    for task in queue["retry"]:
        if panel.tasks[task]["panel"] != "source":
            continue
        selected = shortlist(panel, task, ["parent", "transfer"])
        if "transfer" in selected:
            ready[task] = selected
    result = dict(history=history, queue=queue, independent=ready, production=False)
    immutable(panel.root / "backtransfer-plan.json", result)
    return result


def compare(panel):
    result = {}
    for name, versions in read(panel.root / "backtransfer-plan.json")["independent"].items():
        rows, keys = pool(panel, name, versions, "validation")
        result[name] = ballots(rows, "parent", keys)
        result[name]["scores"] = {k: list(v) for k, v in result[name]["scores"].items()}
    return result


if __name__ == "__main__":
    panel = Adaptive(Path(sys.argv[1]))
    queued = qualify(panel)["independent"]
    print("source validation queue", queued, flush=True)
    for name, versions in queued.items():
        for version in versions:
            panel.develop(name, version, "validation", panel.tasks[name]["validation"])
    immutable(panel.root / "backtransfer-results.json", compare(panel))
