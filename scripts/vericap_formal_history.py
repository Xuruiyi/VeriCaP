"""Historical task exposure. Never return old answers, images or labels to a policy."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re

ROOT = Path("validation-artifacts")
REFERENCE = ROOT / "vericap-four-policy-600-20261212"
FAMILY = re.compile(r"(?:^|[^a-z0-9])libero_90[-:/_](\d{1,2})(?!\d)", re.IGNORECASE)
EXCLUDE = {"code","private","frames","views","images","configs","scripts","src","tests","venv","third_party",
           "candidate","source-staging","backup","checkpoints","assets","__pycache__"}
SIGNALS = {"row.json","native.json","settlement.json","native.jsonl","issued.jsonl","actions.jsonl",
           "native-launch.json","layout.json","layouts.json","request.json","initial.json","receipt.json"}


def number(path):
    found = {int(s) for s in FAMILY.findall(str(path))}
    return found.pop() if len(found)==1 else None


def classify(count, traces, registration):
    if count or traces:
        return "previously_used"
    if registration:
        return "insufficient_history"
    return "no_trial_found"


def trial_record(row):
    """Accept a dated trial or its video manifest, never an unstarted slot."""
    if isinstance(row, list):
        return any(trial_record(r) for r in row)
    if not isinstance(row, dict) or row.get("started") is False:
        return False
    if row.get("status") in {"unstarted", "not_started"}:
        return False
    return (row.get("started") is True
            or any(type(row.get(k)) is int and row[k] > 0 for k in ("steps", "frames"))
            or (isinstance(row.get("usage"), dict) and row["usage"].get("formal_native") == 1))


def historical_programs(evidence, registration):
    """Include older programs with opaque case names, skipping the current round."""
    scanned = 0
    for panel in sorted((ROOT / "vericap-programs").iterdir()):
        if panel.is_symlink() or not panel.is_dir() or panel.name.startswith(("r15_", ".")):
            continue
        for request in sorted(panel.glob("*/[0-9][0-9][0-9][0-9]/request.json")):
            if request.is_symlink():
                continue
            episode = json.loads(request.read_bytes()).get("episode", {})
            scanned += 1
            if episode.get("suite") != "libero_90":
                continue
            i = episode["task_id"]
            registration[i].add(str(request))
            for name in ("native.jsonl", "issued.jsonl", "events.jsonl"):
                file = request.with_name(name)
                if file.is_file() and not file.is_symlink() and file.stat().st_size:
                    evidence[i].setdefault(panel.name, str(file))
                    break
    return scanned


def build():
    baseline = json.loads((REFERENCE/"exposure.json").read_bytes())["libero_90"]
    if set(baseline) != {f"libero_90-{i}" for i in range(90)}:
        raise ValueError("incomplete original inventory")
    evidence = {i: {} for i in range(90)}
    registration = {i: set() for i in range(90)}
    # These are the original pre-registered references. They alone do not show execution.
    for i in (5,14,23,31,34,39,52,57,65,69,74,87):
        registration[i].add("项目文档/07_阶段裁决与正式留出.md")
    with (REFERENCE/"per-slot.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["suite"] == "libero_90":
                i = int(r["task_id"])
                if r["started"].lower() in {"true","1"}:
                    evidence[i].setdefault(REFERENCE.name,str(REFERENCE/"per-slot.csv"))
                registration[i].add(str(REFERENCE/"per-slot.csv"))
    programs = historical_programs(evidence, registration)
    scanned = []
    for root in sorted(ROOT.glob("vericap-*")):
        if root.name == "vericap-programs" or root.is_symlink() or not root.is_dir():
            continue
        scanned.append(root.name)
        for folder, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in EXCLUDE and not d.startswith((".", "review-", "source-", "start-checkout")))
            signals = SIGNALS.intersection(files)
            if not signals:
                continue
            i = number(folder)
            if i not in evidence:
                continue
            for name in sorted(signals):
                file = Path(folder) / name
                if not file.is_file() or file.is_symlink() or not file.stat().st_size:
                    continue
                if name in {"row.json", "native.json", "settlement.json","native.jsonl","issued.jsonl","actions.jsonl"}:
                    if name.endswith(".json"):
                        rec=json.loads(file.read_bytes())
                        if not trial_record(rec):
                            if not registration[i]:
                                registration[i].add(str(file))
                            continue
                    evidence[i].setdefault(root.name,str(file))
                    break
                if not registration[i]:
                    registration[i].add(str(file))
    rows = []
    for i in range(90):
        hist = baseline[f"libero_90-{i}"]
        count = hist["same_project_condition"]
        rows.append(dict(task_id=i, slots=5, historical_project_conditions=count,
                         historical_source_template=hist["source_training_template"],
                         historical_full_goal=hist["full_goal_in_source"],
                         same_scene_template=hist["same_project_template"], code_or_doc_hits=hist["code_or_doc_hits"],
                         registration=sorted(registration[i]), evidence=evidence[i],
                         class_label=classify(count,evidence[i],registration[i])))
    return dict(registered=450, counts=Counter(r["class_label"] for r in rows), tasks=rows,
                prior=str(REFERENCE/"exposure.json"), scanned_roots=scanned, historical_program_requests=programs,
                limitation="Prior project inventory, per-slot registrations, pre-R15 program requests and task-labelled paths. No inference about external training or absence of undocumented trials.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    result = build()
    with parser.parse_args().output.open("x") as file:
        json.dump(result,file,indent=2,ensure_ascii=False)
    print(result["counts"])
