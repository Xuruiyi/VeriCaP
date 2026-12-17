"""Drive a registered course from independent author submissions and sealed feedback.

The actor processes see only their public packet. No API calls are issued on
their behalf. A missing submission suspends this source task before validation.
Reopening a course consumes the existing first receipts, never resamples them.
"""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

from vericap_adaptive import Adaptive
from vericap_aspire_author import read
from vericap_aspire_public import export_trajectory, public_data
from vericap_confirm import digest
from vericap_learning_actor import learn_on_panel
from vericap_panel import immutable

from cap_harness.vericap.learning import Proposal, screening_keys


class NeedsAuthor(Exception):
    pass


def write_feedback(packet, parent, observations, rows, keys, task):
    """Only development evidence from one task and the supplied parent is exportable."""
    if not rows or len(rows) != len(observations) or len(rows) != len(keys):
        raise ValueError("incomplete feedback")
    sources = []
    for row_path, seed in zip(rows, keys, strict=True):
        if row_path.parents[1].name != "development" or row_path.parents[2].name != parent.name:
            raise ValueError("feedback must belong to the development parent")
        row = read(row_path)
        if (row["task"], row["seed"]) != (task, seed) or not row["registered_reset_matches"]:
            raise ValueError("mismatched development row")
        run = Path(row["native_run"])
        if (run / "source/program.py").read_text().strip() != parent.code.strip():
            raise ValueError("development source mismatch")
        sources.append(run)
    summary = dict(parent=parent.name, traces=public_data(observations))
    if not (packet / "index.json").exists():
        assets = {}
        for i, run in enumerate(sources):
            assets.update(export_trajectory(run, packet, f"trial-{i}"))
        immutable(packet / "index.json", assets)
    immutable(packet / "symptoms.json", summary)


class FileActor:
    lanes = ("local", "alternative")

    def __init__(self, panel, task):
        self.panel = panel
        self.task = task
        spec = panel.tasks[task]
        if spec["panel"] == "unfamiliar":
            raise ValueError("cold targets have no feedback path")
        self.dev = screening_keys(spec)
        self.max_steps = spec["episode"]["max_steps"]
        self.inbox = panel.root / "course" / task

    def propose_lane(self, owner, hints, generation, lane):
        if lane not in self.lanes or generation < 1:
            raise ValueError("unknown proposal lane")
        tag = f"g{generation}-{lane}"
        packet = self.inbox / tag / "public"
        folder = self.panel.dev / self.task / owner.name / "development"
        paths = [folder / str(key) / "row.json" for key in self.dev]
        write_feedback(packet, owner, hints, paths, self.dev, self.task)
        response = self.inbox / tag / "submission.json"
        if not response.exists():
            raise NeedsAuthor(str(packet))
        record = read(response)
        if record.get("parent") != owner.name:
            raise ValueError("unregistered parent")
        if record.get("declined"):
            return None
        code = response.parent / "policy.py"
        if digest(code) != record["digest"]:
            raise ValueError("course proposal changed")
        return Proposal(tag, lane, code.read_text(), record["hypothesis"], owner.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("task")
    args = ap.parse_args()
    panel = Adaptive(args.root)
    plan = read(panel.root / "course-plan.json")
    generations = plan["tasks"][args.task]["generations"]
    if (panel.root / "confirmation.json").exists() or not 1 <= generations <= 5:
        raise ValueError("course outside study")
    actor = FileActor(panel, args.task)
    actor.inbox.mkdir(exist_ok=True, parents=True)
    with (actor.inbox / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            _, _, votes = learn_on_panel(panel, actor, generations=generations)
        except NeedsAuthor as exc:
            print(json.dumps({"awaiting_public_revision": str(exc)}))
            return
        print(json.dumps(votes))


if __name__ == "__main__":
    main()
