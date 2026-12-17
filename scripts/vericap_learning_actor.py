"""Public-only first drafts and closed-loop program mutations for the bounded search runner.

The caller supplies a model adapter or local proposer. Constructing a packet never issues a
request. Only explicitly configured author sessions use the subscription transport.
"""

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path

from vericap_aspire_author import AUTHOR_PROTOCOL_V2, asset_index, author, read, save
from vericap_aspire_compare import (
    build_author_packet,
    describe_static_contract,
    make_static_checker,
)
from vericap_aspire_public import public_data, save_text

from cap_harness.vericap.learning import Proposal, screening_keys


@dataclass(frozen=True)
class PublicJob:
    generation: int
    family: str
    hypothesis: str
    packet: Path


class PublicActor:
    """A task-private author. Never mount an evaluation directory into the public view."""

    def __init__(
        self,
        *,
        destination,
        source,
        frame,
        hosts,
        settings,
        max_steps,
        dev_seeds,
        task,
        trials: Callable,
        submit: Callable,
        lanes=("local", "alternative"),
    ):
        self.destination = Path(destination)
        self.source = Path(source)
        self.frame = Path(frame)
        self.hosts = hosts
        self.settings = settings
        self.max_steps = max_steps
        self.task = task
        self.dev = list(dev_seeds)
        self.trials = trials
        self.submit = submit
        self.lanes = tuple(lanes)
        if (
            settings["author_protocol"] != AUTHOR_PROTOCOL_V2
            or not self.dev
            or len(set(self.dev)) != len(self.dev)
            or len(set(self.lanes)) != len(self.lanes)
            or not self.lanes
        ):
            raise ValueError("explicit v2 protocol and unique development layouts required")

    def request(self, parent, generation, family, hypothesis, symptoms):
        if parent is not None and (
            not parent.name or not parent.name.replace("-", "_").isidentifier()
        ):
            raise ValueError("invalid parent program identity")
        branch = f"-from-{parent.name}" if parent is not None else ""
        name = f"g{generation}-{family}{branch}"
        if not family.isidentifier() or not generation >= 0:
            raise ValueError("invalid proposal identity")
        folder = self.destination / name
        rows = []
        previous = None
        if parent is not None:
            previous, rows = self.trials(parent)
            rows = list(map(Path, rows))
            if len(rows) != len(self.dev):
                raise ValueError("incomplete parent development set")
            for seed, p in zip(self.dev, rows, strict=True):
                r = read(p)
                if (
                    r["task"] != self.task
                    or r["seed"] != seed
                    or r["arm"] != "vericap"
                    or r.get("status") not in ("complete", "zero_actions")
                    or r.get("shared_provider_fault")
                    or not r.get("registered_reset_matches")
                    or Path(r["policy"]).read_text().strip() != parent.code.strip()
                    or "development" not in p.relative_to(previous).parts
                ):
                    raise ValueError("feedback must come from the assigned parent and partition")
        contract = describe_static_contract(self.hosts, "vericap", **self.settings)
        packet = build_author_packet(
            self.source,
            folder / "public",
            self.frame,
            "vericap",
            previous_draft=previous,
            development_row=rows or None,
            scope="host",
            max_steps=self.max_steps,
            static_contract=contract,
            author_protocol=AUTHOR_PROTOCOL_V2,
        )
        entries = asset_index(packet)
        # Only the public index is handed to the actor. Physical labels never drive frame selection.
        groups = {}
        for i, summary in enumerate(symptoms):
            relation = summary.get("unresolved_relation") or {}
            category = relation.get("reason") or summary["kind"]
            groups.setdefault(category, []).append(i)
        data = dict(
            groups=public_data(groups),
            remaining_steps=[self.max_steps - summary["steps"] for summary in symptoms],
            generation=generation,
            family=family,
            hypothesis=hypothesis,
            traces=public_data(symptoms),
        )
        text = json.dumps(data, ensure_ascii=False, indent=2)
        if "repair.json" in entries:
            if (packet / "repair.json").read_text() != text:
                raise ValueError("mismatched author context on resume")
        else:
            entries.update(save_text(packet, "repair.json", text, kind="repair_hypothesis"))
            save(packet / "assets.json", entries)
            with (packet / "prompt.txt").open("a") as out:
                out.write(
                    "\nRead repair.json and the complete public evidence. " + hypothesis + "\n"
                )
        code = self.submit(PublicJob(generation, family, hypothesis, packet))
        if not code:
            return None
        return Proposal(name, family, code, hypothesis, parent.name if parent else None)

    def initial(self):
        return self.request(
            None,
            0,
            "initial",
            "Use the first image and live observations. Verify tool capabilities.",
            [],
        )

    def propose_lane(self, parent, symptoms, generation, lane):
        if lane not in self.lanes:
            raise ValueError("unregistered strategy lane")
        intent = (
            "Repair the earliest unrecovered error and preserve successful branches."
            if lane == "local"
            else "Change the approach, perception method or action order. Avoid cosmetic edits."
        )
        return self.request(parent, generation, lane, intent, symptoms)

    def __call__(self, parent, symptoms, generation):
        for lane in self.lanes:
            child = self.propose_lane(parent, symptoms, generation, lane)
            if child is not None:
                yield child


def subscription_submit(hosts, settings, auth_file):
    """Explicit opt-in to the existing isolated author, with write-once attempt receipts."""

    def submit(job):
        dest = job.packet.parent / "author"
        if not (dest / "author.json").exists():
            if dest.exists():
                raise RuntimeError("pending author attempt requires reconciliation")
            author(
                job.packet,
                dest,
                auth_file,
                static_check=make_static_checker(hosts, "vericap", **settings),
                author_protocol=AUTHOR_PROTOCOL_V2,
            )
        receipt = read(dest / "author.json")
        return (dest / "raw.py").read_text() if receipt.get("accepted_response") else None

    return submit


def learn_from_frame(actor, evaluate, validation, *, generations=2, record=lambda *_: None):
    """Drive the same search with a fresh first-frame author, without any historical policy.

    The host must implement evaluate(candidate, split, seeds) using sealed trials, and supply
    actor.trials(parent) returning (parent_dir, development_row_paths). Validation results
    never enter the author packet.
    """
    from cap_harness.vericap.evolution import search

    if (
        set(actor.dev) & set(validation)
        or not validation
        or len(set(validation)) != len(validation)
    ):
        raise ValueError("independent validation layouts required")
    first = actor.initial()
    if first is None:
        from cap_harness.vericap.course import ballots

        decision = ballots({}, "initial", actor.dev)
        record("delivery", decision)
        return None, [], decision
    return search(
        first,
        evaluate,
        actor,
        actor.dev,
        validation,
        generations=generations,
        horizon=actor.max_steps,
        width=len(actor.lanes),
        record=record,
    )


def learn_on_panel(panel, actor, *, generations=2):
    """Use the registered parent, screen and holdout for an explicitly requested adaptive course."""
    from vericap_panel import immutable
    from vericap_release_panel import select, shortlist

    from cap_harness.vericap.evolution import search

    name = actor.task
    task = panel.tasks[name]
    if (
        task["panel"] not in ("source", "cross", "familiar")
        or actor.dev != screening_keys(task)
        or actor.max_steps != task["episode"]["max_steps"]
        or (panel.root / "confirmation.json").exists()
    ):
        raise ValueError("course outside registered development scope")

    parent = Proposal(
        "parent", "base", (panel.inputs / name / "parent.py").read_text(), "registered parent"
    )
    versions = []
    folder = panel.dev / name

    def evaluate(program, split, keys):
        if split == "development":
            if program.name != "parent":
                if not program.name.replace("-", "_").isidentifier():
                    raise ValueError("invalid proposal name")
                path = panel.root / "actors" / name / (program.name + ".py")
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    with path.open("x") as out:
                        out.write(program.code)
                if path.read_text() != program.code:
                    raise ValueError("registered proposal changed")
            versions.append(program.name)
        return panel.develop(name, program.name, split, keys)

    def record(phase, data):
        if phase == "finalists":
            if shortlist(panel, name, versions) != data:
                raise ValueError("registered and search finalists differ")
        else:
            label = f"generation-{data['generation']}" if phase == "generation" else phase
            immutable(folder / f"course-{label}.json", json.loads(json.dumps(data)))

    outcome = search(
        parent,
        evaluate,
        actor,
        actor.dev,
        task["validation"],
        horizon=actor.max_steps,
        generations=generations,
        width=len(actor.lanes),
        validate_incumbent=False,
        record=record,
    )
    if select(panel, name)[0] != outcome[2]["winner"]:
        raise ValueError("registered and search selections differ")
    return outcome
