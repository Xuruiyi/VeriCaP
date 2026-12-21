"""Register the saved-state evaluation, without resetting environments or running policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from vericap_aspire_worker import Episode

from cap_harness.libero.registry import LiberoSuiteRegistry
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.vericap.programs.author_settings import author_settings

CONFIG = Path(__file__).resolve().parents[1] / "configs/vericap/program-evaluation.json"
SAVED_INDICES = tuple(range(5))


def external_panels(config):
    """Plan the external workloads without claiming that their snapshots already exist."""
    bench = config["cross_benchmark"]
    single = bench["robosuite_single"]
    casa = bench["robocasa365"]
    arms = config["cross_embodiment"]["paired_arms_on_robosuite_single"]
    panels = {
        "cross_benchmark": {
            "robosuite": single + bench["robosuite_dual"],
            "robocasa365": casa["atomic"] + casa["composite"],
        },
        "cross_engine": {"maniskill3": config["cross_engine"]["maniskill3"]},
        # Each alternate arm reuses the Panda layout indices, not another Panda rollout.
        "cross_embodiment": {f"robosuite/{arm}": single for arm in arms},
    }
    for sources in panels.values():
        for name, tasks in sources.items():
            if not tasks or len(tasks) != len(set(tasks)):
                raise ValueError(f"{name}: empty or repeated task")
    return panels


def build_plan(registry, config):
    spec = config["libero"]
    indices = config["saved_indices"]
    if (
        config["init_mode"] != "saved"
        or indices != list(SAVED_INDICES)
        or any(type(i) is not int for i in indices)
    ):
        raise ValueError("this evaluation requires saved indices 0 through 4")
    suites = {f"{s}_{d}": 10 for s in spec["suites"] for d in spec["active_suffixes"]}
    cross = spec["cross_task_suite"]
    suites[cross] = spec["cross_task_count"]
    groups = {}
    for suite, size in suites.items():
        tasks = registry.enumerate_tasks([suite])
        if len(tasks) != size or {x.task_id for x in tasks} != set(range(size)):
            raise ValueError(f"{suite}: task enumeration mismatch")
        for item in tasks:
            if item.suite_name != suite:
                raise ValueError("incorrect task suite")
            states = np.asarray(registry.get_init_states(item))
            if (
                states.ndim != 2
                or len(states) != item.init_state_count
                or len(states) <= max(indices)
            ):
                raise ValueError(f"{item.task_ref}: missing saved states")
            selected = states[indices]
            if not np.isfinite(selected).all() or len(np.unique(selected, axis=0)) != len(indices):
                raise ValueError(f"{item.task_ref}: nonfinite or duplicate saved states")
            episodes = []
            for idx in indices:
                # The current LIBERO adapter selects (seed - 1) % count in saved mode.
                ep = Episode(
                    item.task_id,
                    idx + 1,
                    suite=suite,
                    init_mode=config["init_mode"],
                    max_steps=spec["max_steps"],
                )
                episodes.append({"saved_index": idx, "episode": ep.identity()})
            ref = f"libero-pro:{item.task_ref}"
            try:
                common_declaration(ref)
            except ValueError as error:
                if "no registered common scoring declaration" not in str(error):
                    raise
                registered = False
            else:
                registered = True
            groups[ref] = dict(
                panel="cross_task" if suite == cross else "reliability",
                declaration_registered=registered,
                slots=episodes,
            )
    summary = {}
    for panel in ("reliability", "cross_task"):
        chosen = [g for g in groups.values() if g["panel"] == panel]
        summary[panel] = dict(
            tasks=len(chosen),
            slots=sum(len(g["slots"]) for g in chosen),
            registered_declarations=sum(g["declaration_registered"] for g in chosen),
        )
    external = external_panels(config)
    external_slots = {}
    for panel, sources in external.items():
        external_slots[panel] = [
            dict(source=source, task=name, saved_index=i)
            for source, names in sources.items()
            for name in names
            for i in indices
        ]
        summary[panel] = dict(
            tasks=sum(len(names) for names in sources.values()),
            slots=len(external_slots[panel]),
            state_check="pending",
        )
    return dict(
        author_settings=author_settings("v5-astra", qualification=True),
        summary=summary,
        planned_slots=sum(group["slots"] for group in summary.values()),
        external_panels=external,
        external_slots=external_slots,
        saved_indices=indices,
        deferred_suffixes=spec["deferred_suffixes"],
        groups=groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON file for the evaluator only")
    args = parser.parse_args()
    result = build_plan(LiberoSuiteRegistry(), json.loads(CONFIG.read_text()))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
