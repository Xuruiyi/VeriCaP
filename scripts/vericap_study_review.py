"""Read recorded factorial contrasts and scoped, independently authored skill trials."""

import argparse
from collections import defaultdict
from pathlib import Path

from vericap_adaptive import Adaptive
from vericap_aspire_author import read
from vericap_backtransfer import dependency_queue, development_history
from vericap_panel import immutable
from vericap_release_panel import select, shortlist

from cap_harness.vericap.learning import screening_keys, verdict
from cap_harness.vericap.skill_evidence import VERSIONS, compare_intervention, verify_action
from cap_harness.vericap.skill_review import review_scope


def pair_file(panel, name, variant, key):
    if key not in panel.tasks[name]["development"]:
        raise ValueError("mechanism contrast outside development")
    return panel.dev / name / variant / "development" / str(key) / "row.json"


def source_queue(panel):
    plan = read(panel.root / "transfer-plan.json")
    sources = plan["task_suffix"]
    history = {}
    for name, t in panel.tasks.items():
        if t["panel"] == "unfamiliar":
            continue
        files = [pair_file(panel, name, "parent", k) for k in screening_keys(t)]
        rows = [read(p) for p in files] if all(p.is_file() for p in files) else []
        if name in sources and (not files or len(rows) != len(files)):
            raise ValueError(f"missing source parent {name}")
        candidate = panel.dev / name / "transfer" / "policy.py" if name in sources else None
        history[name] = development_history(rows, library="historical", policy=candidate)
    queue = dependency_queue(history, {}, VERSIONS, version="study")
    shortlisted = {}
    for name in queue["retry"]:
        if panel.tasks[name]["panel"] == "source" and name in sources:
            selected = shortlist(panel, name, ["parent", "transfer"])
            if "transfer" in selected:
                shortlisted[name] = selected
    result = dict(history=history, queue=queue, validation=shortlisted, production=False)
    immutable(panel.root / "backtransfer-plan.json", result)
    return result


def contrast(panel, item, suffix):
    skill, phase, name, before, after = item
    keys = screening_keys(panel.tasks[name])
    edge = dict(
        skill=skill,
        phase=phase,
        task=name,
        version=VERSIONS[skill],
        tool="parallel_jaw",
        lineage=name,
        suffix=suffix[name],
    )
    paths = [
        dict(old=str(pair_file(panel, name, before, k)), new=str(pair_file(panel, name, after, k)))
        for k in keys
    ]
    measured = [
        compare_intervention(
            read(Path(p["old"])), read(Path(p["new"])), skill=skill, phase=phase, lineage=name
        )
        for p in paths
    ]
    return edge, dict(edge, keys=keys, pairs=paths), measured


def verifier(panel, environment):
    packet = panel.inputs / "verification.json"
    identity = read(packet)
    plan = read(panel.root / "p2-review-plan.json")
    task = plan["source_verification_task"]
    keys = plan["source_development_keys"]
    if (
        identity["task"] != task
        or identity["author"] != plan["independent_author"]
        or keys != panel.tasks[task]["development"][:5]
    ):
        raise ValueError("unregistered verification")
    drafts = []
    observations = []
    for number in range(1, plan["max_attempts"] + 1):
        files = [pair_file(panel, task, f"verifier{number}", k) for k in keys]
        if not any(p.exists() for p in files):
            break
        if observations and sum(w["verified"] for w in observations[-1]) >= 4:
            raise ValueError("first successful submission already seals verification")
        drafts.append([dict(new=str(f)) for f in files])
        observations.append(
            [
                verify_action(read(f), phase=identity["phase"], suffix=identity["suffix"])
                for f in files
            ]
        )
    if not drafts:
        raise ValueError("missing verifier")
    return dict(
        identity, packet=str(packet), environment=environment, keys=keys, drafts=drafts
    ), observations


def report(panel):
    root = panel.root
    plan = read(root / "transfer-plan.json")
    cfg = read(root / "p2-review-plan.json")
    env = dict(
        host=cfg["legacy_host"],
        perception=panel.plan["vendors"]["sam3"],
        controller="JOINT_POSITION",
        scorer=panel.plan["evidence"],
        tcp="legacy",
    )
    if env["scorer"] == "common-ten-v2":
        env["scorer"] = "vericap-common-ten-v2"
    verification, actions = verifier(panel, env)
    studies = defaultdict(list)
    effects = []
    for key in ("contexts", "supporting"):
        for item in plan[key]:
            edge, trial, measured = contrast(panel, item, plan["task_suffix"])
            effects.append(dict(kind=key, contrast=item, measurements=measured))
            if key == "contexts":
                studies[item[0] + ":" + item[1]].append((edge, trial))
    assessments = {}
    current = {
        **env,
        "host": panel.verify_runtime(),
        "tcp": panel.plan["runtime"]["environment"]["CAP_HARNESS_TOOL_PROFILE"],
    }
    active_checks = {}
    for label, items in studies.items():
        scope = {k: items[0][0][k] for k in ("skill", "version", "phase", "tool")}
        scope.update(author="prior-source", edges=[e for e, _ in items])
        request = dict(scope=scope, environment=env, studies=[t for _, t in items])
        if label == "route_joint:entry":
            request["verifier"] = verification
        assessments[label] = review_scope(request, env)
        active_checks[label] = review_scope(request, current)
    valid = {}
    for name in read(root / "backtransfer-plan.json")["validation"]:
        selected, receipt = select(panel, name)
        pairs = []
        for k in panel.tasks[name]["validation"]:
            a, b = [
                read(panel.dev / name / v / "validation" / str(k) / "row.json")
                for v in ("parent", "transfer")
            ]
            pairs.append(dict(key=k, before=verdict(a), after=verdict(b)))
        valid[name] = dict(selected=selected, votes=receipt["validation"], pairs=pairs)
    return dict(
        interventions=effects,
        verifier=actions,
        historical_scope=assessments,
        gate=active_checks,
        observed_environment=env,
        candidate_environment=current,
        validation=valid,
        production_changes=[],
        mode="research-only",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("queue", "report"))
    args = ap.parse_args()
    panel = Adaptive(args.root)
    if (panel.root / "confirmation.json").exists():
        raise ValueError("closed study")
    if args.phase == "queue":
        print(source_queue(panel)["validation"])
    else:
        result = report(panel)
        immutable(panel.root / "transfer-results.json", result)
        print({k: v["status"] for k, v in result["gate"].items()})
