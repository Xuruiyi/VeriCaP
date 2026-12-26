"""Inventory of unused v3 settings; no registration, ordering change or simulation."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from vericap_formal_variants import base_text, design, recipe
from vericap_formal_variants_audit import _static
from vericap_formal_variants_v3 import intervention, public_keys

from cap_harness.validation.evaluators.bddl_declarations import parse_bddl_text


def _components(key):
    suite, task, params = json.loads(key)
    return {
        (suite, task, axis, json.dumps(value, sort_keys=True)) for axis, value in params.items()
    }


def review(folder):
    """Distinguish full-key exclusions from overlap on individual components."""
    historical = public_keys()
    previous = set().union(*map(_components, historical))
    seen = set(historical)
    stages = {}
    for stage in ("5-validation", "5-initial", "5C-development-only"):
        counts = Counter()
        now = set()
        with (folder / (stage + "-checks.jsonl")).open() as source:
            for line in source:
                key = json.loads(line)["intervention"]
                if key in seen:
                    raise ValueError("previously used complete intervention")
                seen.add(key)
                parts = _components(key)
                counts["complete_key_new"] += 1
                counts["overlapping_components"] += bool(parts & previous)
                now.update(parts)
        stages[stage] = counts
        previous.update(now)
    counts, exclusions = Counter(), []
    with (folder / "options.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if row["status"] != "static_option":
                counts[row["status"]] += 1
                continue
            if row["intervention"] in seen:
                raise ValueError("duplicate alternate setting")
            seen.add(row["intervention"])
            if row["axis"] == "Task":
                initial = parse_bddl_text(base_text(row["index"])).init_predicates
                targets = row["transform"]["task_replacement"][2]
                already = [g for g in targets if tuple(g) in initial and g[0] != "turnon"]
                if already:
                    exclusions.append(dict(source=row["source"], already_satisfied=already))
                    continue
            counts[row["axis"]] += 1
    report = dict(
        stages=stages,
        options_after_initial_goal_review=counts,
        excluded_options=exclusions,
        qualification=dict(original=200, treatments=200, repeats_per_treatment=1),
    )
    with (folder / "overlap.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    return report


def alternatives(folder):
    prior = set(public_keys())
    for stage in ("5-validation", "5-initial", "5C-development-only"):
        with (folder / (stage + "-checks.jsonl")).open() as source:
            for line in source:
                row = json.loads(line)
                key = row["intervention"]
                if not row["compiled"] or key in prior:
                    raise ValueError("unverified or repeated source")
                prior.add(key)
    new, counts = set(), Counter()
    geometry = {}
    with (
        (folder / "cross-stage.jsonl").open() as refs,
        (folder / "options.jsonl").open("x") as stream,
        TemporaryDirectory(dir=folder) as tmp,
    ):
        originals = {}
        for line in refs:
            ref = json.loads(line)
            i, axis, level = ref["index"], ref["axis"], ref["level"]
            item = design(i, [axis], level)
            record = dict(source=ref["source"], index=i, axis=axis, level=level)
            try:
                item["transform"] = recipe(i, [axis], level, revision="v3")
                key = intervention(item)
                if key in prior or key in new:
                    record["status"] = "already_used"
                else:
                    if i not in originals:
                        _, originals[i] = _static(design(i, [], 1), Path(tmp), None, geometry)
                    evidence, _ = _static(item, Path(tmp), originals[i], geometry)
                    if not evidence["compiled"]:
                        raise ValueError(evidence["blocker"])
                    record.update(
                        status="static_option", transform=item["transform"], intervention=key
                    )
                    new.add(key)
            except KeyError as exc:
                if exc.args != (item["template"],):
                    raise
                record.update(status="no_extra_recipe")
            except ValueError as exc:
                record.update(status="not_qualified", reason=str(exc))
            counts[axis, record["status"]] += 1
            print(json.dumps(record), file=stream)
    if sum(counts.values()) != 200:
        raise ValueError("missing treatment")
    return {f"{a}/{k}": v for (a, k), v in counts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--review-only", action="store_true")
    args = parser.parse_args()
    if not args.review_only:
        print(alternatives(args.directory))
    print(review(args.directory))
