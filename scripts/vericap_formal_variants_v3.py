"""Unseeded R15 development assignments. No access to sealed allocations or scores."""

from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

from vericap_formal_variants import AXES, PAIRS, base_text, design, recipe, schedule, transform
from vericap_intervention_history import identity

from cap_harness.vericap.programs.expansion import (
    ORIGINAL_LAYOUTS,
    QUALIFICATION_TOTAL,
    REPEATS,
    RULE_SLOTS,
    TREATMENTS,
)

PUBLIC = Path(__file__).resolve().parents[1] / "results/vericap-formal/release/public-keys-v2.json"


def public_keys(path=PUBLIC):
    library = json.loads(path.read_text())
    if not library.get("keys") or library.get("unknown") != {}:
        raise ValueError("absent or incomplete intervention history")
    return frozenset(library["keys"])


def intervention(item):
    if not item["axes"]:
        return None
    _, meta = transform(base_text(item["index"]), item)
    key = identity(item["suite"], item["task_id"], item["axes"], meta)
    if key is None:
        raise ValueError("intervention is missing an effective parameter")
    return key


def _small(stage, excluded):
    """Assign both panels before any layout is generated. Never replace a signed row."""
    rows = []

    def add(i, axes, level, block, pair=False):
        for candidate in (level, 3 - level):
            item = design(i, axes, candidate)
            setting = intervention(item)
            if setting not in excluded:
                break
        else:
            raise ValueError(f"both levels already used for {stage} {i} {axes}")
        if setting is not None:
            excluded.add(setting)
        group = ("Original", "Single", "Combination")[len(axes)]
        rule = pair or axes in (["Task"], ["Semantic"])
        key = f"{group}_{len(rows):02d}"
        rows.append(
            dict(
                item,
                key=key,
                group=group,
                model="v5-astra",
                rule_control="v5" if rule else None,
                block=block,
            )
        )

    if stage == "5-validation":
        # Even ranks provide five originals per suite. Odd ranks each take one
        # axis. All forty templates are present before drawing combinations.
        for j in range(5):
            for suite in range(4):
                i = 10 * suite + 2 * j
                add(i, [], 1, j)
                add(i + 1, [AXES[(4, 1, 2, 3, 0)[j]]], 1 + (suite + j) % 2, j)
            for k in (2 * j, 2 * j + 1):
                add(10 * ((k + 1) % 4) + k, list(PAIRS[k]), 1 + k % 2, j, pair=k in (2, 7))
    elif stage == "5-initial":
        # Each block sees ten ranks split 3/3/2/2 across suites. Each single
        # axis occurs twice per block and twice per suite.
        for block in range(4):
            templates = [10 * ((block - r) % 4) + r for r in range(10)]
            for i in templates:
                add(i, [], 1, block)
            for r, i in enumerate(templates):
                add(i, [AXES[(r + 3) % 5]], 1 + (r // 5 + block) % 2, block)
            for j, r in enumerate((0, 2, 3, 6, 9)):
                add(
                    templates[r],
                    list(PAIRS[5 * (block % 2) + j]),
                    1 + block // 2,
                    block,
                    pair=j == block,
                )
    else:
        raise ValueError("invalid pre-expansion stage")
    return rows


def check_small(stage, rows):
    diagnostic = stage == "5-validation"
    if not diagnostic and stage != "5-initial":
        raise ValueError("invalid stage")
    factor = 1 if diagnostic else 2
    groups = [
        [r for r in rows if r["group"] == group] for group in ("Original", "Single", "Combination")
    ]
    originals, singles, combos = groups
    if (
        len(rows) != 50 * factor
        or len({r["key"] for r in rows}) != len(rows)
        or [len(g) for g in groups] != [20 * factor, 20 * factor, 10 * factor]
        or any(len({r["template"] for r in g}) != len(g) for g in groups)
        or len({r["template"] for r in originals + singles}) != 40
        or any(
            sorted(Counter(r["suite"] for r in g).values()) != [5 * factor] * 4 for g in groups[:2]
        )
        or sorted(Counter(r["suite"] for r in combos).values())
        != ([2, 2, 3, 3] if diagnostic else [5] * 4)
        or Counter(tuple(r["axes"]) for r in combos) != dict.fromkeys(combinations(AXES, 2), factor)
        or Counter(r["axes"][0] for r in singles) != dict.fromkeys(AXES, 4 * factor)
        or any(
            bool(r["rule_control"]) != (r["axes"] in (["Semantic"], ["Task"]))
            for r in originals + singles
        )
        or sum(bool(r["rule_control"]) for r in combos) != 2 * factor
    ):
        raise ValueError("incomplete or unbalanced LIBERO strata")
    if not diagnostic:
        for block in range(4):
            selected = [r for r in rows if r["block"] == block]
            if (
                Counter(r["group"] for r in selected)
                != {"Original": 10, "Single": 10, "Combination": 5}
                or Counter(r["axes"][0] for r in selected if len(r["axes"]) == 1)
                != dict.fromkeys(AXES, 2)
                or sum(bool(r["rule_control"]) for r in selected) != 5
            ):
                raise ValueError("invalid initial block")


@lru_cache(maxsize=1)
def _expansion_pairs():
    # Preserve all v3 exclusions when compiling the unchanged early panels.
    return frozenset(
        intervention(design(4 * j + b, PAIRS[(j + b) % 10], 1 + j % 2))
        for b in range(4) for j in range(10)
    )


def early_panels(history):
    """Return validation and initial model rows, with same-input rule markers."""
    if not history:
        raise ValueError("missing intervention history")
    excluded = set(history) | _expansion_pairs()
    panels = {}
    for stage in ("5-validation", "5-initial"):
        panels[stage] = _small(stage, excluded)
        check_small(stage, panels[stage])
    return panels


def _dose(r):
    return r["index"], tuple(r["axes"]), r["level"]


def _prior(history, panels):
    prior = set(history)
    for stage in ("5-validation", "5-initial"):
        check_small(stage, panels[stage])
        for row in panels[stage]:
            key = intervention(row)
            if key is not None:
                if key in prior:
                    raise ValueError(f"previously used early intervention {stage} {row['key']}")
                prior.add(key)
    return prior


def expansion(history, panels):
    """Keep v2 parameters unless they conflict. One registered dose per template and axis."""
    banned = _prior(history, panels)
    rows = schedule("5C")
    seen = set()
    for row in rows:
        if row["arm"] == "rule" or not row["axes"]:
            continue
        key = intervention(row)
        if key in banned:
            i, axes, level = _dose(row)
            row["transform"] = recipe(i, axes, level, revision="v3")
            key = intervention(row)
        if key in banned or key in seen:
            raise ValueError(f"old or repeated expansion intervention {row['key']}")
        seen.add(key)
    if len(seen) != TREATMENTS + RULE_SLOTS:
        raise ValueError("wrong expansion denominator")
    return rows


def qualification(expanded):
    """Each registered single-axis 5C dose gets one new layout slot."""
    doses = {_dose(r): r for r in expanded if r["arm"] == "model" and len(r["axes"]) == 1}
    if len(doses) != TREATMENTS:
        raise ValueError("missing or duplicated expansion treatment")
    rows = schedule("6")
    for row in rows:
        if row["axes"]:
            source = doses[_dose(row)]
            row["transform"] = source["transform"]
            row["repeat_of"] = source["slot"]
    return rows


def repeat_inventory(history, panels, expanded, qualifier):
    """Check all references against the exact source of each registered treatment."""
    prior = _prior(history, panels)
    anchors = {r["slot"]: r for r in expanded if r["arm"] == "model" and len(r["axes"]) == 1}
    if (
        len(anchors) != TREATMENTS
        or Counter((r["index"], r["axes"][0]) for r in anchors.values())
        != {(i, axis): 1 for i in range(40) for axis in AXES}
        or len(qualifier) != QUALIFICATION_TOTAL
        or len({r["slot"] for r in qualifier}) != QUALIFICATION_TOTAL
        or Counter(_dose(r) for r in qualifier)
        != (Counter((i, (), 1 + (wave + i) % 2) for i in range(40) for wave in range(ORIGINAL_LAYOUTS))
            | {_dose(r): REPEATS for r in anchors.values()})
    ):
        raise ValueError("changed stage-six treatment denominators")
    used = {}
    for row in qualifier:
        if not row["axes"]:
            if "repeat_of" in row:
                raise ValueError("original layout is not a treatment")
            continue
        ref = row.get("repeat_of")
        source = anchors.get(ref)
        if (
            not source
            or _dose(source) != _dose(row)
            or any(row[k] != source[k] for k in ("suite", "task_id", "template", "transform"))
        ):
            raise ValueError("unbound or changing qualification treatment")
        if ref not in used:
            key = intervention(source)
            if key in prior:
                raise ValueError("a historical setting cannot be registered as a repeat")
            prior.add(key)
            used[ref] = dict(
                index=row["index"],
                axis=row["axes"][0],
                level=row["level"],
                source=ref,
                intervention=key,
                repeats=[],
            )
        used[ref]["repeats"].append(row["slot"])
    if len(used) != TREATMENTS or any(len(r["repeats"]) != REPEATS for r in used.values()):
        raise ValueError("incomplete repeat inventory")
    return used


def audit_panels(panels, history, out):
    """Compile distinct substitutes and check complete combinations across stages."""
    from tempfile import TemporaryDirectory

    from vericap_formal_variants_audit import _static

    out.mkdir(parents=True, exist_ok=False)
    prior = set(history)
    summary = {"old_keys": len(prior), "resets": 0, "authors": 0, "stages": {}}
    geometry = {}
    with TemporaryDirectory(dir=out) as tmp:
        original = {}
        for stage, rows in panels.items():
            single, seen, failures = Counter(), set(), []
            with (
                (out / f"{stage}.jsonl").open("x") as data,
                (out / f"{stage}-checks.jsonl").open("x") as checks,
            ):
                for n, row in enumerate(rows):
                    if "seed" in row:
                        raise ValueError("unexpected allocation")
                    print(json.dumps(row), file=data)
                    if row.get("arm") == "rule":
                        continue
                    i = row["index"]
                    k = intervention(row)
                    if not k:
                        continue
                    if k in prior:
                        failures.append(dict(key=row["key"], issue="old_setting"))
                    if k in seen:
                        if stage != "6-qualification":
                            failures.append(dict(key=row["key"], issue="duplicate"))
                        continue
                    seen.add(k)
                    if len(row["axes"]) == 1:
                        single[row["axes"][0]] += 1
                    if i not in original:
                        _, original[i] = _static(design(i, [], 1), Path(tmp), None, geometry)
                    result, _ = _static(
                        dict(row, key=f"check_{stage}_{n}"), Path(tmp), original[i], geometry
                    )
                    if result["blocker"]:
                        failures.append(dict(key=row["key"], issue=result["blocker"]))
                    print(json.dumps(dict(result, key=row["key"], intervention=k)), file=checks)
            summary["stages"][stage] = dict(
                model_rows=sum(r.get("arm") != "rule" for r in rows),
                paired=sum(bool(r.get("rule_control")) or r.get("arm") == "rule" for r in rows),
                distinct_interventions=len(seen),
                singles=single,
                failures=failures,
            )
            prior.update(seen)
    with (out / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    return summary


def build(out, history):
    """Write public substitutes only. A signed host must bind layouts independently."""
    from vericap_expansion import registration

    panels = early_panels(history)
    expanded = expansion(history, panels)
    registration(
        expanded, version="v3", accepted_version="v3", candidate="demo", accepted_candidate="demo"
    )
    six = qualification(expanded)
    repeats = repeat_inventory(history, panels, expanded, six)
    summary = audit_panels({**panels, "5C-development-only": expanded}, history, out)
    for filename, items in [("6-qualification", six), ("cross-stage", repeats.values())]:
        with (out / f"{filename}.jsonl").open("x") as f:
            for row in items:
                print(json.dumps(row), file=f)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--public-keys", type=Path, default=PUBLIC)
    args = parser.parse_args()
    report = build(args.output, public_keys(args.public_keys))
    print(report)
    if any(group["failures"] for group in report["stages"].values()):
        raise SystemExit(1)
