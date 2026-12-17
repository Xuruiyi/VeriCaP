"""Register and assess the Stage 4 short-task development gate."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.release import load_receipt, read_json
from vericap_stage2a_patch import bind_version
from vericap_stage2b import rollout
from vericap_stage3_panel import PANEL, family_inputs
from vericap_stage3_report import data, matched, six_cells

GATE_SEEDS = (451, 452)
ARMS = ("A", "C", "force_second")


def specification(phase):
    if phase == "gate":
        return [(family, arm, GATE_SEEDS) for family in PANEL for arm in ARMS]
    return [(PANEL[index], arm, (441,)) for index, arm in (
        (2, "A"), (3, "force_second"), (4, "A"), (5, "A"), (5, "force_second"),
        (6, "A"), (7, "force_second"), (8, "A"), (10, "A"), (11, "A"),
    )]


def execute(root, family, arm, seeds, commit):
    if arm == "force_second":
        family = replace(family, contacts=family.contacts[::-1])
    source, audit = family_inputs(family, None)
    audit_path = (root / "audit-inputs" / f"{family.lineage}.json").resolve()
    manifest = {"version": "stage4-contact-development", "execution_profile": "stage4",
                "contact_arm": "A" if arm == "force_second" else arm,
                "contact_audit_file": str(audit_path)}
    runs = rollout(root / "runs", family.case, "natural", arm, manifest, seeds, 1, commit, source=source)
    return [str(run) for run in runs]


def summary(specs, completed, protection_probes=()):
    rows = {}
    for family, arm, seeds in specs:
        block = {seed: {} for seed in seeds}
        for path in completed.get(f"{family.lineage}:{arm}", {}).get("runs", ()):
            run = Path(path)
            seed = read_json(run / "run.json")["seed"]
            block[seed] = data(run)
        for seed, receipt in block.items():
            rows[family.lineage, seed, arm] = receipt

    modes, baseline = defaultdict(list), defaultdict(list)
    for family, arm, seeds in specs:
        for seed in seeds:
            row = rows[family.lineage, seed, arm]
            if arm == "C":
                baseline[family.lineage].append(row.get("protocol") is True)
            else:
                mode = family.contacts[arm == "force_second"]
                modes[mode].append(None if row.get("protocol") is None else
                                   row.get("mode") == mode and row["protocol"] is True)
    modes = {mode: {"success": ends.count(True), "registered": len(ends),
                    "unlabelled": ends.count(None)} for mode, ends in modes.items()}
    all_rows = list(rows.values())
    terminal = six_cells(all_rows, "protocol", "online")
    protection = six_cells([*(row for row in all_rows if row.get("protection_required")), *protection_probes],
                           "protected", "online_protected")
    kept, displaced = protection["positive"], protection["negative"]
    protection_passed = (sum(kept.values()) > 0 and sum(displaced.values()) > 0
                         and protection["label_unavailable"] == 0
                         and kept["true"] / sum(kept.values()) >= .90
                         and displaced["false"] == sum(displaced.values()))
    positive, negative = terminal["positive"], terminal["negative"]
    total_baseline = sum(map(len, baseline.values()))
    ok_baseline = sum(map(sum, baseline.values()))
    nonzero = sum(any(group) for group in baseline.values())
    fpr = negative["true"] / sum(negative.values()) if sum(negative.values()) else None
    fnr = 1 - positive["true"] / sum(positive.values()) if sum(positive.values()) else None
    known = sum(row.get("protocol") is not None for row in all_rows)
    distinct = defaultdict(set)
    for (lineage, _, arm), row in rows.items():
        if arm == "C" and row.get("layout") is not None:
            distinct[lineage].add(tuple(row["layout"]))
    independent_layouts = sum(len(layouts) for layouts in distinct.values())
    common_prefix = sum(matched(row, rows.get((lineage, seed, "C"))) for (lineage, seed, arm), row in rows.items()
                        if arm != "C" and (lineage, seed, "C") in rows)
    impossible = [mode for mode, x in modes.items() if 2 * (x["success"] + x["unlabelled"]) < x["registered"]]
    return {
        "registered": len(rows), "independently_labelled": known,
        "modes_below_gate_even_if_all_remaining_succeed": impossible,
        "common_prefix_verified": common_prefix, "modes": modes,
        "independent_layouts": independent_layouts,
        "baseline_C": {"success": ok_baseline, "registered": total_baseline, "nonzero_lineages": nonzero},
        "terminal": terminal, "false_positive_rate": fpr, "positive_not_verified_rate": fnr,
        "protection": protection,
        "short_gate_passed": (known == len(rows) and common_prefix == 48 and independent_layouts == 24
                              and len(modes) == 5 and protection_passed
                              and all(x["success"] * 2 >= x["registered"] for x in modes.values())
                              and total_baseline == 24 and ok_baseline >= 16 and nonzero >= 10
                              and fpr is not None and fpr <= .05 and fnr is not None and fnr <= .15),
        "rows": [{"lineage": key[0], "seed": key[1], "arm": key[2], "mode": row.get("mode"),
                  "protocol": row.get("protocol"), "online": row.get("online"), "stop": row.get("stop"),
                  "failure": row.get("failure"), "path": row.get("path")} for key, row in rows.items()],
    }


def run_blocks(root, groups, jobs, commit, completed):
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(execute, root, f, a, s, commit): f"{f.lineage}:{a}" for f, a, s in groups}
        for future in as_completed(futures):
            key = futures[future]
            try:
                completed[key] = {"runs": future.result()}
            except Exception as exc:
                completed[key] = {"error": str(exc)}
            atomic_json(root / "completed-blocks.json", completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("pilot", "gate"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--protection-run", type=Path, action="append", default=[])
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    commit = bind_version(root)
    specs = specification(args.phase)
    first = [group for group in specs if args.phase == "gate" and group[1] == "A"
             and group[0].contacts[0] in {"handle", "edge"}]
    rest = [group for group in specs if group not in first]
    registration = {
        "phase": args.phase, "futility_rule": "Stop if even every outstanding run succeeding cannot pass a modality.",
        "protection_runs": [str(run.resolve()) for run in args.protection_run],
        "blocks": [{"lineage": f.lineage, "scope": f.case.scope, "arm": a, "seeds": list(s),
                    "wave": 1 if (f, a, s) in first else 2} for f, a, s in specs],
    }
    plan = root / "registration.json"
    if plan.exists() and read_json(plan) != registration:
        parser.error("development registration differs from the existing run")
    atomic_json(plan, registration)
    (root / "audit-inputs").mkdir(exist_ok=True)
    for family, _, _ in specs:
        _, audit = family_inputs(family, None)
        atomic_json(root / "audit-inputs" / f"{family.lineage}.json", audit)
    completed = {}
    run_blocks(root, first, args.jobs, commit, completed)
    interim = summary(specs, completed)
    if not interim["modes_below_gate_even_if_all_remaining_succeed"]:
        run_blocks(root, rest, args.jobs, commit, completed)
    else:
        for family, arm, _ in rest:
            completed[f"{family.lineage}:{arm}"] = {"not_run": "modality_futility"}
        atomic_json(root / "completed-blocks.json", completed)
    probes = []
    for path in args.protection_run:
        if read_json(path / "source/provenance.json")["harness_git"]["commit"] != commit:
            parser.error("protection evidence needs the registered execution version")
        probe = load_receipt(path)
        audit = probe["audit"]
        probes.append({"protected": audit.get("episode_protected", audit.get("protected")),
                       "online_protected": probe.get("episode_protected")})
    if len(set(registration["protection_runs"])) != len(probes):
        parser.error("duplicate protection receipt")
    atomic_json(root / "summary.json", summary(specs, completed, probes))


if __name__ == "__main__":
    main()
