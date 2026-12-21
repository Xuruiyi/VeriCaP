"""Stage 5 R6 development diagnostics. No saved reset, model fallback or replacement."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import shutil
import sys

from vericap_program_pilot import BASE, development_lane, run, snapshot
from vericap_round5 import inspect

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.programs.recovery_audit import compute_snapshot_digest

DRAWER = (
    "lower_close_0_open",
    "lower_close_0_restricted_rule",
    "lower_close_1_open",
    "lower_close_1_restricted_rule",
)
GROUPS = {
    "drawer": [("supp5_transfer", DRAWER), ("supp5_floor", DRAWER[2:])],
    "retention": [("supp5_transfer", DRAWER[2:]), ("supp5_floor", DRAWER[2:])],
    "staged": [("supp5_transfer", DRAWER[:2])],
    "fresh": [("supp5_transfer", DRAWER[:2])],
    "oven": [
        (
            "r5_sweep",
            (
                "oven_0_open",
                "oven_0_restricted_rule",
                "oven_1_open",
                "oven_1_restricted_rule",
                "oven",
                "oven__Task",
            ),
        )
    ],
    "mixed": [
        (
            "r5_reg_a",
            (
                "bowl_between",
                "bowl_between__Environment",
                "bowl_between__Task",
                "cheese_bowl__Object",
                "cheese_bowl__Task",
                "lower_close__Task",
                "soup_cheese__on",
                "soup_cheese__off",
                "mug_pudding",
                "mug_pudding__Task",
            ),
        )
    ],
    "reference": [
        ("supp5_release", ("bowl_next_plate_1_open",)),
        ("supp5_transfer", ("bowl_between_0_restricted_rule",)),
    ],
}


def register(name, group):
    if not name.startswith("r6_") or not name.isidentifier() or group not in GROUPS:
        raise ValueError("use a new R6 diagnostics directory")
    out = BASE / name
    out.mkdir()
    (out / "scenes").mkdir()
    rows = []
    for src, cases in GROUPS[group]:
        old = BASE / src
        plan = json.loads((old / "plan.json").read_text())
        by_case = {r["case"]: r for r in plan["rows"]}
        dest = out / "dev-declarations.json"
        if dest.exists() and dest.read_bytes() != (old / dest.name).read_bytes():
            raise ValueError("inconsistent declarations")
        shutil.copyfile(old / dest.name, dest)
        for case in cases:
            row = deepcopy(by_case[case])
            if row["episode"]["init_mode"] != "seeded" or row["planner"].partition("+")[0] != "v5":
                raise ValueError("expected procedural rule regression")
            row.pop("paired_with", None)
            row.update(
                case=src + "_" + case,
                source_batch=src,
                source_case=case,
                keyframes=True,
                arm="rule_regression",
            )
            if "variant_v5" in row:
                rel = row["variant_v5"]["bddl_relpath"]
                shutil.copyfile(old / rel, out / rel)
            if group == "fresh":
                row.pop("expected_initial", None)
                row["episode"]["seed"] = 69700804
            rows.append(row)
    snapshot(out)
    plan = dict(
        version=name,
        group=group,
        phase="dev",
        jobs=min(8, len(rows)),
        devices="OSMesa CPU",
        planner="v5",
        author="rule",
        model_limit=0,
        max_model_attempts=0,
        identity_version=3,
        argv=sys.argv,
        rows=rows,
        snapshot_sha256=compute_snapshot_digest(out / "code"),
        dev_declarations_sha256=json.loads(dest.read_text())["bundle_sha256"],
    )
    if group == "fresh":
        atomic_json(out / "design.json", plan)
        with development_lane(), ProcessPoolExecutor(2) as pool:
            results = list(pool.map(inspect, rows, [out] * len(rows)))
        if len({v["digest"] for v in results}) != 1 or not all(
            v["spatial"]["valid"] for v in results
        ):
            raise ValueError("unpaired or invalid reset")
        for r, v in zip(rows, results, strict=True):
            r["expected_initial"] = v["digest"]
    atomic_json(out / "plan.json", plan)
    return out, plan


if __name__ == "__main__":
    folder, plan = register(*sys.argv[1:])
    sys.exit(run(folder, plan, plan["jobs"]))
