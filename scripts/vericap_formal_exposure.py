"""Extend the R5 exposure inventory, retaining rejected pairs and layout lineage."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from vericap_intervention_history import history
from vericap_platform_exposure import collect, prior_locks
from vericap_program_pilot import DEFAULT_BASE as BASE
from vericap_program_pilot import read

from cap_harness.vericap.programs.exposure_index import (
    build_exposure_index,
    check_directory_coverage,
)

R14 = Path("results/vericap-stage5-r14")
FIELDS = ("transforms", "shift", "distractor_shift", "tint", "tint_object", "camera_dx_m",
          "scale_object", "scale_body", "scale_joint", "scale_factor", "scale_xyz", "replace_object", "extra_protections",
          "task_change", "receiver_switch", "paraphrase", "active_target_object", "reference_item", "required_order")


def complete_rejected_pairs(records, unavailable):
    for item in unavailable:
        base = item.get("paired_with", item["case"])
        match = [r for r in records if r["batch"] == "r14_val_b4" and r["case"] == base]
        if (len(match) != 1 or match[0]["source_status"] != "rejected_reset"
                or match[0]["seed"] != item["episode"]["seed"] or item["author_calls"] != 0):
            raise ValueError("unbound rejected B4 pair")
        parent = match[0]
        parent.update(condition=item["condition"], axes=item["axes"], outcome=item["status"])
        if "paired_with" in item:
            if any(r["batch"] == "r14_val_b4" and r["case"] == item["case"] for r in records):
                raise ValueError("rejected pair already recorded")
            records.append(dict(parent, case=item["case"], planner="v5", paired_with=base,
                                source_status="paired_rejected_reset", additional_resets=0))


def annotate(records, base):
    plans = {}
    stages = {}
    for record in records:
        batch = record["batch"]
        if batch.startswith("lock:") or not record.get("case"):
            continue
        folder = base / batch
        if batch not in plans:
            file = folder / "plan.json"
            plan = read(file) if file.is_file() else {}
            if not plan and (folder/"registration.json").is_file():
                declared = read(folder/"registration.json")
                if isinstance(declared, dict) and declared.get("observation_only") is True:
                    plan = dict(stage="observation_only", rows=[declared["row"]])
            rows = plan.get("rows", [])
            stages[batch] = plan.get("stage")
            plans[batch] = {(r.get("case"), r.get("slot", 0), (r.get("episode") or {}).get("seed")): r
                            for r in rows if isinstance(r, dict)}
        key = (record["case"], record.get("slot", 0), record.get("seed"))
        row = plans[batch].get(key)
        if not row:
            continue
        if stages[batch] == "static-contact-analysis" and (folder / "contacts.json").is_file():
            record.update(source_status="static_contact_reset", exposure_class="actual_exposure",
                          outcome="diagnostic_only", controls=0)
        if stages[batch] == "5-channel-probe" and (folder / "probe.json").is_file():
            receipt = read(folder / "probe.json")
            if receipt.get("verified") is True and receipt.get("submitted") == 3:
                record.update(source_status="channel_probe", exposure_class="actual_exposure",
                              outcome="diagnostic_only", controls=receipt["hold_steps"])
        variant = row.get("variant_v5") or {}
        if "paired_with" in row:
            record["paired_with"] = row["paired_with"]
        record["target"] = [record.get("suite"), record.get("task_id"), row.get("template"),
                            row.get("instruction") or record.get("instruction")]
        record["intervention"] = {k: variant[k] for k in FIELDS if k in variant} if variant else None
        record["asset_definition"] = variant.get("bddl_sha256")
        name = row.get("reset_check") or row["case"]
        check = folder / "check" / name / f"{row.get('slot', 0):04d}" / "initial.json"
        if stages[batch] == "observation_only":
            check = folder / name / f"{row.get('slot', 0):04d}" / "before.json"
        if check.is_file():
            evidence = read(check)
            state = evidence.get("state", evidence)
            if state.get("seed") is not None and state["seed"] != record["seed"]:
                raise ValueError(f"misbound preflight {check}")
            record["lineage"] = {"path": str(check.relative_to(base)),
                                 "sampled_qpos": state.get("placement", {}).get("sampled_qpos"),
                                 "stable_qpos": state.get("qpos")}
            if batch == "r14_initial_130" and (
                not record["lineage"]["sampled_qpos"] or not record["lineage"]["stable_qpos"]
                or evidence["digest"] != row["expected_initial"] or evidence["valid"] is not True
            ):
                raise ValueError("missing R14 initial evidence")


def include_archive(index, archive):
    """The live SSD and the archive share a single experiment namespace."""
    archive = archive.resolve(strict=True)
    current = Path(index["base_dir"]).resolve()
    if current in archive.parents or archive in current.parents or archive == current:
        raise ValueError("nested exposure trees")
    if not archive.is_dir():
        raise ValueError("invalid archive")
    if not any(archive.iterdir()):
        return
    other = build_exposure_index(archive)
    coverage = check_directory_coverage(archive, other)
    if not coverage["complete"] or not coverage["may_claim_unseen"]:
        raise ValueError(f"incomplete archive: {coverage}")
    existing = {r["batch"] for r in index["records"]}
    if existing.intersection(r["batch"] for r in other["records"]):
        raise ValueError("ambiguous duplicate batch name across disks")
    annotate(other["records"], archive)
    for item in other["records"]:
        item["evidence_root"] = str(archive)
    index.setdefault("archive_coverage", {})[str(archive)] = coverage
    index["records"].extend(other["records"])
    index["batches_indexed"] += other["batches_indexed"]


def supplement_platforms(index):
    """A batch name containing 'kitchen' need not denote the mobile benchmark."""
    for record in index["records"]:
        if str(record.get("suite")).startswith("libero_"):
            record["platform"] = "libero_mujoco"
    index["by_platform"] = dict(Counter(r["platform"] for r in index["records"]))
    index["platform_exclusions"] = collect(index)
    index["interventions"] = history(index)
    return index


def build(archives=()):
    locks = prior_locks() + tuple(sorted(R14.glob("lock_*prod.json")))
    before = {f.name for f in BASE.iterdir()}
    index = build_exposure_index(BASE, extra_locks=locks)
    # Concurrent, separately registered work may have created another root.
    # Include such roots once, then check the complete directory tree again.
    delta = frozenset(f.name for f in BASE.iterdir() if f.name not in before)
    if delta:
        supplement = build_exposure_index(BASE, only_roots=delta)
        for field in ("skipped_dirs", "metadata_dirs", "loose_files"):
            index[field] = sorted(set(index[field]) | set(supplement[field]))
        index["records"] = [r for r in index["records"] if r["batch"].split("/")[0] not in delta]
        index["records"].extend(supplement["records"])
        index.update(skipped_dirs_count=len(index["skipped_dirs"]), metadata_dirs_count=len(index["metadata_dirs"]),
                     batches_indexed=len({r["batch"] for r in index["records"]
                                          if not r["batch"].startswith("lock:") and r["batch"] not in index["metadata_dirs"]}))
    coverage = check_directory_coverage(BASE, index, extra_locks=locks)
    if index["skipped_dirs"] or not coverage["complete"] or not coverage["may_claim_unseen"]:
        raise ValueError(f"uncovered exposures: {coverage}")
    records = index["records"]
    prior = read(R14 / "exposure_r14_v21_r5.json")["records"]

    def inventory(items):
        return Counter((r["batch"], r.get("case"), r.get("slot"), r.get("seed")) for r in items)

    missing = inventory(prior) - inventory(records)
    if missing:
        raise ValueError(f"lost R5 inputs: {list(missing)[:3]}")
    complete_rejected_pairs(records, read(R14 / "validation_b4_summary.json")["unavailable"])
    annotate(records, BASE)
    for archive in archives:
        include_archive(index, archive)
    initial = [r for r in records if r["batch"] == "r14_initial_130"]
    admitted = [r for r in initial if "target" in r]
    if (len(initial) != 122 or len(admitted) != 120 or len({r["initial_state_sha256"] for r in admitted}) != 100
            or sum(bool(r.get("paired_with")) for r in admitted) != 20
            or {r["initial_state_sha256"] for r in admitted}
            != {r["initial"] for r in read(BASE / "r14_initial_130/preflight.json")}):
        raise ValueError("unreconciled R14 preflight identities")
    for name, field in (("by_outcome", "outcome"), ("by_platform", "platform"),
                        ("by_exposure_class", "exposure_class"), ("by_family", "action_family")):
        index[name] = dict(Counter(r[field] for r in records))
    index["top_planners"] = dict(Counter(str(r.get("planner")) for r in records).most_common(12))
    index["reserved_ranges"] = read(Path("results/vericap-formal/startup/allocations.json"))["reservations"]
    index["unique_initial_states"] = len({r["initial_state_sha256"] for r in records if r.get("initial_state_sha256")})
    index["unique_suite_task_seeds"] = len({(r.get("suite"), r.get("task_id"), r["seed"])
                                             for r in records if r.get("seed") is not None})
    index.update(total_records=len(records), prior_records=len(prior), coverage=coverage,
                 with_lineage=sum(bool((r.get("lineage") or {}).get("sampled_qpos")) for r in records),
                 prior_missing=0, r14_admitted=len(admitted), r14_failed_resets=2,
                 r14_position_controls=sum(r["batch"] == "r14_initial_130/position-controls" for r in records))
    return supplement_platforms(index)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--archive", type=Path, action="append", default=[])
    args = cli.parse_args()
    path = args.output
    data = build(args.archive)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
    print({k: v for k, v in data.items()
           if k not in {"records", "metadata_dirs", "top_planners", "platform_exclusions", "interventions"}})
    print(data["platform_exclusions"]["families"])
    print("Intervention keys", len(data["interventions"]["keys"]), data["interventions"]["unknown"])
