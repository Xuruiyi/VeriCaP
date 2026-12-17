"""Assemble development receipts and manage frozen simulation releases."""

from argparse import ArgumentParser
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json

from .calibration import calibrate, calibration_support
from .evidence import DAG_PROTOCOL, Requirement, choose_mode, paired_statistics
from .release import STRATEGIES, Manifest, ReleaseStore, load_receipt, matching_pairs, read_json


def native_divergence(old: dict, new: dict) -> dict:
    def issued(receipt: dict) -> list | None:
        path = Path(receipt["run_dir"]) / "episode/native-actions.jsonl"
        if not path.is_file():
            return None
        records = [json.loads(line) for line in path.read_text().splitlines()]
        terminal = {}
        dispatched = []
        for record in records:
            step, phase = record["step"], record["phase"]
            if phase == "issued":
                dispatched.append((step, record["action"]))
            terminal[step] = phase
        if any(phase != "observation_ready" for phase in terminal.values()):
            return None
        return dispatched

    old_actions, new_actions = issued(old), issued(new)
    if old_actions is None or new_actions is None:
        return {"status": "native_action_evidence_unavailable"}
    first = next((
        step for (step, a), (_, b) in zip(old_actions, new_actions) if a != b
    ), None)
    if first is not None:
        return {"status": "native_vector_differs", "first_step": first}
    return {
        "status": "one_trajectory_ended" if len(old_actions) != len(new_actions) else "same_native_vectors",
        "common_steps": min(len(old_actions), len(new_actions)),
    }


def policy_row(receipt: dict, layout_id: str) -> dict:
    keys = (
        "scope", "caller", "protocol", "origin", "mode", "stage_protected", "episode_protected",
        "protected_role", "protection_window", "holding", "ticks", "handoff", "requirement",
        "features", "evaluation_terminal", "technical_missing", "run_dir",
    )
    return {"layout_id": layout_id, **{key: receipt.get(key) for key in keys}}


def collect_pairs(roots: list[Path]) -> dict:
    groups = {}
    for root in roots:
        receipt = load_receipt(root)
        if receipt.get("origin") == "constructed_probe":
            raise ValueError("injected diagnostic outcomes cannot enter a development comparison pool")
        run = read_json(root / "run.json")
        receipt["run_dir"] = str(root.resolve())
        metadata = receipt["manifest"]
        key = (
            receipt["scope"], run["seed"], run["init_mode"], receipt["caller"],
            receipt["protocol"], metadata["old_implementation"], metadata["new_implementation"],
            metadata["checker"], metadata["placer"], metadata["schema_version"], metadata["version"],
            metadata.get("execution_profile", "stage2"),
            (receipt.get("audit") or {}).get("schema"),
            receipt.get("caller_source"),
            run["capture"]["max_steps"], run["capture"]["camera_width"], run["capture"]["camera_height"],
        )
        mode = receipt["mode"] or metadata.get("requested_mode")
        group = groups.setdefault(key, {})
        if mode not in ("old", "new") or mode in group:
            raise ValueError("expected one receipt per registered mode and caller/layout")
        group[mode] = receipt
    pairs, rejected, layouts, comparisons = [], [], [], []
    for group in groups.values():
        old, new = group.get("old"), group.get("new")
        if old is None or new is None:
            rejected.append({"reason": "missing_partner", "receipts": list(group.values())})
            continue
        if (
            old["layout"] is None or old["layout"] != new["layout"]
            or old["decision_layout"] is None or old["decision_layout"] != new["decision_layout"]
            or old.get("features") != new.get("features")
            or old.get("requirement") != new.get("requirement")
        ):
            rejected.append({"reason": "unmatched_world_or_decision", "receipts": [old, new]})
            continue
        divergence = native_divergence(old, new)
        decision = (old.get("audit") or {}).get("decision_step")
        if (
            (divergence["status"] == "native_vector_differs" and decision is not None
             and divergence["first_step"] <= decision)
            or (old["protocol"] == DAG_PROTOCOL and (
                old["native_prefix"] is None or old["native_prefix"] != new["native_prefix"]
            ))
        ):
            rejected.append({"reason": "different_native_prefix", "receipts": [old, new]})
            continue
        if old["layout"] not in layouts:
            layouts.append(old["layout"])
        layout_id = f"layout-{layouts.index(old['layout']) + 1}"
        pairs.append((policy_row(old, layout_id), policy_row(new, layout_id)))
        comparisons.append({"layout_id": layout_id, "caller": old["caller"], **divergence})
    return {
        "registered": len(groups), "pairs": pairs, "rejected_pairs": rejected,
        "layouts": layouts, "native_divergence": comparisons,
    }


def compare(pairs: dict, run: Path) -> dict:
    observation = load_receipt(run)
    requirement = Requirement(**observation["requirement"])
    scope, features, caller = (observation[key] for key in ("scope", "features", "caller"))
    protocol = observation.get("protocol")
    direct = matching_pairs(pairs, scope, features, caller, direct=True, requirement=requirement, protocol=protocol)
    reuse = matching_pairs(pairs, scope, features, caller, direct=False, requirement=requirement, protocol=protocol)
    calibration = calibration_support(pairs, scope, caller, features, requirement, protocol=protocol)
    return {
        "caller": observation["caller"], "requirements": observation["requirement"],
        "registered_pairs": pairs["registered"],
        "direct_tau": paired_statistics(direct, requirement),
        "outcome_reuse": paired_statistics(reuse, requirement),
        "calibration": calibration,
        "dispatch": {
            strategy: choose_mode(
                strategy, requirement, observation["preflight"],
                direct if strategy == "direct_tau" else reuse,
                min_support=observation["manifest"]["min_support"],
                calibrated=calibration["eligible"],
            )
            for strategy in STRATEGIES
        },
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pair = commands.add_parser("pair", help="build an old/new development evidence pool")
    pair.add_argument("--output", type=Path, required=True)
    pair.add_argument("runs", nargs="+", type=Path)
    calibration = commands.add_parser("calibrate", help="calibrate with a disjoint development pool")
    calibration.add_argument("--training", type=Path, required=True)
    calibration.add_argument("--validation", type=Path, required=True)
    calibration.add_argument("--min-layouts", type=int, required=True)
    calibration.add_argument("--max-false-acceptance", type=float, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    comparison = commands.add_parser("compare", help="read one pool with all three strategies")
    comparison.add_argument("pool", type=Path)
    comparison.add_argument("run", type=Path)
    for action in ("initialize", "publish", "activate", "rollback", "revoke", "revoke-by-checker"):
        release = commands.add_parser(action)
        release.add_argument("store", type=Path)
        if action in {"initialize", "publish"}:
            release.add_argument("--manifest", type=Path, required=True)
        if action == "publish":
            release.add_argument("--development", type=Path, required=True)
            release.add_argument("--confirmation", type=Path, nargs=2, required=True)
        if action in {"activate", "revoke"}:
            release.add_argument("--version", required=action == "activate")
        if action == "revoke-by-checker":
            release.add_argument("--checker", required=True)
    args = parser.parse_args()
    if args.action == "pair":
        pool = collect_pairs(args.runs)
        atomic_json(args.output, pool)
        result = {"valid_pairs": len(pool["pairs"]), "registered": pool["registered"]}
    elif args.action == "calibrate":
        pool = calibrate(
            read_json(args.training), read_json(args.validation), min_layouts=args.min_layouts,
            max_false_acceptance=args.max_false_acceptance,
        )
        atomic_json(args.output, pool)
        result = pool["calibration"]
    elif args.action == "compare":
        result = compare(read_json(args.pool), args.run)
    else:
        try:
            result = ReleaseStore(args.store).update(
                args.action,
                manifest=Manifest.load(args.manifest) if hasattr(args, "manifest") else None,
                development=getattr(args, "development", None),
                confirmation=tuple(getattr(args, "confirmation", ())),
                version=getattr(args, "version", None),
                checker=getattr(args, "checker", None),
            )
        except (ValueError, KeyError, FileNotFoundError) as exc:
            parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
