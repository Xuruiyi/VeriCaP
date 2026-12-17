"""Compare public and native-geometry observations on previously used open ASPIRE programs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.release import load_receipt, read_json
from vericap_stage2a_patch import bind_version
from vericap_stage2b import Case, rollout


CASES = (
    (Case("soup-in-basket", "libero-pro", "libero_object_swap", 0, ("open", "open"), 1600),
     "object_swap_seed1.py", "saved", (1,), {"can": "alphabet_soup_1", "basket": "basket_1"},
     {"blue soup can": "can", "the basket": "basket"}, "can"),
    (Case("wine-on-drawer", "libero-pro", "libero_goal", 2, ("open", "open"), 1800),
     "put_wine_bottle_on_drawer.py", "seeded", (1, 2),
     {"bottle": "wine_bottle_1", "cabinet": "wooden_cabinet_1"},
     {"wine bottle": "bottle", "dark green wine bottle": "bottle"}, "bottle"),
)


def run_block(root, spec, commit):
    case, script, init, seeds, bindings, aliases, target = spec
    path = (root / f"{case.name}.json").resolve()
    declaration = {"scope": case.scope, "bindings": bindings, "localization_probe": aliases,
                   "required": {"released": [target], "preserve_position": []}}
    atomic_json(path, declaration)
    source = (Path("examples/libero") / script).read_text(encoding="utf-8")
    by_layout = {seed: {} for seed in seeds}
    for arm in ("open", "open-geometry"):
        manifest = {"version": "open-development-v1", "execution_profile": "stage4",
                    "contact_arm": arm, "contact_audit_file": str(path)}
        runs = rollout(root / "runs", case, "open", arm, manifest, seeds, 1, commit, source=source, init_mode=init)
        for run in runs:
            row = load_receipt(run)
            outcome = read_json(run / "outcome.json")
            seed = read_json(run / "run.json")["seed"]
            by_layout[seed][arm] = {
                "run": str(run), "layout": row["layout"], "native_initial": row["audit"]["native_initial"],
                "first_native": row["audit"]["native_first"], "native_final": row["native_terminal"],
                "protocol": row["evaluation_terminal"], "release": row["audit"]["released_at_settlement_and_final"],
                "diagnostic_localizations": row["audit"]["diagnostic_localizations"],
                "program_ok": row["program_ok"], "stop": outcome["termination_reason"],
                "ticks": outcome["steps_executed"], "wall_s": outcome["wall_duration_s"],
            }
    for pair in by_layout.values():
        if pair["open"].pop("layout") != pair["open-geometry"].pop("layout"):
            raise ValueError(f"mismatched initial states for {case.scope}")
    return {"scope": case.scope, "init_mode": init, "results": by_layout}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    commit = bind_version(root)
    atomic_json(root / "registration.json", [
        {"scope": case.scope, "script": script, "init_mode": init, "seeds": seeds, "max_steps": case.max_steps}
        for case, script, init, seeds, *_ in CASES
    ])
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda spec: run_block(root, spec, commit), CASES))
    atomic_json(root / "summary.json", results)


if __name__ == "__main__":
    main()
