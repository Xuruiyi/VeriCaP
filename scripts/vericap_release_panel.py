"""Select only on registered development and validation rows. Seal once before dispatch."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

from vericap_adaptive import Adaptive
from vericap_aspire_worker import matching_layout
from vericap_confirm import collect, digest, dispatch, verify_package
from vericap_panel import effective_receipt, immutable, read

from cap_harness.vericap.course import ballots
from cap_harness.vericap.evolution import archives
from cap_harness.vericap.learning import finalists, require_partitions, screening_keys


def pool(panel, name, versions, split):
    if split not in ("development", "validation"):
        raise ValueError("outside selection partitions")
    keys = panel.tasks[name][split]
    if split == "development":
        keys = screening_keys(panel.tasks[name])
    if not versions or versions[0] != "parent" or len(set(versions)) != len(versions):
        raise ValueError("need registered parent and distinct alternatives")
    rows = {}
    for version in versions:
        bound = panel.bind_version(name, version)
        entries = []
        for key in keys:
            folder = panel.dev / name / version / split / str(key)
            r = effective_receipt(panel.root, folder, read(folder / "row.json"))
            if (r["task"], r["seed"]) != (name, key) or r["registered_program"] != {
                k: bound[k] for k in ("flags", "policy")
            }:
                raise ValueError("development binding mismatch")
            if r["status"] == "technical_missing":
                entries.append(r)
                continue
            if digest(Path(r["native_run"]) / "source/program.py") != digest(bound["policy"]):
                raise ValueError("development artifact mismatch")
            if r["status"] not in ("zero_actions", "complete") or not r["registered_reset_matches"]:
                raise ValueError("incomplete development trial")
            if r["steps"]:
                from cap_harness.validation.common_replay import score_common_receipt

                score = read(Path(r["independent_receipt"]))
                if (
                    score.get("native_run") != r["native_run"]
                    or score.get("episode", {}).get("seed") != key
                    or score.get("strategy_steps") != r["steps"]
                    or score.get("strategy_native_at_stop") is not r["native_stop"]
                    or score.get("strategy_native_first_success_step") != r.get("native_first_step")
                ):
                    raise ValueError("independent trial binding mismatch")
                if score != r["common"] or any(
                    score.get(k) != v for k, v in score_common_receipt(score).items()
                ):
                    raise ValueError("invalid independent development evidence")
            entries.append(r)
        rows[version] = entries
    return rows, keys


def _screen(rows, keys, *, legacy=False, allow_retain=True):
    votes = ballots(rows, "parent", keys, allow_retain=allow_retain)
    selected = finalists(votes, "parent")
    if legacy:
        # Reconstruct the stored adaptive-1 schema for historical receipt comparisons.
        fields = (
            "native",
            "physical",
            "guarded",
            "eligible",
            "winner",
            "retain",
            "abstain",
            "scores",
        )
        votes = {key: votes[key] for key in fields}
    votes["scores"] = {n: list(v) for n, v in votes["scores"].items()}
    return votes, selected


def shortlist(panel, name, versions):
    if getattr(panel, "plan", {}).get("protocol") in {"familiar-factorial-v1", "familiar-mechanisms-v2"}:
        raise ValueError("the paired pilot uses its own locked screen and a single finalist")
    if (panel.root / "confirmation.json").exists() or panel.tasks[name]["panel"] not in (
        "cross",
        "familiar",
        "source",
    ):
        raise ValueError("outside source development")
    task = panel.tasks[name]
    if set(task["development"]) & set(task["validation"]):
        raise ValueError("validation overlaps development")
    rows, keys = pool(panel, name, versions, "development")
    votes, selected = _screen(rows, keys)
    folder = panel.dev / name
    prospects, stages = archives(rows, votes["winner"], horizon=task["episode"]["max_steps"])
    payload = json.loads(json.dumps(dict(prospects=prospects, branches=stages)))
    immutable(folder / "frontier.json", payload)
    immutable(folder / "screen.json", dict(versions=versions, votes=votes, keys=keys))
    immutable(folder / "finalists.json", selected)
    return selected


def select(panel, name):
    if getattr(panel, "plan", {}).get("protocol") in {"familiar-factorial-v1", "familiar-mechanisms-v2"}:
        raise ValueError("the paired pilot uses its own locked screen and a single finalist")
    t = panel.tasks[name]
    if t["panel"] == "unfamiliar":
        if t["validation"] or t["development"] or (panel.dev / name / "parent").exists():
            raise ValueError("unseen target contaminated")
        if any(p.name != "draft1" for p in (panel.dev / name).glob("*/") if p.is_dir()):
            raise ValueError("unexpected extra submission on novel task")
        novel = panel.dev / name
        if (
            any(novel.rglob("row.json"))
            or any(novel.rglob("native.jsonl"))
            or any(novel.rglob("episode.json"))
        ):
            raise ValueError("cold-start target already executed")
        return "draft1", dict(protocol="unassisted-first-draft")
    folder = panel.dev / name
    if not (folder / "screen.json").exists():
        if any(p.is_file() for p in folder.glob("*/validation/*/row.json")):
            raise ValueError("validation without a shortlist")
        if (folder / "finalists.json").exists() or (folder / "frontier.json").exists():
            raise ValueError("missing development screen")
        return "parent", dict(protocol="fixed-incumbent")
    if set(t["development"]) & set(t["validation"]):
        raise ValueError("validation overlaps development")
    screen = read(folder / "screen.json")
    versions = read(folder / "finalists.json")
    rows, keys = pool(panel, name, screen["versions"], "development")
    legacy = not panel.plan.get("integrated") and "status" not in screen["votes"]
    votes, expected = _screen(rows, keys, legacy=legacy)
    if screen["votes"] != votes or keys != screen["keys"] or versions != expected:
        raise ValueError("shortlist changed")
    if not versions:
        return None, dict(protocol="no-selection", screen=screen, status=votes["status"])
    if len(versions) == 1:
        return "parent", dict(protocol="protected-parent", screen=screen)
    rows, keys = pool(panel, name, versions, "validation")
    validation, _ = _screen(rows, keys, legacy=legacy, allow_retain="parent" in votes["eligible"])
    return validation["winner"], dict(protocol="paired-gain", screen=screen, validation=validation)


def check_campaign_entries(panel, expected):
    """Use the reviewed participant list, not just the subset found in screen.json."""
    required = {n for n, t in panel.tasks.items() if t["panel"] in {"cross", "familiar"}}
    if set(expected) != required:
        raise ValueError("unreviewed or missing confirmation task")
    for task in required:
        folder = panel.dev / task
        ordered = expected[task]
        screen = folder / "screen.json"
        if not ordered or ordered[0] != "parent" or len(set(ordered)) != len(ordered):
            raise ValueError("invalid review roster")
        if len(ordered) > 1:
            if not screen.is_file() or read(screen)["versions"] != ordered:
                raise ValueError(f"missing or changed challengers: {task}")
            finalists = read(folder / "finalists.json")
        else:
            if screen.exists():
                raise ValueError(f"unexpected screening of protected task: {task}")
            finalists = []
        expected_rows = (
            {(v, str(k)) for v in finalists for k in panel.tasks[task]["validation"]}
            if len(finalists) > 1
            else set()
        )
        found = {(p.parents[2].name, p.parent.name) for p in folder.glob("*/validation/*/row.json")}
        if found != expected_rows:
            raise ValueError(f"unregistered validation rows: {task}")


def lock_panel(panel):
    verify_package(panel.checkout)
    revision = panel.verify_runtime()
    root = panel.root
    review = read(root / "review.json")
    if review.get("cleared_commit") != revision:
        raise ValueError("independent review must be reconciled with the final version")
    if panel.plan.get("integrated"):
        check_campaign_entries(panel, review["roster"])
        if (
            not panel.plan["runtime"].get("record_video")
            or panel.plan["runtime"].get("confirmation_capture") != "full"
        ):
            raise ValueError("integrated confirmation requires recording")
        for item, value in review["study_inputs"].items():
            if digest(root / item) != value:
                raise ValueError(f"modified reviewed study input: {item}")
    records = {}
    occupied = []
    excluded = []
    for task in panel.tasks:
        meta = panel.tasks[task]
        folder = panel.run_root / task / "frame"
        reserved = set(meta["development"] + meta["validation"])
        excluded.append(read(folder / "layout.json"))
        excluded.extend(
            entry for entry in read(folder / "layouts.json")["entries"] if entry["seed"] in reserved
        )

    for name, t in panel.tasks.items():
        if t["panel"] == "source":
            continue
        panel.prepare(name, verify_only=True)
        item = read(panel.run_root / name / "keys.json")
        frame = Path(item["frame"])
        keys = item["keys"]
        if len(keys) != 10 or not set(keys) <= set(t["candidates"]):
            raise ValueError("missing or replaced opportunities")
        if t["panel"] != "unfamiliar":
            require_partitions(t["public_seed"], t["development"], t["validation"], keys)
        elif t["public_seed"] in keys:
            raise ValueError("reused first frame")
        # The holdout has no target-side development keys. Reject solved resets in every arm.
        for entry in [read(frame / "layout.json"), *read(frame / "layouts.json")["entries"]]:
            if entry.get("goal") and entry["seed"] in keys:
                raise ValueError("already solved initial state")
            if entry["seed"] in keys:
                if any(matching_layout(entry, x, tolerance=1e-6) for x in occupied + excluded):
                    raise ValueError("cross-task duplicate physical reset")
                occupied.append(entry)
        chosen, reason = select(panel, name)
        if chosen is None:
            raise ValueError(f"{name}: no eligible program, confirmation cannot be sealed")
        spec = panel.bind_version(name, chosen)
        bindings = spec["flags"]
        companion = {}
        if t["panel"] == "unfamiliar":
            view = panel.inputs / name / "author-view.json"
            assets = read(view)["materials"]
            if bindings or set(assets) != {
                "public.json",
                "agentview.png",
                "api.json",
                "api-reference.md",
            }:
                raise ValueError("unregistered input in fresh submission")
            if any(
                digest(root / "actors" / name / path) != expected
                for path, expected in assets.items()
            ):
                raise ValueError("author input changed")
            if any(digest(frame / k) != assets[k] for k in ["public.json", "agentview.png"]):
                raise ValueError("public frame mismatch")
            companion[str(view)] = digest(view)
        if bindings and bindings[0] != "--wave0-checkout":
            path = Path(bindings[1])
            companion[str(path)] = digest(path)
            if bindings[0] == "--vericap-open-library":
                for item in read(path).values():
                    source = path.parent / item["source"]
                    companion[str(source)] = digest(source)
        if panel.plan.get("integrated"):
            from vericap_next import tool_profile

            spec = dict(spec, tool_profile=tool_profile(panel.plan, name, chosen))
        records[name] = dict(
            panel=t["panel"],
            candidate=spec,
            program_digest=digest(spec["policy"]),
            binding_digests=companion,
            layout_digest=digest(frame / "layouts.json"),
            keys=keys,
            rationale=reason,
        )
    if Counter(t["panel"] for t in records.values()) != {
        "familiar": 5,
        "unfamiliar": 5,
        "cross": 5,
    }:
        raise ValueError("wrong panel sizes")
    return dict(
        candidate=revision,
        registration=digest(root / "registration.json"),
        review=digest(root / "review.json"),
        mechanisms=digest(root / "mechanisms.json"),
        tasks=records,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["freeze", "confirm", "report", "screen", "choose"])
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    panel = Adaptive(args.root)
    if not 1 <= args.workers <= panel.plan["limits"]["workers"]:
        raise ValueError("worker limit")
    with (panel.root / "panel.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "screen":
            for entry in args.tasks:
                name, *versions = entry.split(":")
                print(name, shortlist(panel, name, versions), flush=True)
        if args.phase == "choose":
            for name in args.tasks:
                print(name, select(panel, name)[0])
        if args.phase == "freeze":
            immutable(panel.root / "confirmation.json", lock_panel(panel))
        if args.phase == "confirm":
            dispatch(panel, args.workers, lock_builder=lock_panel)
        if args.phase == "report":
            if lock_panel(panel) != read(panel.root / "confirmation.json"):
                raise ValueError("lock mismatch")
            print(collect(panel, True)["all"])


if __name__ == "__main__":
    main()
