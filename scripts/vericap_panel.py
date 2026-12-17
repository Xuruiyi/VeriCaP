"""Run the registered 15-task single-arm panel with frozen programs and independent replay."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
from pathlib import Path

from vericap_aspire_author import AUTHOR_PROTOCOL_V2, read, save
from vericap_aspire_batch import library_flags
from vericap_aspire_compare import compile_policy, git, now
from vericap_next import Panel
from vericap_repairs import JOINT, propose, repair_public_geometry, with_shared_motion

from cap_harness.vericap.learning import (
    Proposal,
    compare_pool,
    evolve,
    paired_evidence,
    require_partitions,
    verdict,
)

SEARCH = ("libero_90-5", "libero_90-74", "nut_assembly-0", "two_arm_handover-0")
LIB = Path("examples/vericap/learning_library/skills.json")


def immutable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != data:
            raise ValueError(f"sealed record differs: {path}")
    else:
        save(path, data)


def start_program(history, name):
    old = read(history / "campaign" / name / "vericap/selection.json")
    if old["selected"] is None:
        policy = history / "supplement/campaign" / name / "vericap/draft-1/policy.py"
        return policy, False
    winner = next(r for r in old["candidates"] if r["number"] == old["selected"])
    return Path(winner["policy"]), old["selected"] == 0


def effective_receipt(root, folder, row):
    """Keep the first record, consume only documented, necessary technical recoveries."""
    if row.get("status") != "technical_missing":
        return row
    source = row.get("recovered")
    if not source and not row.get("recovered_independent_receipt"):
        return row
    grants = read(root / "recovery-grants.json")

    def granted(path):
        if not grants.get(str(path.relative_to(root))):
            raise ValueError("unregistered recovery")

    result = dict(row)
    if source:
        granted(folder / "native")
        if (
            (folder / "native/receipt.json").exists() and not row.get("shared_provider_fault")
        ) or Path(source["native"]) != folder / "native-recovery":
            raise ValueError("cannot replace an available first execution")
        result.update(source)
        # Keep the first fault on the original. A replacement carries its own provider status.
        if source.get("registered_reset_matches") is True and source.get("status") in (
            "complete", "zero_actions"
        ):
            result["shared_provider_fault"] = source.get("shared_provider_fault", False)
    if result.get("recovered_independent_receipt"):
        first = folder / ("review-of-recovery" if source else "review")
        granted(first)
        if (first / "common-score.json").exists() and read(first / "common-score.json")[
            "replay_status"
        ] != "technical_missing":
            raise ValueError("cannot replace a complete independent replay")
        evidence = Path(result["recovered_independent_receipt"])
        if evidence != first.with_name(first.name + "-recovery") / "common-score.json":
            raise ValueError("wrong recovery path")
        score = read(evidence)
        if score["native_run"] != result["native_run"] or score["episode"]["seed"] != row["seed"]:
            raise ValueError("recovery scope mismatch")
        if score["replay_status"] == "complete" or score.get("zero_actions"):
            result.update(
                status="complete" if result["steps"] else "zero_actions",
                common=score,
                independent_receipt=str(evidence),
            )
    result["technical_recovery"] = True
    return result


class Experiment(Panel):
    def __init__(self, root):
        super().__init__(root)
        self.library = self.checkout / LIB
        self.dev = self.root / "study"
        self.inputs = self.root / "inputs"

    def setup(self):
        if Counter(v["panel"] for v in self.tasks.values()) != dict.fromkeys(
            self.plan["panels"], 5
        ):
            raise ValueError("expected five tasks per panel")
        for name, t in self.tasks.items():
            require_partitions(t["public_seed"], t["development"], t["validation"], t["candidates"])
            path, wave = start_program(self.history, name)
            entry = self.inputs / name
            entry.mkdir(parents=True, exist_ok=True)
            base = entry / "parent.py"
            if not base.exists():
                with base.open("xb") as f:
                    f.write(path.read_bytes())
            if base.read_bytes() != path.read_bytes():
                raise ValueError("different parent")
            immutable(entry / "origin.json", {"path": str(path), "wave0": wave})
        immutable(
            self.root / "study-plan.json",
            dict(
                search=list(SEARCH),
                dev=[41311, 41312],
                validation=[41321, 41322],
                generations=2,
                width=2,
                parent="prior selected program or first frozen supplement",
                verifier=[41313, 41314, 41315],
                old_task="libero_90-31",
                shared=list(JOINT),
                controls=["libero_goal-2", "spill_wipe-0"],
                confirmation="one program per task, 10 new keys",
                rule="strict paired independent gain on validation, preserve all parent positives and protections",
                recovery="preserve first valid trials; pause on technical failure",
            ),
        )

    def flags(self, name, code):
        if read(self.inputs / name / "origin.json")["wave0"]:
            return ["--wave0-checkout", str(self.history / "historical-parent")]
        if 'vericap_skill("budgeted_joint"' in code:
            return library_flags(self.library.parent, dict(open_library="skills.json"), "vericap")
        return library_flags(
            self.history / "frozen-source", dict(open_library="skills.json"), "vericap"
        )

    def incumbent(self, name):
        return Proposal(
            "parent", "retained", (self.inputs / name / "parent.py").read_text(), "prior program"
        )

    def bind(self, name, candidate):
        folder = self.dev / name / candidate.name
        folder.mkdir(parents=True, exist_ok=True)
        flags = self.flags(name, candidate.code)
        raw = folder / "input.py"
        if not raw.exists():
            with raw.open("x") as f:
                f.write(candidate.code)
        if raw.read_text() != candidate.code:
            raise ValueError("a registered proposal has changed")
        immutable(
            folder / "proposal.json", {k: v for k, v in asdict(candidate).items() if k != "code"}
        )
        if flags[0] == "--wave0-checkout":
            # resolve_public_binding requires the actual registered historical file.
            program = Path(read(self.inputs / name / "origin.json")["path"])
            if program.read_bytes() != raw.read_bytes():
                raise ValueError("parent contents differ")
        else:
            ep = self.tasks[name]["episode"]
            status = compile_policy(
                self.hosts,
                "vericap",
                raw,
                folder,
                scope="host",
                python=self.python(name),
                benchmark=ep["benchmark"],
                suite=ep["suite"],
                task=ep["task_id"],
                freeze_args=flags,
                author_protocol=AUTHOR_PROTOCOL_V2,
            )
            if status["status"] != "accepted":
                raise ValueError(f"cannot freeze {folder}: {status}")
            program = folder / "policy.py"
            if program.read_text().strip() != raw.read_text().strip():
                raise ValueError("compiler output differs from input")
        return dict(name=candidate.name, policy=str(program), flags=flags)

    def trial(self, name, spec, seed, folder):
        row = self.episode(name, "vericap", seed, folder, spec["policy"], flags=spec["flags"])
        row = effective_receipt(self.root, folder, row)
        if row.get("status") not in ("complete", "zero_actions") or not row.get(
            "registered_reset_matches"
        ):
            raise RuntimeError(f"{folder}: {row['status']}, check native and review receipts")
        return row

    def test_candidate(self, name, candidate, purpose, seeds):
        split = "development" if purpose == "verification" else purpose
        if not set(seeds) <= set(self.tasks[name][split]) or split not in (
            "development",
            "validation",
        ):
            raise ValueError("outside assigned development partition")
        spec = self.bind(name, candidate)
        rows = []
        for seed in seeds:
            folder = self.dev / name / candidate.name / purpose / str(seed)
            previous = folder / "row.json"
            if previous.exists() and read(previous).get("shared_provider_fault"):
                grant = read(self.root / "development-recovery.json")
                if str(folder.relative_to(self.root)) not in grant:
                    raise RuntimeError("unclassified provider failure")
                folder = folder / "recovery-1"
            row = self.trial(name, spec, seed, folder)
            rows.append(row)
            print(
                now(),
                purpose,
                name,
                candidate.name,
                seed,
                row["steps"],
                verdict(row),
                str(row["program_report"])[:110],
                flush=True,
            )
        return rows

    def learn(self, name):
        if not (self.run_root / name / "keys.json").exists():
            raise ValueError(f"{name}: layout preparation incomplete")
        parent = self.incumbent(name)
        folder = self.dev / name
        folder.mkdir(exist_ok=True, parents=True)
        decision = folder / "decision.json"
        if decision.exists():
            return read(decision)
        plan = read(self.root / "study-plan.json")
        dev, val = plan["dev"], plan["validation"]
        if name in SEARCH:

            def record(phase, data):
                key = f"round-{data['generation']}" if phase == "generation" else phase
                immutable(folder / (key + ".json"), data)

            winner, _, selection = evolve(
                parent,
                lambda p, split, keys: self.test_candidate(name, p, split, keys),
                lambda p, hints, g: propose(name, p, hints, g),
                dev,
                val,
                generations=plan["generations"],
                width=plan["width"],
                record=record,
            )
            if winner is None:
                raise ValueError(f"{name}: {selection['status']}, no policy available for binding")
        elif name in plan["controls"]:
            self.test_candidate(name, parent, "development", dev)
            winner = parent
        else:
            winner = parent
        result = self.bind(name, winner)
        immutable(decision, result)
        return result

    def transfer(self):
        name = read(self.root / "study-plan.json")["old_task"]
        parent = self.incumbent(name)
        new = Proposal(
            "backward",
            "travel",
            with_shared_motion(name, parent.code),
            "apply the travel rule to an older single-arm task",
            parent.name,
        )
        seeds = self.tasks[name]["development"][2:]
        pool = {p.name: self.test_candidate(name, p, "verification", seeds) for p in (parent, new)}
        evidence = paired_evidence(pool[parent.name], pool[new.name])
        ranking = compare_pool(pool, parent.name, seeds)
        immutable(self.dev / name / "transfer.json", dict(evidence=evidence, ranking=ranking))
        winner = parent
        if ranking["selected"] == new.name:
            val = self.tasks[name]["validation"]
            results = {
                p.name: self.test_candidate(name, p, "validation", val) for p in (parent, new)
            }
            v = compare_pool(results, parent.name, val)
            immutable(self.dev / name / "validation.json", v)
            if v["selected"] == new.name and v["scores"][new.name][0] > v["scores"][parent.name][0]:
                winner = new
        immutable(self.dev / name / "decision.json", self.bind(name, winner))

    def geometry(self, name):
        plan = read(self.root / "supplemental-plan.json")
        if name not in plan["tasks"] or set(plan["fit"]) & set(plan["check"]):
            raise ValueError("unregistered geometry intervention")
        folder = self.dev / name
        if read(folder / "decision.json")["name"] != "parent":
            raise ValueError("supplement only applies to the failed incumbent")
        parent = self.incumbent(name)
        candidate = repair_public_geometry(name, parent)
        fit = self.test_candidate(name, candidate, "development", plan["fit"])
        if not any(r["steps"] for r in fit):
            immutable(folder / "geometry-result.json", dict(status="no_action", selected="parent"))
            return
        pool = {
            p.name: self.test_candidate(name, p, "verification", plan["check"])
            for p in (parent, candidate)
        }
        rank = compare_pool(pool, parent.name, plan["check"])
        physical_gain = (
            rank["selected"] == candidate.name
            and rank["scores"][candidate.name][0] > rank["scores"][parent.name][0]
        )
        # A claimed pickup alone does not qualify. Require the independent terminal when
        # the development receipt has no independent lift witness.
        selected = candidate if physical_gain else parent
        immutable(
            folder / "geometry-result.json",
            dict(status="evaluated", ranking=rank, selected=selected.name),
        )
        immutable(folder / "geometry-decision.json", self.bind(name, selected))

    def verify_runtime(self):
        for pkg, revision in self.plan["vendors"].items():
            vendor = self.install / "third_party" / pkg
            if git(vendor, "rev-parse", "HEAD") != revision or git(vendor, "status", "--porcelain"):
                raise ValueError(f"vendor changed: {pkg}")
        for key, var in [("frozen-source", "source_commit"), ("historical-parent", "wave")]:
            repo = self.history / key
            version = (
                read(self.history / "registration.json")["source_commit"]
                if var != "wave"
                else "c2e7a10"
            )
            if not git(repo, "rev-parse", "HEAD").startswith(version) or git(
                repo, "status", "--porcelain"
            ):
                raise ValueError("source library or wave0 checkout changed")
        return git(self.checkout, "rev-parse", "HEAD")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=["setup", "learn", "transfer", "geometry", "combined"])
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    panel = Experiment(args.root)
    if not 1 <= args.workers <= panel.plan["limits"]["workers"]:
        raise ValueError("worker limit")
    with (panel.root / "studies.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "setup":
            panel.setup()
            return
        panel.verify_runtime()
        if args.phase == "transfer":
            panel.transfer()
            return
        with ThreadPoolExecutor(args.workers) as pool:

            def perform(name):
                if args.phase == "geometry" or (
                    args.phase == "combined" and name in ("nut_assembly-0", "libero_90-5")
                ):
                    return panel.geometry(name)
                if args.phase == "combined" and name == "libero_90-31":
                    return panel.transfer()
                return panel.learn(name)

            for job in as_completed([pool.submit(perform, n) for n in args.tasks]):
                job.result()


if __name__ == "__main__":
    main()
