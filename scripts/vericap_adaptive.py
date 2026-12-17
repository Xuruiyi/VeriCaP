"""Versioned source development, one-shot authoring and independent confirmation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import re

from vericap_aspire_author import AUTHOR_PROTOCOL_V2, read
from vericap_aspire_compare import compile_policy, git, now
from vericap_confirm import digest, verify_services
from vericap_next import tool_profile, video_evidence
from vericap_panel import Experiment, immutable

from cap_harness.vericap.learning import verdict
from cap_harness.vericap.release import PAIRED_PROFILES


class Adaptive(Experiment):
    def __init__(self, root):
        super().__init__(root)
        if self.plan.get("schema") != "adaptive-1":
            raise ValueError("requires an independent adaptive registration")
        self.previous = Path(self.plan["previous"])
        if self.plan.get("protocol") == "familiar-factorial-v1":
            # No implicit two-key fallback for a newly constructed reader.
            from cap_harness.vericap.familiar import TASKS, restore_screen

            for name in TASKS:
                task = self.tasks[name]
                path = self.root / "locks" / (name + ".json")
                if not path.exists():
                    task["screen"] = None
                    continue
                package = read(path)
                frame = self.run_root / name / "frame/layouts.json"
                if (digest(self.root / "registration.json") != package["registration"]
                        or digest(frame) != package["layouts"]):
                    raise ValueError("registered inputs changed")
                layouts = {x["seed"]:x for x in read(frame)["entries"]}
                self.tasks[name] = restore_screen(name,task,layouts,package)
        if self.plan.get("protocol") == "familiar-mechanisms-v2":
            from cap_harness.vericap.mechanisms import split_layouts

            for name, task in self.tasks.items():
                path = self.run_root / name / "frame/layouts.json"
                task["screen"] = split_layouts(name,task,read(path)["entries"]) if path.is_file() else None

    def setup(self):
        self.run_root.mkdir(exist_ok=True)
        self.dev.mkdir(exist_ok=True)
        self.inputs.mkdir(exist_ok=True)
        previous = read(self.previous / "confirmation.json")
        if not previous["candidate"].startswith(self.plan["base"]):
            raise ValueError("incorrect historical version")
        for name, task in self.tasks.items():
            dst = self.inputs / name
            dst.mkdir(exist_ok=True)
            if task["panel"] == "unfamiliar":
                continue
            if name=="libero_90-74" and self.plan.get("protocol")=="familiar-mechanisms-v2":
                self.setup_book(name,dst)
                continue
            parent = (
                read(Path(task["parent_root"]) / "confirmation.json")
                if task.get("parent_root")
                else previous
            )
            old = parent["tasks"][name]
            policy = Path(old["candidate"]["policy"])
            if digest(policy) != old["program_digest"]:
                raise ValueError("changed prior policy")
            immutable(dst / "origin.json", old["candidate"])
            if not (dst / "parent.py").exists():
                with (dst / "parent.py").open("xb") as out:
                    out.write(policy.read_bytes())
            if digest(dst / "parent.py") != old["program_digest"]:
                raise ValueError("parent mismatch")

    def setup_book(self, name, dst):
        """Reuse the independent book caller. Only the entry switch may differ."""
        from vericap_transfer import direct_program

        folder=self.previous/"study"/name/"verifier1"
        policy=folder/"policy.py"
        if digest(policy)!=read(self.previous/"inputs/verifier1-submission.json")["digest"]:
            raise ValueError("book source changed")
        immutable(dst/"origin.json",read(folder/"program.json"))
        source=policy.read_text()
        if source.count("track_entry=True")!=1 or source.count("track_carry=False")!=1:
            raise ValueError("unexpected book intervention site")
        library=self.root/"library"
        library.mkdir(exist_ok=True)
        index=read(self.previous/"library/skills.json")
        immutable(library/"skills.json",index)
        def preserve(path, text):
            if not path.exists():
                with path.open("x") as f:
                    f.write(text)
            if path.read_text()!=text:
                raise ValueError("frozen input changed")
        for entry in index.values():
            filename=entry["source"]
            preserve(library/filename,(self.previous/"library"/filename).read_text())
        actors=self.root/"actors"/name
        actors.mkdir(parents=True,exist_ok=True)
        for arm,flag in (("book_on","True"),("book_off","False")):
            caller=source.replace("track_entry=True","track_entry="+flag)
            preserve(actors/(arm+".py"),direct_program(caller,library/"skills.json"))

    def bind_version(self, name, version):
        task = self.tasks[name]
        if not re.fullmatch("[a-z][a-z0-9_-]*", version):
            raise ValueError("invalid proposal name")
        folder = self.dev / name / version
        folder.mkdir(exist_ok=True, parents=True)
        source = self.inputs / name
        if task["panel"] == "unfamiliar":
            if version != "draft1" or (source / "parent.py").exists():
                raise ValueError("novel task may use only one unassisted first draft")
            flags = []
        else:
            old = read(source / "origin.json")
            flags = old["flags"]
            if version == "parent" and flags and flags[0] == "--wave0-checkout":
                return dict(name=version, policy=old["policy"], flags=flags)
            if version in ("adaptive", "measured", "fused", "coupled", "reference", *PAIRED_PROFILES):
                if not flags or flags[0] != "--wave0-checkout":
                    raise ValueError("managed branch only")
                path = folder / "manifest.json"
                ep = task["episode"]
                immutable(
                    path,
                    dict(
                        version=version + "-v1",
                        scope=f"{ep['benchmark']}:{ep['suite']}:{ep['task_id']}",
                        strategy="reference",
                        execution_profile="stage2" if version == "reference" else version,
                    ),
                )
                flags = ["--vericap-manifest", str(path)]
            elif version != "parent":
                flags = []
        if version in ("adaptive", "measured", "fused", "coupled", "reference", "parent", *PAIRED_PROFILES):
            raw = source / "parent.py"
        else:
            raw = self.root / "actors" / name / (version + ".py")
        code = raw.read_text()
        if task["panel"] != "unfamiliar" and version != "parent" and "vericap_skill(" in code:
            flags = ["--vericap-open-library", str(self.root / "library/skills.json")]
        if (
            task["panel"] != "unfamiliar"
            and version != "parent"
            and not flags
            and "vericap_check(" in code
        ):
            flags = ["--vericap-open-library", str(self.history / "frozen-source/skills.json")]
        staged = folder / "input.py"
        if not staged.exists():
            with staged.open("x") as stream:
                stream.write(code)
        if staged.read_text() != code:
            raise ValueError("changed proposal")
        ep = task["episode"]
        status = compile_policy(
            self.hosts,
            "vericap",
            staged,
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
            raise ValueError(f"rejected {staged} {status}")
        program = folder / "policy.py"
        if program.read_text().strip() != code.strip():
            raise ValueError("source substitution")
        result = dict(name=version, policy=str(program), flags=flags)
        immutable(folder / "program.json", result)
        return result

    def trial(self, name, spec, seed, folder):
        row = super().trial(name, spec, seed, folder)
        if self.plan.get("runtime", {}).get("record_video"):
            receipt = read(Path(row["native_journal"]).parent / "receipt.json")
            if not receipt.get("capture_video"):
                raise ValueError("batch recording was not enabled")
            if self.plan.get("integrated") and receipt["tool_profile"] != tool_profile(
                self.plan, name, spec["name"]
            ):
                raise ValueError("tool convention mismatch")
            immutable(folder / "videos.json", video_evidence(row["native_run"], row["steps"]))
        return row

    def develop(self, name, version, split, keys):
        if (self.root / "confirmation.json").exists() or self.tasks[name]["panel"] == "unfamiliar":
            raise ValueError("evaluation tasks are sealed")
        if split not in ("development", "validation") or not keys or len(set(keys)) != len(keys):
            raise ValueError("unknown or duplicated keys")
        if not set(keys) <= set(self.tasks[name][split]):
            raise ValueError("unregistered development key")
        if split == "validation" and version not in read(self.dev / name / "finalists.json"):
            raise ValueError("not a frozen finalist")
        spec = self.bind_version(name, version)
        result = []
        for seed in keys:
            path = self.dev / name / version / split / str(seed)
            path.mkdir(parents=True, exist_ok=True)
            with (path / "worker.lock").open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                verify_services(self.root)
                r = self.trial(name, spec, seed, path)
            print(
                now(),
                name,
                version,
                split,
                seed,
                r["steps"],
                verdict(r),
                str(r.get("program_report"))[:90],
                flush=True,
            )
            result.append(r)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("setup", "study", "bind"))
    parser.add_argument("jobs", nargs="*", help="task:version:begin-index:end-index")
    parser.add_argument("--split", choices=("development", "validation"), default="development")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    panel = Adaptive(args.root)
    if panel.plan.get("protocol") in {"familiar-mechanisms-v2", "familiar-dual-v3", "familiar-contact-v4"} and args.phase != "setup":
        raise ValueError("use the locked mechanism pilot or its independent review entry point")
    if args.phase == "setup":
        panel.setup()
        return
    if (
        git(panel.checkout, "status", "--porcelain")
        or not 1 <= args.workers <= panel.plan["limits"]["workers"]
    ):
        raise ValueError("freeze the code and use registered workers")
    panel.verify_runtime()

    def run(job):
        name, v, *limits = job.split(":")
        if args.phase == "bind":
            return panel.bind_version(name, v)
        a, b = map(int, limits)
        return panel.develop(name, v, args.split, panel.tasks[name][args.split][a:b])

    if len({j.split(":")[0] + ":" + j.split(":")[1] for j in args.jobs}) != len(args.jobs):
        raise ValueError("bundle all keys for a candidate in one job")
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, args.jobs))


if __name__ == "__main__":
    main()
