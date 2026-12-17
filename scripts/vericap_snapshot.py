"""Materialize a complete local learning snapshot. Never touch the source index or old trials."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

PACKAGE = {
    "iterative-debugging": (
        "scripts/campaign.py",
        "scripts/dispatch.py",
        "scripts/gen_progress.py",
        "scripts/init_run.py",
        "scripts/lint_skills.py",
        "scripts/run_validation.py",
        "scripts/scene_snapshot.py",
        "verifier-prompt.md",
        "skills/README.md",
    ),
    "evosearch": (
        "scripts/evosearch_eval.py",
        "scripts/analyze_evosearch_traces.py",
        "scripts/freeze_best.py",
        "skills/evosearch-iteration.md",
    ),
}


def validate_package(root, paths):
    for skill, required in PACKAGE.items():
        prefix = ".claude/skills/" + skill + "/"
        pointer = ".codex/skills/" + skill + "/SKILL.md"
        if pointer not in paths or prefix + "SKILL.md" not in (root / pointer).read_text():
            raise ValueError(f"missing forwarder: {skill}")
        for item in (
            *required,
            "SKILL.md",
            "main-agent-prompt.md",
            "subagent-prompt.md",
            "clean-task-slate.md",
        ):
            file = prefix + item
            if file not in paths or not (root / file).is_file():
                raise ValueError("incomplete learning snapshot: " + file)


def capture(source, dest):
    paths = subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(source),
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            ".agents",
            ".claude",
            ".codex",
            "src",
            "tests",
            "scripts",
            "docs",
            "assets",
            "configs",
            "examples",
            ".gitignore",
            ".gitmodules",
            "pyproject.toml",
            "uv.lock",
            "LICENSE",
            "NOTICE",
            "README.md",
            "AGENTS.md",
        ]
    )
    names = {name.decode() for name in paths.split(b"\0") if name}
    # Before staging, Git also lists the previous paths of archived scripts.
    for name in sorted(names):
        if name.startswith("scripts/archive/"):
            previous = "scripts/" + Path(name).name
            if not (source / previous).exists():
                names.discard(previous)
    validate_package(source, names)
    dest.mkdir(parents=True, exist_ok=False)
    for name in sorted(names):
        file = source / name
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"missing file or link requires explicit packaging: {name}")
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, dest / name)
    validate_package(dest, names)
    deps = {}
    for vendor in (source / "third_party").iterdir():
        if (vendor / ".git").exists():
            deps[vendor.name] = subprocess.check_output(
                ["git", "--no-optional-locks", "-C", str(vendor), "rev-parse", "HEAD"], text=True
            ).strip()
    (dest / "snapshot.json").write_text(
        json.dumps({"files": sorted(names), "external_vendors": deps}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    capture(Path(__file__).resolve().parents[1], args.destination.resolve())
