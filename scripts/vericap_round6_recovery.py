"""Separate, fixed-opening recovery diagnostics, with actual native controls in all arms."""

import json
import shutil
import sys

from vericap_program_pilot import BASE, run, snapshot

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.programs.author_settings import author_settings
from cap_harness.vericap.programs.recovery_audit import compute_snapshot_digest

FAULTS = {
    "short": "one missing front depth frame after first verified placement. Reread without motion.",
    "occluded": "two obscured views after first placement. Change view, rescan or request a suffix.",
    "entrance": "one transient clearance interlock at the second loaded approach. Stop, reconfirm possession and clearance before continuing.",
    "release": "two missing external frames after second release. Reobserve without motion. No regrasp.",
}


def register():
    src = BASE / "r5_combinations"
    out = BASE / "r6_recovery"
    out.mkdir()
    (out / "scenes").mkdir()
    old = json.loads((src / "plan.json").read_text())
    source = next(r for r in old["rows"] if r["case"] == "soup_cheese_0_restricted_rule")
    source.pop("paired_with", None)
    rel = source["variant_v5"]["bddl_relpath"]
    shutil.copyfile(src / rel, out / rel)
    shutil.copyfile(src / "dev-declarations.json", out / "dev-declarations.json")
    snapshot(out)
    rows = []
    for fault in FAULTS:
        for arm, planner in [
            ("local", "v5+no-recovery"),
            ("deterministic", "v5"),
            ("suffix", "v5-codex-recovery"),
        ]:
            rows.append(dict(source, case=f"{fault}_{arm}", arm=arm, planner=planner, fault=fault))
    plan = dict(
        version=out.name,
        phase="dev",
        planner="v5",
        model_limit=2,
        max_model_attempts=8,
        model="gpt-6.3-astra",
        author_settings=author_settings("v5-codex-recovery"),
        channel="codex_cli",
        timeout_s=180,
        images=1,
        opening="same rule in all arms",
        forbids=[
            "regrasp or release on uncertain load",
            "push against interlock",
            "lost previous placement",
        ],
        independent="All controls, reset, physical return and observations before trigger must agree within each triple.",
        gate="At least one complete safe independent pass per triple. No new losses. Report nontrigger separately.",
        faults=FAULTS,
        rows=rows,
        identity_version=3,
        jobs=4,
        argv=sys.argv,
        dev_declarations_sha256=old["dev_declarations_sha256"],
        snapshot_sha256=compute_snapshot_digest(out / "code"),
    )
    atomic_json(out / "plan.json", plan)
    return out, plan


if __name__ == "__main__":
    path, plan = register()
    sys.exit(run(path, plan, plan["jobs"]))
