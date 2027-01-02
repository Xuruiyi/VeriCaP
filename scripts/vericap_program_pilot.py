"""LIBERO development batches with independent native execution and replay."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from vericap_aspire_worker import Episode

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.programs.author_settings import author_settings

DEFAULT_BASE = Path("validation-artifacts/vericap-programs").resolve()
BASE = Path(os.environ.get("VERICAP_EVIDENCE_ROOT", DEFAULT_BASE)).resolve()
LANES = 3
LANE_CAPACITY = 8


@contextmanager
def development_lane(*, inherited=None):
    """Share the three R6 lanes across development launches, resets and resumes.

    A worker keeps the same open file description as its parent. If the
    launcher exits, the last surviving worker still holds the reservation.
    """
    # The storage device never grants extra compute capacity.
    root = (DEFAULT_BASE if os.environ.get("VERICAP_EVIDENCE_ROOT") else BASE) / ".r6-simulation-lanes"
    root.mkdir(parents=True, exist_ok=True)
    paths = [root / f"lane-{i}.lock" for i in range(LANES)]
    if inherited is not None:
        fd = int(inherited)
        if not any(p.exists() and os.path.samestat(os.fstat(fd), p.stat()) for p in paths):
            raise ValueError("invalid development lane descriptor")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
        return
    for path in paths:
        with path.open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield stream.fileno()
            return
    raise RuntimeError("no free development lane; leave group unstarted")


# Only this scheduler and the evaluator see these mappings.
CASES = {
    "single": ("libero_object", 0, 24),
    "single_paired": ("libero_practice", 0, 5),
    "double": ("libero_10", 0, 5),
    "plate": ("libero_goal", 8, 10),
    "upper": ("libero_goal", 3, 12),
    "upper_clear": ("libero_practice", 1, 12),
    "lower_close": ("libero_10", 3, 8),
    "slot": ("libero_10", 5, 9),
    "oven": ("libero_10", 9, 2),
    "push": ("libero_goal", 5, 15),
    "rotate": ("libero_goal", 7, 16),
    # Stage 5A representative cases (indices follow results/libero40/tasks.json)
    "mugs_plates": ("libero_10", 4, 0),
    "mug_pudding": ("libero_10", 6, 1),
    "stove_pot": ("libero_10", 2, 3),
    "soup_cheese": ("libero_10", 7, 4),
    "two_pots": ("libero_10", 8, 6),
    "cheese_butter": ("libero_10", 1, 7),
    "wine_rack": ("libero_goal", 9, 11),
    "cheese_bowl": ("libero_goal", 6, 13),
    "wine_cabinet": ("libero_goal", 2, 14),
    "bowl_stove": ("libero_goal", 1, 17),
    "bowl_cabinet": ("libero_goal", 4, 18),
    "open_middle": ("libero_goal", 0, 19),
    "bowl_between": ("libero_spatial", 0, 34),
    "bowl_next_plate": ("libero_spatial", 8, 36),
    "bowl_table_center": ("libero_spatial", 2, 38),
    # Remaining 16 original LIBERO-40 tasks (zero-based index matches results/libero40/tasks.json)
    "obj_orange_juice": ("libero_object", 9, 20),
    "obj_ketchup": ("libero_object", 4, 21),
    "obj_cream_cheese": ("libero_object", 1, 22),
    "obj_bbq_sauce": ("libero_object", 3, 23),
    "obj_milk": ("libero_object", 7, 25),
    "obj_salad_dressing": ("libero_object", 2, 26),
    "obj_butter": ("libero_object", 6, 27),
    "obj_tomato_sauce": ("libero_object", 5, 28),
    "obj_chocolate_pudding": ("libero_object", 8, 29),
    "bowl_next_cookies": ("libero_spatial", 6, 30),
    "bowl_in_drawer": ("libero_spatial", 4, 31),
    "bowl_on_ramekin": ("libero_spatial", 5, 32),
    "bowl_on_stove": ("libero_spatial", 7, 33),
    "bowl_on_cookies": ("libero_spatial", 3, 35),
    "bowl_next_ramekin": ("libero_spatial", 1, 37),
    "bowl_on_cabinet": ("libero_spatial", 9, 39),
    # Stage 5A/5D development practice scenes (kept separate from the original 40 tasks)
    "novel_cheese_plate": ("libero_practice", 2, 13),
    "mug_method_clear": ("libero_practice", 3, 1),
    "mug_method_rim_blocked": ("libero_practice", 4, 1),
    "novel_heldout_butter_plate": ("libero_practice", 5, 13),
    "novel_heldout_pot_plate": ("libero_practice", 6, 3),
    "d5_cheese_plate_neg_y": ("libero_practice", 7, 13),
    "d5_cheese_plate_neg_x": ("libero_practice", 8, 13),
    "d5_butter_plate_clear": ("libero_practice", 9, 13),
    "d5_cheese_plate_pos_x": ("libero_practice", 10, 13),
    "d5_cheese_plate_bottle_x": ("libero_practice", 11, 13),
    "d5_butter_plate_bottle_y": ("libero_practice", 12, 13),
    "d5_butter_plate_bottle_x": ("libero_practice", 13, 13),
    "d5_soup_plate_bottle_y": ("libero_practice", 14, 13),
    "pkg_method_top_blocked": ("libero_practice", 15, 13),
    "pkg_method_clear": ("libero_practice", 16, 13),
}

ORIGINAL_40_CASES = tuple(
    name
    for name, (suite, _task, _idx) in sorted(
        ((k, v) for k, v in CASES.items() if v[0] != "libero_practice"),
        key=lambda kv: kv[1][2],
    )
)


def read(path):
    return json.loads(path.read_text())


def registration(names, start, count, planner):
    if not 1 <= count <= 100 or len(names) != len(set(names)):
        raise ValueError("invalid cases or count")
    rows = []
    for slot in range(count):
        for name in names:
            suite, task, key = CASES[name]
            ep = Episode(task, start + 100 * key + slot, suite=suite, max_steps=2200)
            rows.append(dict(case=name, slot=slot, index=key, episode=ep.identity()))
    plan = dict(planner=planner, phase="dev", rows=rows)
    if settings := author_settings(planner):
        plan["author_settings"] = settings
    return plan


def _slot_identity_meta(folder: Path, plan: dict | None, row: dict, planner: str) -> dict:
    from cap_harness.vericap.programs.recovery_audit import compute_variant_params_digest

    eff_planner = row.get("planner", planner)
    meta = {
        "batch": folder.name,
        "identity_version": plan.get("identity_version") if plan else None,
        "case": row.get("case"),
        "slot": row.get("slot"),
        "planner": eff_planner,
        "snapshot_sha256": plan.get("snapshot_sha256") if plan else None,
        "dev_declarations_sha256": plan.get("dev_declarations_sha256") if plan else None,
        "instruction": row.get("instruction"),
        "expected_initial": row.get("expected_initial"),
        "fault": row.get("fault"),
        "prereg_budget_limit": row.get("prereg_budget_limit"),
    }
    if plan and "mujoco_version" in plan:
        import mujoco

        version = mujoco.mj_versionString()
        if version != mujoco.__version__ or version != plan["mujoco_version"]:
            raise ValueError("MuJoCo runtime differs from registration")
        meta["mujoco_version"] = version
    if plan and plan.get("placement_version"):
        meta["placement_version"] = plan["placement_version"]
    if plan and plan.get("fixture_policy"):
        if plan["fixture_policy"] != row.get("fixture_policy") or "fixture_roles" not in row:
            raise ValueError("missing development fixture obligations")
        meta.update(fixture_policy=plan["fixture_policy"], delivery_policy=plan.get("delivery_policy"))
    vmeta = row.get("variant_v5")
    if isinstance(vmeta, dict):
        meta.update(
            {
                "instruction": vmeta.get("instruction"),
                "variant_id": vmeta.get("variant_id"),
                "bddl_sha256": vmeta.get("bddl_sha256"),
                "declaration_scope": vmeta.get("declaration_scope"),
                "declaration_sha256": vmeta.get("declaration_sha256"),
                "variant_params_sha256": vmeta.get("variant_params_sha256")
                or compute_variant_params_digest(vmeta),
            }
        )
    return meta


def development_backend(folder, row, phase, plan):
    from cap_harness.libero.adapter import LiberoAdapter

    base = LiberoAdapter
    if plan and "placement_version" in plan:
        from cap_harness.libero.seeded_placement import ENGINE, VERSION, SeededClearanceAdapter

        if (
            plan["placement_version"] != VERSION
            or plan.get("mujoco_version") != ENGINE
            or plan.get("phase") != "dev"
            or row["episode"]["init_mode"] != "seeded"
            or "variant" in row
        ):
            raise ValueError("unregistered development placement")
        base = SeededClearanceAdapter
    if plan and "workspace_sampling" in plan:
        if ("placement_version" not in plan or plan["workspace_sampling"] != "center-workspace-v1"
                or plan["stage"] not in {"5-validation", "5-initial", "5-integration"}
                or plan.get("channel") != "codex_subscription"):
            raise ValueError("unsupported workspace sampling registration")
        from cap_harness.libero.workspace_center import CenterWorkspaceAdapter

        base = CenterWorkspaceAdapter
    if "variant_v5" in row:
        from vericap_variants_v5 import development_adapter_v5

        return development_adapter_v5(folder, row, phase, base=base)
    if "variant" in row:
        from vericap_variants import development_adapter

        return development_adapter(folder, row, phase)
    return base


def worker(folder, row, planner, phase, *, expected_snapshot_sha256=None, plan=None, subscription=None):
    from vericap_libero40_trial import native, replay

    from cap_harness.vericap.programs.recovery_audit import guard_slot_submission

    ep = Episode(**row["episode"])
    path = folder / row["case"] / f"{row['slot']:04d}"
    code_dir = folder / "code" if expected_snapshot_sha256 is not None else None
    guard_slot_submission(
        path,
        row,
        phase=phase,
        expected_snapshot_sha256=expected_snapshot_sha256,
        code_dir=code_dir,
        plan=plan,
        batch_dir=folder,
    )
    identity_meta = _slot_identity_meta(folder, plan, row, planner)
    if phase == "native" and plan and plan.get("placement_version"):
        from vericap_stage5_preflight import verify_reset

        verify_reset(folder, plan, row)
    options = {"backend": development_backend(folder, row, phase, plan)}
    replay_options = {}
    if "variant_v5" in row:
        replay_options["declaration_scope"] = row["variant_v5"]["declaration_scope"]
    if phase == "native":
        eff_planner = row.get("planner", planner)
        if "arm" in row and "policy" in row:
            from vericap_experience import load_policy

            eff_planner = load_policy(
                folder / "library", None if row["arm"] == "active" else row["policy"]
            )
            if eff_planner != row["policy"]:
                raise ValueError("registered and active policies differ")
        expected = author_settings(eff_planner)
        if (plan or {}).get("channel") == "codex_subscription" and _is_model_planner(eff_planner):
            if (eff_planner != "v5-astra" or subscription is None or plan.get("author_settings") != expected
                    or plan.get("ledger") != str(subscription.ledger)
                    or plan.get("registration_sha256") != subscription.registration
                    or str(path.relative_to(subscription.ledger.parent)) != subscription.opportunity):
                raise ValueError("unregistered subscription worker")
            options["subscription"] = subscription
        elif subscription is not None:
            raise ValueError("unregistered subscription channel")
        if eff_planner.partition("+")[0] in {"v5-agy", "v5-agy-recovery"}:
            active = os.environ.get("VERICAP_AGY_LEDGER")
            if (not active or not plan or not plan.get("ledger")
                    or Path(active).resolve() != Path(plan["ledger"]).resolve()):
                raise ValueError("active agy ledger differs from registration")
        if expected and plan:
            if plan.get("author_settings", expected) != expected or plan.get("model", expected["model"]) != expected["model"]:
                raise ValueError("development author differs from registration")
        native(
            path,
            row["index"],
            ep,
            "dev",
            planner=eff_planner,
            layout_base=path.parent,
            outage=row.get("fault") or row.get("outage", 0),
            keyframes=row.get("keyframes", False),
            identity_meta=identity_meta,
            **options,
        )
    else:
        summary = replay(
            path,
            row["index"],
            ep,
            "dev",
            identity_meta=identity_meta,
            **options,
            **replay_options,
        )
        _development_review(path, plan, row, summary)
        atomic_json(path / "row.json", summary)


def _development_review(path, plan, row, result):
    """Keep original endpoints and the registered development gate separate."""
    if plan and "development_review" in plan:
        from cap_harness.validation.common_replay import score_common_receipt
        from cap_harness.validation.evaluators.development import VERSION, review_development

        if (plan["development_review"] != VERSION or plan["phase"] != "dev"
                or plan.get("identity_version") != 3 or row["episode"]["init_mode"] != "seeded"):
            raise ValueError("invalid development review registration")
        score = read(path / "score.json")
        result["development"] = review_development(
            score, read(path / "bindings.json"), row, verdict=score_common_receipt(score)
        )


def snapshot(folder):
    # Include the local working tree and versioned official declaration configs/bundles.
    for pattern in (
        "src/cap_harness/**/*.py",
        "src/cap_harness/configs/**/*.bddl",
        "src/cap_harness/configs/**/*.json",
        "configs/vericap/program-evaluation.json",
        "configs/vericap/declarations-v*.json",
        "scripts/vericap*.py",
    ):
        for source in Path(".").glob(pattern):
            filename = folder / "code" / source
            filename.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, filename)


def _is_model_planner(planner: str) -> bool:
    return any(tok in planner for tok in ("exchange", "agy", "gemini", "astra", "codex"))


def _next_log_path(folder: Path, i: int, phase: str) -> Path:
    base = folder / f"{i:03d}-{phase}.log"
    if not base.exists():
        return base
    k = 1
    while True:
        cand = folder / f"{i:03d}-{phase}-resume{k}.log"
        if not cand.exists():
            return cand
        k += 1


def _reconstruct_complete_row(folder: Path, plan: dict, path: Path, row: dict) -> dict:
    """Reconstruct missing row.json ONLY after full slot identity & score verification."""
    from vericap_libero40_trial import summarize

    from cap_harness.vericap.programs.recovery_audit import verify_slot_identity

    verify_slot_identity(
        path,
        row,
        plan=plan,
        batch_dir=folder,
        expected_snapshot_sha256=plan.get("snapshot_sha256"),
        code_dir=folder / "code",
        require_complete=True,
        verify_existing_row=False,
    )
    record = summarize(path)
    if "variant_v5" in row:
        bundle = folder / plan.get("dev_declarations", "dev-declarations.json")
        previous = os.environ.get("VERICAP_DEV_DECLARATIONS")
        try:
            os.environ["VERICAP_DEV_DECLARATIONS"] = str(bundle.resolve())
            _development_review(path, plan, row, record)
        finally:
            if previous is None:
                os.environ.pop("VERICAP_DEV_DECLARATIONS", None)
            else:
                os.environ["VERICAP_DEV_DECLARATIONS"] = previous
    else:
        _development_review(path, plan, row, record)
    atomic_json(path / "row.json", record)
    return record


def run(folder, plan, jobs, *, resume=False):
    if plan.get("stage") == "5C-development-only":
        raise ValueError("5C requires expansion.roll_window and per-slot receipt review")
    cap = plan.get("jobs", LANE_CAPACITY)
    if any(type(n) is not int or not 1 <= n <= LANE_CAPACITY for n in (jobs, cap)):
        raise ValueError("development batches require 1 to 8 workers")
    jobs = min(jobs, cap)
    from cap_harness.vericap.programs.recovery_audit import (
        AmbiguousDeliveryError,
        RecoveryError,
        compute_snapshot_digest,
        inspect_slot,
        slot_recovery_lock,
        verify_slot_identity,
    )

    source = folder / "code"
    expected_sha = plan.get("snapshot_sha256")
    if expected_sha is not None:
        actual_sha = compute_snapshot_digest(source)
        if actual_sha != expected_sha:
            raise RecoveryError(
                f"batch snapshot changed since registration: expected {expected_sha[:12]}, got {actual_sha[:12]}"
            )

    dev_decl_path = folder / "dev-declarations.json"
    if dev_decl_path.is_file():
        os.environ["VERICAP_DEV_DECLARATIONS"] = str(dev_decl_path.resolve())

    def execute(i):
        row = plan["rows"][i]
        path = folder / row["case"] / f"{row['slot']:04d}"
        with slot_recovery_lock(folder, row["case"], row["slot"]):
            if resume:
                insp = inspect_slot(path, root=folder)
                if insp.status == "complete":
                    if (path / "row.json").is_file():
                        verify_slot_identity(
                            path,
                            row,
                            plan=plan,
                            batch_dir=folder,
                            expected_snapshot_sha256=expected_sha,
                            code_dir=source,
                            require_complete=True,
                            verify_existing_row=True,
                        )
                        record = read(path / "row.json")
                        print(row["case"], row["slot"], "KEEP_COMPLETE", record, flush=True)
                    else:
                        record = _reconstruct_complete_row(folder, plan, path, row)
                        print(row["case"], row["slot"], "REBUILT_ROW_COMPLETE", record, flush=True)
                    return {**row, **record}
                if insp.delivery_ambiguous:
                    raise AmbiguousDeliveryError(
                        f"slot {insp.slot_relpath} has ambiguous delivery ({insp.detail}); refusing native resubmission"
                    )
                if insp.status == "corrupted":
                    raise RecoveryError(f"slot {insp.slot_relpath} is corrupted ({insp.detail})")
                if insp.status == "needs_replay_only":
                    verify_slot_identity(
                        path,
                        row,
                        plan=plan,
                        batch_dir=folder,
                        expected_snapshot_sha256=expected_sha,
                        code_dir=source,
                        require_complete=False,
                        verify_existing_row=False,
                    )
                    phases = ("replay",)
                elif insp.status == "unstarted":
                    phases = ("native", "replay")
                else:
                    raise RecoveryError(
                        f"slot {insp.slot_relpath} has interrupted prefix ({insp.detail}); reconcile in a new batch rather than overwriting"
                    )
            else:
                phases = ("native", "replay")

            if (
                "native" in phases
                and plan.get("identity_version") == 3
                and _is_model_planner(row.get("planner", plan.get("planner", "")))
            ):
                # Halt new model submissions on a sustained service outage. Never resubmit in-flight work.
                finished = []
                for journal in folder.glob("*/*/author_attempts.jsonl"):
                    with journal.open() as stream:
                        for line in stream:
                            if line.endswith("\n"):
                                att = json.loads(line)
                                if att.get("phase") == "finished" and att.get("author_mode") == "model_direct":
                                    finished.append(att)
                recent = sorted(finished, key=lambda a: a.get("finished_at", 0))[-2:]
                if any(a.get("isolation_violation") or a.get("delivery_uncertain") or (a.get("delivery_channel") in ("codex_cli", "agy_cli_auto") and a["status"]!="succeeded") for a in finished) or (
                    len(recent) == 2 and all(a["status"] != "succeeded" for a in recent)
                ):
                    return {**row, "passed": False, "status": "not_started", "error": "author service stopped"}
            env = dict(
                os.environ,
                PYTHONPATH=f"{source}/src:{source}/scripts",
                VERICAP_SIMULATION_FD=str(lane_fd),
                MUJOCO_EGL_DEVICE_ID=str(i % 2),
                CUDA_VISIBLE_DEVICES=str(i % 2),
            )
            if dev_decl_path.is_file():
                env["VERICAP_DEV_DECLARATIONS"] = str(dev_decl_path.resolve())
            for phase in phases:
                log = _next_log_path(folder, i, phase)
                with log.open("xb") as stream:
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            str(source / "scripts" / Path(__file__).name),
                            folder.name,
                            "--worker",
                            str(i),
                            phase,
                        ],
                        env=env,
                        pass_fds=(lane_fd,),
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                if result.returncode:
                    record = dict(passed=False, status="technical_missing", error=log.name)
                    break
            else:
                record = read(path / "row.json")
            print(row["case"], row["slot"], record, flush=True)
            return {**row, **record}

    with development_lane() as lane_fd, ThreadPoolExecutor(max_workers=jobs) as executor:
        rows = list(executor.map(execute, range(len(plan["rows"]))))
    summary = dict(passed=sum(r["passed"] for r in rows), n=len(rows), rows=rows)
    if "development_review" in plan:
        summary["strict"] = sum(r.get("development", {}).get("strict") is True for r in rows)
        summary["losses"] = sum(r.get("development", {}).get("loss") is True for r in rows)
    atomic_json(folder / "summary.json", summary)
    print(summary["passed"], "/", summary["n"], flush=True)
    return int(any(r["status"] != "complete" for r in rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES)[:7])
    p.add_argument("--all40", action="store_true", help="register all 40 original LIBERO tasks (index 0..39)")
    p.add_argument("--resume", action="store_true", help="safely resume an existing batch with recovery guards")
    p.add_argument("--start", type=int)
    p.add_argument(
        "--outage",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="mask N external frames after first witnessed placement",
    )
    practice_group = p.add_mutually_exclusive_group()
    practice_group.add_argument(
        "--practice", choices=("variants", "variants-v5", "r4-comparison", "experience")
    )
    practice_group.add_argument(
        "--recheck", type=Path, help="read the retained rule after experience review"
    )
    p.add_argument(
        "--v5-templates",
        nargs="+",
        default=None,
        help="optional subset of v5 pilot templates for --practice variants-v5",
    )
    p.add_argument(
        "--v5-conditions",
        nargs="+",
        default=None,
        help="optional subset of v5 pilot conditions for --practice variants-v5",
    )
    p.add_argument(
        "--v5-rule-conditions",
        nargs="*",
        default=None,
        help="optional rule-control conditions for --practice variants-v5 (default: Semantic Task)",
    )
    p.add_argument("--count", type=int, default=1)
    p.add_argument(
        "--planner",
        choices=(
            "exchange",
            "grammar",
            "shared",
            "shared-exchange",
            "v5",
            "v5-exchange",
            "v5-exchange+explicit-park",
            "v5-rescan-only+explicit-park",
            "v5-gemini",
            "v5-agy",
            "v5-agy-recovery",
            "v5-agy+explicit-park",
            "v5-agy+no-recovery",
            "v5-astra",
            "v5+no-recovery",
            "v5+rank=current_only+no-recovery",
            "v5+rank=successor_aware+no-recovery",
            "v5+explicit-park",
            "v5+backtrack-rim",
            "v5+backtrack-pkg",
            "v5+land=source",
            "v5+land=fixed90",
            "v5+land=cond",
            "v5+land=lock_source",
            "v5+land=lock_fixed90",
            "v5+land=lock_cond",
            "v5+lookahead=on",
            "v5+lookahead=off",
            "v5-agy+lookahead=on",
            "v5-agy+lookahead=off",
        ),
        default="grammar",
    )
    p.add_argument("--register-only", action="store_true", help="write snapshot and plan.json without launching workers")
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    p.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or args.name == "exchange":
        p.error("invalid batch name")
    folder = BASE / args.name
    if args.worker:
        i, phase = args.worker
        plan = read(folder / "plan.json")
        with development_lane(inherited=os.environ.get("VERICAP_SIMULATION_FD")):
            worker(
                folder,
                plan["rows"][int(i)],
                plan["planner"],
                phase,
                expected_snapshot_sha256=plan.get("snapshot_sha256"),
                plan=plan,
            )
        return 0
    if args.resume:
        plan = read(folder / "plan.json")
        return run(folder, plan, args.jobs, resume=True)
    if args.start is None:
        p.error("choose a new development seed range with --start")
    selected_cases = list(ORIGINAL_40_CASES) if args.all40 else args.cases
    plan = registration(selected_cases, args.start, args.count, args.planner)
    plan.update(
        jobs=args.jobs,
        identity_version=2,
        argv=sys.argv,
        version=args.name,
        repetitions=1,
        pairs=[["single_paired", "double"], ["upper", "upper_clear"]],
        model_limit=3 if _is_model_planner(args.planner) else 0,
        devices="EGL round robin 0,1",
        replay="fresh process, exact reset and issued controls + 10 ticks, retain all failures",
    )
    for row in plan["rows"]:
        row["outage"] = args.outage
    folder.mkdir(parents=True, exist_ok=False)
    if args.practice or args.recheck:
        if args.recheck:
            from vericap_experience import recheck

            practice = recheck(folder, args.start, args.recheck)
            plan.update(
                practice,
                model_limit=0,
                recording="every RGB-D request, raw issued and returned controls",
            )
            for row in plan["rows"]:
                row["keyframes"] = True
        elif args.practice == "variants":
            from vericap_variants import variants

            practice = variants(folder, args.start)
            plan.update(
                practice,
                model_limit=0,
                recording="every RGB-D request, raw issued and returned controls",
            )
            for row in plan["rows"]:
                row["keyframes"] = True
        elif args.practice == "variants-v5":
            from vericap_variants_v5 import build_pilot_5dim

            kw = {"model_planner": args.planner}
            if args.v5_templates is not None:
                kw["templates"] = tuple(args.v5_templates)
            if args.v5_conditions is not None:
                kw["conditions"] = tuple(args.v5_conditions)
            if args.v5_rule_conditions is not None:
                kw["rule_control_conditions"] = tuple(args.v5_rule_conditions)
            practice = build_pilot_5dim(folder, args.start, **kw)
            plan.update(
                practice,
                model_limit=3 if _is_model_planner(args.planner) else 0,
                recording="every RGB-D request, raw issued and returned controls",
            )
        elif args.practice == "r4-comparison":
            from vericap_variants_v5 import build_r4_dev_comparison

            practice = build_r4_dev_comparison(
                folder,
                args.start,
                model_planner=args.planner,
                rule_planner="v5",
            )
            plan.update(
                practice,
                model_limit=3 if _is_model_planner(args.planner) else 0,
                recording="every RGB-D request, raw issued and returned controls",
            )
        else:
            from vericap_experience import experiment

            practice = experiment(folder, args.start)
            plan.update(
                practice,
                model_limit=0,
                recording="every RGB-D request, raw issued and returned controls",
            )
            for row in plan["rows"]:
                row["keyframes"] = True
    snapshot(folder)
    from cap_harness.vericap.programs.recovery_audit import compute_snapshot_digest

    plan["snapshot_sha256"] = compute_snapshot_digest(folder / "code")
    atomic_json(folder / "plan.json", plan)
    if args.register_only:
        print(f"REGISTERED {folder.name}: {len(plan['rows'])} slots snapshot={plan['snapshot_sha256'][:12]}", flush=True)
        return 0
    return run(folder, plan, args.jobs)


if __name__ == "__main__":
    sys.exit(main())
