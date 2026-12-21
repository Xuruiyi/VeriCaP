"""Stage 5E-E2 tests: independent BDDL declarations (250-task audit), adversarial scoring, and prefix recovery."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from cap_harness.libero.adapter import ProceduralRegistry
from cap_harness.validation.common_replay import score_common_receipt
from cap_harness.validation.evaluators import bddl_declarations
from cap_harness.validation.evaluators.bddl_declarations import (
    audit_evaluation_roster,
    generate_declaration_from_bddl,
)
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.vericap.programs.recovery_audit import (
    AmbiguousDeliveryError,
    DuplicateSubmissionError,
    ModelRequestMismatchError,
    RecoveryError,
    RegistrationMismatchError,
    SnapshotMismatchError,
    compute_snapshot_digest,
    guard_slot_submission,
    inspect_slot,
    plan_batch_recovery,
    verify_cached_model_exchange,
)

HERE = Path(__file__).resolve().parents[1]
ARTIFACT_BASE = HERE / "validation-artifacts/vericap-programs"


def _make_receipt(
    declaration,
    *,
    native_goal=True,
    released_map=None,
    support_map=None,
    protect_trace_override=None,
    strategy_steps=5,
):
    """Build a minimal valid v2 common replay receipt to test scoring verdicts."""
    rel_map = released_map if released_map is not None else dict.fromkeys(declaration["released"], True)
    sup_map = (
        support_map
        if support_map is not None
        else {s["item"]: {"supported": True, "weight_fraction": 0.95} for s in declaration["support"]}
    )
    window = declaration["window_ticks"]
    endpoint_samples = [
        {
            "step": strategy_steps + offset,
            "native_goal": native_goal,
            "released": dict(rel_map),
            "support": dict(sup_map),
        }
        for offset in range(window + 1)
    ]
    total_ticks = strategy_steps + window + 1
    protect_trace = []
    stage_trace = []
    for tick in range(total_ticks):
        row = {}
        stage_row = {}
        for name, spec in declaration["protect"].items():
            if protect_trace_override and name in protect_trace_override:
                row[name] = protect_trace_override[name](tick)
            else:
                row[name] = True
            if "stage" in spec:
                stage_row[name] = row[name]
        protect_trace.append(row)
        if tick <= strategy_steps:
            stage_trace.append(stage_row)

    return {
        "scoring_protocol": "vericap-common-ten-v2",
        "scope": declaration["scope"],
        "declaration": declaration,
        "replay_status": "complete",
        "program_status": "ok",
        "strategy_steps": strategy_steps,
        "replay_steps": strategy_steps,
        "scoring_steps": window,
        "initial_layout_matches": True,
        "initial_state_max_error": {"qpos": 0.0, "qvel": 0.0},
        "stop_state_max_error": {"qpos": 0.0, "qvel": 0.0},
        "strategy_native_trace": [False] * strategy_steps + [native_goal],
        "endpoints": endpoint_samples,
        "protection_trace": protect_trace,
        "protection_stage_trace": stage_trace,
        "physical_trace": [{} for _ in range(total_ticks)],
    }


def test_bddl_generator_is_independent_of_policy_parser():
    """E2 requirement: evaluator declaration generator must not import policy language parser."""
    src = inspect.getsource(bddl_declarations)
    assert "cap_harness.vericap.programs" not in src
    assert "semantics" not in src
    assert "extract_obligations" not in src


def test_250_libero_evaluation_roster_static_audit():
    cfg = json.loads((HERE / "configs/vericap/program-evaluation.json").read_text())
    report = audit_evaluation_roster(ProceduralRegistry(), cfg)
    assert report["baseline"] == {"existing_registered": 15, "missing": 235}
    assert report["counts"]["total"] == 250
    assert report["counts"]["existing_verified"] == 15
    assert report["counts"]["generated_verified"] == 235
    assert report["counts"]["manual_review_required"] == 0
    assert report["counts"]["registered_resolvable"] == 250
    # Verify all 9 former exception items are resolved & registered with common_declaration()
    for scope in (
        "libero-pro:libero_goal_swap:3",
        "libero-pro:libero_goal_object:1",
        "libero-pro:libero_goal_object:3",
        "libero-pro:libero_goal_lan:3",
        "libero-pro:libero_goal_task:3",
        "libero-pro:libero_goal_task:7",
        "libero-pro:libero_10_object:2",
        "libero-pro:libero_10_object:3",
        "libero-pro:libero_90:39",
    ):
        decl = common_declaration(scope)
        assert decl["scope"] == scope and decl["native_goal"]


def test_registered_generated_declarations_positive_and_negative_scoring():
    """Validate newly registered E2 declarations through actual common_declaration -> score_common_receipt."""
    # Cover every generated family: yellow_stove geom, yellow_cabinet + implicit open,
    # wooden_cabinet bottom geom, turnoff stove, multi-item basket_object, spatial sibling.
    sample_scopes = (
        "libero-pro:libero_goal_object:1",  # yellow_stove_1_collision_burner
        "libero-pro:libero_goal_object:3",  # yellow_cabinet_1_g16 + opened_top_drawer
        "libero-pro:libero_10_object:3",    # wooden_cabinet_1_g38 + close
        "libero-pro:libero_goal_task:7",    # turnoff flat_stove_1
        "libero-pro:libero_90:39",          # turnoff flat_stove_1
        "libero-pro:libero_10_swap:0",      # multi-item basket + distractors
        "libero-pro:libero_spatial_swap:2", # spatial bowl + sibling protection
    )
    for scope in sample_scopes:
        decl = common_declaration(scope)
        # Positive synthetic physics receipt passes
        assert score_common_receipt(_make_receipt(decl))["independent_success"] is True
        # Negative 1: native goal False fails
        assert score_common_receipt(_make_receipt(decl, native_goal=False))["independent_success"] is False
        # Negative 2: unreleased fails
        if decl["released"]:
            unrel = dict.fromkeys(decl["released"], True)
            unrel[decl["released"][0]] = False
            assert score_common_receipt(_make_receipt(decl, released_map=unrel))["independent_success"] is False
        # Negative 3: wrong support fails
        if decl["support"]:
            bad_sup = {
                s["item"]: {"supported": False, "weight_fraction": 0.1} for s in decl["support"]
            }
            assert score_common_receipt(_make_receipt(decl, support_map=bad_sup))["independent_success"] is False
        # Negative 4: protection loss fails (establish for ticks 0..3 >= establish_ticks=3, lose at tick 4)
        if decl["protect"]:
            first_p = next(iter(decl["protect"]))
            res = score_common_receipt(
                _make_receipt(decl, protect_trace_override={first_p: lambda t: t < 4})
            )
            assert res["independent_success"] is False
            assert res["protection"][first_p]["first_lost"] == 4


def test_bddl_generator_cross_checks_all_40_stage5a_tasks():
    tasks = json.loads((HERE / "results/libero40/tasks.json").read_text())
    bddl_root = HERE / "third_party/LIBERO-PRO/libero/libero/bddl_files"
    for row in tasks:
        rep = generate_declaration_from_bddl(row["scope"], bddl_root / row["bddl"])
        assert rep.existing_registered is True
        assert rep.status == "existing_verified"
        assert rep.declaration["native_goal"] == row["goal"]


def test_adversarial_negative_scoring_catches_all_five_failure_modes():
    """Verify independent scorer rejects: missing item, wrong object, wrong support, unreleased, protection loss."""
    # Multi-item task with distractors: libero_10:0 (alphabet_soup + tomato_sauce in basket)
    decl_pair = common_declaration("libero-pro:libero_10:0")

    # 0. Positive control passes
    pos = score_common_receipt(_make_receipt(decl_pair))
    assert pos["independent_success"] is True

    # 1. Missing item (缺件): second item not supported & native goal False
    missing_item = score_common_receipt(
        _make_receipt(
            decl_pair,
            native_goal=False,
            support_map={
                "alphabet_soup_1": {"supported": True, "weight_fraction": 0.95},
                "tomato_sauce_1": {"supported": False, "weight_fraction": 0.0},
            },
        )
    )
    assert missing_item["independent_success"] is False

    # 2. Wrong object (错物体): distractor moved instead of requested object -> native_goal False + protection lost
    wrong_obj = score_common_receipt(
        _make_receipt(
            decl_pair,
            native_goal=False,
            protect_trace_override={"preserve_cream_cheese_1": lambda t: t < 2},
        )
    )
    assert wrong_obj["independent_success"] is False
    assert wrong_obj["protection"]["preserve_cream_cheese_1"]["first_lost"] == 2

    # 3. Wrong support (错支撑): native_goal True, but weight_fraction < 0.5 (resting on rim/external prop)
    wrong_support = score_common_receipt(
        _make_receipt(
            decl_pair,
            native_goal=True,
            support_map={
                "alphabet_soup_1": {"supported": False, "weight_fraction": 0.12},
                "tomato_sauce_1": {"supported": True, "weight_fraction": 0.95},
            },
        )
    )
    assert wrong_support["independent_success"] is False

    # 4. Not released (未脱手): gripper still touching alphabet_soup_1 during settlement
    unreleased = score_common_receipt(
        _make_receipt(
            decl_pair,
            native_goal=True,
            released_map={"alphabet_soup_1": False, "tomato_sauce_1": True},
        )
    )
    assert unreleased["independent_success"] is False

    # 5. Protection loss (保护失守): single-item task where distractor is disturbed mid-episode
    decl_spatial = common_declaration("libero-pro:libero_spatial:8")
    prot_loss = score_common_receipt(
        _make_receipt(
            decl_spatial,
            native_goal=True,
            protect_trace_override={"preserve_akita_black_bowl_2": lambda t: t < 3},
        )
    )
    assert prot_loss["independent_success"] is False
    assert prot_loss["protection"]["preserve_akita_black_bowl_2"]["first_lost"] == 3


def test_recovery_audit_on_historical_11_interrupted_prefixes():
    """Read-only extraction from actual historical interrupted prefixes in validation-artifacts."""
    if not (ARTIFACT_BASE / "ref2a").is_dir():
        pytest.skip("historical validation-artifacts not present")

    # 1. ref2a had 4 complete, 4 needs_replay_only, 2 interrupted prefixes (oven, push), 1 unstarted (rotate)
    ref2a = plan_batch_recovery(ARTIFACT_BASE / "ref2a")
    assert ref2a["counts"]["complete"] == 4
    assert ref2a["counts"]["needs_replay_only"] == 4
    assert ref2a["counts"]["interrupted_prefix"] == 2
    assert ref2a["counts"]["unstarted"] == 1
    by_case = {s["case"]: s for s in ref2a["slots"]}
    assert by_case["oven"]["issued_ticks"] == 584 and by_case["oven"]["returned_ticks"] == 584
    assert by_case["push"]["issued_ticks"] == 426 and by_case["push"]["returned_ticks"] == 426
    # Completed native slots recommend replay_only (never re-run native!)
    for s in ref2a["slots"]:
        if s["status"] == "needs_replay_only":
            assert s["recommended_action"] == "replay_only"

    # 2. ref2m had ambiguous in-flight delivery: 656 issued vs 655 returned!
    ref2m = plan_batch_recovery(ARTIFACT_BASE / "ref2m")
    assert len(ref2m["ambiguous_delivery_prefixes"]) == 1
    assert ref2m["ambiguous_delivery_prefixes"][0]["issued_ticks"] == 656
    assert ref2m["ambiguous_delivery_prefixes"][0]["returned_ticks"] == 655

    # 3. ref4v had 7 interrupted prefixes, 6 with issued != returned
    ref4v = plan_batch_recovery(ARTIFACT_BASE / "ref4v")
    assert ref4v["counts"]["interrupted_prefix"] == 7
    assert len(ref4v["ambiguous_delivery_prefixes"]) == 6

    # 4. ref4e had 5 completed native slots that only needed replay
    ref4e = plan_batch_recovery(ARTIFACT_BASE / "ref4e")
    assert ref4e["counts"]["needs_replay_only"] == 5

    # 5. Read-only guard check: ALL 7 delivery-ambiguous prefixes MUST be refused for native rerun!
    blocked = 0
    for batch in ("ref2a", "ref2model", "ref2m", "ref4v", "ref4e"):
        root = ARTIFACT_BASE / batch
        for row in json.loads((root / "plan.json").read_text())["rows"]:
            slot = root / row["case"] / f"{row['slot']:04d}"
            state = inspect_slot(slot)
            if state.status == "interrupted_prefix" and state.delivery_ambiguous:
                assert state.recommended_action == "reconcile_before_rerun"
                with pytest.raises(AmbiguousDeliveryError):
                    guard_slot_submission(slot, row, phase="native")
                blocked += 1
    assert blocked == 7


def test_recovery_guards_duplicate_snapshot_registration_and_model_mismatch(tmp_path):
    """Test duplicate submission, version mismatch, registration mismatch, and model request mismatch."""
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "solver.py").write_text("x = 1\n")
    digest = compute_snapshot_digest(code_dir)

    slot = tmp_path / "case" / "0000"
    slot.mkdir(parents=True)
    reg_row = {"case": "case", "slot": 0, "index": 5, "episode": {"suite": "libero_10", "task_id": 0, "seed": 1}}
    (slot / "request.json").write_text(
        json.dumps({"index": 5, "episode": reg_row["episode"], "stage": "dev", "planner": "v5"})
    )
    (slot / "issued.jsonl").write_text('{"action": [0], "before_timestep": 10}\n')
    (slot / "native.jsonl").write_text(
        json.dumps({"seed": 1, "internal_timestep": 10, "selected_init_state_index": None, "qpos": [0.0], "qvel": [0.0]})
        + "\n"
        + '{"action": [0], "internal_timestep": 11}\n'
    )
    (slot / "native.json").write_text(json.dumps({"steps": 1, "program": "ok"}))
    (slot / "events.jsonl").write_text(
        json.dumps({"event": "proposal", "instruction": "test", "author_meta": {"author_mode": "rule", "delivery_channel": "rule"}})
        + "\n"
    )

    # Native already done -> duplicate native rejected, replay allowed!
    with pytest.raises(DuplicateSubmissionError):
        guard_slot_submission(slot, reg_row, phase="native", expected_snapshot_sha256=digest, code_dir=code_dir)
    insp = guard_slot_submission(slot, reg_row, phase="replay", expected_snapshot_sha256=digest, code_dir=code_dir)
    assert insp.recommended_action == "replay_only"

    # Score finalized -> duplicate replay rejected (retains first valid result)
    (slot / "score.json").write_text(json.dumps({"replay_steps": 1, "independent_success": True}))
    with pytest.raises(DuplicateSubmissionError):
        guard_slot_submission(slot, reg_row, phase="replay", expected_snapshot_sha256=digest, code_dir=code_dir)

    # Snapshot mutated -> SnapshotMismatchError
    (code_dir / "solver.py").write_text("x = 2\n")
    with pytest.raises(SnapshotMismatchError):
        guard_slot_submission(slot, reg_row, phase="replay", expected_snapshot_sha256=digest, code_dir=code_dir)

    # Registration mismatch -> RegistrationMismatchError
    slot2 = tmp_path / "case2" / "0000"
    slot2.mkdir(parents=True)
    (slot2 / "request.json").write_text(json.dumps({"index": 99, "episode": {"seed": 999}, "stage": "dev"}))
    with pytest.raises(RegistrationMismatchError):
        guard_slot_submission(slot2, reg_row, phase="native")

    # Model request / view hash mismatch -> ModelRequestMismatchError
    ex = tmp_path / "ex"
    ex.mkdir()
    req = {"instruction": "Turn on the stove", "turn": 0}
    (ex / "request.json").write_text(json.dumps(req))
    (ex / "view.png").write_bytes(b"PNG-A")
    (ex / "reply.py").write_text('turn_on("stove")')
    assert verify_cached_model_exchange(ex, req, b"PNG-A") == 'turn_on("stove")'
    with pytest.raises(ModelRequestMismatchError):
        verify_cached_model_exchange(ex, {"instruction": "Other", "turn": 0}, b"PNG-A")
    with pytest.raises(ModelRequestMismatchError):
        verify_cached_model_exchange(ex, req, b"PNG-B")

    # Incomplete interrupted prefix (issued != returned) cannot be replayed OR naively rerun!
    slot3 = tmp_path / "case3" / "0000"
    slot3.mkdir(parents=True)
    (slot3 / "issued.jsonl").write_text('{"a": 1}\n{"a": 2}\n')
    (slot3 / "native.jsonl").write_text('{"h": 1}\n{"a": 1}\n')
    with pytest.raises(AmbiguousDeliveryError):
        guard_slot_submission(slot3, reg_row, phase="native")
    (slot3 / "native.json").write_text(json.dumps({"steps": 2}))
    with pytest.raises(RecoveryError):
        guard_slot_submission(slot3, reg_row, phase="replay")


def test_r3_detached_snapshot_resolves_all_250_scopes_and_rejects_missing_or_corrupt(tmp_path):
    """5E-E2: Fresh detached snapshot resolves 250/250 scopes without repo cwd; corrupt/missing raises."""
    import os
    import subprocess
    import sys

    from vericap_program_pilot import snapshot

    snap_root = tmp_path / "detached_batch"
    snap_root.mkdir()
    snapshot(snap_root)

    code_dir = snap_root / "code"
    assert (code_dir / "configs/vericap/program-evaluation.json").is_file()
    assert (code_dir / "configs/vericap/declarations-v2.json").is_file()

    # 1. Detached subprocess with cwd=/tmp resolves ALL 250 official scopes identically!
    probe_code = """
import json
from pathlib import Path
from cap_harness.validation.evaluators.common_declarations import common_declaration
cfg = json.loads(Path("configs/vericap/program-evaluation.json").read_text()) if Path("configs/vericap/program-evaluation.json").is_file() else None
assert cfg is None  # proving cwd is detached from repo!
bundle = json.loads(Path(__import__("cap_harness").__file__).resolve().parents[2].joinpath("configs/vericap/declarations-v2.json").read_text())
resolved = 0
for scope, expected in bundle["declarations"].items():
    got = common_declaration(scope)
    assert got == expected, f"mismatch on {scope}"
    resolved += 1
print(f"RESOLVED={resolved}")
"""
    env = {
        **os.environ,
        "PYTHONPATH": f"{code_dir / 'src'}:{code_dir / 'scripts'}",
    }
    res = subprocess.run(
        [sys.executable, "-B", "-c", probe_code],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RESOLVED=250" in res.stdout

    # 2. Version mismatch in declarations-v2.json explicitly raises (never silently degrades to {})
    bundle_file = code_dir / "configs/vericap/declarations-v2.json"
    orig_text = bundle_file.read_text(encoding="utf-8")
    tampered = json.loads(orig_text)
    tampered["declaration_version"] = 999
    bundle_file.write_text(json.dumps(tampered), encoding="utf-8")
    bad_ver = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from cap_harness.validation.evaluators.bddl_declarations import load_registered_bddl_declarations; load_registered_bddl_declarations()",
        ],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_ver.returncode != 0
    assert "version mismatch" in bad_ver.stderr

    # 3. Missing BOTH declarations-v2.json AND program-evaluation.json raises FileNotFoundError (never returns {})
    bundle_file.unlink()
    (code_dir / "configs/vericap/program-evaluation.json").unlink()
    missing = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from cap_harness.validation.evaluators.bddl_declarations import load_registered_bddl_declarations; load_registered_bddl_declarations()",
        ],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode != 0
    assert "FileNotFoundError" in missing.stderr


def test_r3_resume_reconstructs_missing_row_json_and_summary_without_false_failure(tmp_path):
    """5E-E2: --resume on a complete slot missing row.json reconstructs passed=True from score.json."""
    from vericap_program_pilot import run as pilot_run

    batch = tmp_path / "synth_resume_batch"
    code_dir = batch / "code"
    code_dir.mkdir(parents=True)
    (code_dir / "dummy.py").write_text("ok = True\n", encoding="utf-8")
    snap_sha = compute_snapshot_digest(code_dir)

    slot = batch / "single" / "0000"
    (slot / "views").mkdir(parents=True)
    (slot / "views" / "0000-agentview.png").write_bytes(b"PNG")
    (slot / "views" / "0000-agentview.npz").write_bytes(b"NPZ")
    ep_id = {"suite": "libero_object", "task_id": 0, "seed": 68000001}
    row = {"case": "single", "slot": 0, "index": 24, "episode": ep_id}
    (slot / "request.json").write_text(
        json.dumps(
            {
                "index": 24,
                "episode": ep_id,
                "stage": "dev",
                "planner": "v5",
                "snapshot_sha256": snap_sha,
            }
        )
    )
    (slot / "issued.jsonl").write_text(
        "".join(
            json.dumps({"action": [0, 0, 0, 0, 0, 0, 0, 1], "before_timestep": 10 + k}) + "\n"
            for k in range(3)
        )
    )
    (slot / "native.jsonl").write_text(
        json.dumps({"seed": 68000001, "internal_timestep": 10, "selected_init_state_index": None, "qpos": [0.0], "qvel": [0.0]})
        + "\n"
        + "".join(
            json.dumps({"action": [0, 0, 0, 0, 0, 0, 0, 1], "internal_timestep": 11 + k}) + "\n"
            for k in range(3)
        )
    )
    (slot / "events.jsonl").write_text(
        json.dumps(
            {
                "event": "proposal",
                "instruction": "Pick the alphabet soup and place it in the basket",
                "author_meta": {"author_mode": "rule", "delivery_channel": "rule"},
            }
        )
        + "\n"
    )
    (slot / "native.json").write_text(
        json.dumps(
            {
                "steps": 3,
                "program": "ok",
                "error": None,
                "views": 1,
                "keyframes_only": True,
                "wall_s": 1.2,
            }
        )
    )
    decl = common_declaration("libero-pro:libero_object:0")
    receipt = _make_receipt(decl, strategy_steps=3)
    scored = {**receipt, **score_common_receipt(receipt)}
    scored.update({"wall_s": 0.5, "replay_steps": 3, "scoring_steps": 10, "episode": ep_id})
    (slot / "score.json").write_text(json.dumps(scored))
    # Intentionally omit row.json and summary.json!
    assert not (slot / "row.json").exists()
    assert not (batch / "summary.json").exists()

    plan = {"planner": "v5", "snapshot_sha256": snap_sha, "rows": [row]}
    rc = pilot_run(batch, plan, jobs=1, resume=True)
    assert rc == 0
    rebuilt_row = json.loads((slot / "row.json").read_text(encoding="utf-8"))
    assert rebuilt_row["passed"] is True
    assert rebuilt_row["independent"] is True
    assert rebuilt_row["status"] == "complete"
    summary = json.loads((batch / "summary.json").read_text(encoding="utf-8"))
    assert summary["passed"] == 1 and summary["n"] == 1


def test_r3_v5_5dim_pilot_builder_generates_36_valid_paired_slots_and_dev_registry(tmp_path, monkeypatch):
    """5-dim pilot builder produces 28 model + 8 paired rule controls with verified v2 dev declarations."""
    from vericap_variants_v5 import build_pilot_5dim

    batch = tmp_path / "pilot_5dim_dry"
    batch.mkdir()
    plan = build_pilot_5dim(batch, start=68100000, model_planner="v5-agy", rule_planner="v5")
    assert plan["invalid"] == []
    rows = plan["rows"]
    assert len(rows) == 36
    model_rows = [r for r in rows if r["arm"] == "auto_model"]
    rule_rows = [r for r in rows if r["arm"] == "rule_control"]
    assert len(model_rows) == 28
    assert len(rule_rows) == 8
    assert all(r["planner"] == "v5-agy" for r in model_rows)
    assert all(r["planner"] == "v5" for r in rule_rows)

    # Every rule control shares exact BDDL SHA-256, declaration scope, and episode seed with its model pair
    by_case = {r["case"]: r for r in rows}
    for rr in rule_rows:
        mr = by_case[rr["paired_with"]]
        assert rr["episode"] == mr["episode"]
        assert rr["variant_v5"]["bddl_sha256"] == mr["variant_v5"]["bddl_sha256"]
        assert rr["variant_v5"]["declaration_scope"] == mr["variant_v5"]["declaration_scope"]

    # Batch-local dev-declarations.json resolves all 28 scopes via common_declaration when configured,
    # rejects tampering, and never leaks into official scopes
    reg_file = batch / "dev-declarations.json"
    assert reg_file.is_file()
    monkeypatch.setenv("VERICAP_DEV_DECLARATIONS", str(reg_file))
    for mr in model_rows:
        scope = mr["variant_v5"]["declaration_scope"]
        decl = common_declaration(scope)
        assert decl["declaration_version"] == 2
        assert decl["scope"] == scope
        assert score_common_receipt(_make_receipt(decl))["independent_success"] is True

    # Tampered dev-declarations.json raises ValueError
    tampered = json.loads(reg_file.read_text(encoding="utf-8"))
    tampered["bundle_sha256"] = "0" * 64
    reg_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        common_declaration(model_rows[0]["variant_v5"]["declaration_scope"])


def test_r4_e2_soup_to_ketchup_misattribution_and_identity_regressions(tmp_path, monkeypatch):
    """R4 E2: isolated regression of R3 soup->ketchup misattribution, author swap, wrong version, wrong row, unidentifiable slot, and valid recovery."""
    import shutil

    from vericap_program_pilot import run as pilot_run

    src_batch = ARTIFACT_BASE / "ref5c_r3_pilot_5dim_v3"
    if not src_batch.is_dir():
        pytest.skip("R3 pilot batch not present")

    src_plan = json.loads((src_batch / "plan.json").read_text(encoding="utf-8"))
    by_case = {r["case"]: r for r in src_plan["rows"]}
    task_row = by_case["single__Task"]

    def make_isolated_batch(name: str, row_spec: dict, copy_from_case: str, *, drop_row: bool = True):
        b = tmp_path / name
        shutil.copytree(src_batch / "code", b / "code")
        shutil.copy2(src_batch / "dev-declarations.json", b / "dev-declarations.json")
        bddl_rel = row_spec["variant_v5"]["bddl_relpath"]
        (b / bddl_rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_batch / bddl_rel, b / bddl_rel)
        dst_slot = b / row_spec["case"] / f"{row_spec['slot']:04d}"
        shutil.copytree(src_batch / copy_from_case / "0000", dst_slot)
        if drop_row and (dst_slot / "row.json").is_file():
            (dst_slot / "row.json").unlink()
        plan = {
            "planner": src_plan["planner"],
            "snapshot_sha256": src_plan["snapshot_sha256"],
            "dev_declarations": "dev-declarations.json",
            "dev_declarations_sha256": src_plan["dev_declarations_sha256"],
            "rows": [row_spec],
        }
        (b / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        return b, plan, dst_slot

    # Forbid worker spawning throughout these recovery identity tests
    def forbid_spawn(*_a, **_kw):
        raise AssertionError("worker subprocess must NOT be launched during recovery identity test")

    import subprocess

    monkeypatch.setattr(subprocess, "run", forbid_spawn)

    # 1. R3 counterexample: single__Original (alphabet soup, 613 steps) placed at single__Task (ketchup/tomato sauce, 622 steps)
    #    SAME index=24, SAME episode.seed=68122001, DIFFERENT variant -> MUST REJECT!
    b_soup, p_soup, s_soup = make_isolated_batch("soup_into_task_missing_row", task_row, "single__Original", drop_row=True)
    with pytest.raises(RegistrationMismatchError):
        pilot_run(b_soup, p_soup, jobs=1, resume=True)
    assert not (s_soup / "row.json").exists()

    # 1b. Same misattribution even when row.json IS present -> MUST REJECT preserving existing wrong row!
    b_soup2, p_soup2, _ = make_isolated_batch("soup_into_task_with_row", task_row, "single__Original", drop_row=False)
    with pytest.raises(RegistrationMismatchError):
        pilot_run(b_soup2, p_soup2, jobs=1, resume=True)

    # 2. Same variant, DIFFERENT author: single__Task__rule (rule v5) placed at single__Task (v5-agy) -> MUST REJECT!
    b_auth, p_auth, s_auth = make_isolated_batch("rule_into_model", task_row, "single__Task__rule", drop_row=True)
    with pytest.raises(RegistrationMismatchError, match=r"author_mode|delivery_channel"):
        pilot_run(b_auth, p_auth, jobs=1, resume=True)
    assert not (s_auth / "row.json").exists()

    # 3. Wrong snapshot version -> MUST REJECT with SnapshotMismatchError!
    b_ver, p_ver, _ = make_isolated_batch("wrong_version", task_row, "single__Task", drop_row=False)
    (b_ver / "code" / "tamper.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RecoveryError):
        pilot_run(b_ver, p_ver, jobs=1, resume=True)

    # 4. Tampered existing row.json (wrong steps or flipped passed flag) -> MUST REJECT!
    b_row, p_row, s_row = make_isolated_batch("tampered_row", task_row, "single__Task", drop_row=False)
    bad_row = json.loads((s_row / "row.json").read_text(encoding="utf-8"))
    bad_row["steps"] = 999
    (s_row / "row.json").write_text(json.dumps(bad_row), encoding="utf-8")
    with pytest.raises(RegistrationMismatchError, match=r"row\.json steps mismatch"):
        pilot_run(b_row, p_row, jobs=1, resume=True)

    # 5. Unidentifiable slot (stripped events.jsonl and planner) -> MUST REJECT!
    b_unid, p_unid, s_unid = make_isolated_batch("unidentifiable", task_row, "single__Task", drop_row=True)
    (s_unid / "events.jsonl").unlink()
    with pytest.raises(RegistrationMismatchError, match="missing author provenance"):
        pilot_run(b_unid, p_unid, jobs=1, resume=True)

    # 6. VALID isolated copy of single__Task missing row.json and summary.json -> accurately recovers 622 steps, passed=True!
    b_ok, p_ok, s_ok = make_isolated_batch("valid_copy", task_row, "single__Task", drop_row=True)
    assert not (s_ok / "row.json").exists() and not (b_ok / "summary.json").exists()
    rc = pilot_run(b_ok, p_ok, jobs=1, resume=True)
    assert rc == 0
    rebuilt = json.loads((s_ok / "row.json").read_text(encoding="utf-8"))
    assert rebuilt["passed"] is True and rebuilt["steps"] == 622 and rebuilt["replay_steps"] == 622
    summary = json.loads((b_ok / "summary.json").read_text(encoding="utf-8"))
    assert summary["passed"] == 1 and summary["n"] == 1


def test_r4_e2_concurrent_resume_submits_once_and_native_only_runs_replay_only(tmp_path):
    """R4 E2: two competing --resume processes on the same slot submit ONCE; native-only runs replay only."""
    batch = tmp_path / "concurrent_batch"
    code_dir = batch / "code"
    (code_dir / "scripts").mkdir(parents=True)
    (code_dir / "src").mkdir(parents=True)

    ep_id = {"suite": "libero_object", "task_id": 0, "seed": 69000001}
    decl = common_declaration("libero-pro:libero_object:0")
    receipt = _make_receipt(decl, strategy_steps=2)
    scored = {**receipt, **score_common_receipt(receipt)}
    scored.update({"wall_s": 0.1, "replay_steps": 2, "scoring_steps": 10, "episode": ep_id})

    # Fake worker script inside snapshot code/scripts/vericap_program_pilot.py that records EVERY invocation!
    calls_log = batch / "worker_invocations.jsonl"
    fake_worker_code = f"""
import json, sys, time
from pathlib import Path
from cap_harness.artifacts import atomic_json

batch = Path({str(batch)!r})
calls_log = Path({str(calls_log)!r})
plan = json.loads((batch / "plan.json").read_text())
idx = int(sys.argv[3])
phase = sys.argv[4]
row = plan["rows"][idx]
slot = batch / row["case"] / f"{{row['slot']:04d}}"
with calls_log.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"case": row["case"], "phase": phase, "ts": time.time()}}) + "\\n")
time.sleep(0.25)
if phase == "native":
    (slot / "views").mkdir(parents=True, exist_ok=True)
    (slot / "views" / "0000-agentview.png").write_bytes(b"PNG")
    (slot / "views" / "0000-agentview.npz").write_bytes(b"NPZ")
    atomic_json(slot / "request.json", {{"index": row["index"], "episode": row["episode"], "stage": "dev", "planner": "v5"}})
    (slot / "issued.jsonl").write_text(
        json.dumps({{"action": [0,0,0,0,0,0,0,1], "before_timestep": 10}}) + "\\n"
        + json.dumps({{"action": [0,0,0,0,0,0,0,1], "before_timestep": 11}}) + "\\n"
    )
    (slot / "native.jsonl").write_text(
        json.dumps({{"seed": row["episode"]["seed"], "internal_timestep": 10, "selected_init_state_index": None, "qpos": [0.0], "qvel": [0.0]}}) + "\\n"
        + json.dumps({{"action": [0,0,0,0,0,0,0,1], "internal_timestep": 11}}) + "\\n"
        + json.dumps({{"action": [0,0,0,0,0,0,0,1], "internal_timestep": 12}}) + "\\n"
    )
    (slot / "events.jsonl").write_text(
        json.dumps({{"event": "proposal", "instruction": "test", "author_meta": {{"author_mode": "rule", "delivery_channel": "rule"}}}}) + "\\n"
    )
    atomic_json(slot / "native.json", {{"steps": 2, "program": "ok", "error": None, "views": 1, "keyframes_only": True, "wall_s": 0.2}})
elif phase == "replay":
    scored_payload = json.loads({json.dumps(json.dumps(scored))})
    scored_payload["episode"] = row["episode"]
    atomic_json(slot / "score.json", scored_payload)
    atomic_json(slot / "row.json", {{"passed": True, "independent": True, "lost": {{}}, "status": "complete", "program": "ok", "steps": 2, "replay_steps": 2, "scoring_steps": 10, "error": None, "wall_s": 0.3, "video_bytes": 0}})
"""
    (code_dir / "scripts" / "vericap_program_pilot.py").write_text(fake_worker_code, encoding="utf-8")
    snap_sha = compute_snapshot_digest(code_dir)

    # Slot 0: unstarted (two competing processes will race on it!)
    row0 = {"case": "unstarted_case", "slot": 0, "index": 24, "episode": ep_id}
    # Slot 1: native already complete, ONLY replay missing!
    ep_id1 = {"suite": "libero_object", "task_id": 0, "seed": 69000002}
    row1 = {"case": "native_only_case", "slot": 0, "index": 24, "episode": ep_id1}
    slot1 = batch / "native_only_case" / "0000"
    (slot1 / "views").mkdir(parents=True)
    (slot1 / "views" / "0000-agentview.png").write_bytes(b"PNG")
    (slot1 / "views" / "0000-agentview.npz").write_bytes(b"NPZ")
    (slot1 / "request.json").write_text(json.dumps({"index": 24, "episode": ep_id1, "stage": "dev", "planner": "v5"}))
    (slot1 / "issued.jsonl").write_text(
        json.dumps({"action": [0, 0, 0, 0, 0, 0, 0, 1], "before_timestep": 10}) + "\n"
        + json.dumps({"action": [0, 0, 0, 0, 0, 0, 0, 1], "before_timestep": 11}) + "\n"
    )
    (slot1 / "native.jsonl").write_text(
        json.dumps({"seed": 69000002, "internal_timestep": 10, "selected_init_state_index": None, "qpos": [0.0], "qvel": [0.0]}) + "\n"
        + json.dumps({"action": [0, 0, 0, 0, 0, 0, 0, 1], "internal_timestep": 11}) + "\n"
        + json.dumps({"action": [0, 0, 0, 0, 0, 0, 0, 1], "internal_timestep": 12}) + "\n"
    )
    (slot1 / "events.jsonl").write_text(
        json.dumps({"event": "proposal", "instruction": "test", "author_meta": {"author_mode": "rule", "delivery_channel": "rule"}}) + "\n"
    )
    (slot1 / "native.json").write_text(
        json.dumps({"steps": 2, "program": "ok", "error": None, "views": 1, "keyframes_only": True, "wall_s": 0.2})
    )

    plan = {"planner": "v5", "snapshot_sha256": snap_sha, "rows": [row0, row1]}
    (batch / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

    # Launch TWO independent OS processes running pilot_run(..., resume=True) concurrently!
    import os
    import subprocess
    import sys

    runner_code = f"""
from pathlib import Path
import json
from vericap_program_pilot import run
batch = Path({str(batch)!r})
plan = json.loads((batch / "plan.json").read_text())
raise SystemExit(run(batch, plan, jobs=2, resume=True))
"""
    env = dict(os.environ, PYTHONPATH=f"{HERE / 'src'}:{HERE / 'scripts'}")
    p1 = subprocess.Popen([sys.executable, "-B", "-c", runner_code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p2 = subprocess.Popen([sys.executable, "-B", "-c", runner_code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out1, err1 = p1.communicate(timeout=30)
    out2, err2 = p2.communicate(timeout=30)
    assert p1.returncode == 0, f"p1 failed: {out1}\n{err1}"
    assert p2.returncode == 0, f"p2 failed: {out2}\n{err2}"

    invocations = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Slot 0 (unstarted): native ONCE, replay ONCE across BOTH competing processes!
    s0_calls = [c["phase"] for c in invocations if c["case"] == "unstarted_case"]
    assert s0_calls == ["native", "replay"], f"expected single native+replay, got {s0_calls}"
    # Slot 1 (native_only): ZERO native calls, replay ONCE!
    s1_calls = [c["phase"] for c in invocations if c["case"] == "native_only_case"]
    assert s1_calls == ["replay"], f"expected replay only, got {s1_calls}"


def test_r4_e2_r3_ambiguous_340_339_refused_and_auto_directory_scanner_matches_24_batches_191_slots():
    """R4 E2: R3 340/339 ambiguous prefix refused; auto scanner reconciles 24 R3 batches / 191 slots without hardcoding."""
    from cap_harness.vericap.programs.recovery_audit import audit_batches_directory

    if not (ARTIFACT_BASE / "ref5d_r3_lock_cond").is_dir():
        pytest.skip("R3 validation-artifacts not present")

    # 1. Verify R3's 340 issued / 339 returned prefix is refused by guard_slot_submission
    r3_ambig_batch = ARTIFACT_BASE / "ref5d_r3_lock_cond"
    r3_plan = json.loads((r3_ambig_batch / "plan.json").read_text(encoding="utf-8"))
    target_row = next(r for r in r3_plan["rows"] if r["case"] == "d5_soup_plate_bottle_y")
    target_slot = r3_ambig_batch / target_row["case"] / f"{target_row['slot']:04d}"
    insp = inspect_slot(target_slot)
    assert insp.issued_ticks == 340 and insp.returned_ticks == 339 and insp.delivery_ambiguous
    with pytest.raises(AmbiguousDeliveryError):
        guard_slot_submission(target_slot, target_row, phase="native", plan=r3_plan, batch_dir=r3_ambig_batch)

    # 2. Automatic directory scan (no hardcoded batch names, strictly read-only)
    report = audit_batches_directory(ARTIFACT_BASE, pattern="ref5*_r3*")
    t = report["totals"]
    assert t["batches"] == 24
    assert t["planned"] == 191
    assert t["passed"] == 133
    assert t["failed"] == 7
    assert t["unknown"] == 34
    assert t["native_only"] == 5
    assert t["interrupted_ambiguous"] == 1
    assert t["interrupted_clean"] == 2
    assert t["unstarted"] == 9
    assert t["corrupted"] == 0
    assert t["identity_mismatch"] == 0
    assert t["issued_ticks"] == 112703
    assert t["returned_ticks"] == 112702
    assert t["replay_steps"] == 109023
    assert t["settlement_steps"] == 1400
    assert len(report["ambiguous_slots"]) == 1
    assert report["ambiguous_slots"][0]["issued_ticks"] == 340
    assert report["ambiguous_slots"][0]["returned_ticks"] == 339


def test_r4_explicit_wine_bottle_protection_binding_and_three_continuous_trajectories(tmp_path, monkeypatch):
    """R4 Protection: unregistered language protection rejected; registered design obligation binds window & tol.

    Scorer checks mid-trajectory return-to-origin violation, clean trajectory, and missing observations.
    """
    from math import radians

    from vericap_variants_v5 import transform_replace_language, transform_replace_section

    base_bddl = (
        HERE
        / "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.bddl"
    ).read_text(encoding="utf-8")
    # Build upper__Task BDDL with language adding 'without moving the wine bottle'
    mod_bddl = transform_replace_language(
        base_bddl, "put the bowl on top of the cabinet without moving the wine bottle"
    )
    mod_bddl = transform_replace_section(
        mod_bddl,
        ":obj_of_interest",
        "(:obj_of_interest\n    akita_black_bowl_1\n    wooden_cabinet_1_top_side\n  )",
    )
    mod_bddl = transform_replace_section(
        mod_bddl,
        ":goal",
        "(:goal\n    (And (On akita_black_bowl_1 wooden_cabinet_1_top_side))\n  )",
    )
    bddl_file = tmp_path / "upper_protect_wine.bddl"
    bddl_file.write_text(mod_bddl, encoding="utf-8")

    # 1. R3 counterexample: language edited WITHOUT binding design_obligations -> MUST NOT mark generated_verified!
    rep_missing = generate_declaration_from_bddl("dev-variant:upper_wine_unregistered", bddl_file)
    assert rep_missing.status == "manual_review_required"
    assert any("missing_design_protection_obligation:wine_bottle_1" in f for f in rep_missing.review_flags)

    # 2. Proper variant design_obligations binding instance, full window, and tolerance -> verified & bound!
    design_ob = {
        "protect_objects": [
            {
                "instance": "wine_bottle_1",
                "translation_m": 0.02,
                "tilt_rad": radians(15),
                "window": {"start_tick": 0, "end": "settlement_end"},
            }
        ]
    }
    rep_ok = generate_declaration_from_bddl(
        "dev-variant:upper_wine_registered", bddl_file, design_obligations=design_ob
    )
    assert rep_ok.status == "generated_verified", f"unexpected flags: {rep_ok.review_flags}"
    decl = rep_ok.declaration
    assert "preserve_wine_bottle_1" in decl["protect"]
    pspec = decl["protect"]["preserve_wine_bottle_1"]
    assert pspec["object"] == "wine_bottle_1"
    assert pspec["translation_m"] == pytest.approx(0.02)
    assert pspec["window"] == {"start_tick": 0, "end": "settlement_end"}

    # Mismatched design obligation (wrong object or conflicting with goal) -> rejected!
    rep_mismatch = generate_declaration_from_bddl(
        "dev-variant:upper_wine_mismatch",
        bddl_file,
        design_obligations={
            "protect_objects": [
                {
                    "instance": "cream_cheese_1",
                    "translation_m": 0.02,
                    "tilt_rad": radians(15),
                    "window": {"start_tick": 0, "end": "settlement_end"},
                }
            ]
        },
    )
    assert rep_mismatch.status == "manual_review_required"

    # Register dev declaration temporarily so score_common_receipt validates it end-to-end
    import hashlib

    decls_table = {decl["scope"]: decl}
    raw_sha = hashlib.sha256(
        json.dumps(decls_table, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    dev_bundle = tmp_path / "dev-declarations.json"
    dev_bundle.write_text(
        json.dumps(
            {
                "declaration_version": 2,
                "registry_kind": "dev_variants_only",
                "count": 1,
                "bundle_sha256": raw_sha,
                "declarations": decls_table,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("VERICAP_DEV_DECLARATIONS", str(dev_bundle))

    # 3a. Trajectory A: violates tolerance mid-trajectory (tick 2), then RETURNS to original pose (ticks 3..15 True)!
    #     Continuous protection MUST still fail at first_lost=2!
    r_transient = score_common_receipt(
        _make_receipt(
            decl,
            strategy_steps=5,
            protect_trace_override={"preserve_wine_bottle_1": lambda t: t != 2},
        )
    )
    assert r_transient["independent_success"] is False
    assert r_transient["score_status"] == "false"
    assert r_transient["protection"]["preserve_wine_bottle_1"]["first_lost"] == 2
    assert r_transient["protection"]["preserve_wine_bottle_1"]["satisfied"] is False

    # 3b. Trajectory B: stays within tolerance across entire strategy + 10 settlement ticks -> passes!
    r_clean = score_common_receipt(_make_receipt(decl, strategy_steps=5))
    assert r_clean["independent_success"] is True
    assert r_clean["score_status"] == "true"
    assert r_clean["protection"]["preserve_wine_bottle_1"]["first_lost"] is None
    assert r_clean["protection"]["preserve_wine_bottle_1"]["satisfied"] is True

    # 3c. Trajectory C: missing observation sample (tick 3 is None) -> MUST NOT be marked verified or passed!
    r_missing = score_common_receipt(
        _make_receipt(
            decl,
            strategy_steps=5,
            protect_trace_override={"preserve_wine_bottle_1": lambda t: None if t == 3 else True},
        )
    )
    assert r_missing["independent_success"] is None
    assert r_missing["score_status"] == "unknown"
    assert r_missing["protection"]["preserve_wine_bottle_1"]["satisfied"] is None
    assert r_missing["protection"]["preserve_wine_bottle_1"]["first_lost"] is None


def test_r4_80slot_builder_registration_and_static_250_official_scope_unchanged(tmp_path):
    """R4: build_r4_dev_comparison produces exact 80-slot design; 250 official LIBERO declarations unchanged."""
    from vericap_variants_v5 import build_r4_dev_comparison

    # 1. Rejects historical exposed seed ranges
    with pytest.raises(ValueError, match="historical exposed"):
        build_r4_dev_comparison(tmp_path / "bad_seed", 68120000)

    # 2. Builds exact 80-slot comparison on fresh dev seeds
    out = tmp_path / "r4_80"
    plan = build_r4_dev_comparison(out, 69100000, model_planner="v5-agy", rule_planner="v5")
    rows = plan["rows"]
    assert len(rows) == 80
    assert plan["counts"]["original_40_model"] == 40
    assert plan["counts"]["directed_variants_model"] == 24
    assert plan["counts"]["paired_rule_controls"] == 16
    assert plan["counts"]["novel_task_variants_vs_orig40"] == 8
    assert plan["counts"]["explicit_protection_task_variants"] == 2
    assert plan["counts"]["physical_axes"] == {"Position": 2, "Object": 3, "Environment": 3}

    # Verify deduplication: the 8 variant templates reuse exact seeds of their original_40 slots
    orig_seeds = {r["index"]: r["episode"]["seed"] for r in rows if r["group"] == "original_40"}
    assert len(orig_seeds) == 40
    for r in rows:
        if r["group"] != "original_40":
            assert r["episode"]["seed"] == orig_seeds[r["index"]]
            assert r["variant_v5"]["variant_params_sha256"]

    # Verify all 3 Object variants have real 3D geometry scale (not tint-only!)
    obj_rows = [r for r in rows if r["group"] == "variant_physical_object"]
    assert len(obj_rows) == 3
    for r in obj_rows:
        assert "scale_object" in r["variant_v5"] and "scale_xyz" in r["variant_v5"]

    # Verify both explicit protection Task variants carry continuous protect_objects in dev-declarations.json
    dev_decls = json.loads((out / "dev-declarations.json").read_text(encoding="utf-8"))["declarations"]
    prot_rows = [r for r in rows if r["arm"] == "auto_model" and r.get("explicit_protection")]
    assert len(prot_rows) == 2
    for r in prot_rows:
        scope = r["variant_v5"]["declaration_scope"]
        decl = dev_decls[scope]
        assert "preserve_wine_bottle_1" in decl["protect"]
        assert decl["protect"]["preserve_wine_bottle_1"]["window"] == {
            "start_tick": 0,
            "end": "settlement_end",
        }

    # Verify 16 paired rule controls match exact BDDL/seed/declaration of their model twin
    by_case = {r["case"]: r for r in rows}
    rule_rows = [r for r in rows if r["arm"] == "rule_control"]
    assert len(rule_rows) == 16
    for rr in rule_rows:
        twin = by_case[rr["paired_with"]]
        assert rr["episode"] == twin["episode"]
        assert rr["instruction"] == twin["instruction"]
        assert rr["variant_v5"]["bddl_sha256"] == twin["variant_v5"]["bddl_sha256"]
        assert rr["variant_v5"]["declaration_sha256"] == twin["variant_v5"]["declaration_sha256"]

    # 3. Static 250-scope official LIBERO declaration check (zero official runs!)
    cfg = json.loads((HERE / "configs/vericap/program-evaluation.json").read_text())
    audit_250 = audit_evaluation_roster(ProceduralRegistry(), cfg)
    assert audit_250["counts"]["total"] == 250
    assert audit_250["counts"]["existing_verified"] == 15
    assert audit_250["counts"]["generated_verified"] == 235
    assert audit_250["counts"]["manual_review_required"] == 0
    assert audit_250["counts"]["registered_resolvable"] == 250
