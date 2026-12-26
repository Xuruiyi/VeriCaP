"""R12 static 130-slot interleaved 4-block design (NO resets, NO calls, NO launch authority).

Strictly separate from R11 locks and all prior exposures. Freezes per-slot geometry retry
envelopes (`+1000` x 5 max) inside the immutable lock so effective seeds always derive
deterministically from the signed registration.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys

from vericap_program_pilot import BASE, CASES, ORIGINAL_40_CASES

from cap_harness.vericap.programs.author_settings import author_settings

REPO = Path(__file__).resolve().parents[1]
# The host must also work from the normal src:scripts environment.
TEMPLATES = REPO / "results/vericap-stage5-r6-admission"
if str(TEMPLATES) not in sys.path:
    sys.path.insert(0, str(TEMPLATES))
from panel_design import BENCH as BASE_BENCH  # noqa: E402
from panel_design import PAIRED_COMBOS, PAIRS, SINGLES, recipe  # noqa: E402

SEED_BASE = 84000000
SEED_RANGE = (84000000, 84099999)
MOBILE_SEED_BASE = 84090001
GEOM_RETRY_STEP = 1000
MAX_GEOM_RETRY_PER_SLOT = 5
PLATFORM_BLOCKS = [
    ["Panda", "IIWA", "UR5e"],
    ["PhysX", "start_a"],
    ["start_b", "dual_handover", "dual_handover_empty_stroke_limited"],
    ["Panda_socket", "Panda_socket_offset"],
]
PANEL_ATTEMPTS_MAX = 150
DEFAULT_LEDGER_PATH = (BASE / ".agy-author/attempts-r14.jsonl").resolve()
LEGACY_HISTORY_PATH = REPO / "results/vericap-stage5-r8/r8j/exposure.json"
OVERLAP_HARD_TOL_M = 1e-6
OVERLAP_NEAR_TOL_M = 1e-3
ALLOWED_DESIGN_STAGES = frozenset({"5-initial", "prospective-static-only"})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
DRAFT_HANDOFF_LOCKS = (
    REPO / "results/vericap-stage5-r12/future_130_r12_draft.json",
    REPO / "results/vericap-stage5-r13/future_130_r13_draft.json",
)
PRIOR_LOCKS = (
    REPO / "results/vericap-stage5-r6-admission/r6m/panel-lock.json",
    REPO / "results/vericap-stage5-r7/r7d/panel-lock.json",
    REPO / "results/vericap-stage5-r8/r8j/panel-lock.json",
    REPO / "results/vericap-stage5-r11/panel-lock-v1-preflight-rejected.json",
    REPO / "results/vericap-stage5-r11/panel-lock.json",
)


def r12_bench() -> dict:
    bench = deepcopy(BASE_BENCH)
    bench["handover"]["cases"] = ["dual_handover", "dual_handover_empty_stroke_limited"]
    bench["mobile"]["poses"][0]["seed"] = MOBILE_SEED_BASE
    bench["mobile"]["poses"][1]["seed"] = MOBILE_SEED_BASE + 1
    return bench


def prospective_r12() -> tuple[list[dict], dict[str, list[int]]]:
    rows: list[dict] = []
    retries: dict[str, list[int]] = {}

    def add(i: int, group: str, axes: list[str], n: int, paired: bool) -> None:
        name = ORIGINAL_40_CASES[i]
        suite, task, index = CASES[name]
        assert index == i and suite != "libero_practice"
        key = f"{group}_{n:02d}"
        seed = SEED_BASE + {"Original": 0, "Single": 10000, "Combination": 20000}[group] + n
        block = i // 10
        rows.append(
            {
                "key": key,
                "block": block,
                "group": group,
                "template": name,
                "index": i,
                "suite": suite,
                "task_id": task,
                "axes": list(axes),
                "model": "v5-agy",
                "rule_control": "v5" if paired else None,
                "seed": seed,
                "transform": recipe(i, axes, n),
            }
        )
        retries[key] = [seed + (k + 1) * GEOM_RETRY_STEP for k in range(MAX_GEOM_RETRY_PER_SLOT)]

    for i in range(40):
        add(i, "Original", [], i, False)
    for i in range(40):
        (axis,) = [k for k, ids in SINGLES.items() if i in ids]
        add(i, "Single", [axis], i, axis in ("Task", "Semantic"))
    for k, (pair, indices) in enumerate(zip(combinations(SINGLES, 2), PAIRS, strict=True)):
        for j, index in enumerate(indices):
            add(index, "Combination", list(pair), k * 2 + j, index in PAIRED_COMBOS)
    return rows, retries


def interleave_blocks(rows: list[dict], platform_blocks: list[list[str]]) -> list[dict]:
    order: list[dict] = []
    for b in range(4):
        b_rows = [r for r in rows if r["block"] == b]
        orig = [r for r in b_rows if r["group"] == "Original"]
        single = [r for r in b_rows if r["group"] == "Single"]
        combo = [r for r in b_rows if r["group"] == "Combination"]
        assert len(orig) == 10 and len(single) == 10 and len(combo) == 5
        assert Counter(r["axes"][0] for r in single) == dict.fromkeys(SINGLES, 2)
        paired_count = sum(bool(r["rule_control"]) for r in b_rows)
        assert paired_count == 5, f"block {b} has {paired_count} rule pairs"
        for item in orig + single + combo:
            order.append({"kind": "libero", "block": b, "key": item["key"], "arm": "model"})
            if item["rule_control"]:
                order.append(
                    {
                        "kind": "libero",
                        "block": b,
                        "key": item["key"] + "_rule",
                        "arm": "rule",
                        "paired_with": item["key"],
                    }
                )
        for pk in platform_blocks[b]:
            order.append({"kind": "platform", "block": b, "key": pk, "arm": "platform"})
    counts = [sum(1 for e in order if e["block"] == b) for b in range(4)]
    assert counts == [33, 32, 33, 32], f"unexpected block counts: {counts}"
    assert len(order) == 130
    return order


def _is_finite_num(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _coord_max_diff(a: object, b: object) -> float | None:
    """Recursively compute max absolute numerical difference; None if schema/types mismatch."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return None
        worst = 0.0
        for k in a:
            d = _coord_max_diff(a[k], b[k])
            if d is None:
                return None
            worst = max(worst, d)
        return worst
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return None
        worst = 0.0
        for x, y in zip(a, b, strict=True):
            d = _coord_max_diff(x, y)
            if d is None:
                return None
            worst = max(worst, d)
        return worst
    if _is_finite_num(a) and _is_finite_num(b):
        return abs(float(a) - float(b))
    if a == b and type(a) is type(b):
        return 0.0
    return None


def _validate_platform_coords(bench: dict) -> None:
    """Verify all platform physical coordinate fields are present and finite."""
    if not isinstance(bench, dict):
        raise ValueError("platforms must be a dict")
    mobile = bench.get("mobile")
    if not isinstance(mobile, dict) or not isinstance(mobile.get("poses"), list) or not isinstance(mobile.get("cases"), list):
        raise ValueError("incomplete mobile platform configuration")
    if len(mobile["poses"]) != len(mobile["cases"]):
        raise ValueError("mobile poses/cases length mismatch")
    for pose in mobile["poses"]:
        if not isinstance(pose, dict) or type(pose.get("seed")) is not int:
            raise ValueError("mobile pose missing integer seed")
        for key in ("base_init_xy", "block_init_xy", "pad_init_xy"):
            vec = pose.get(key)
            if not isinstance(vec, list) or len(vec) != 2 or not all(_is_finite_num(v) for v in vec):
                raise ValueError(f"invalid or missing mobile coordinate {key}")
    for fam, cfg in bench.items():
        if fam == "mobile":
            continue
        if not isinstance(cfg, dict):
            raise ValueError(f"invalid platform family config: {fam}")
        for key in ("cube", "target", "bar_center", "handover_pos", "center_offsets_m"):
            if key not in cfg:
                continue
            val = cfg[key]
            if isinstance(val, list):
                if not val or not all(_is_finite_num(v) or (isinstance(v, list) and v and all(_is_finite_num(u) for u in v)) for v in val):
                    raise ValueError(f"invalid platform coordinate {fam}.{key}")
            elif not _is_finite_num(val):
                raise ValueError(f"invalid platform coordinate {fam}.{key}")


def _extract_platform_coords(fam: str, cfg: dict) -> list[tuple[str, dict]]:
    if fam == "mobile":
        return [
            (f"{fam}:{cfg['cases'][i]}", {k: pose.get(k) for k in ("base_init_xy", "block_init_xy", "pad_init_xy")})
            for i, pose in enumerate(cfg.get("poses", []))
        ]
    return [
        (
            fam,
            {
                k: cfg.get(k)
                for k in ("cube", "target", "bar_center", "handover_pos", "center_offsets_m")
                if k in cfg
            },
        )
    ]


def check_platform_layout_overlap(
    bench: dict,
    prior_locks=PRIOR_LOCKS,
    *,
    tol_m: float = OVERLAP_HARD_TOL_M,
) -> list[dict]:
    """Flag any platform case whose physical coordinates match a prior lock within `tol_m`."""
    if not _is_finite_num(tol_m) or float(tol_m) < 0:
        raise ValueError("invalid overlap tolerance")
    seen: list[tuple[str, str, dict]] = []
    for lp in prior_locks:
        if not lp.is_file():
            raise FileNotFoundError(lp)
        lk = json.loads(lp.read_text(encoding="utf-8"))
        plats = lk.get("platforms") or {}
        for fam, cfg in plats.items():
            for label, coords in _extract_platform_coords(fam, cfg):
                seen.append((lp.name, label, coords))
    overlaps: list[dict] = []
    for fam, cfg in bench.items():
        if fam == "mobile":
            for i, pose in enumerate(cfg.get("poses", [])):
                coords = {k: pose.get(k) for k in ("base_init_xy", "block_init_xy", "pad_init_xy")}
                hits = [
                    f"{ln}:{lb}"
                    for ln, lb, s in seen
                    if (d := _coord_max_diff(coords, s)) is not None and d <= float(tol_m)
                ]
                if hits:
                    overlaps.append({"case": cfg["cases"][i], "seed": pose["seed"], "matched": hits})
        else:
            coords = {
                k: cfg.get(k)
                for k in ("cube", "target", "bar_center", "handover_pos", "center_offsets_m")
                if k in cfg
            }
            hits = [
                f"{ln}:{lb}"
                for ln, lb, s in seen
                if (d := _coord_max_diff(coords, s)) is not None and d <= float(tol_m)
            ]
            if hits:
                overlaps.append({"family": fam, "cases": cfg["cases"], "matched": hits})
    return overlaps


def near_platform_layout_matches(
    bench: dict,
    prior_locks=PRIOR_LOCKS,
    *,
    hard_tol_m: float = OVERLAP_HARD_TOL_M,
    near_tol_m: float = OVERLAP_NEAR_TOL_M,
) -> list[dict]:
    """Disclose platform cases within `(hard_tol_m, near_tol_m]` of any prior lock."""
    if (
        not _is_finite_num(hard_tol_m)
        or not _is_finite_num(near_tol_m)
        or float(hard_tol_m) < 0
        or float(near_tol_m) < float(hard_tol_m)
    ):
        raise ValueError("invalid near overlap tolerances")
    seen: list[tuple[str, str, dict]] = []
    for lp in prior_locks:
        if not lp.is_file():
            raise FileNotFoundError(lp)
        lk = json.loads(lp.read_text(encoding="utf-8"))
        for fam, cfg in (lk.get("platforms") or {}).items():
            for label, coords in _extract_platform_coords(fam, cfg):
                seen.append((lp.name, label, coords))
    near: list[dict] = []
    for fam, cfg in bench.items():
        for label, coords in _extract_platform_coords(fam, cfg):
            matched = []
            for ln, lb, s in seen:
                d = _coord_max_diff(coords, s)
                if d is not None and hard_tol_m < d <= near_tol_m:
                    matched.append({"source": f"{ln}:{lb}", "max_diff_m": d})
            if matched:
                near.append({"family": fam, "label": label, "near_matched": matched})
    return near


def draft_handoff_comparison(lock: dict, draft_paths=DRAFT_HANDOFF_LOCKS) -> dict:
    """Read-only comparison of a lock against existing static handoff drafts (R12 and R13)."""
    report: dict[str, dict] = {}
    for dp in draft_paths:
        if not dp.is_file():
            report[dp.name] = {"present": False}
            continue
        draft = json.loads(dp.read_text(encoding="utf-8"))
        diffs = sorted(
            k for k in (set(lock) | set(draft))
            if k not in ("snapshot", "host_sha256", "stage", "authorized_to_reset", "authorized_to_run",
                         "exposure_sha256", "operator_key_sha256")
            and lock.get(k) != draft.get(k)
        )
        report[dp.name] = {
            "present": True,
            "path": str(dp),
            "stage": draft.get("stage"),
            "snapshot": draft.get("snapshot"),
            "host_sha256": draft.get("host_sha256"),
            "design_diffs": diffs,
        }
    return report


def panel_exposure(lock: dict, index: dict) -> dict:
    """Consume only exact reservations of this design in the two unlaunched drafts.

    Keep every actual, ambiguous, unrelated or differently assigned record (including
    any planner, platform, caller, slot, case, condition, suite, task_id, or axes
    mismatch). The original index is also retained for reporting and coordinate
    comparisons.
    """
    sources = {f"lock:{dp.parent.name}/{dp.name}" for dp in DRAFT_HANDOFF_LOCKS if dp.is_file()}
    expected = {
        r["seed"]: (
            r["key"],
            r["template"],
            r["group"],
            r["suite"],
            r["task_id"],
            r["axes"],
            r["model"],
            "libero_mujoco",
        )
        for r in lock["rows"]
    }
    for case, seeds in lock["geometry_retries"].items():
        for seed in seeds:
            expected[seed] = (case, case, "retry_reserved", None, None, [], None, "libero_mujoco")
    mobile = lock["platforms"]["mobile"]
    for case, pose in zip(mobile["cases"], mobile["poses"], strict=True):
        expected[pose["seed"]] = (case, case, "mobile", None, None, [], "rule", "robocasa365_mujoco")

    def inherited(r):
        return (
            r.get("batch") in sources
            and r.get("exposure_class") == "design_reserved"
            and r.get("source_status") == "preflight_lock"
            and r.get("outcome") == "locked_exposed"
            and r.get("delivery_ambiguous") is False
            and not r.get("initial_state_sha256")
            and not r.get("planned_initial")
            and type(r.get("slot", 0)) is int
            and r.get("slot", 0) == 0
            and expected.get(r.get("seed")) == (
                r.get("case"),
                r.get("caller"),
                r.get("condition"),
                r.get("suite"),
                r.get("task_id"),
                r.get("axes"),
                r.get("planner"),
                r.get("platform"),
            )
        )

    records = [r for r in index["records"] if not inherited(r)]
    return {**index, "records": records, "total_records": len(records)}


def validate_r12_lock(
    lock: dict,
    exposure_index: dict | None = None,
    *,
    legacy_excluded_seeds: set[int] | None = None,
    expected_ledger_path: Path | None = None,
) -> dict:
    if not __debug__:
        raise RuntimeError("panel validation requires assertions enabled")
    stage = lock.get("stage")
    if stage not in ALLOWED_DESIGN_STAGES:
        raise ValueError(f"unsupported panel lock stage: {stage!r}")
    rows = lock["rows"]
    bench = lock["platforms"]
    retries = lock["geometry_retries"]
    lo, hi = lock["seed_range"]
    expected_rows, expected_retries = prospective_r12()

    def design_records(items):
        return json.dumps([{k: v for k, v in r.items() if k != "seed"} for r in items], sort_keys=True)

    if design_records(rows) != design_records(expected_rows):
        raise ValueError("panel template or intervention differs from registered design")
    _validate_platform_coords(bench)
    expected_overlaps = check_platform_layout_overlap(r12_bench())
    # Invariants apply to EVERY design stage, never bypassed by changing stage != "5-initial".
    if (
        [r["seed"] for r in rows] != [r["seed"] for r in expected_rows]
        or retries != expected_retries
        or [lo, hi] != list(SEED_RANGE)
        or bench != r12_bench()
        or lock.get("geom_retry_step") != GEOM_RETRY_STEP
        or lock.get("max_geom_retry_per_slot") != MAX_GEOM_RETRY_PER_SLOT
        or lock.get("placement") != "seeded-clearance-v3"
        or lock.get("platform_layout_disclosure", {}).get("overlaps") != expected_overlaps
    ):
        raise ValueError("panel seeds, placement or platform assignment changed")
    if stage == "5-initial":
        if not legacy_excluded_seeds:
            raise ValueError("stage 5-initial requires non-empty legacy_excluded_seeds")
        exp_sha = lock.get("exposure_sha256")
        op_sha = lock.get("operator_key_sha256")
        if not isinstance(exp_sha, str) or not _HEX64_RE.fullmatch(exp_sha):
            raise ValueError("stage 5-initial requires valid 64-hex exposure_sha256")
        if not isinstance(op_sha, str) or not _HEX64_RE.fullmatch(op_sha):
            raise ValueError("stage 5-initial requires valid 64-hex operator_key_sha256")
        target_ledger = (expected_ledger_path or DEFAULT_LEDGER_PATH).resolve()
        if not lock.get("ledger") or Path(lock["ledger"]).resolve() != target_ledger:
            raise ValueError(f"stage 5-initial requires default production ledger {target_ledger}")
    if lock["block_counts"] != [33,32,33,32] or lock["platform_blocks"] != PLATFORM_BLOCKS:
        raise ValueError("unexpected panel blocks")
    if lock["pass_lines"] != dict(original=38, single=36, each_axis=7, combination=18, rule_pairs=20, platform_matches=10):
        raise ValueError("unexpected panel pass lines")
    if lock.get("cli_model_slug") != "gemini-helium-high" or lock["preflight_stage"] != "5-initial":
        raise ValueError("invalid model or preflight stage")
    if any(lock["budget"].get(k) != v for k,v in dict(
        timeout_s=120, current_image_per_request=1, weekly_pause_remaining_percent=1.0,
        five_hour_pause_remaining_percent=1.0, min_free_disk_gib=30.0).items()):
        raise ValueError("invalid resource envelope")
    assert lock["actor"] == author_settings("v5-agy")
    assert lock["channel"] == "agy_cli_auto"
    assert lock["budget"]["model_slots"] == 100
    assert lock["budget"]["rule_slots"] == 20
    assert lock["budget"]["platform_controls"] == 10
    if type(lock["budget"].get("model_attempts_max")) is not int or lock["budget"]["model_attempts_max"] != PANEL_ATTEMPTS_MAX:
        raise ValueError("invalid initial panel attempt ceiling")
    assert lock["budget"]["episode_cap"] == 3
    assert lock["budget"]["control_limit"] == 2200
    assert lock["budget"]["hz"] == 20
    assert lock["budget"]["settlement"] == 10
    assert lock["budget"]["rule_and_platform_online_model_calls"] == 0
    assert len(rows) == len({r["seed"] for r in rows}) == len({r["key"] for r in rows}) == 100
    assert Counter(r["group"] for r in rows) == {"Original": 40, "Single": 40, "Combination": 20}
    assert sum(bool(r["rule_control"]) for r in rows) == 20
    assert set(retries) == {r["key"] for r in rows}

    envelope: list[int] = []
    for r in rows:
        base = r["seed"]
        cand = retries[r["key"]]
        assert type(base) is int and lo <= base <= hi
        assert isinstance(cand, list) and 1 <= len(cand) <= MAX_GEOM_RETRY_PER_SLOT
        expected = [base + (k + 1) * GEOM_RETRY_STEP for k in range(len(cand))]
        assert cand == expected and all(type(s) is int and lo <= s <= hi for s in cand)
        envelope.append(base)
        envelope.extend(cand)
    mobile_seeds = [p["seed"] for p in bench["mobile"]["poses"]]
    assert all(type(s) is int and lo <= s <= hi for s in mobile_seeds)
    envelope.extend(mobile_seeds)
    assert len(envelope) == len(set(envelope)), "duplicate seed inside panel + retry envelope"

    order = interleave_blocks(rows, lock["platform_blocks"])
    assert order == lock["execution_order"]
    assert Counter(e["kind"] for e in order) == {"libero": 120, "platform": 10}
    assert Counter(e["arm"] for e in order) == {"model": 100, "rule": 20, "platform": 10}
    plat_keys = [k for blk in lock["platform_blocks"] for k in blk]
    assert len(set(plat_keys)) == 10
    assert set(plat_keys) == {k for g in bench.values() for k in g["cases"]}

    paired = [r for r in rows if r["rule_control"]]
    assert sum(r["group"] == "Single" and r["axes"] == ["Semantic"] for r in paired) == 8
    assert sum(r["group"] == "Single" and r["axes"] == ["Task"] for r in paired) == 8
    assert sorted(r["index"] for r in paired if r["group"] == "Combination") == sorted(PAIRED_COMBOS)

    if exposure_index is not None:
        from cap_harness.vericap.programs.exposure_index import query_exposure

        exposure_index = panel_exposure(lock, exposure_index)
        for s in envelope:
            hits = query_exposure(exposure_index, seed=s)
            assert not hits, f"seed {s} collides with exposure index: {hits[:2]}"

    if legacy_excluded_seeds is not None:
        hit_leg = sorted(set(envelope) & legacy_excluded_seeds)
        assert not hit_leg, f"envelope collides with legacy excluded seeds: {hit_leg[:5]}"

    return {
        "valid": True,
        "envelope_size": len(envelope),
        "seed_range": [min(envelope), max(envelope)],
        "platform_layout_overlaps": check_platform_layout_overlap(bench),
    }


def build_lock_dict(snapshot_sha256: str, *, host_sha256: str | None = None, ledger_path: Path | None = None) -> dict:
    rows, retries = prospective_r12()
    bench = r12_bench()
    order = interleave_blocks(rows, PLATFORM_BLOCKS)
    overlaps = check_platform_layout_overlap(bench)
    return {
        "schema_version": "r12-panel-lock-v1",
        "snapshot": snapshot_sha256,
        "host_sha256": host_sha256,
        "stage": "prospective-static-only",
        "authorized_to_reset": False,
        "authorized_to_run": False,
        "issued": 0,
        "resets": 0,
        "model_requests": 0,
        "seed_range": list(SEED_RANGE),
        "geom_retry_step": GEOM_RETRY_STEP,
        "max_geom_retry_per_slot": MAX_GEOM_RETRY_PER_SLOT,
        "budget": {
            "model_slots": 100,
            "rule_slots": 20,
            "platform_controls": 10,
            "model_attempts_max": PANEL_ATTEMPTS_MAX,
            "timeout_s": 120,
            "current_image_per_request": 1,
            "episode_cap": 3,
            "control_limit": 2200,
            "hz": 20,
            "settlement": 10,
            "rule_and_platform_online_model_calls": 0,
            "weekly_pause_remaining_percent": 1.0,
            "five_hour_pause_remaining_percent": 1.0,
            "min_free_disk_gib": 30.0,
        },
        "actor": author_settings("v5-agy"),
        "cli_model_slug": "gemini-helium-high",
        "channel": "agy_cli_auto",
        "ledger": str((ledger_path or DEFAULT_LEDGER_PATH).resolve()),
        "placement": "seeded-clearance-v3",
        "preflight_stage": "5-initial",
        "score": "common-ten-v2 plus support-impulse-1 + fixture-roles-1 + stage5-development-v1",
        "pass_lines": {
            "original": 38,
            "single": 36,
            "each_axis": 7,
            "combination": 18,
            "rule_pairs": 20,
            "platform_matches": 10,
        },
        "early_stop_policy": (
            "NO 5C early stop thresholds; halt immediately on platform failure, protection breach, "
            "false success claim, isolation/identity anomaly, unresolved remote delivery, "
            "corrupted artifact, stale decision/manifest mismatch, or resource stop (weekly/5h <= 1%, disk < 30 GiB)."
        ),
        "invalid_reset_policy": (
            "Geometry-only preflight retry strictly for lateral overlap with zero policy/author calls: "
            "archive rejected dir under invalid-resets/, persist invalid_resets.json incrementally, "
            "keep full design.json and preflight.json, draw ONLY from frozen lock['geometry_retries'][case] "
            "(+1000 step, max 5 tries, strictly inside seed_range, unexposed & unused), sync paired rows & digests."
        ),
        "platform_layout_disclosure": {
            "reused_layout_warning": bool(overlaps),
            "rule": "Changing mobile seed alone does not make identical platform coordinates unseen.",
            "overlaps": overlaps,
        },
        "block_counts": [33, 32, 33, 32],
        "platform_blocks": PLATFORM_BLOCKS,
        "execution_order": order,
        "rows": rows,
        "geometry_retries": retries,
        "platforms": bench,
    }


if __name__ == "__main__":
    snap = sys.argv[1]
    out_path = Path(sys.argv[2])
    host_sha = sys.argv[3] if len(sys.argv) > 3 else None
    lk = build_lock_dict(snap, host_sha256=host_sha)
    res = validate_r12_lock(lk)
    out_path.write_text(json.dumps(lk, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
