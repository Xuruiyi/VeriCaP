"""Read-only unified historical exposure index across all development batches.

Indexes initial states, seeds, semantic goals/instructions, assets, obligations, callers,
action families, platforms, variants, planners/authors, faults, snapshots, and outcomes —
including preflighted/reset-only slots, design reservations, paused metadata, and nested
self-built platform benchmarks (stage5-e3, stage5-e4, r6_axial, refactor) — without
modifying any artifact on disk.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any


def _normalize_seed(value: Any) -> int | None:
    """Normalize integer or decimal-string seeds; reject bools and malformed values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if type(value) is int:
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if re.fullmatch(r"[+-]?[0-9]+", s):
            return int(s)
    return None


_KNOWN_INFRA_DIRS = frozenset({".abandoned-snapshots", ".agy-author", ".codex-author", ".r6-simulation-lanes"})
_PLAN_FILENAMES = frozenset({"plan.json", "reset-plan.json", "design.json"})
_EXECUTION_FILENAMES = frozenset({"native.json", "replay.json", "row.json", "initial.json", "rejected.json"})
_STATIC_EVAL_EXCLUDED_KEYS = frozenset({"rows", "kinds", "cases", "configs", "designs"})


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"invalid index input {path}")
        return data
    except FileNotFoundError:
        return None


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def _extract_assets(case_name: str, instruction: str | None, ep: dict[str, Any] | None = None) -> list[str]:
    low = _norm_text(f"{case_name} {instruction or ''}")
    known = (
        "alphabet soup", "tomato sauce", "cream cheese", "bbq sauce", "orange juice",
        "salad dressing", "chocolate pudding", "butter", "milk", "ketchup",
        "white mug", "yellow and white mug", "red mug", "moka pot", "wine bottle",
        "black bowl", "bowl", "plate", "left plate", "right plate", "book",
        "basket", "top drawer", "middle drawer", "bottom drawer", "cabinet",
        "microwave", "stove", "wine rack", "ramekin", "cookies box", "caddy",
        "red block", "blue pad", "red bar", "square socket", "peg",
    )
    found = [k for k in known if k in low]
    if ep and ep.get("bddl_file"):
        found.append(f"bddl:{Path(str(ep['bddl_file'])).name}")
    return sorted(set(found))


def _obligation_key(instruction: str | None, condition: str | None, axes: list[Any], suite: str | None, task_id: Any) -> str:
    raw = json.dumps(
        {
            "instr": _norm_text(instruction),
            "cond": _norm_text(condition),
            "axes": sorted(str(a) for a in axes),
            "suite": suite,
            "task_id": task_id,
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _platform_from_batch(batch: str, plan: dict[str, Any], kind: str = "") -> str:
    platforms = plan.get("platforms") or {}
    if kind and kind in platforms.get("mobile", {}).get("cases", ()):
        return "robocasa365_mujoco"
    if kind == "PhysX" or kind.startswith("PhysX_"):
        return "maniskill3_physx"
    if kind in {"Panda", "IIWA", "UR5e"} or kind.startswith(("dual_handover", "Panda_socket")):
        return "robosuite_mujoco"
    low = f"{batch} {kind} {plan.get('stage', '')}".lower()
    if "r10-platforms" in low or "wp-e-families" in low:
        return "robosuite_mujoco"
    if "physx" in low or "maniskill" in low:
        return "maniskill3_physx"
    if "robocasa" in low or "kitchen" in low or "stage5-e4" in low or "mobile" in low:
        return "robocasa365_mujoco"
    if "axial" in low:
        return "mujoco_axial_bench"
    if "stage5-e3" in low or "dual" in low or "iiwa" in low or "ur5e" in low or "robosuite" in low or "ref3" in low:
        return "robosuite_mujoco"
    return "libero_mujoco"


def compare_raw_and_stable_layout(
    state_a: dict[str, Any],
    state_b: dict[str, Any],
    *,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Compare BOTH raw sampled qpos and stabilized qpos to catch same-physics re-seeding."""
    if type(tol) not in (float,int) or not math.isfinite(tol) or tol < 0:
        raise ValueError("invalid layout tolerance")

    def _vec(st: dict[str, Any], key: str) -> list[float] | None:
        if key == "sampled":
            arr = (st.get("placement") or {}).get("sampled_qpos")
            if arr is None:
                arr = st.get("sampled_qpos")
        else:
            arr = st.get("qpos")
        if not isinstance(arr, list) or len(arr) <= 9:
            return None
        vals = arr[9:]
        if not all(type(v) in (int, float) and math.isfinite(float(v)) for v in vals):
            return None
        return [float(v) for v in vals]

    def _match(u: list[float] | None, v: list[float] | None) -> tuple[bool, float | None]:
        if u is None or v is None or len(u) != len(v):
            return False, None
        diff = max((abs(a - b) for a, b in zip(u, v, strict=True)), default=0.0)
        return diff <= tol, diff

    raw_ok, raw_diff = _match(_vec(state_a, "sampled"), _vec(state_b, "sampled"))
    stable_ok, stable_diff = _match(_vec(state_a, "stable"), _vec(state_b, "stable"))
    return {
        "duplicate": bool(raw_ok or stable_ok),
        "comparable": raw_diff is not None or stable_diff is not None,
        "raw_match": raw_ok,
        "raw_max_diff": raw_diff,
        "stable_match": stable_ok,
        "stable_max_diff": stable_diff,
        "tolerance": tol,
    }


def _action_family(case_name: str, condition: str | None) -> str:
    low = f"{case_name} {condition or ''}".lower()
    if any(t in low for t in ("basket", "soup", "cheese", "butter", "milk", "juice", "ketchup", "bbq", "salad", "double", "single", "pkg")):
        return "packaging"
    if any(t in low for t in ("oven", "microwave")):
        return "hinged_cavity"
    if any(t in low for t in ("upper", "lower", "drawer", "open_middle")):
        return "drawer"
    if any(t in low for t in ("mug", "cup")):
        return "mug"
    if "push" in low:
        return "corridor_push"
    if "rotate" in low or "stove" in low:
        return "stove_or_pot"
    if "wine" in low or "bottle" in low:
        return "bottle"
    if "slot" in low or "book" in low or "socket" in low or "axial" in low:
        return "slot_insertion"
    if "handover" in low or "dual" in low:
        return "handover"
    if "stack" in low:
        return "stack"
    if "bowl" in low or "plate" in low:
        return "bowl"
    if "mobile" in low or "kitchen" in low:
        return "mobile_transfer"
    return "other"


def _index_non_slot_plan(
    batch: str,
    entry: Path,
    plan: dict[str, Any],
) -> list[dict[str, Any]]:
    """Index self-built platform, axial bench, and mobile kitchen plans."""
    out: list[dict[str, Any]] = []
    snap = plan.get("snapshot_sha256")
    snap12 = snap[:12] if isinstance(snap, str) else None
    kinds = plan.get("kinds",plan.get("cases"))
    if isinstance(kinds,list):
        for kind in kinds:
            sub = entry / str(kind)
            native = _safe_read_json(sub / "native.json") if sub.is_dir() else None
            replay = _safe_read_json(sub / "replay.json") if sub.is_dir() else None
            if replay is not None:
                outcome = "pass" if replay.get("passed") else "fail"
                status = "executed"
            elif native is not None:
                outcome = "native_only"
                status = "executed"
            elif (sub/"reset.json").is_file() and (sub/"initial.npy").is_file():
                outcome = "diagnostic_only"
                status = "diagnostic_reset"
            else:
                outcome = "unstarted"
                status = "design_reserved"
            instr = (native or {}).get("instruction") or plan.get("instruction")
            plat = _platform_from_batch(batch, plan, str(kind))
            seed = _normalize_seed(plan.get("seed"))
            # The panel host writes 'kinds', while standalone kitchen tests
            # use 'configs'. Preserve per-pose seeds in both representations.
            mobile = (plan.get("platforms") or {}).get("mobile", {})
            if kind in mobile.get("cases", ()):
                seed = mobile["poses"][mobile["cases"].index(kind)]["seed"]
                if type(seed) is not int or any(
                    item is not None and item.get("seed") != seed for item in (native, replay)
                ):
                    raise ValueError(f"mobile exposure seed mismatch: {batch}/{kind}")
            else:
                n_seed = _normalize_seed((native or {}).get("seed"))
                r_seed = _normalize_seed((replay or {}).get("seed"))
                if n_seed is not None and r_seed is not None and n_seed != r_seed:
                    raise ValueError(f"exposure seed mismatch: {batch}/{kind} ({n_seed} != {r_seed})")
                receipt_seed = n_seed if n_seed is not None else r_seed
                if seed is not None and receipt_seed is not None and seed != receipt_seed:
                    raise ValueError(f"exposure seed mismatch: {batch}/{kind} ({seed} != {receipt_seed})")
                if seed is None:
                    seed = receipt_seed
            out.append(
                {
                    "batch": batch,
                    "case": str(kind),
                    "caller": str(kind),
                    "slot": 0,
                    "suite": plat,
                    "task_id": None,
                    "seed": seed,
                    "init_mode": "self_built",
                    "initial_state_sha256": None,
                    "instruction": instr,
                    "obligation_key": _obligation_key(instr, str(kind), [], plat, None),
                    "assets": _extract_assets(str(kind), instr),
                    "condition": str(plan.get("stage") or "platform"),
                    "axes": [],
                    "action_family": (str(kind).partition("_")[0] if "cases" in plan
                                      else _action_family(str(kind), instr)),
                    "platform": plat,
                    "planner": plan.get("planner") or "rule",
                    "snapshot_sha256": snap12,
                    "fault": None,
                    "outcome": outcome,
                    "delivery_ambiguous": False,
                    "source_status": status,
                    "exposure_class": "design_reserved" if status == "design_reserved" else "actual_exposure",
                }
            )
    elif isinstance(plan.get("designs"), dict):
        for name in plan["designs"]:
            sub = entry / str(name)
            receipt_err = None
            try:
                replay = _safe_read_json(sub / "replay.json") if sub.is_dir() else None
            except json.JSONDecodeError as exc:
                replay = None
                receipt_err = f"corrupted_replay:{exc.msg}"
            try:
                native = _safe_read_json(sub / "native.json") if sub.is_dir() else None
            except json.JSONDecodeError as exc:
                native = None
                receipt_err = f"corrupted_native:{exc.msg}"
            if receipt_err is not None:
                outcome = "corrupted_receipt"
                status = "corrupted_receipt"
            elif replay is not None:
                outcome = "pass" if replay.get("match") else "fail"
                status = "executed"
            elif native is not None:
                outcome = "native_only"
                status = "executed"
            else:
                outcome = "unstarted"
                status = "design_reserved"
            plat = _platform_from_batch(batch, plan, str(name))
            out.append(
                {
                    "batch": batch,
                    "case": str(name),
                    "caller": "axial_insertion",
                    "slot": 0,
                    "suite": plat,
                    "task_id": None,
                    "seed": None,
                    "init_mode": "self_built",
                    "initial_state_sha256": None,
                    "instruction": f"axial_insertion:{name}",
                    "obligation_key": _obligation_key(f"axial_insertion:{name}", name, [], plat, None),
                    "assets": ["square socket", "peg"],
                    "condition": str(name),
                    "axes": [],
                    "action_family": "slot_insertion",
                    "platform": plat,
                    "planner": "rule",
                    "snapshot_sha256": snap12,
                    "fault": receipt_err,
                    "outcome": outcome,
                    "delivery_ambiguous": False,
                    "source_status": status,
                    "exposure_class": "actual_exposure" if status in ("executed", "corrupted_receipt") else "design_reserved",
                }
            )
    elif isinstance(plan.get("configs"), (list, dict)):
        cfgs = list(plan["configs"].keys()) if isinstance(plan["configs"], dict) else list(plan["configs"])
        instr = plan.get("instruction")
        plat = _platform_from_batch(batch, plan)
        for cfg in cfgs:
            sub = entry / str(cfg)
            replay = _safe_read_json(sub / "replay.json") if sub.is_dir() else None
            native = _safe_read_json(sub / "native.json") if sub.is_dir() else None
            if replay is not None:
                outcome = "pass" if replay.get("passed") else "fail"
                status = "executed"
            elif native is not None:
                outcome = "native_only"
                status = "executed"
            else:
                outcome = "unstarted"
                status = "design_reserved"
            cfg_seed = None
            if isinstance(plan.get("configs"), dict) and isinstance(plan["configs"].get(cfg), dict):
                cfg_seed = _normalize_seed(plan["configs"][cfg].get("seed"))
            n_seed = _normalize_seed((native or {}).get("seed"))
            r_seed = _normalize_seed((replay or {}).get("seed"))
            if n_seed is not None and r_seed is not None and n_seed != r_seed:
                raise ValueError(f"exposure seed mismatch: {batch}/{cfg} ({n_seed} != {r_seed})")
            rec_seed = n_seed if n_seed is not None else (r_seed if r_seed is not None else cfg_seed)
            out.append(
                {
                    "batch": batch,
                    "case": str(cfg),
                    "caller": "mobile_transfer",
                    "slot": 0,
                    "suite": plat,
                    "task_id": None,
                    "seed": rec_seed,
                    "init_mode": "self_built",
                    "initial_state_sha256": None,
                    "instruction": instr,
                    "obligation_key": _obligation_key(instr, str(cfg), [], plat, None),
                    "assets": _extract_assets(str(cfg), instr),
                    "condition": str(plan.get("env_name") or "mobile_kitchen"),
                    "axes": [],
                    "action_family": "mobile_transfer",
                    "platform": plat,
                    "planner": "rule",
                    "snapshot_sha256": snap12,
                    "fault": None,
                    "outcome": outcome,
                    "delivery_ambiguous": False,
                    "source_status": status,
                    "exposure_class": "actual_exposure" if status == "executed" else "design_reserved",
                }
            )
    if (
        not out
        and entry.name.startswith("evaluation-")
        and isinstance(plan.get("groups"), dict)
        and isinstance(plan.get("summary"), dict)
        and "seed" not in plan
        and "sampled_qpos" not in plan
    ):
        for gname, gval in sorted(plan["groups"].items()):
            if not isinstance(gval, dict) or not isinstance(gval.get("slots"), list):
                continue
            for idx_s, srec in enumerate(gval["slots"]):
                if not isinstance(srec, dict) or not isinstance(srec.get("episode"), dict):
                    continue
                ep = srec["episode"]
                seed = _normalize_seed(ep.get("seed"))
                suite = ep.get("suite")
                task_id = ep.get("task_id")
                out.append(
                    {
                        "batch": batch,
                        "case": str(gname),
                        "caller": "evaluation_manifest",
                        "slot": int(srec.get("saved_index", idx_s) or 0),
                        "suite": suite,
                        "task_id": task_id,
                        "seed": seed,
                        "init_mode": ep.get("init_mode"),
                        "initial_state_sha256": None,
                        "instruction": srec.get("instruction"),
                        "obligation_key": None,
                        "assets": [],
                        "condition": "static_reserved_manifest",
                        "axes": [],
                        "action_family": "other",
                        "platform": "libero_mujoco",
                        "planner": None,
                        "snapshot_sha256": snap12,
                        "fault": None,
                        "outcome": "static_reserved",
                        "delivery_ambiguous": False,
                        "source_status": "static_manifest",
                        "exposure_class": "static_reserved",
                    }
                )
    return out


def _coord_vectors(state: dict[str, Any]):
    return (
        ("stable", state.get("qpos")),
        ("raw", (state.get("placement") or {}).get("sampled_qpos", state.get("sampled_qpos"))),
    )


def prior_layout_samples(
    data: dict[str, Any],
    history: dict[str, Any],
    *,
    extra_roots: tuple[Path, ...] = (),
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Read the same legacy, rejected, preflight and actual layouts for all development gates."""
    samples = list(json.loads(Path(history["prior_layout_index"]).read_text(encoding="utf-8")))
    counts: Counter[str] = Counter()
    # A diagnostic restore may have only the first native state, or have
    # disagreed with the intended preflight. Keep both actual and intended
    # layouts. A rejected reset can share its case name with an admitted seed.
    for r in data["records"]:
        if (r.get("platform") != "libero_mujoco" or r.get("init_mode") != "seeded"
                or r["batch"].startswith("lock:") or not r.get("case")
                or r.get("source_status") in {"rejected_reset", "paired_rejected_reset"}
                or (r.get("lineage") and not r.get("initial_mismatch"))):
            continue
        root = Path(r.get("evidence_root", data["base_dir"]))
        path = root / r["batch"] / r["case"] / f"{r.get('slot') or 0:04d}" / "native.jsonl"
        if not path.is_file():
            continue
        if path.is_symlink() or root.resolve() not in path.resolve().parents:
            raise ValueError("native layout outside evidence root")
        with path.open("rb") as stream:
            first = stream.readline()
        if not first:
            counts["empty_native"] += 1
            continue
        state = json.loads(first)
        if (_normalize_seed(state.get("seed")) != _normalize_seed(r["seed"])
                or state.get("selected_init_state_index") is not None or not state.get("qpos")):
            raise ValueError(f"unbound native layout: {path}")
        samples.append(state)
        counts["native_headers"] += 1
    paths = {Path(r["path"]).resolve() for r in history.get("legacy_keys", ())} | {
        Path(p).resolve() for p in history.get("auxiliary", ())
    }
    roots = {
        Path(r.get("evidence_root", data["base_dir"])) / r["batch"]
        for r in data["records"]
        if not r["batch"].startswith("lock:")
    }
    roots.update(Path(r["path"]).parent.resolve() for r in history.get("registrations", ()))
    roots.update(Path(r).resolve() for r in extra_roots)
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for pattern in (
            "check/*/*/initial.json",
            "*/check/*/*/initial.json",
            "*/layouts/*/*.json",
            "invalid-resets/*/*/initial.json",
            "*/[0-9][0-9][0-9][0-9]/before.json",
        ):
            paths.update(root.glob(pattern))
    for p in sorted(paths):
        record = json.loads(p.read_text(encoding="utf-8"))
        st = record.get("state", record)
        if st.get("selected_init_state_index") is None and st.get("qpos"):
            samples.append(st)
    return samples, counts


def load_prior_coords(
    data: dict[str, Any],
    history: dict[str, Any],
    *,
    extra_roots: tuple[Path, ...] = (),
) -> tuple[dict[tuple[str, int], list[Any]], dict[str, int]]:
    """Index raw and settled vectors by length. Neither substitutes for missing evidence."""
    from collections import defaultdict

    import numpy as np

    samples, counts = prior_layout_samples(data, history, extra_roots=extra_roots)
    pool: dict[tuple[str, int], list[Any]] = defaultdict(list)
    for st in samples:
        for kind, q in _coord_vectors(st):
            if q is None:
                counts["missing_" + kind] += 1
                continue
            arr = np.asarray(q, dtype=float)
            if arr.ndim != 1 or len(arr) <= 9 or not np.isfinite(arr).all():
                raise ValueError(f"invalid {kind} coordinates")
            pool[(kind, len(arr))].append(arr[9:].tolist())
            counts[kind] += 1
    return dict(pool), dict(counts)


def check_layout_dedup(
    data: dict[str, Any],
    folder: Path,
    history: dict[str, Any],
    *,
    expected_count: int | None = None,
    tol: float = 1e-6,
    exclude_batch: bool = False,
) -> dict[str, Any]:
    """Cross-check panel initial states against seeds, legacy excluded seeds, raw and stable vectors."""
    import numpy as np

    from .recovery_audit import initial_state_digest

    if not np.isfinite(tol) or tol < 0:
        raise ValueError("invalid layout tolerance")
    filtered = data
    if exclude_batch:
        name = folder.name
        filtered = {
            **data,
            "records": [
                r
                for r in data["records"]
                if r["batch"] != name and not r["batch"].startswith(name + "/")
            ],
        }
    pool, counts = load_prior_coords(filtered, history)
    seeds = set(history.get("excluded_seeds", ()))
    collisions: list[dict[str, Any]] = []
    checked: list[int] = []
    for path in sorted(folder.glob("check/*/*/initial.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        state = rec["state"]
        if rec.get("valid") is not True or initial_state_digest(state) != rec.get("digest"):
            raise ValueError(f"invalid reset receipt: {path}")
        seed = rec["episode"]["seed"]
        seed_hit = bool(seed in seeds or query_exposure(filtered, seed=seed))
        raw_hits = 0
        stable_hits = 0
        for kind, q in _coord_vectors(state):
            if q is None:
                raise ValueError(f"missing {kind} coordinates: {path}")
            arr = np.asarray(q, dtype=float)
            if arr.ndim != 1 or len(arr) <= 9 or not np.isfinite(arr).all():
                raise ValueError(f"invalid {kind} coordinates: {path}")
            # Raw samples can match a prior settled layout (and conversely).
            # Compare both kinds before inserting either vector for this reset.
            peers = pool.get(("raw", len(arr)), []) + pool.get(("stable", len(arr)), [])
            if peers:
                diffs = np.max(np.abs(np.asarray(peers, dtype=float) - arr[9:]), axis=1)
                n_hit = int(np.count_nonzero(diffs <= tol))
                if kind == "raw":
                    raw_hits = n_hit
                else:
                    stable_hits = n_hit
        if seed_hit or raw_hits or stable_hits:
            collisions.append(
                {
                    "check": path.parent.parent.name,
                    "seed": seed,
                    "seed_hit": seed_hit,
                    "raw_hits": raw_hits,
                    "stable_hits": stable_hits,
                }
            )
        seeds.add(seed)
        for kind, q in _coord_vectors(state):
            arr = np.asarray(q, dtype=float)
            pool.setdefault((kind, len(arr)), []).append(arr[9:].tolist())
        checked.append(seed)
    if expected_count is not None and len(checked) != expected_count:
        raise ValueError(f"incomplete reset inventory: {len(checked)} != {expected_count}")
    return {
        "checked": len(checked),
        "tol": tol,
        "legacy_excluded_seeds": len(history.get("excluded_seeds", ())),
        "prior_counts": counts,
        "collisions": collisions,
    }


def _reset_exposures(entry, plan):
    """Recover individual checks even if a partial retry plan survived a crash."""
    rows = plan.get("rows", [])
    known = {(r.get("reset_check") or r.get("case"), (r.get("episode") or {}).get("seed"))
             for r in rows}
    extra = {}
    retries = _safe_read_json(entry / "invalid_resets.json")
    if retries is not None:
        if retries["count"] != len(retries["rows"]):
            raise ValueError("incomplete invalid reset journal")
        for sub in retries["rows"]:
            for seed in (sub["old_seed"], sub["new_seed"]):
                key = (sub["case"], seed)
                if key not in known:
                    extra[key] = dict(case=key[0], episode=dict(seed=seed), retry_status="retry_reserved")
    for prefix in ("invalid-resets", "check"):
        for path in sorted(entry.glob(f"{prefix}/*/*/*.json")):
            if path.name not in ("initial.json", "rejected.json"):
                continue
            name = path.parent.parent.name
            receipt = _safe_read_json(path)
            case = name if prefix == "check" else receipt.get("case") or name.rsplit("_seed_", 1)[0]
            ep = receipt.get("episode") or {"seed": receipt.get("state", {}).get("seed")}
            if ep.get("seed") is None:
                # Older checks may carry only a digest. The registered row at
                # that address already binds the seed and reads the digest.
                if prefix == "check" and any(
                    (r.get("reset_check") or r.get("case")) == case
                    and r.get("slot", 0) == int(path.parent.name) for r in rows
                ):
                    continue
                raise ValueError(f"missing seed for unregistered reset: {path}")
            key = (case, ep["seed"])
            if key in known:
                continue
            extra[key] = dict(case=case, episode=ep, instruction=receipt.get("instruction"),
                              expected_initial=receipt.get("digest"),
                              retry_status="preflight_reset" if receipt.get("valid", path.name == "initial.json") else "rejected_reset")
    return list(extra.values())


def _walk_dir_for_plans(
    root: Path,
    base_dir: Path,
) -> tuple[list[Path], list[str], list[Path]]:
    """Recursively discover plan/reset-plan/design dirs without following symlinks.

    Returns (candidate_entries, symlink_dirs_rel, execution_files).
    """
    candidates: list[Path] = [root]
    symlinks: list[str] = []
    exec_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        keep_dirs: list[str] = []
        for dn in sorted(dirnames):
            child = dp / dn
            if child.is_symlink():
                symlinks.append(child.relative_to(base_dir).as_posix())
            else:
                keep_dirs.append(dn)
        dirnames[:] = keep_dirs
        fset = set(filenames)
        if fset & _PLAN_FILENAMES and dp not in candidates:
            candidates.append(dp)
        for fn in sorted(fset & _EXECUTION_FILENAMES):
            exec_files.append(dp / fn)
    return candidates, symlinks, exec_files


def _json_contains_forbidden_keys(text: str, keys: frozenset[str] = frozenset({"seed", "sampled_qpos"})) -> bool:
    r"""Parse JSON/JSONL and recursively check keys (defeating Unicode escapes like \u0073eed)."""
    def _walk(obj: Any) -> bool:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(k, str) and k in keys:
                    return True
                if _walk(v):
                    return True
        elif isinstance(obj, list):
            return any(_walk(item) for item in obj)
        return False

    stripped = text.strip()
    if not stripped:
        return False
    try:
        return _walk(json.loads(stripped))
    except json.JSONDecodeError:
        for line in stripped.splitlines():
            ln = line.strip()
            if not ln:
                continue
            try:
                if _walk(json.loads(ln)):
                    return True
            except json.JSONDecodeError:
                # Fail closed on malformed JSON inside candidate metadata directories.
                return True
        return False


def _classify_special_prefix_dir(
    root: Path,
    base_dir: Path,
) -> dict[str, Any] | None:
    """Explicitly classify known infrastructure/exchange/static-eval prefix dirs.

    Returns a metadata record dict if `root` is strictly verified to contain no
    hidden execution state or unindexed run plans; otherwise returns None so the
    caller falls through to full recursive plan indexing / fail-closed coverage.
    """
    name = root.name
    if root.is_symlink():
        return None
    if not (name.startswith(".") or name.startswith(("evaluation", "official", "formal", "exchange"))):
        return None
    _, symlinks, exec_files = _walk_dir_for_plans(root, base_dir)
    if symlinks or exec_files:
        return None

    # Gather all plan/reset-plan/design files at any depth
    plan_files: list[Path] = []
    for dirpath, _, filenames in os.walk(root, followlinks=False):
        for fn in filenames:
            if fn in _PLAN_FILENAMES:
                plan_files.append(Path(dirpath) / fn)

    # Known infra dirs (.abandoned-snapshots, .agy-author, .codex-author, .r6-simulation-lanes)
    if name in _KNOWN_INFRA_DIRS:
        if plan_files:
            return None
        for dirpath, _, filenames in os.walk(root, followlinks=False):
            for fn in filenames:
                if fn in {"initial.json", "native.json", "replay.json", "score.json", "row.json", "request.json"}:
                    return None
                if name in (".agy-author", ".codex-author") and fn.endswith(".json"):
                    raw_txt = (Path(dirpath) / fn).read_text(encoding="utf-8", errors="replace")
                    if _json_contains_forbidden_keys(raw_txt, frozenset({"seed", "sampled_qpos"})):
                        return None
        ledger_digests: dict[str, str] = {}
        if name in (".agy-author", ".codex-author"):
            for lf in sorted(root.glob("attempts*.jsonl")):
                if lf.is_file() and not lf.is_symlink():
                    ledger_digests[lf.name] = hashlib.sha256(lf.read_bytes()).hexdigest()
        return {
            "batch": name,
            "case": "metadata",
            "caller": "infrastructure",
            "slot": 0,
            "suite": None,
            "task_id": None,
            "seed": None,
            "init_mode": None,
            "initial_state_sha256": None,
            "instruction": None,
            "obligation_key": None,
            "assets": [],
            "condition": "infrastructure_metadata",
            "axes": [],
            "action_family": "other",
            "platform": _platform_from_batch(name, {}),
            "planner": None,
            "snapshot_sha256": None,
            "fault": None,
            "outcome": "metadata_only",
            "delivery_ambiguous": False,
            "source_status": "author_ledger_metadata" if ledger_digests else "infrastructure_metadata",
            "exposure_class": "metadata_only",
            **({"ledger_sha256": ledger_digests} if ledger_digests else {}),
        }

    # Known exchange payload dirs (no plans, no seeds/sampled_qpos in json)
    if name == "exchange" or name.startswith("exchange-"):
        if plan_files:
            return None
        for dirpath, _, filenames in os.walk(root, followlinks=False):
            for fn in filenames:
                if fn.endswith((".json", ".jsonl")):
                    txt = (Path(dirpath) / fn).read_text(encoding="utf-8", errors="replace")
                    if _json_contains_forbidden_keys(txt):
                        return None
        return {
            "batch": name,
            "case": "metadata",
            "caller": "exchange",
            "slot": 0,
            "suite": None,
            "task_id": None,
            "seed": None,
            "init_mode": None,
            "initial_state_sha256": None,
            "instruction": None,
            "obligation_key": None,
            "assets": [],
            "condition": "exchange_metadata",
            "axes": [],
            "action_family": "other",
            "platform": _platform_from_batch(name, {}),
            "planner": None,
            "snapshot_sha256": None,
            "fault": None,
            "outcome": "metadata_only",
            "delivery_ambiguous": False,
            "source_status": "exchange_metadata",
            "exposure_class": "metadata_only",
        }

    # Known static evaluation manifests (evaluation-*) with single plan.json containing groups/summary only
    if name.startswith("evaluation-") and len(plan_files) == 1 and plan_files[0] == root / "plan.json":
        plan = _safe_read_json(plan_files[0])
        if (
            plan is not None
            and isinstance(plan.get("groups"), dict)
            and isinstance(plan.get("summary"), dict)
            and not (_STATIC_EVAL_EXCLUDED_KEYS & plan.keys())
        ):
            raw_txt = plan_files[0].read_text(encoding="utf-8", errors="replace")
            if not _json_contains_forbidden_keys(raw_txt):
                return {
                    "batch": name,
                    "case": "static_manifest",
                    "caller": "evaluation_manifest",
                    "slot": 0,
                    "suite": None,
                    "task_id": None,
                    "seed": None,
                    "init_mode": None,
                    "initial_state_sha256": None,
                    "instruction": None,
                    "obligation_key": None,
                    "assets": [],
                    "condition": "static_reserved_manifest",
                    "axes": [],
                    "action_family": "other",
                    "platform": "libero_mujoco",
                    "planner": None,
                    "snapshot_sha256": None,
                    "fault": None,
                    "outcome": "static_reserved",
                    "delivery_ambiguous": False,
                    "source_status": "static_manifest",
                    "exposure_class": "static_reserved",
                    "planned_slots": plan.get("planned_slots"),
                    "saved_indices": plan.get("saved_indices"),
                }
    return None


def _index_loose_top_level_json(
    path: Path,
    base_dir: Path,
) -> list[dict[str, Any]]:
    """Index seeds/rows inside a loose top-level JSON/JSONL file outside any batch dir."""
    rel = path.relative_to(base_dir).as_posix()
    out: list[dict[str, Any]] = []
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data.get("rows") if isinstance(data, dict) and isinstance(data.get("rows"), list) else []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            ep = item.get("episode") if isinstance(item.get("episode"), dict) else {}
            seed = _normalize_seed(ep.get("seed", item.get("seed")))
            suite = ep.get("suite", item.get("suite"))
            task_id = ep.get("task_id", item.get("task_id"))
            case = str(item.get("case") or item.get("key") or f"row_{idx}")
            out.append(
                {
                    "batch": f"file:{rel}",
                    "case": case,
                    "caller": str(item.get("template") or case),
                    "slot": int(item.get("slot", 0) or 0),
                    "suite": suite,
                    "task_id": task_id,
                    "seed": seed,
                    "init_mode": ep.get("init_mode"),
                    "initial_state_sha256": item.get("expected_initial") or item.get("initial_state_sha256"),
                    "instruction": item.get("instruction"),
                    "obligation_key": _obligation_key(item.get("instruction"), str(item.get("condition") or "loose"), list(item.get("axes") or []), suite, task_id),
                    "assets": _extract_assets(case, item.get("instruction"), ep),
                    "condition": str(item.get("condition") or "loose_top_level"),
                    "axes": list(item.get("axes") or []),
                    "action_family": _action_family(case, None),
                    "platform": _platform_from_batch(rel, data if isinstance(data, dict) else {}),
                    "planner": item.get("planner") or item.get("model"),
                    "snapshot_sha256": None,
                    "fault": None,
                    "outcome": "loose_top_level",
                    "delivery_ambiguous": False,
                    "source_status": "loose_top_level_json",
                    "exposure_class": "actual_exposure" if seed is not None else "metadata_only",
                }
            )
    return out


def _linked_platform_snapshot(entry, base_dir):
    """A supervisor has no runs of its own. Verify its child evidence instead of double counting."""
    doc = _safe_read_json(entry/"admitted.json")
    if (not doc or not str(doc.get("stage", "")).endswith("-standalone-development")
            or doc.get("platform_audit") != "substeps-v1" or doc.get("official") is not False
            or not (entry/"code/src/cap_harness").is_dir()
            or {p.name for p in entry.iterdir()} - {"code","platforms","admitted.json",".supervisor.lock"}):
        return False
    allowed = set(doc.get("order") or [doc.get("case")])
    if None in allowed or not (entry/"platforms").is_dir():
        return False
    markers = list((entry/"platforms").glob("*.reserved"))
    for path in markers:
        record = _safe_read_json(path)
        if (path.stem not in allowed or not record or record.get("case") != path.stem
                or record.get("snapshot") != doc.get("snapshot")):
            return False
        mobile = path.stem in ("start_a", "start_b")
        tag = "kitchen" if mobile else "physx" if path.stem == "PhysX" else "fixed"
        sub = base_dir / ("stage5-e4" if mobile else "stage5-e3") / (entry.name+"_"+tag)
        plan = _safe_read_json(sub/"plan.json")
        if (not plan or plan.get("snapshot_sha256") != doc["snapshot"] or path.stem not in plan.get("kinds", [])
                or plan.get("platforms") != doc.get("platforms") or not (sub/path.stem).is_dir()):
            return False
    return bool(markers) and all((entry/"platforms"/(p.stem+".reserved")).is_file()
                                 for p in (entry/"platforms").glob("*.terminal"))


def build_exposure_index(
    base_dir: Path,
    *,
    extra_locks: tuple[Path, ...] = (),
    only_roots: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Scan all batches in `base_dir` read-only and return a unified exposure index."""
    records: list[dict[str, Any]] = []
    seen_seeds: set[tuple[str | None, int | None, int | None]] = set()
    seen_initials: set[str] = set()
    by_family = Counter()
    by_platform = Counter()
    by_exposure_class = Counter()
    by_planner = Counter()
    by_outcome = Counter()
    batches_indexed = 0
    skipped_dirs: list[str] = []
    metadata_dirs: list[str] = []
    loose_files: list[str] = []
    resolved_extra_locks = {Path(lp).resolve() for lp in extra_locks}

    if not base_dir.is_dir():
        raise FileNotFoundError(base_dir)
    for root in sorted(base_dir.iterdir()):
        if only_roots is not None and root.name not in only_roots:
            continue
        if root.is_symlink():
            skipped_dirs.append(root.relative_to(base_dir).as_posix())
            continue
        if not root.is_dir():
            if root.is_file() and root.suffix in (".json", ".jsonl"):
                if root.resolve() in resolved_extra_locks:
                    continue
                loose_rel = root.relative_to(base_dir).as_posix()
                loose_files.append(loose_rel)
                try:
                    loose_recs = _index_loose_top_level_json(root, base_dir)
                except (ValueError, json.JSONDecodeError, OSError):
                    skipped_dirs.append(f"file:{loose_rel}")
                    continue
                if loose_recs:
                    for rec in loose_recs:
                        records.append(rec)
                        if rec.get("seed") is not None:
                            seen_seeds.add((rec["suite"], rec["task_id"], int(rec["seed"])))
                        by_family[rec["action_family"]] += 1
                        by_platform[rec["platform"]] += 1
                        by_exposure_class[rec["exposure_class"]] += 1
                        by_outcome[rec["outcome"]] += 1
                else:
                    skipped_dirs.append(f"file:{loose_rel}")
            continue
        special = _classify_special_prefix_dir(root, base_dir)
        if special is not None:
            metadata_dirs.append(root.name)
            records.append(special)
            by_family[special["action_family"]] += 1
            by_platform[special["platform"]] += 1
            by_exposure_class[special["exposure_class"]] += 1
            by_outcome[special["outcome"]] += 1
            continue
        candidate_entries, symlink_dirs, _ = _walk_dir_for_plans(root, base_dir)
        skipped_dirs.extend(symlink_dirs)

        root_had_nested = len(candidate_entries) > 1
        for entry in candidate_entries:
            batch = entry.relative_to(base_dir).as_posix()
            plan = None
            for name in ("plan.json", "reset-plan.json", "design.json"):
                plan = _safe_read_json(entry / name)
                if plan is not None:
                    break
            if plan is None and (entry/"registration.json").is_file():
                registered = _safe_read_json(entry/"registration.json")
                if (registered and registered.get("observation_only") is True
                        and registered.get("controls") == 0 and registered.get("model_calls_allowed") == 0
                        and isinstance(registered.get("row"),dict)):
                    plan = dict(stage="observation_only", rows=[registered["row"]],
                                snapshot_sha256=registered["snapshot"])
            if plan is None and ((entry / "invalid_resets.json").exists() or (entry / "invalid-resets").is_dir()):
                plan = {"rows": []}
            if plan is None and (entry / "check").is_dir():
                # Preflight can be interrupted before a batch plan is committed.
                recovered = []
                for path in sorted(entry.glob("check/*/*/initial.json")):
                    receipt = _safe_read_json(path)
                    if receipt is None or not receipt.get("digest") or not receipt.get("episode"):
                        raise ValueError(f"invalid reset-only exposure: {path}")
                    recovered.append(dict(case=path.parent.parent.name,slot=int(path.parent.name),
                                          episode=receipt["episode"],instruction=receipt.get("instruction")))
                if recovered or any(entry.glob("check/*/*/rejected.json")):
                    plan = {"rows": recovered}
            if plan is None:
                children = {f.name for f in entry.iterdir()}
                is_snapshot = (
                    ((entry / "src/cap_harness").is_dir() and children <= {"src", "configs", "scripts"})
                    or ((entry / "code/src/cap_harness").is_dir() and children <= {"code"})
                )
                if is_snapshot or (entry is root and root_had_nested) or _linked_platform_snapshot(entry, base_dir):
                    metadata_dirs.append(batch)
                elif (entry / "pause.json").is_file() or (entry / "final-ledger.json").is_file():
                    metadata_dirs.append(batch)
                    records.append(
                        {
                            "batch": batch,
                            "case": "metadata",
                            "caller": "metadata",
                            "slot": 0,
                            "suite": None,
                            "task_id": None,
                            "seed": None,
                            "init_mode": None,
                            "initial_state_sha256": None,
                            "instruction": None,
                            "obligation_key": None,
                            "assets": [],
                            "condition": "paused_or_summary",
                            "axes": [],
                            "action_family": "other",
                            "platform": _platform_from_batch(batch, {}),
                            "planner": None,
                            "snapshot_sha256": None,
                            "fault": None,
                            "outcome": "metadata_only",
                            "delivery_ambiguous": False,
                            "source_status": "paused_metadata" if (entry / "pause.json").is_file() else "summary_ledger",
                            "exposure_class": "metadata_only",
                        }
                    )
                    by_exposure_class["metadata_only"] += 1
                    by_outcome["metadata_only"] += 1
                else:
                    skipped_dirs.append(batch)
                continue

            if entry is not root and name == "design.json":
                parent = _safe_read_json(entry.parent/"plan.json") or {}
                if (parent.get("designs") or {}).get(entry.name)==plan:
                    metadata_dirs.append(batch)
                    continue
            if not isinstance(plan.get("rows"), list):
                extra_recs = _index_non_slot_plan(batch, entry, plan)
                if extra_recs:
                    batches_indexed += 1
                    for rec in extra_recs:
                        records.append(rec)
                        by_family[rec["action_family"]] += 1
                        by_platform[rec["platform"]] += 1
                        by_exposure_class[rec["exposure_class"]] += 1
                        by_planner[str(rec["planner"])] += 1
                        by_outcome[rec["outcome"]] += 1
                else:
                    skipped_dirs.append(batch)
                continue

            batches_indexed += 1
            batch_planner = plan.get("planner")
            batch_snap = plan.get("snapshot_sha256")
            extra = _reset_exposures(entry, plan)
            if not plan["rows"] and not extra:
                skipped_dirs.append(batch)
                continue
            for r in plan["rows"] + extra:
                case = str(r.get("case", ""))
                slot_idx = r.get("slot", 0)
                ep = r.get("episode") or {}
                vmeta = r.get("variant_v5") or {}
                slot_dir = entry / case / f"{int(slot_idx):04d}"
                retry = r.get("retry_status")
                if retry:
                    # A new seed may already have an executed row at this address.
                    slot_dir = entry / "invalid-resets" / f"{case}_seed_{ep['seed']}" / f"{int(slot_idx):04d}"
                req = _safe_read_json(slot_dir / "request.json") if slot_dir.is_dir() else None
                native = _safe_read_json(slot_dir / "native.json") if slot_dir.is_dir() else None
                score = _safe_read_json(slot_dir / "score.json") if slot_dir.is_dir() else None
                row_j = _safe_read_json(slot_dir / "row.json") if slot_dir.is_dir() else None

                check_dir = entry / "check" / (r.get("reset_check") or case) / f"{int(slot_idx):04d}"
                reset = None if retry else _safe_read_json(check_dir / "initial.json")
                if reset and (reset.get("episode") or {}).get("seed", ep.get("seed")) != ep.get("seed"):
                    reset = None
                init_sha = (
                    (score or {}).get("initial_state_sha256")
                    or (native or {}).get("initial_state_sha256")
                    or (reset or {}).get("digest")
                    or r.get("expected_initial")
                )
                seed = _normalize_seed(ep.get("seed", r.get("seed")))
                suite = ep.get("suite", r.get("suite"))
                task_id = ep.get("task_id", r.get("task_id"))
                instruction = (
                    (native or {}).get("instruction_override")
                    or r.get("instruction_override")
                    or vmeta.get("instruction")
                    or (req or {}).get("instruction")
                    or r.get("instruction")
                )
                condition = vmeta.get("condition") or r.get("condition") or "Original"
                axes = list(vmeta.get("axes") or r.get("axes") or [])
                planner = r.get("planner") or batch_planner
                fault = r.get("fault") or r.get("outage") or None
                caller = str(r.get("template") or case)
                family = _action_family(caller, instruction or condition)
                plat = _platform_from_batch(batch, plan)
                if str(suite).startswith("libero_"):
                    plat = "libero_mujoco"

                if retry:
                    source_status = retry
                    outcome = "unstarted"
                    exp_class = "design_reserved" if retry == "retry_reserved" else "actual_exposure"
                elif plan.get("stage") == "observation_only" and (slot_dir/"receipt.json").is_file():
                    report = _safe_read_json(slot_dir/"receipt.json")
                    if (not report or report.get("steps") != 0 or report.get("author_requests") != 0
                            or not req or req.get("episode") != ep or not report.get("initial")):
                        raise ValueError("unbound observation-only receipt")
                    init_sha = report["initial"]
                    source_status = "diagnostic_reset"
                    outcome = "diagnostic_only"
                    exp_class = "actual_exposure"
                elif row_j is not None:
                    dev = row_j.get("development") or {}
                    if "strict" in dev:
                        outcome = "strict_pass" if dev["strict"] else ("unknown" if dev.get("verified") is False else "fail")
                    elif row_j.get("passed") is True:
                        outcome = "pass"
                    elif row_j.get("independent") is None:
                        outcome = "unknown"
                    else:
                        outcome = "fail"
                    source_status = "executed"
                    exp_class = "actual_exposure"
                elif native is not None and score is None:
                    outcome = "native_only"
                    source_status = "executed"
                    exp_class = "actual_exposure"
                elif req is not None or (slot_dir / "issued.jsonl").is_file() or (slot_dir / "native.jsonl").is_file():
                    outcome = "interrupted"
                    source_status = "interrupted"
                    exp_class = "actual_exposure"
                else:
                    outcome = "unstarted"
                    source_status = "preflight_reset" if reset else "registered_unexecuted"
                    exp_class = "actual_exposure" if reset else "design_reserved"
                    rejected = _safe_read_json(check_dir / "rejected.json")
                    if rejected and rejected["episode"]["seed"] == seed:
                        source_status, exp_class = "rejected_reset", "actual_exposure"
                    elif not reset and (check_dir / "initial.png").exists():
                        source_status, exp_class = "incomplete_reset", "actual_exposure"

                issued_lines = 0
                returned_lines = 0
                if (slot_dir / "issued.jsonl").is_file():
                    issued_lines = sum(1 for ln in (slot_dir / "issued.jsonl").read_bytes().splitlines() if ln.strip())
                if (slot_dir / "native.jsonl").is_file():
                    nlines = sum(1 for ln in (slot_dir / "native.jsonl").read_bytes().splitlines() if ln.strip())
                    returned_lines = max(0, nlines - 1)
                ambiguous = issued_lines != returned_lines
                if not native and (slot_dir / "native.jsonl").is_file():
                    with (slot_dir / "native.jsonl").open("rb") as fp:
                        first = fp.readline()
                    if first:
                        from .recovery_audit import initial_state_digest

                        header = json.loads(first)
                        if "qpos" in header and "layout_state" in header and "qvel" in header and "controller" in header:
                            init_sha = initial_state_digest(header)
                    elif not reset and not req:
                        init_sha = None

                rec = {
                    "batch": batch,
                    "case": case,
                    "caller": caller,
                    "slot": int(slot_idx),
                    "suite": suite,
                    "task_id": task_id,
                    "seed": seed,
                    "init_mode": ep.get("init_mode"),
                    "initial_state_sha256": init_sha,
                    "planned_initial": r.get("expected_initial"),
                    "initial_mismatch": bool(init_sha and r.get("expected_initial") and init_sha != r["expected_initial"]),
                    "instruction": instruction,
                    "obligation_key": _obligation_key(instruction, condition, axes, suite, task_id),
                    "assets": _extract_assets(caller, instruction, ep),
                    "condition": condition,
                    "axes": axes,
                    "action_family": family,
                    "platform": plat,
                    "planner": planner,
                    "snapshot_sha256": batch_snap[:12] if isinstance(batch_snap, str) else None,
                    "fault": fault,
                    "outcome": outcome,
                    "delivery_ambiguous": ambiguous,
                    "source_status": source_status,
                    "exposure_class": exp_class,
                }
                records.append(rec)
                if init_sha:
                    seen_initials.add(str(init_sha))
                if seed is not None:
                    seen_seeds.add((suite, task_id, int(seed)))
                by_family[family] += 1
                by_platform[plat] += 1
                by_exposure_class[exp_class] += 1
                by_planner[str(planner)] += 1
                by_outcome[outcome] += 1

    # Also incorporate external lock files (e.g. preflighted unexecuted panel locks).
    for lock_path in extra_locks:
        lock = _safe_read_json(lock_path)
        if not lock or not isinstance(lock.get("rows"), list):
            raise ValueError(f"missing or invalid exposure lock {lock_path}")
        reservations = list(lock["rows"])
        for change in lock.get("replaced_invalid_resets", []):
            for seed in (change["old_seed"], change["new_seed"]):
                if not any(item.get("seed") == seed for item in reservations):
                    reservations.append(dict(key=change["case"], seed=seed, group="invalid_reset"))
        for case, seeds in lock.get("geometry_retries", {}).items():
            reservations.extend(dict(key=case, seed=seed, group="retry_reserved") for seed in seeds)
        for group, settings in (lock.get("platforms") or {}).items():
            for i, case in enumerate(settings["cases"]):
                seed = settings["poses"][i]["seed"] if group == "mobile" else None
                platform = ("robocasa365_mujoco" if group == "mobile" else
                            "maniskill3_physx" if case == "PhysX" else "robosuite_mujoco")
                reservations.append(dict(key=case, seed=seed, group=group, platform=platform, planner="rule"))
        for item in reservations:
            ep = item.get("episode") or {}
            seed = ep.get("seed", item.get("seed"))
            suite = ep.get("suite", item.get("suite"))
            task_id = ep.get("task_id", item.get("task_id"))
            init_sha = item.get("expected_initial") or item.get("initial_state_sha256")
            case = str(item.get("case") or item.get("key") or item.get("template", ""))
            condition = item.get("condition") or item.get("group", "locked")
            axes = list(item.get("axes") or [])
            instr = item.get("instruction")
            platform = item.get("platform", "libero_mujoco")
            family = _action_family(item.get("template") or case, condition)
            exp_class = "actual_exposure" if init_sha else "design_reserved"
            records.append(
                {
                    "batch": f"lock:{lock_path.parent.name}/{lock_path.name}",
                    "case": case,
                    "caller": str(item.get("template") or case),
                    "slot": int(item.get("slot", 0)),
                    "suite": suite,
                    "task_id": task_id,
                    "seed": seed,
                    "init_mode": ep.get("init_mode"),
                    "initial_state_sha256": init_sha,
                    "instruction": instr,
                    "obligation_key": _obligation_key(instr, condition, axes, suite, task_id),
                    "assets": _extract_assets(case, instr, ep),
                    "condition": condition,
                    "axes": axes,
                    "action_family": family,
                    "platform": platform,
                    "planner": item.get("planner") or item.get("model"),
                    "snapshot_sha256": None,
                    "fault": item.get("fault"),
                    "outcome": "locked_exposed",
                    "delivery_ambiguous": False,
                    "source_status": "preflight_lock",
                    "exposure_class": exp_class,
                }
            )
            if init_sha:
                seen_initials.add(str(init_sha))
            if seed is not None:
                seen_seeds.add((suite, task_id, int(seed)))
            by_family[family] += 1
            by_platform[platform] += 1
            by_exposure_class[exp_class] += 1
            by_outcome["locked_exposed"] += 1

    return {
        "schema_version": "exposure-index-v3",
        **({"partial_roots": sorted(only_roots)} if only_roots is not None else {}),
        "skipped_dirs": sorted(skipped_dirs),
        "metadata_dirs": sorted(metadata_dirs),
        "loose_files": sorted(loose_files),
        "base_dir": str(base_dir),
        "batches_indexed": batches_indexed,
        "skipped_dirs_count": len(skipped_dirs),
        "metadata_dirs_count": len(metadata_dirs),
        "total_records": len(records),
        "unique_initial_states": len(seen_initials),
        "unique_suite_task_seeds": len(seen_seeds),
        "by_family": dict(sorted(by_family.items())),
        "by_platform": dict(sorted(by_platform.items())),
        "by_exposure_class": dict(sorted(by_exposure_class.items())),
        "by_outcome": dict(sorted(by_outcome.items())),
        "top_planners": dict(by_planner.most_common(12)),
        "records": records,
    }


def check_directory_coverage(
    base_dir: Path,
    index: dict[str, Any],
    *,
    extra_locks: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Fail-closed check ensuring unindexed directories, symlinks, deep plans, and loose files are caught."""
    indexed = {str(r.get("batch")) for r in index.get("records", ())}
    indexed.update(str(d) for d in index.get("metadata_dirs", ()))
    skipped = {str(d) for d in index.get("skipped_dirs", ())}
    resolved_extra_locks = {Path(lp).resolve() for lp in extra_locks}
    uncovered: list[str] = []
    if not base_dir.is_dir():
        raise FileNotFoundError(base_dir)
    if not index.get("records"):
        raise ValueError("empty exposure index")
    for root in sorted(base_dir.iterdir()):
        if root.is_symlink():
            uncovered.append(root.relative_to(base_dir).as_posix())
            continue
        if not root.is_dir():
            if root.is_file() and root.suffix in (".json", ".jsonl"):
                if root.resolve() in resolved_extra_locks:
                    continue
                uncovered.append(f"file:{root.relative_to(base_dir).as_posix()}")
            continue
        rel = root.name
        if rel in index.get("metadata_dirs", ()):
            # Re-verify a metadata_dir has not gained new plans or execution state.
            if _classify_special_prefix_dir(root, base_dir) is not None:
                continue
        candidates, symlink_dirs, _ = _walk_dir_for_plans(root, base_dir)
        uncovered.extend(symlink_dirs)
        for cand in candidates[1:]:
            name = cand.relative_to(base_dir).as_posix()
            if name not in indexed:
                uncovered.append(name)
        if not any(b == rel or b.startswith(rel + "/") for b in indexed):
            uncovered.append(rel)
    uncovered_sorted = sorted(set(uncovered))
    return {
        "complete": not uncovered_sorted and not skipped,
        "uncovered_roots": uncovered_sorted,
        "skipped_dirs": sorted(skipped),
        "may_claim_unseen": not uncovered_sorted and not skipped and "partial_roots" not in index,
    }


def query_exposure(
    index: dict[str, Any],
    *,
    seed: int | str | None = None,
    initial_state_sha256: str | None = None,
    instruction: str | None = None,
    suite: str | None = None,
    task_id: int | None = None,
    caller: str | None = None,
    action_family: str | None = None,
    platform: str | None = None,
    asset: str | None = None,
    obligation_key: str | None = None,
    allow_unindexed: bool = False,
) -> list[dict[str, Any]]:
    """Query whether a candidate initial state, seed, obligation, caller, asset, or platform was exposed."""
    if not allow_unindexed and index.get("skipped_dirs"):
        raise ValueError(f"exposure index has unindexed directories: {index['skipped_dirs']}")
    norm_seed: int | None = None
    if seed is not None:
        norm_seed = _normalize_seed(seed)
        if norm_seed is None:
            raise ValueError(f"invalid seed query: {seed!r}")
    matches = []
    norm_instr = _norm_text(instruction) if instruction else None
    for rec in index.get("records", ()):
        if initial_state_sha256 and rec.get("initial_state_sha256") == initial_state_sha256:
            matches.append(rec)
            continue
        if obligation_key and rec.get("obligation_key") == obligation_key:
            matches.append(rec)
            continue
        if norm_seed is not None and _normalize_seed(rec.get("seed")) == norm_seed:
            if (suite is None or rec.get("suite") == suite) and (
                task_id is None or rec.get("task_id") == task_id
            ):
                matches.append(rec)
                continue
        if norm_instr and rec.get("instruction"):
            if _norm_text(rec["instruction"]) == norm_instr:
                matches.append(rec)
                continue
        if caller and rec.get("caller") == caller:
            matches.append(rec)
            continue
        if action_family and rec.get("action_family") == action_family:
            matches.append(rec)
            continue
        if platform and rec.get("platform") == platform:
            matches.append(rec)
            continue
        if asset and asset in (rec.get("assets") or ()):
            matches.append(rec)
    return matches
