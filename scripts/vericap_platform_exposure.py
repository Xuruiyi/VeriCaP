"""Compare public development registrations and measured starting layouts across versions."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from vericap_platform_design import parameters
from vericap_r12_design import (
    DRAFT_HANDOFF_LOCKS,
    OVERLAP_HARD_TOL_M,
    OVERLAP_NEAR_TOL_M,
    PRIOR_LOCKS,
    REPO,
    _coord_max_diff,
)


def prior_locks():
    """The installed frozen package is distinct from the operator evidence tree."""
    return tuple(Path.cwd()/lp.relative_to(REPO) for lp in PRIOR_LOCKS + DRAFT_HANDOFF_LOCKS)


def signature(family, cfg):
    """Use the same metre axes even where old records omit a fixed Z or a robot ID."""
    if family == "mobile":
        return {k: list(cfg[k][:2]) for k in ("base_init_xy", "block_init_xy", "pad_init_xy")}
    portion = dict(start=list(cfg["start"][:2]))
    if family in ("transfer", "insertion"):
        portion.update(target=list(cfg["target"][:2]))
        if family == "insertion":
            portion.update(offset=list(cfg["offset"]))
    elif family == "handover" and "handover" in cfg:
        portion.update(handover=list(cfg["handover"]))
    elif family != "handover":
        raise ValueError("unsupported platform family")
    return portion


def registered(bench):
    for family, group in bench.items():
        for i, case in enumerate(group["cases"]):
            # The legacy interface probe recorded a seed and layout ID only.
            if family == "mobile" and case == "kitchen" and "base_init_xy" not in group["poses"][i]:
                continue
            yield family, case, parameters(bench, case)


def measured(case, rec):
    start = rec.get("start")
    if isinstance(rec.get("start_gt"), dict):
        st = rec["start_gt"]
        if all(st.get(key) for key in ("base_pos", "block_pos", "pad_pos")):
            return "mobile", dict(base_init_xy=st["base_pos"], block_init_xy=st["block_pos"],
                                  pad_init_xy=st["pad_pos"], seed=rec.get("seed"))
    if not isinstance(start, list) or len(start) < 2:
        return None
    if "handover" in case:
        cfg = rec.get("assignment") or {}
        return "handover", {**cfg, "start": start}
    target = rec.get("target_zone")
    if not isinstance(target, list) or len(target) < 2:
        return None
    cfg = dict(start=start, target=target)
    if (rec.get("guide") or {}).get("center"):
        cfg["offset"] = [x-y for x, y in zip(rec["guide"]["center"][:2], target[:2], strict=True)]
        return "insertion", cfg
    return "transfer", cfg


def older_plan(case, data):
    pose = data.get("configs", {}).get(case) if isinstance(data.get("configs"), dict) else None
    if isinstance(pose, dict) and all(k in pose for k in ("base_init_xy", "block_init_xy", "pad_init_xy")):
        return "mobile", pose
    if case.startswith("dual_handover"):
        if data.get("bar_center") and data.get("handover_pos"):
            return "handover", dict(start=data["bar_center"], handover=data["handover_pos"])
    elif data.get("cube") and data.get("target"):
        pair = dict(start=data["cube"], target=data["target"])
        guide = (data.get("guides") or {}).get(case)
        if guide and guide.get("center"):
            pair["offset"] = [x-y for x, y in zip(guide["center"][:2], pair["target"][:2], strict=True)]
            return "insertion", pair
        return "transfer", pair
    return None


def collect(index):
    items = []
    unknown = []
    files = {}

    def read(path):
        if path not in files:
            files[path] = json.loads(path.read_bytes())
        return files[path]

    def add(path, family, case, cfg, source):
        items.append(dict(path=str(path), case=case, source=source, family=family,
                          coords=signature(family, cfg), seed=cfg.get("seed")))

    locks = set(prior_locks())
    for path in Path("results").glob("vericap-stage5-r*/**/*lock*.json"):
        if path.is_file() and "code" not in path.parts and path.stat().st_size < 2_000_000:
            locks.add(path.resolve())
    for path in sorted(locks):
        rec = read(path)
        if not isinstance(rec, dict) or not isinstance(rec.get("platforms"), dict):
            continue
        for family, case, cfg in registered(rec["platforms"]):
            add(path, family, case, cfg, "registration")
    plans = set()
    for row in index["records"]:
        if (row.get("platform") == "libero_mujoco" or str(row.get("suite")).startswith("libero_")
                or row["batch"].startswith("lock:")
                or not row.get("case")):
            continue
        base = Path(row.get("evidence_root", index["base_dir"]))
        folder = base / row["batch"]
        plan, case = folder / "plan.json", row["case"]
        data = read(plan) if plan.is_file() else {}
        if plan not in plans and isinstance(data.get("platforms"), dict):
            plans.add(plan)
            for family, kind, cfg in registered(data["platforms"]):
                add(plan, family, kind, cfg, "plan")
        condition = case.split("_", 1)[-1]
        if (data.get("stage", "").endswith("robosuite-public-ipc")
                and condition in data.get("conditions", {})):
            start, target = data["conditions"][condition]
            add(plan, "transfer", case, dict(start=start, target=target), "plan")
        elif pair := older_plan(case, data):
            add(plan, pair[0], case, pair[1], "plan")
        native = folder / case / "native.json"
        pair = measured(case, read(native)) if native.is_file() else None
        if pair:
            add(native, pair[0], case, pair[1], "native")
        elif not any(x["path"] == str(plan) and x["case"] == case for x in items):
            unknown.append(dict(batch=row["batch"], case=case, seed=row.get("seed"),
                                family=row.get("action_family")))
    return dict(schema="platform-exclusion-v1", entries=items, incomplete=unknown,
                sources=Counter(row["source"] for row in items), families=Counter(row["family"] for row in items))


def compare(bench, index):
    registry = index["platform_exclusions"]
    if (registry["schema"] != "platform-exclusion-v1"
            or set(registry["families"]) != {"transfer", "insertion", "handover", "mobile"}
            or Counter(item["family"] for item in registry["entries"]) != registry["families"]):
        raise ValueError("incomplete platform registry")
    seen_seeds = {r["seed"] for r in index["records"] if r.get("seed") is not None}
    seen_seeds.update(r["seed"] for r in registry["entries"] if r["seed"] is not None)
    hard, close, checked = [], [], []
    for family, case, cfg in registered(bench):
        key = signature(family, cfg)
        checked.append(case)
        if "seed" in cfg and (cfg["seed"] in seen_seeds or any(
                r["lo"] <= cfg["seed"] <= r["hi"] for r in index.get("reserved_ranges", ()))):
            hard.append(dict(case=case, seed=cfg["seed"]))
        for item in registry["entries"]:
            if item["family"] != family:
                continue
            # For older handovers lacking the exchange point, reject reuse
            # of the measured source alone instead of assuming a new layout.
            old = item["coords"]
            diff = _coord_max_diff({k: key[k] for k in old}, old)
            if diff is None:
                raise ValueError("incomparable historical platform layout")
            if diff <= OVERLAP_NEAR_TOL_M:
                hit = dict(case=case, prior=item["case"], path=item["path"], max_difference_m=diff)
                (hard if diff <= OVERLAP_HARD_TOL_M else close).append(hit)
    if len(checked) != 10 or len(set(checked)) != 10:
        raise ValueError("all ten platform cases required")
    return dict(checked=checked, collisions=hard, nearby=close,
                prior_without_full_geometry=registry["incomplete"])
