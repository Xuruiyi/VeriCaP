"""Compare effective development transformations independently of the seed and file name."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from vericap_variants_v5 import _sha256_text

from cap_harness.validation.evaluators.bddl_declarations import parse_bddl_text
from cap_harness.vericap.programs.expansion import (
    QUALIFICATION,
    QUALIFICATION_TOTAL,
    REPEATS,
    TOTAL,
    TREATMENTS,
)


def identity(suite, task, axes, variant, *, actual_goals=None):
    """Compare the complete combination, while recording semantic overlap separately."""
    params = {}
    if "Task" in axes:
        goals = actual_goals or variant.get("task_change")
        if not isinstance(goals, (tuple, list)) or not goals or not all(isinstance(g,(tuple,list)) for g in goals):
            return None
        params["Task"] = sorted([[str(s).casefold() for s in g] for g in goals])
        ordered = variant.get("required_order")
        if ordered is not None:
            pieces = [list(g) for g in goals if g[0] in ("in","on")]
            if ordered != pieces or len(ordered) != 2 or len({v[1] for v in ordered}) != 2:
                return None
            params["Task"] = {"goals":params["Task"], "order":ordered}
    if "Semantic" in axes:
        text = variant.get("paraphrase") or variant.get("instruction")
        if not isinstance(text,str) or not text.strip():
            return None
        params["Semantic"] = " ".join(re.findall(r"[\w'-]+",text.casefold()))
    if "Position" in axes:
        translation = variant.get("shift")
        if isinstance(translation,list) and len(translation)==2:
            translation = dict(region=translation[0],dx_m=translation[1],dy_m=0.)
        if not isinstance(translation,dict) or not translation.get("region"):
            return None
        params["Position"] = [translation["region"],round(float(translation["dx_m"]),9),
                              round(float(translation["dy_m"]),9)]
    if "Object" in axes:
        if variant.get("scale_object") and variant.get("scale_xyz"):
            params["Object"] = [variant["scale_object"],variant.get("scale_body"),variant.get("scale_joint"),
                                [round(float(x), 9) for x in variant["scale_xyz"]]]
        elif variant.get("tint_object") and variant.get("tint"):
            params["Object"] = {"tint": variant["tint"], "item": variant["tint_object"]}
        else:
            return None
    if "Environment" in axes:
        params["Environment"] = {k:variant[k] for k in ("distractor_shift","tint","tint_object") if k in variant}
        if variant.get("camera_dx_m") is not None:
            params["Environment"]["camera_dx_m"] = round(float(variant["camera_dx_m"]),9)
        if not params["Environment"]:
            return None
    if not params or set(params)!=set(axes):
        return None
    return json.dumps([suite,task,params],sort_keys=True,separators=(",",":"),allow_nan=False)


def history(index):
    """Known blind fixtures are never used to select a variant. Read public historical declarations only."""
    batches = {}
    goals = {}
    for row in index["records"]:
        if not row.get("intervention") or "Task" not in row.get("axes",[]):
            continue
        if row["batch"].startswith(("lock:", "r15_selection_")):
            continue
        folder = Path(row.get("evidence_root", index["base_dir"]))/row["batch"]
        if folder not in batches:
            file = folder/"plan.json"
            if file.is_file():
                rows = json.loads(file.read_bytes())["rows"]
            elif (folder/"registration.json").is_file():
                rows = [json.loads((folder/"registration.json").read_bytes())["row"]]
            else:
                rows = []
            batches[folder] = {(r["case"],r.get("slot",0),(r.get("episode") or {}).get("seed")):r for r in rows}
        record = batches[folder].get((row["case"],row["slot"],row["seed"]),{})
        meta = record.get("variant_v5") or {}
        rel, digest = meta.get("bddl_relpath"), row.get("asset_definition")
        if not rel or not digest or digest in goals:
            continue
        path = folder/rel
        if not path.is_file():
            continue
        if folder.resolve() not in path.resolve().parents or any(part in {"..","private"} for part in Path(rel).parts):
            raise ValueError("unexpected development scene path")
        text = path.read_text()
        if _sha256_text(text) != digest:
            raise ValueError(f"historical scene content differs from registration: {path}")
        goals[digest] = parse_bddl_text(text).goal_predicates
    by_setting = defaultdict(list)
    missing = Counter()
    unchanged = 0
    for row in index["records"]:
        if not row.get("intervention"):
            continue
        if not row["axes"] and row["intervention"] == {"transforms": []}:
            unchanged += 1
            continue
        key = identity(row["suite"], row["task_id"], row["axes"], row["intervention"],
                       actual_goals=goals.get(row.get("asset_definition")))
        if key is None:
            missing["+".join(row["axes"])] += 1
        else:
            by_setting[key].append([row["batch"],row["case"],row["slot"]])
    return dict(keys=dict(by_setting), unknown=dict(missing), goal_sources=len(goals), unchanged=unchanged)


def compare(rows, library):
    """Original templates are intentionally reused. Compare their actual layout in preflight."""
    found, unresolved, count = [], [], 0
    for row in rows:
        if not row.get("axes") or row.get("arm") == "rule":
            continue
        count += 1
        ep = row["episode"]
        key = identity(ep["suite"],ep["task_id"],row["axes"],row["variant_v5"])
        if key is None:
            unresolved.append(row["case"])
        elif key in library["keys"]:
            found.append(dict(case=row["case"],axes=row["axes"],prior=library["keys"][key]))
    return dict(checked=count, missing=unresolved, matching=found, unknown_history=library["unknown"])


def verify_repetitions(rows, findings, source, batch):
    """Only the exact 200 reviewed 5C doses, each with one new layout, can recur in qualification."""
    if (len(rows)!=QUALIFICATION_TOTAL or findings["checked"]!=TREATMENTS * REPEATS or findings["missing"]
            or len(source["rows"])!=TOTAL or source["stage"]!="5C-development-only"
            or not batch or source["version"]!=batch):
        raise ValueError("missing full expansion and qualification designs")
    anchors = {s["design_slot"]:s for s in source["rows"] if s["arm"]=="model" and len(s["axes"])==1}
    prior = {r["case"]:r["prior"] for r in findings["matching"]}
    if len(anchors)!=TREATMENTS or len(prior)!=TREATMENTS * REPEATS or len(findings["matching"])!=len(prior):
        raise ValueError("incomplete or duplicate treatment references")
    ids = set()
    seeds = {s["episode"]["seed"] for s in source["rows"]}
    matched = defaultdict(list)
    for r in rows:
        if r.get("arm")!="model" or not r.get("design_slot") or r["design_slot"] in ids:
            raise ValueError("unregistered or repeated layout slot")
        ids.add(r["design_slot"])
        ep = r["episode"]
        if type(ep["seed"]) is not int or ep["seed"] in seeds:
            raise ValueError("qualification requires fresh seeds")
        seeds.add(ep["seed"])
        if not r["axes"]:
            if "repeat_of" in r or r["case"] in prior:
                raise ValueError("original cannot name a treatment")
            continue
        ref = r.get("repeat_of")
        base = anchors.get(ref)
        if (base is None or any(r[k]!=base[k] for k in ("axes","level","template","index","instruction"))
                or any(ep[k]!=base["episode"][k] for k in ("suite","task_id"))
                or prior.get(r["case"])!=[[batch,base["case"],base["slot"]]]):
            raise ValueError("unapproved or historically duplicated treatment")
        def treatment(record):
            episode = record["episode"]
            return identity(episode["suite"],episode["task_id"],record["axes"],record["variant_v5"])
        key = treatment(r)
        if not key or key!=treatment(base):
            raise ValueError("changed intervention in declared repetition")
        matched[ref].append(r["design_slot"])
    if set(matched)!=set(anchors) or any(len(v)!=REPEATS for v in matched.values()):
        raise ValueError("expected one independent layout per treatment")
    return dict(source=batch, original=QUALIFICATION["Original"][0], treatments=len(matched), repeated_slots=TREATMENTS * REPEATS, repeats=dict(matched))
