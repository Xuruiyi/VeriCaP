"""Geometry-only sampling for newly registered, seeded development diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import vericap_r12_host as host
from vericap_stage5_preflight import check_group

from cap_harness.artifacts import atomic_json
from cap_harness.libero.seeded_placement import ENGINE, EPS_M, LATERAL, VERSION
from cap_harness.vericap.programs.recovery_audit import compute_variant_params_digest

MODE = "center-workspace-v1"
MECHANICAL = "mechanical-first-v1"
CONSTRAINED = "cannot resolve overlap with a constrained body"


def chains(lock):
    """A single preregistration binds every primary and both unused alternatives."""
    if not ({"geometry_retries", "workspace_sampling", "geometry_policy"} & lock.keys()):
        return []
    if (lock["stage"] == "5-integration" and lock.get("workspace_sampling") == MODE
            and not ({"geometry_policy", "geometry_retries"} & lock.keys())):
        return []
    mechanical = lock.get("geometry_policy") == MECHANICAL
    if (("geometry_policy" in lock and not mechanical)
            or lock["stage"] not in (("5-validation", "5-initial") if mechanical else ("5-validation",))
            or lock.get("workspace_sampling") != MODE
            or "prior_preflight" in lock or lock.get("generator") != "general-v1"):
        raise ValueError("geometry allocation outside development validation")
    extra = lock.get("geometry_retries")
    if type(extra) is not dict or set(extra) != {r["key"] for r in lock["rows"]}:
        raise ValueError("incomplete geometry registration")
    seeds = []
    for row in lock["rows"]:
        spare = extra[row["key"]]
        if type(spare) is not list or len(spare) != 2:
            raise ValueError("two frozen alternatives required")
        seeds.extend([row["seed"], *spare])
    if any(type(x) is not int or not 0 < x < 2**31 for x in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("invalid or duplicate geometry seed")
    if lock["stage"] == "5-initial" and any(p["seed"] in seeds for p in lock["platforms"]["mobile"]["poses"]):
        raise ValueError("platform and geometry seed collision")
    return seeds


def _local_pair(contacts, geoms, bodies, addresses, *, fixture=False):
    """Allow only the two bodies in question and upward support by a registered base."""
    found = False
    for c in contacts:
        nz = c["normal_z"]
        free = c["free"]
        if fixture and None in free and set(c["bodies"]) == set(bodies):
            order = slice(None) if c["bodies"] == bodies else slice(None, None, -1)
            if free[order] != addresses:
                raise ValueError("inconsistent fixture contact")
            if c["geoms"][order] == geoms and c["distance_m"] < -EPS_M:
                found = True
            continue
        if None in free:
            lower = free.index(None)
            if (free[1-lower] is None or c.get("bodies", [None, None])[lower] != 0
                    or c.get("workspace_base", [False, False])[lower] is not True
                    or not (1-1e-6 <= (-nz if lower else nz) <= 1+1e-6)):
                raise ValueError("mixed constrained contact")
            continue
        order = slice(None) if c["bodies"] == bodies else slice(None, None, -1)
        if c["bodies"][order] != bodies or free[order] != addresses:
            raise ValueError("another intersecting pair of free bodies")
        if c["geoms"][order] == geoms and c["distance_m"] < -EPS_M and abs(nz) < .7:
            found = True
    return found


def classify(evidence, *, fixture=False):
    """Reject mixed faults and intersections introduced only by the clearance projection."""
    e = evidence
    if (e["version"] != VERSION or e["engine"] != ENGINE
            or e["reason"] != ("constrained" if fixture else "lateral")
            or e["committed"] is not False or e["settle_ticks"] != 0
            or not (e["distance_m"] < -EPS_M and (fixture or abs(e["normal_z"]) < .7))
            or len(e["changes"]) != e["uncommitted_changes"]):
        raise ValueError("not a pure lateral rejection")
    raw, prior = e["raw_sample"], e["before_clearance"]
    if prior["qpos"] != e["sampled_qpos"]:
        raise ValueError("inconsistent placement before clearance")
    work = list(prior["qpos"])
    for change in e["changes"]:
        i = change["z_address"]
        if change["before_m"] != work[i]:
            raise ValueError("inconsistent scratch correction")
        work[i] = change["after_m"]
    if work != e["rejected_qpos"] or not np.isfinite([raw["qpos"], prior["qpos"], work]).all():
        raise ValueError("unexplained placement change")
    geoms = [m["geometry"] for m in e["members"]]
    bodies = [m["welded_body"] for m in e["members"]]
    addresses = [m["free_address"] for m in e["members"]]
    if (len(addresses) != 2 or len(set(bodies)) != 2 or len(set(addresses)) != 2
            or addresses.count(None) != int(fixture)):
        raise ValueError("unexpected pair of intersecting bodies")
    if fixture:
        idx = addresses.index(None)
        proof = e.get("fixture") or {}
        if (proof.get("valid") is not True or proof["geometry"] != geoms[idx]
                or proof["welded_body"] != bodies[idx] or not bodies[idx]
                or e["members"][idx]["joint_types"] != ["mjJNT_SLIDE"]):
            raise ValueError("missing registered fixture state")
        j = proof["qpos_index"]
        if not (0 <= j < len(work) and raw["qpos"][j] == prior["qpos"][j] == work[j]):
            raise ValueError("changed fixture joint")
    by_address = {r["qpos_index"]: r for r in e["workspace"]}
    if len(by_address) != len(e["workspace"]) or not (set(addresses) - {None}) <= by_address.keys():
        raise ValueError("missing direct workspace origin")
    for i, item in by_address.items():
        bounds = np.asarray(item["effective_ranges_xy"], float)
        center = np.asarray(raw["qpos"][i:i+2]) - item["reference_xyz"][:2]
        if (item["boundary_inset"] is not False or item["inverted"] is not False
                or item["ranges_xy"] != item["effective_ranges_xy"] or bounds.shape != (2, 2)
                or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1])
                or item["sampled_world_xy"] != raw["qpos"][i:i+2]
                or raw["qpos"][i:i+2] != prior["qpos"][i:i+2]
                or not np.allclose(center, item["sampled_local_xy"], rtol=0, atol=1e-12)
                or np.any(center < bounds[:, 0]-1e-12) or np.any(center > bounds[:, 1]+1e-12)):
            raise ValueError("sample outside registered center domain")
    if not _local_pair(e["rejected_contacts"], geoms, bodies, addresses, fixture=fixture):
        raise ValueError("missing rejected pair")
    if not _local_pair(prior["contacts"], geoms, bodies, addresses, fixture=fixture):
        raise ValueError("clearance introduced the conflict")
    original = _local_pair(raw["contacts"], geoms, bodies, addresses, fixture=fixture)
    if fixture:
        if not original:
            raise ValueError("fixture intersection absent at original draw")
        return "fixture_sample"
    return "sample" if original else "intervention"


def _failure(path, check, group, policy):
    record = path / "rejected.json"
    conflict = path / "placement-conflict.json"
    fixture = policy == MECHANICAL and check.get("reset_error") == CONSTRAINED
    if (check.get("valid") is not False or (not fixture and check.get("reset_error") != LATERAL)
            or check["checks"] != {"reset": False} or check["case"] != group[0]["case"]
            or check["cases"] != [r["case"] for r in group] or group[0]["arm"] != "model"
            or any(check["episode"] != r["episode"] for r in group)
            or check != dict(json.loads(record.read_bytes()), cases=check["cases"])
            or check["placement_conflict_sha256"] != host._sha256_file(conflict)
            or (path / "initial.json").exists()):
        raise ValueError("not an eligible pre-control rejection")
    return classify(json.loads(conflict.read_bytes()), fixture=fixture)


def resolve(folder: Path, lock, plan, checks, *, lane, reserve):
    """Continue only this fresh preflight. An interrupted panel cannot re-enter."""
    policy = lock.get("geometry_policy")
    if (not chains(lock) or plan.get("workspace_sampling") != MODE or Path(plan["ledger"]).exists()
            or plan.get("geometry_policy") != policy):
        raise ValueError("unregistered geometry continuation")
    root = folder / "geometry"
    root.mkdir(mode=0o700)
    by_name = {r["case"]: r for r in plan["rows"]}
    items = lock["rows"]
    if (len(checks) != len(items) or [c["cases"][0] for c in checks] != [i["key"] for i in items]
            or [name for check in checks for name in check["cases"]] != list(by_name)):
        raise ValueError("invalid reset sequence")
    journal = []
    primary_failures = {}
    # Mixed primary failures must stop before any additional sampling.
    for check in checks:
        if check.get("valid") is not True:
            key = check["cases"][0]
            primary_failures[key] = _failure(folder/"check"/key/"0000", check,
                                             [by_name[k] for k in check["cases"]], policy)
    for i, item in enumerate(items):
        case = item["key"]
        group = [by_name[k] for k in checks[i]["cases"]]
        seeds = [item["seed"], *lock["geometry_retries"][case]]
        for attempt, seed in enumerate(seeds):
            if checks[i].get("valid") is True:
                break
            host._assert_no_policy_or_author_started(folder, checks[i]["cases"])
            if Path(plan["ledger"]).exists() or group[0]["episode"]["seed"] != seed:
                raise ValueError("geometry sequence or delivery conflict")
            rejected = folder / "check" / case
            reason = primary_failures[case] if attempt == 0 else _failure(rejected/"0000", checks[i], group, policy)
            if attempt == 2:
                raise ValueError("geometry alternatives exhausted")
            new = seeds[attempt+1]
            row = dict(case=case, cases=checks[i]["cases"], attempt=attempt+1, old_seed=seed, new_seed=new,
                       checks=checks[i]["checks"], reset_error=checks[i]["reset_error"], policy_calls=0, model_calls=0,
                       origin=reason, placement_conflict_sha256=checks[i]["placement_conflict_sha256"])
            entry = root / f"{case}_{attempt+1}"
            entry.mkdir()
            reserve(entry/"reserved.json", row)
            rejected.rename(entry/"rejected")
            journal.append(row)
            for member in group:
                member["episode"]["seed"] = new
                if v := member.get("variant_v5"):
                    v["seed"] = new
                    v["variant_params_sha256"] = compute_variant_params_digest(v)
            (result,) = check_group(folder, dict(plan, rows=group), persist=False, lane=lane)
            reserve(entry/"terminal.json", result)
            checks[i] = result
            atomic_json(folder/"preflight.json", checks)
    host.verify_seed_derivation(lock, plan, journal)
    reserve(root/"journal.json", {"rows": journal})
    return len(journal)
