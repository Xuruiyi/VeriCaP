"""Static slot inventory. No simulator, author, hidden state or score access."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from vericap_aspire_worker import Episode
from vericap_evaluation_plan import CONFIG, SAVED_INDICES, external_panels

from cap_harness.vericap.programs.author_settings import author_settings

FIRST = dict(reliability=800, cross_task=450, cross_benchmark=140, cross_engine=100, cross_embodiment=60)
COMPLETE = dict(FIRST, reliability=1000)


MIXED_FIRST = dict(reliability=592, cross_task=270, cross_benchmark=84, cross_engine=60, cross_embodiment=36)
MIXED_COMPLETE = dict(MIXED_FIRST, reliability=732)
MIXED_SAVED = MIXED_FIRST["reliability"] + MIXED_FIRST["cross_task"]
SCHEDULE = "spatial-and-started-object-five-others-three"


# At the operator change, 10 Position and 6 Object tasks in LIBERO-Object
# had entered scoring. None of its other tasks had an active reservation.
STARTED_OBJECT = {f"libero-pro:libero_object_swap:{i}" for i in range(10)} | {
    f"libero-pro:libero_object_object:{i}" for i in range(6)
}


def state_count(task):
    spatial = task.startswith(("libero-pro:libero_spatial_", "Environment/libero_spatial/"))
    return 5 if spatial or task in STARTED_OBJECT else 3


def saved_offset(group, mixed):
    """Return the compact zero-based ordinal without changing the catalog group ID."""
    return 5 * group - (2 * max(0, group - 56) if mixed else 0)


def saved_group(ordinal, mixed):
    if mixed and ordinal >= 280:
        return 56 + (ordinal - 280) // 3
    return ordinal // 5


def mixed_roster(original):
    """Filter the signed order before running any affected task. Keep original position IDs separately."""
    source = original["rows"]
    if (len(source) != sum(COMPLETE.values()) or original["first_count"] != sum(FIRST.values())
            or len({r["slot"] for r in source}) != len(source)):
        raise ValueError("not the original five-state inventory")
    rows, mapping = [], []
    for i, row in enumerate(source):
        if (type(row["saved_index"]) is not int or row["saved_index"] != i % 5
                or row["task"] != source[i-i%5]["task"] or row["panel"] != source[i-i%5]["panel"]
                or row["slot"] != f"{row['panel']}/{row['task']}/{i%5}"):
            raise ValueError("invalid original group")
        if row["saved_index"] < state_count(row["task"]):
            rows.append(dict(row))
            mapping.append(i+1)
    first = sum(MIXED_FIRST.values())
    ids = {r["slot"] for r in rows}
    refs = Counter(r["panda_reference"] for r in rows if "panda_reference" in r)
    if (Counter(r["panel"] for r in rows[:first]) != MIXED_FIRST
            or Counter(r["panel"] for r in rows) != MIXED_COMPLETE
            or not set(refs) <= ids or len(refs) != 18 or set(refs.values()) != {2}
            or mapping[:280] != list(range(1,281)) or len({r["task"] for r in rows}) != 350):
        raise ValueError("changed membership or Panda pairing")
    return dict(purpose="inventory_only", schedule=SCHEDULE, first=MIXED_FIRST, complete=MIXED_COMPLETE,
                first_count=first, complete_count=len(rows), extension_count=len(rows)-first,
                saved_slots=MIXED_SAVED, max_requests_first=original["max_requests_first"],
                max_requests_total=original["max_requests_total"], source_positions=mapping, rows=rows)


def roster(prior, current, config):
    """Preserve original registration. Reserve extension slots without inventing assets."""
    if current != dict(prior, author_settings=author_settings("v5-astra", qualification=True)):
        raise ValueError("unreviewed change to first registration")
    if (current["planned_slots"] != sum(FIRST.values()) or current["saved_indices"] != list(SAVED_INDICES)
            or current["external_panels"] != external_panels(config) or current["deferred_suffixes"] != ["env"]):
        raise ValueError("changed first release or extension")
    rows = []
    spec = config["libero"]
    allowed = {f"libero-pro:{suite}_{suffix}:{task}"
               for suite in spec["suites"] for suffix in spec["active_suffixes"] for task in range(10)}
    cross = {f"libero-pro:libero_90:{task}" for task in range(90)}
    if set(current["groups"]) != allowed | cross:
        raise ValueError("incomplete suite membership")
    for ref, group in current["groups"].items():
        panel = "reliability" if ref in allowed else "cross_task"
        if group["panel"] != panel or group["declaration_registered"] is not True:
            raise ValueError("invalid panel or missing declaration")
        for i, slot in zip(SAVED_INDICES, group["slots"], strict=True):
            ep = Episode(**slot["episode"])
            if (type(slot["saved_index"]) is not int or slot["saved_index"] != i or ep.scope != ref
                    or ep.init_mode != "saved" or ep.seed != i + 1 or ep.max_steps != 2200):
                raise ValueError("inconsistent saved-state binding")
            rows.append(dict(panel=panel, task=ref, saved_index=i, seed=ep.seed, binding="registered"))
    for panel, sources in current["external_panels"].items():
        expected = [dict(source=k, task=t, saved_index=i) for k, tasks in sources.items()
                    for t in tasks for i in SAVED_INDICES]
        if expected != current["external_slots"][panel]:
            raise ValueError("inconsistent external registration")
        for slot in expected:
            task = f"{slot['source']}:{slot['task']}"
            row = dict(panel=panel, task=task, saved_index=slot["saved_index"], binding="snapshot_pending")
            if panel == "cross_embodiment":
                row["panda_reference"] = f"cross_benchmark/robosuite:{slot['task']}/{slot['saved_index']}"
            rows.append(row)
    first_count = len(rows)
    if Counter(r["panel"] for r in rows) != FIRST:
        raise ValueError("first denominator changed")
    for suite in spec["suites"]:
        for task in range(10):
            for i in SAVED_INDICES:
                rows.append(dict(panel="reliability", task=f"Environment/{suite}/{task}", saved_index=i,
                                 binding="official_pair_pending"))
    for row in rows:
        row["slot"] = f"{row['panel']}/{row['task']}/{row['saved_index']}"
    ids = {r["slot"] for r in rows}
    links = [r["panda_reference"] for r in rows if "panda_reference" in r]
    if (Counter(r["panel"] for r in rows) != COMPLETE or len(ids) != len(rows)
            or len(links) != 60 or not set(links).issubset(ids) or len(set(links)) != 30
            or set(Counter(links).values()) != {2}):
        raise ValueError("extension or matched Panda reference mismatch")
    return dict(purpose="inventory_only", first=FIRST, complete=COMPLETE, first_count=first_count,
                complete_count=len(rows), extension_count=len(rows) - first_count,
                max_requests_first=first_count * 3, max_requests_total=len(rows) * 3, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("prior", "current", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = roster(*(json.loads(p.read_bytes()) for p in (args.prior, args.current, CONFIG)))
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
    print({k: v for k, v in result.items() if k != "rows"})
