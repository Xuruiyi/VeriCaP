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
