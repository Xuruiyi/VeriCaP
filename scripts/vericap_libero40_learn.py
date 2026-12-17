"""Compile evidence-backed contact clearances from complete development pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from vericap_libero40_batch import batch_path, read, verify
from vericap_libero40_transfer import CANDIDATE, EXPOSED, POLICY, SOURCE
from vericap_libero40_trial import lines

from cap_harness.artifacts import atomic_json
from cap_harness.validation.common_replay import score_common_receipt
from cap_harness.vericap.learning import first_change, paired_evidence, promotion

REPORT = Path("results/libero40")
LIBRARY = Path("src/cap_harness/vericap/libero40/experience.py")


def trial(root, index, slot):
    """Bind the replay and the original controls to one development key."""
    folder = root / f"{index:02d}" / f"{slot:04d}"
    row = read(folder / "row.json")
    score = read(folder / "score.json")
    check = score_common_receipt(score)
    if (
        row["stage"] != "dev"
        or row["index"] != index
        or row["slot"] != slot
        or row["seed"] != score["episode"]["seed"]
        or row["scope"] != score["declaration"]["scope"]
        or row["steps"] != score["strategy_steps"]
        or row["program"] != "ok"
        or check["independent_success"] is not row["passed"]
        or check["protection"] != score["protection"]
    ):
        raise ValueError(f"unmatched trial: {folder}")
    return dict(
        row,
        task=row["scope"],
        common=score,
        registered_reset_matches=True,
        native_stop=check["strategy_native_at_stop"],
        native_first_step=check["strategy_native_first_success_step"],
        native_journal=folder / "native.jsonl",
        issued_journal=folder / "issued.jsonl",
        events=lines(folder / "events.jsonl"),
    )


def learn_height(old, new, *, expected, source_index, trigger):
    """Return one transfer candidate only when provenance and preservation hold."""
    if not expected or len(set(expected)) != len(expected) or source_index not in expected:
        raise ValueError("declare a source and unique application tasks")
    if list(expected) != [row["index"] for row in old] or list(expected) != [
        row["index"] for row in new
    ]:
        raise ValueError("incomplete or reordered development evidence")
    evidence = paired_evidence(old, new)
    offsets = []
    for left, right, pair in zip(old, new, evidence["pairs"], strict=True):
        a = next(event for event in left["events"] if trigger(event))
        b = next(event for event in right["events"] if trigger(event))
        if (
            pair["kind"] != "issued"
            or pair["tick"] != a["start"] + 1
            or a["start"] != b["start"]
            or a["R"] != b["R"]
            or a["target"][:2] != b["target"][:2]
        ):
            raise ValueError("mismatched intervention boundary")
        pair["index"] = left["index"]
        offsets.append(b["target"][2] - a["target"][2])
    if not np.allclose(offsets, offsets[0], atol=1e-10, rtol=0):
        raise ValueError("inconsistent intervention")
    rescues = [p["index"] for p in evidence["pairs"] if p["event"] == "rescue"]
    gate = promotion(evidence, True, [row["task"] for row in old])
    if gate == "transfer_candidate" and not (
        source_index in rescues and set(rescues) - {source_index}
    ):
        gate = "source_or_transfer_unconfirmed"
    return dict(
        source=source_index,
        decision=gate,
        observed_delta_m=round(float(np.median(offsets)), 9),
        rescues=rescues,
        **evidence,
    )


def motion_evidence(base, combined):
    result = []
    for index in (8, 19, 30, 33):
        before = trial(base, index, 0)
        after = trial(combined, index, 0)
        event = next(e for e in before["events"] if e["event"] == "move" and e["status"] == "limit")
        finish = next(
            e for e in after["events"] if e["event"] == "move" and e["start"] == event["start"]
        )
        change = first_change(before, after)
        if (
            change != {"kind": "ended", "tick": event["step"] + 1}
            or event["target"] != finish["target"]
            or event["R"] != finish["R"]
            or event["step"] - event["start"] != 180
        ):
            raise ValueError("motion prefix not preserved")
        result.append(
            dict(
                index=index,
                start=event["start"],
                old_ticks=180,
                new_ticks=finish["step"] - finish["start"],
                new_status=finish["status"],
                prefix=event["step"],
                new_limit=finish["max_steps"],
                original_success=before["passed"],
                combined_success=after["passed"],
            )
        )
    return result


def review():
    baseline, candidate, combined = (
        batch_path("dev", name) for name in (SOURCE, CANDIDATE, "bowls02")
    )
    for root in (baseline, candidate, combined):
        verify(root)
        if not (root / "summary.json").exists():
            raise ValueError("pending development batch")
    original = read(baseline / "sources.json")
    modified = read(candidate / "sources.json")
    if original.keys() != modified.keys() or [
        k for k in original if original[k] != modified[k]
    ] != [POLICY]:
        raise ValueError("the intervention must be the only code change")
    exposure = [t["index"] for t in read(candidate / "plan.json")["tasks"]]
    if sorted(exposure) != EXPOSED:
        raise ValueError("missing opportunities")
    gate = learn_height(
        [trial(baseline, i, 0) for i in EXPOSED],
        [trial(candidate, i, 0) for i in EXPOSED],
        expected=EXPOSED,
        source_index=10,
        trigger=lambda e: e["event"] == "move" and e["tol"] == 0.0015 and e["speed"] == 0.005,
    )
    return dict(rim=gate, reach=motion_evidence(baseline, combined))


def compile_lesson(gate):
    if gate["decision"] != "transfer_candidate":
        raise ValueError("the evidence does not qualify for transfer")
    offset = gate["observed_delta_m"]
    if not np.isfinite(offset) or not 0.0 < offset < 0.04:
        raise ValueError("invalid upward seating clearance")
    return f'''"""Reviewed, development-only parameters compiled for the public skill library.

Do not read run directories or update these values during a policy episode.
The paired evidence and regeneration command live in results/libero40/transfer.md.
"""

# Seating a thin bowl rim after upright transport.
RIM_SLIP_M = {offset!r}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", action="store_true", help="write the reviewed public skill parameter"
    )
    args = parser.parse_args()
    result = review()
    proposed = compile_lesson(result["rim"])
    if args.export:
        atomic_json(REPORT / "transfer.json", result)
        LIBRARY.write_text(proposed)
    elif proposed != LIBRARY.read_text() or result != read(REPORT / "transfer.json"):
        raise ValueError("the recorded review or compiled lesson differs from its evidence")
    print(json.dumps(dict(rim=result["rim"]["counts"], reach=result["reach"])))


if __name__ == "__main__":
    main()
