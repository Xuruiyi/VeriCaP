"""Evaluate the preregistered transfer, independent transmission and suffix diagnostics."""

from collections import Counter
import json
import math
from pathlib import Path
import sys

from vericap_panel import immutable, read
from vericap_transfer import USES

from cap_harness.call_trace import read_calls
from cap_harness.vericap.course import affected_queue, transfer_gate
from cap_harness.vericap.learning import first_change, verdict
from cap_harness.vericap.skill_evidence import compare_intervention, verify_action
from cap_harness.vericap.skill_review import review_scope

__all__ = ["compare_intervention", "report", "review_scope", "shared_effect", "verify_action"]


def calls(row):
    run = Path(row["native_run"])
    records = read_calls(run)
    with (run / "trace/events.jsonl").open() as f:
        events = [json.loads(line) for line in f]
    out = []
    starts = {}
    for ev in events:
        name = ev["name"]
        if name not in ("move_to_joints", "move_to_pose", "open_gripper", "close_gripper"):
            continue
        sid = ev["span_id"]
        timestamp = round(ev["simulator_time_s"] * 20)
        if ev["event"] == "span_start":
            starts[sid] = timestamp
            continue
        payload = records["call-" + sid.split("-")[-1] + "-" + name.replace("_", "-")]["input"]
        args, options = payload["args"], payload["kwargs"]
        out.append(
            dict(
                tool=name,
                start=starts[sid],
                end=timestamp,
                arm=options.get("arm", "primary"),
                request=args[0] if args else options.get("target"),
                cap=options.get("max_steps", 120),
                tracking=options.get("track_path", False),
                tolerance=options.get("tolerance", 0.01),
                ok=ev["ok"],
            )
        )
    return out


def shared_effect(old, new):
    diff = first_change(old, new)
    tick = diff.get("tick", 0)
    events = new.get("library", {}).get("calls", [])
    act = [c for c in events if c["returned"] and c["start_step"] < tick <= c["end_step"]]
    attribution = False
    change = {}
    if len(act) == 1 and diff["kind"] == "issued" and act[0]["name"] == "route_joint":
        start = act[0]["start_step"]
        requests = []
        for row in (old, new):
            requests.append(
                [c for c in calls(row) if c["start"] == start and c["tool"] == "move_to_joints"]
            )
        if all(len(x) == 1 for x in requests):
            a, b = (x[0] for x in requests)
            same = all(a[k] == b[k] for k in ("arm", "request", "tolerance"))
            attribution = same and a["tracking"] != b["tracking"] and tick == start + 1
            change = dict(
                start=start,
                old_cap=a["cap"],
                new_cap=b["cap"],
                same_request=same,
                before_tracking=a["tracking"],
                after_tracking=b["tracking"],
            )
    return dict(
        key=old["seed"],
        before=verdict(old),
        after=verdict(new),
        fork=diff,
        triggered=bool(act),
        attributable=attribution,
        request=change,
        active=act,
        exercised=dict(Counter(c["name"] for c in events if c["returned"])),
        protected=all(x["satisfied"] is True for x in new["common"].get("protection", {}).values()),
    )


def verify_transport(row):
    """Identify real short transverse motion between closing and releasing on the bottle task."""
    events = calls(row)
    run = Path(row["native_run"])
    with (run / "episode/steps.jsonl").open() as f:
        ticks = [None] + [
            json.loads(line)["robot_state"]["end_effector_poses"]["primary"]["position"][
                "$array_inline"
            ]
            for line in f
        ]
    closed = False
    opened = False
    segments = []
    for e in events:
        if e["tool"] == "close_gripper":
            closed = True
        elif closed and e["tool"] == "open_gripper":
            opened = True
            break
        elif closed and e["tool"] == "move_to_joints" and e["end"] > e["start"] > 0:
            a, b = ticks[e["start"]], ticks[e["end"]]
            horizontal = math.dist(a[:2], b[:2])
            if horizontal > 0.009 and abs(a[2] - b[2]) < 0.012:
                segments.append(dict(start=e["start"], end=e["end"], xy_m=horizontal, ok=e["ok"]))
    triggered = len(segments) >= 2 and all(s["ok"] and s["xy_m"] <= 0.046 for s in segments)
    return dict(
        key=row["seed"],
        segments=segments,
        triggered=triggered,
        release_command=opened,
        verified=triggered and opened and verdict(row) is True,
        success=verdict(row),
    )


def report(root):
    plan = read(root / "registration.json")

    def load(t, v, k):
        r = read(root / "study" / t / v / "development" / str(k) / "row.json")
        if (r["task"], r["seed"]) != (t, k) or r["status"] not in ("complete", "zero_actions"):
            raise ValueError("unfinished or mismatched development trial")
        return r

    history = {}
    paired = []
    for task, (suffix, _, _) in USES.items():
        old = []
        selection = read(root / "actors" / task / "retrieval.json")
        for seed in plan["tasks"][task]["development"][:2]:
            parent = load(task, "parent", seed)
            child = load(task, "transfer", seed)
            old.append(verdict(parent))
            paired.append(dict(lineage=task, suffix=suffix, **shared_effect(parent, child)))
        history[task] = dict(
            library="source-1522731",
            development_rate=sum(v is True for v in old) / len(old),
            requires=[item["skill"] for item in selection["retrieved"]],
        )
    queue = affected_queue(history, "adaptive-proposal-1", {"route_joint", "palm_clearance"})
    bridge = read(root / "suffix-plan.json")
    t = bridge["task"]
    interaction = []
    for k in bridge["keys"]:
        matrix = {m: load(t, v, k) for m, v in bridge["matrix"].items()}
        y = {m: verdict(r) for m, r in matrix.items()}
        interaction.append(
            dict(
                key=k,
                results=y,
                effects={
                    a + "-" + b: first_change(matrix[a], matrix[b])
                    for a, b in [("00", "10"), ("01", "11"), ("00", "01"), ("10", "11")]
                },
                contrast=None
                if None in y.values()
                else int(y["11"]) - int(y["10"]) - int(y["01"]) + int(y["00"]),
            )
        )
    bottle = "libero_goal-2"
    verification = {}
    for version in ["verifier1", "verifier2"]:
        samples = [
            verify_transport(load(bottle, version, k))
            for k in plan["tasks"][bottle]["development"][:5]
        ]
        verification[version] = dict(
            trials=samples,
            task_pass=sum(r["success"] is True for r in samples) >= 4,
            action_pass=sum(bool(r["verified"]) for r in samples) >= 4,
        )
    ablation = []
    for k in read(root / "counterfactual-plan.json")["keys"]:
        direct = load(bottle, "direct", k)
        segmented = load(bottle, "verifier2", k)
        ablation.append(
            dict(
                key=k,
                direct=verdict(direct),
                segmented=verdict(segmented),
                first_change=first_change(direct, segmented),
                control_ticks=[direct["steps"], segmented["steps"]],
            )
        )
    # A verifier of short Cartesian transfer cannot authorize the joint controller.
    scope = {
        name: transfer_gate([x for x in paired if x["lineage"] in expected], verified=False)
        for name, expected in {
            "route_joint": set(USES) - {"libero_90-5"},
            "palm_clearance": {"libero_90-31", "libero_90-5"},
        }.items()
    }
    return dict(
        transfer=paired,
        retrospective_queue=queue,
        history=history,
        suffix_interaction=interaction,
        transmission=verification,
        gate=scope,
        ablation=ablation,
        backtransfer=read(root / "backtransfer-results.json"),
        historical_diagnostics=read(root / "diagnostic-results.json"),
        production_changes=False,
    )


if __name__ == "__main__":
    base = Path(sys.argv[1])
    if len(sys.argv) == 4:
        immutable(
            base / "skill-review.json",
            review_scope(read(Path(sys.argv[2])), read(Path(sys.argv[3]))),
        )
    else:
        immutable(base / "mechanisms.json", report(base))
