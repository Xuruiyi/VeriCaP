"""Check the published results from CSV and JSON without simulator dependencies."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def recount(folder):
    with (folder / "per-slot.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = json.loads((folder / "counts.json").read_text(encoding="utf-8"))
    manifest = folder / "manifest.json"
    goals = set()
    if manifest.is_file():
        for name, task in json.loads(manifest.read_text(encoding="utf-8"))["tasks"].items():
            check((ROOT.parent / task["policy"]).is_file(), f"missing policy for {name}")
            if "sha256" in task:
                actual = hashlib.sha256((ROOT.parent / task["policy"]).read_bytes()).hexdigest()
                check(actual == task["sha256"], f"policy changed for {name}")
            goals.update((task["panel"], name, key) for key in task["keys"])
    ids = {(r["panel"], r["task"], int(r["seed"])) for r in rows}
    check(len(rows) == len(ids) == 150, "missing or duplicate opportunities")
    check(not goals or ids == goals, "manifest and CSV differ")
    check(set(Counter(r["task"] for r in rows).values()) == {10}, "wrong task denominator")
    counters = defaultdict(Counter)
    for row in rows:
        check(row["status"] == "complete" and int(row["steps"]) > 0, "incomplete episode")
        for name in ("independent", "stable", "stop", "recovered"):
            check(row[name] in {"True", "False"}, f"missing {name}")
        stop = row["stop"] == "True"
        stable = row["stable"] == "True"
        success = row["independent"] == "True"
        check(not success or (stable and row["protection_lost"] == "0"), "invalid success")
        check(not stable or stop, "invalid stable goal")
        check(not stop or row["first"] != "", "missing first hit")
        for key in ("all", row["panel"], row["task"]):
            counters[key].update(
                slots=1,
                settled=1,
                started=1,
                moved=1,
                judged=1,
                steps=int(row["steps"]),
                first=int(bool(row["first"])),
                stop=int(stop),
                stable=int(stable),
                success=int(success),
                protection_lost=int(row["protection_lost"]),
                skill_calls=int(row["skill_calls"]),
            )
    check(dict(counters) == expected, "per-slot table differs from archived counts")
    if folder.name == "cdef7db":
        audit = json.loads((folder / "checks.json").read_text(encoding="utf-8"))["audit"]["counts"]
        for group, values in counters.items():
            stats = audit[group]
            check(
                (values["success"], values["steps"], values["protection_lost"])
                == (stats["passed"], stats["step"], stats["loss"]),
                f"independent audit: {group}",
            )
        views = {"two_arm_handover-0": 3}
        n = sum(views.get(r["task"], 2) for r in rows)
        frames = sum(views.get(r["task"], 2) * (int(r["steps"]) + 1) for r in rows)
        check(
            (n, frames) == (audit["all"]["video_count"], audit["all"]["frames"]),
            "camera and step counts disagree with recording summary",
        )
    for panel in ("familiar", "unfamiliar", "cross", "all"):
        c = counters[panel]
        check(c["slots"] == (150 if panel == "all" else 50), "wrong panel denominator")
    return counters


def recount_pairs(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    counts = json.loads((folder / "counts.json").read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    check(len(tasks) == 5, "expected five familiar tasks")
    planned = {}
    for name, task in tasks.items():
        check(len(task["seeds"]) == len(set(task["seeds"])) == 10, "wrong layout count")
        check((ROOT.parent / task["program"]).is_file(), f"missing program for {name}")
        for seed in task["seeds"]:
            planned[name, seed] = task["profiles"]

    pairs = defaultdict(dict)
    totals = {"A": Counter(), "B": Counter()}
    with (folder / "per-slot.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["task"], int(row["seed"])
            arm = row["arm"]
            check(key in planned and arm in totals and arm not in pairs[key], "unexpected slot")
            check(row["profile"] == planned[key][arm], f"wrong program at {key}")
            steps = int(row["steps"])
            check(0 < steps <= manifest["step_limit"], "invalid step count")
            fields = ("stop", "stable", "independent", "released", "supported")
            check(all(row[f] in {"0", "1"} for f in fields), "incomplete verdict")
            stop, stable, passed, released, supported = (int(row[f]) for f in fields)
            lost = int(row["lost_ticks"])
            check(lost >= 0 and bool(row["first_loss"]) == bool(lost), "invalid protection data")
            check(not row["first"] or 1 <= int(row["first"]) <= steps, "invalid first hit")
            check(stable <= stop <= bool(row["first"]), "inconsistent native goal")
            check(passed == (stable and released and supported and not lost), "verdict mismatch")
            totals[arm].update(
                n=1,
                steps=steps,
                first=int(bool(row["first"])),
                stop=stop,
                stable=stable,
                passed=passed,
                lost=int(lost > 0),
                lost_ticks=lost,
            )
            pairs[key][arm] = row

    check(set(pairs) == set(planned), "missing familiar test pair")
    outcomes = Counter()
    identical = same_profile = 0
    for key, arms in pairs.items():
        check(set(arms) == set(totals), f"incomplete pair at {key}")
        a, b = arms["A"], arms["B"]
        outcomes[a["independent"] + b["independent"]] += 1
        same_profile += a["profile"] == b["profile"]
        diff = b["difference_from_a"]
        check(diff in {"issued", "identical"}, f"unknown action comparison at {key}")
        if diff == "identical":
            identical += 1
            check(
                not b["first_changed_tick"] and a["steps"] == b["steps"], "invalid identical pair"
            )
        else:
            check(
                1 <= int(b["first_changed_tick"]) <= min(int(a["steps"]), int(b["steps"])),
                "invalid first changed tick",
            )
    check(
        outcomes == counts["pairs"]
        and identical == counts["identical"]
        and same_profile == counts["same_profile"],
        "paired summary mismatch",
    )
    for arm, record in totals.items():
        expected = counts["by_arm"][arm.lower()]
        check(all(expected[k] == v for k, v in record.items()), f"summary mismatch for {arm}")
    return totals


def recount_formal():
    with (ROOT / "formal" / "per-slot.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    check([int(r["slot"]) for r in rows] == list(range(1, 368)), "invalid formal slot sequence")
    outcomes = Counter((r["outcome"], r["reason"]) for r in rows)
    expected = {("pass", ""): 357, ("fail", "zero_actions"): 5,
                ("fail", "release"): 3, ("fail", "support"): 2}
    check(outcomes == expected, "formal outcome mismatch")
    for row in rows:
        steps = int(row["steps"])
        check(steps >= 0 and (steps == 0) == (row["reason"] == "zero_actions"), "invalid steps")
        check(int(row["attempts"]) >= 1, "missing scored attempt")
    passed = outcomes["pass", ""]
    first = sum(r["outcome"] == "pass" and r["attempts"] == "1" for r in rows)
    check(first == 241, "formal first-attempt count mismatch")
    print(f"LIBERO-Pro (interim) {passed}/{len(rows)}  {passed / len(rows):.1%}")


if __name__ == "__main__":
    import importlib.util

    recount_formal()
    integrated = recount(ROOT / "cdef7db")
    arms = recount_pairs(ROOT / "familiar")
    print("Verified 250 independent replay episodes (150 three-panel + 100 familiar paired).")
    summary = (
        ("Pos (Familiar)", max(record["passed"] for record in arms.values())),
        ("Task (Unseen)", integrated["unfamiliar"]["success"]),
        ("Cross-Benchmark", integrated["cross"]["success"]),
    )
    for title, best in summary:
        print(f"{title:<18} {best}/50  {best / 50:.0%}")

    libero40_script = ROOT / "libero40" / "recount.py"
    if libero40_script.is_file():
        spec = importlib.util.spec_from_file_location("vericap_libero40_recount", libero40_script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        print("\nVerifying LIBERO 40-Task panels (13 validation panels + 800-slot formal r01):")
        mod.recount()
