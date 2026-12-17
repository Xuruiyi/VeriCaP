"""Compute full-denominator mechanism results from the frozen Stage 3 panel."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta, norm

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.calibration import deployment_risk
from cap_harness.vericap.evidence import Requirement, interval
from cap_harness.vericap.release import load_receipt, read_json


def data(path):
    if not (path / "source/vericap.json").is_file():
        return {"path": str(path), "technical_missing": True}
    row = load_receipt(path)
    out = read_json(path / "outcome.json")
    stages = row["stages"]
    audit = row["audit"]
    transfer = (row.get("transfers") or [{}])[0]
    return {
        "path": str(path), "mode": row["mode"], "protocol": row["evaluation_terminal"],
        "online": row["terminal"], "native": row["native_terminal"],
        "first_native": out["success_observed_step"], "steps": out["steps_executed"],
        "wall_s": out["wall_duration_s"], "timing": out.get("timing"), "layout": row["layout"],
        "decision_layout": row["decision_layout"],
        "native_prefix": [] if audit.get("decision_step") == 0 else row["native_prefix"],
        "technical_missing": row["technical_missing"], "protected": audit.get("episode_protected"),
        "protection_required": audit.get("protection_required", False),
        "online_protected": row.get("episode_protected"), "transfer": transfer,
        "transfers": row.get("transfers"), "failure": row.get("failure"), "program_ok": out["program_ok"],
        "stop": out["termination_reason"], "attachment": audit.get("attachment_samples"),
        "diagnostic": [s for s in stages if s["event"] == "diagnostic_binding"],
        "bytes": sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
    }


def paired(a, b):
    cells = Counter(dict.fromkeys(("00", "01", "10", "11", "unknown"), 0))
    lo = hi = 0
    elapsed = []
    for left, right in zip(a, b, strict=True):
        x, y = left.get("protocol"), right.get("protocol")
        cells["unknown" if None in (x, y) else f"{int(x)}{int(y)}"] += 1
        ix, iy = interval(x), interval(y)
        lo += iy[0] - ix[1]
        hi += iy[1] - ix[0]
        if "wall_s" in left and "wall_s" in right:
            elapsed.append(right["wall_s"] - left["wall_s"])
    n = len(a)
    return {"n": n, "cells": dict(cells), "delta_bounds": [lo/n, hi/n] if n else None,
            "delta": (cells["01"] - cells["10"]) / n if n and not cells["unknown"] else None,
            "paired_wall_difference_s": float(np.mean(elapsed)) if elapsed else None}


def tango_interval(gains, losses, n, confidence=.95):
    """Invert Tango's paired score test, profiling the discordance rate."""
    difference = (gains - losses) / n
    concordant = n - gains - losses
    critical = norm.ppf((1 + confidence) / 2) ** 2
    if gains + losses == 0:
        radius = critical / (n + critical)
        return -radius, radius

    def acceptance(delta):
        # Constrained MLE over |delta| <= q <= 1, including zero cells.
        linear = gains + losses + (gains - losses) * delta
        constant = (gains - losses) * delta - concordant * delta ** 2
        q = (linear + np.sqrt(max(0., linear ** 2 - 4 * n * constant))) / (2 * n)
        q = np.clip(q, abs(delta), 1.)
        return critical * (q - delta ** 2) - n * (difference - delta) ** 2

    interior = np.clip(difference, -1. + 1e-12, 1. - 1e-12)
    low = -1. if difference == -1. else brentq(acceptance, -1., interior)
    high = 1. if difference == 1. else brentq(acceptance, interior, 1.)
    return float(low), float(high)


def fixed_panel_interval(strata):
    """Resample independent layouts within fixed lineages, keeping the arms together."""
    draws = np.random.default_rng(20261210)
    lower, upper = [], []
    flips = 0
    for cases in strata:
        ends = [(interval(a.get("protocol")), interval(b.get("protocol"))) for a, b in cases]
        if not ends:
            continue
        a, b = np.asarray(ends).transpose((1, 2, 0))
        lo = b[0] - a[1]
        hi = b[1] - a[0]
        lower.append(lo)
        upper.append(hi)
        flips += int(np.count_nonzero((lo == hi) & (lo != 0)))
    n = sum(len(x) for x in lower)
    if not n:
        return None
    missing = any(np.any(lo != hi) for lo, hi in zip(lower, upper, strict=True))
    if flips < 8 and not missing:
        gains = sum(int(np.count_nonzero(lo == 1)) for lo in lower)
        losses = flips - gains
        limits = tango_interval(gains, losses, n)
        method = "Tango_paired_score_independent_layouts"
    elif flips < 8:
        # With unlabelled pairs, retain a conservative bound on all registered layouts.
        radius = float(np.sqrt(2 * np.log(40) / n))
        limits = ((sum(x.sum() for x in lower) / n) - radius, (sum(x.sum() for x in upper) / n) + radius)
        method = "independent_layout_Hoeffding"
    else:
        low_draws, high_draws = np.zeros(5000), np.zeros(5000)
        for lo, hi in zip(lower, upper, strict=True):
            indices = draws.integers(0, len(lo), size=(5000, len(lo)))
            low_draws += lo[indices].sum(axis=1) / n
            high_draws += hi[indices].sum(axis=1) / n
        limits = (float(np.quantile(low_draws, .025)), float(np.quantile(high_draws, .975)))
        method = "paired_layout_resampling_within_lineage"
    return {"limits": [max(-1., float(limits[0])), min(1., float(limits[1]))], "method": method}


def matched(a, b):
    return bool(a and b and a.get("layout") is not None and a["layout"] == b.get("layout")
                and a.get("decision_layout") is not None and a["decision_layout"] == b.get("decision_layout")
                and a.get("native_prefix") is not None and a["native_prefix"] == b.get("native_prefix"))


def six_cells(rows, expected, online):
    labels = ("true", "false", "unknown")
    matrix = {"positive": dict.fromkeys(labels, 0), "negative": dict.fromkeys(labels, 0),
              "label_unavailable": 0}
    for row in rows:
        truth = row.get(expected)
        predicted = row.get(online)
        if truth is None:
            matrix["label_unavailable"] += 1
        else:
            matrix["positive" if truth else "negative"][
                "unknown" if predicted is None else "true" if predicted else "false"
            ] += 1
    return matrix


def layout_row(rows):
    strong = rows["C"]
    terminal = strong.get("protocol")
    reached = strong.get("transfer", {}).get("reached", False)
    picked = strong.get("mode")
    mode_set = {c["mode"] for c in strong.get("transfer", {}).get("feasible", [])}
    observed_other = {}
    for arm in ("A", "alternate"):
        arm_row = rows.get(arm, {})
        mode = arm_row.get("mode")
        if matched(strong, arm_row) and mode is not None and mode != picked:
            observed_other[mode] = arm_row.get("protocol")
    natural_rescue = reached and picked is not None and terminal is False and True in observed_other.values()
    covered = (picked is not None and len(mode_set) == 2 and set(observed_other) == mode_set - {picked}
               and None not in observed_other.values() and terminal is not None)
    unknown_rescue = bool((terminal is None or (terminal is False and reached))
                          and not natural_rescue and not covered)
    missing = None
    if unknown_rescue:
        if terminal is None:
            missing = "strong_terminal_unlabelled"
        elif picked is None:
            missing = "strong_preflight_no_dispatch"
        elif len(mode_set) < 2:
            missing = "second_mode_screened"
        elif None in observed_other.values():
            missing = "alternative_terminal_unlabelled"
        elif "alternate" not in rows:
            missing = "alternative_not_registered"
        else:
            missing = "registered_alternative_not_executed_or_unmatched"
    return {"C_reached": reached, "C_selected": picked, "C_terminal": terminal,
            "covered": covered, "observed_other": observed_other, "rescue": natural_rescue,
            "unknown_rescue": unknown_rescue, "missing_rescue_evidence": missing}


FEATURES = ("load_clearance_diff", "grasp_clearance_diff", "cost_gap", "width", "points")


def predictor_samples(panel, evaluations):
    labelled = []
    for identity, row in evaluations.items():
        if not row["covered"]:
            continue
        layout = panel[identity]["C"]["transfer"]
        options = {p["mode"]: p for p in layout.get("feasible", ())}
        chosen = options[row["C_selected"]]
        alternate = next(p for p in options.values() if p is not chosen)
        features = (
            alternate["load_clearance_m"] - chosen["load_clearance_m"],
            alternate["grasp_clearance_m"] - chosen["grasp_clearance_m"],
            alternate["ticks"] - chosen["ticks"], min(layout["source_extent_m"][:2]),
            layout["source_points"],
        )
        labelled.append((identity, features, bool(row["rescue"])))
    return labelled


def score_prediction(samples):
    """A single threshold selected on source lineages, evaluated on an excluded lineage."""
    predictions = []
    for lineage in sorted({key[0] for key, _, _ in samples}):
        train = [x for x in samples if x[0][0] != lineage]
        test = [x for x in samples if x[0][0] == lineage]
        positives = sum(y for _, _, y in train)
        negatives = len(train) - positives
        if positives == 0 or negatives == 0:
            predictions.extend({"lineage": lineage, "seed": key[1], "truth": y, "prediction": None}
                               for key, _, y in test)
            continue
        best = (.50, None, None, None)
        for feature in range(len(FEATURES)):
            for t in sorted({x[feature] for _, x, _ in train}):
                for direction in (1, -1):
                    tp = sum(y and direction * (x[feature] - t) > 0 for _, x, y in train)
                    tn = sum(not y and direction * (x[feature] - t) <= 0 for _, x, y in train)
                    score = (tp / positives + tn / negatives) / 2
                    if score > best[0]:
                        best = (score, feature, t, direction)
        _, feature, t, direction = best
        predictions.extend({
            "lineage": lineage, "seed": key[1], "truth": y,
            "prediction": bool(direction * (x[feature] - t) > 0) if feature is not None else False,
            "feature": FEATURES[feature] if feature is not None else None,
        } for key, x, y in test)
    counts = Counter("unknown" if x["prediction"] is None else f"{int(x['truth'])}{int(x['prediction'])}"
                     for x in predictions)
    positive_lineages = len({key[0] for key, _, y in samples if y})
    return {"covered_labelled": len(samples), "positive": sum(y for _, _, y in samples),
            "positive_lineages": positive_lineages,
            "cross_lineage_signal_testable": positive_lineages >= 2,
            "cells_truth_prediction": dict(counts), "rows": predictions}


def panel_report(root, recovery=None):
    plan = read_json(root / "registration.json")
    rows = defaultdict(dict)
    audits = {}
    for spec in plan:
        lineage, arm = spec["lineage"], spec["arm"]
        audits[lineage] = spec["audit"]
        for seed in spec["seeds"]:
            rows[lineage, seed][arm] = {}
        directory = root / "runs" / lineage / "natural" / arm
        for receipt in directory.rglob("outcome.json"):
            seed = read_json(receipt.parent / "run.json")["seed"]
            if seed not in spec["seeds"] or rows[lineage, seed][arm]:
                raise ValueError(f"unregistered or duplicate run: {receipt}")
            rows[lineage, seed][arm] = data(receipt.parent)
    recovery_receipts = []
    if recovery is not None:
        registered = {(s["lineage"], s["arm"], int(seed)): start
                      for s in read_json(recovery / "registration.json")
                      for seed, start in s["first_attempts"].items()}
        seen = set()
        for group in read_json(recovery / "completed-blocks.json"):
            family, arm = group["lineage"], group["arm"]
            for directory in map(Path, group["runs"]):
                seed = read_json(directory / "run.json")["seed"]
                key = family, arm, seed
                first = rows[family, seed][arm]
                followup = data(directory)
                if (key in seen or registered[key] != first["path"] or first.get("stop") != "provider_error"
                        or first.get("layout") != followup.get("layout")
                        or (Path(first["path"]) / "source/program.py").read_bytes()
                        != (directory / "source/program.py").read_bytes()):
                    raise ValueError(f"unmatched provider recovery: {directory}")
                if first.get("decision_layout") is not None and not matched(first, followup):
                    raise ValueError(f"provider recovery changed the registered decision prefix: {directory}")
                seen.add(key)
                recovered = not followup.get("technical_missing")
                if recovered:
                    rows[family, seed][arm] = followup
                recovery_receipts.append({"lineage": family, "arm": arm, "seed": seed, "used": recovered,
                                          "first": first["path"], "retry": str(directory),
                                          "retry_wall_s": followup.get("wall_s"), "retry_bytes": followup.get("bytes"),
                                          "retry_steps": followup.get("steps")})
        if seen != registered.keys():
            raise ValueError("a registered provider recovery receipt is missing")
    n = len(rows)
    coverage = {k: layout_row(v) for k, v in rows.items()}
    layout_rescues = sum(x["rescue"] for x in coverage.values())
    uncertain = sum(x["unknown_rescue"] for x in coverage.values())
    by_arm = {}
    for arm in sorted({arm for layout in rows.values() for arm in layout}):
        observations = [layout[arm] for layout in rows.values() if arm in layout]
        observed = [obs for obs in observations if "path" in obs]
        known = [obs for obs in observed if "wall_s" in obs]
        protected = [obs for obs in observed if obs.get("protection_required")]
        by_arm[arm] = {
            "registered": len(observations), "recorded": len(observed), "steps": sum(o["steps"] for o in known),
            "native_first": sum(o["first_native"] is not None for o in known),
            "native_final": sum(o.get("native") is True for o in observed),
            "protocol": {str(v): sum(o.get("protocol") is v for o in observations) for v in (True, False, None)},
            "online": {str(v): sum(o.get("online") is v for o in observations) for v in (True, False, None)},
            "protected": {str(v): sum(o.get("protected") is v for o in protected) for v in (True, False, None)},
            "protection_required": len(protected),
            "online_protected": {str(v): sum(o.get("online_protected") is v for o in protected)
                                 for v in (True, False, None)},
            "decision_reached": sum(o.get("transfer", {}).get("reached", False) for o in observed),
            "selected": sum(o.get("mode") is not None for o in observed),
            "technical_missing": len(observations) - len(observed) + sum(o.get("technical_missing", False) for o in observed),
            "wall_s": sum(o["wall_s"] for o in known),
            "p95_s": float(np.quantile([o["wall_s"] for o in known], .95)) if known else None,
            "bytes": sum(o["bytes"] for o in known),
        }

    def compare(first, second, *, diagnostic=None, lineage=None):
        strata = defaultdict(list)
        for (family, _), layout in rows.items():
            if (first in layout and second in layout and (lineage is None or family == lineage)
                    and (diagnostic is None or audits[family]["diagnostic"] == diagnostic)):
                strata[family].append((layout[first], layout[second]))
        candidates = [pair for group in strata.values() for pair in group]
        a, b = zip(*candidates) if candidates else ((), ())
        return paired(a, b) | {"common_prefix_verified": sum(matched(x, y) for x, y in candidates),
                              "fixed_panel_ci95": fixed_panel_interval(strata.values())}

    groups = {}
    sizes = {}
    for family in audits:
        outcomes = [x for (lineage, _), x in coverage.items() if lineage == family]
        sizes[family] = compare("A", "C", lineage=family)
        groups[family] = {"layouts": len(outcomes), "rescues": sum(x["rescue"] for x in outcomes),
                          "covered": sum(x["covered"] for x in outcomes),
                          "unresolved": sum(x["unknown_rescue"] for x in outcomes),
                          "A_to_C": sizes[family]}
    gpu_peaks = {}
    gpu_series = defaultdict(list)
    if (root / "gpu.csv").is_file():
        with (root / "gpu.csv").open(newline="") as reader:
            for fields in csv.reader(reader):
                if len(fields) == 4 and fields[1].strip().isdigit() and fields[3].strip().isdigit():
                    index, memory = int(fields[1]), int(fields[3])
                    gpu_peaks[index] = max(gpu_peaks.get(index, 0), memory)
                    if fields[2].strip().isdigit():
                        t = datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f")
                        gpu_series[index].append((t, int(fields[2]) / 100))
    gpu_observed = {}
    for index, values in gpu_series.items():
        elapsed = [(right[0] - left[0]).total_seconds() for left, right in zip(values, values[1:])]
        gpu_observed[index] = {
            "samples": len(values), "sample_span_s": sum(elapsed),
            "host_device_busy_sampled_s": sum(
                dt * (first[1] + last[1]) / 2 for dt, first, last in zip(elapsed, values, values[1:])
            ),
        }
    calibration = {}
    for arm in ("A", "C"):
        calibration[arm] = deployment_risk([
            {"layout": f"{identity[0]}:{identity[1]}", "action": row[arm].get("mode"),
             "implementation": "stage3-shared-contact-prim", "suffix": row[arm].get("transfer", {}).get("relation"),
             "terminal": row[arm].get("protocol"), "accepted": row[arm].get("transfer", {}).get("handoff") is not None}
            for identity, row in rows.items() if arm in row
        ])
    recovery = [item["D"].get("transfer", {}) for item in rows.values() if "D" in item]
    predictions = score_prediction(predictor_samples(rows, coverage))
    switches = []
    for row in predictions["rows"]:
        if row["prediction"] is True:
            layout = coverage[row["lineage"], row["seed"]]
            alternative = next(iter(layout["observed_other"].values()))
            switches.append(int(alternative) - int(layout["C_terminal"]))
    predictions.update(switches=len(switches), delta_successes=sum(switches))
    factorial = {}
    for kind in ("pregrasp", "postgrasp"):
        values, missing = [], 0
        for (family, _), layout in rows.items():
            if audits[family]["diagnostic"] != kind or "B" not in layout:
                continue
            a, c, b, bc = (layout[x].get("protocol") for x in ("A", "C", "B", "BC"))
            if None in (a, c, b, bc):
                missing += 1
            else:
                values.append(int(bc) - int(c) - int(b) + int(a))
        factorial[kind] = {"registered": len(values) + missing, "joint_labelled": len(values),
                           "interaction": float(np.mean(values)) if values and not missing else None}
    natural = [layout[a] for layout in rows.values() for a in ("A", "C", "D", "alternate") if a in layout]
    holdout_sizes = defaultdict(set)
    for (family, _), layout in rows.items():
        a = layout.get("A", {})
        if a.get("layout") is not None:
            holdout_sizes[family].add(tuple(a["layout"]))
    handoff_residuals, phase_lengths = [], []
    for outcome in natural:
        stage = outcome.get("transfer") or {}
        handoff = stage.get("handoff")
        if not handoff:
            continue
        samples = outcome.get("attachment") or ()
        truth = next((s for s in samples if s["step"] == handoff["step"]), {})
        measured = truth.get("eef_to_bottom_m")
        if measured is not None:
            handoff_residuals.append(handoff["eef_to_bottom_m"] - measured)
        released = stage.get("release_at")
        finished = stage.get("end")
        if None not in (released, finished) and outcome.get("protocol") is True:
            phase_lengths.append((stage["grasp_end"] - stage["start"], released - stage["grasp_end"],
                                  finished - released))
    return {
        "layouts": n, "arms": by_arm, "gpu_sampled_device_peak_mib": gpu_peaks,
        "gpu_device_activity_samples": gpu_observed,
        "observed_distinct_A_layouts_per_lineage": {k: len(v) for k, v in holdout_sizes.items()},
        "pairs": {
            "A_C": compare("A", "C"), "C_D": compare("C", "D"),
            "C_alternate": compare("C", "alternate"),
            **{kind: {"A_B": compare("A", "B", diagnostic=kind),
                      "C_BC": compare("C", "BC", diagnostic=kind),
                      "B_BC": compare("B", "BC", diagnostic=kind)} for kind in ("pregrasp", "postgrasp")},
        },
        "candidate_rescue": {
            "verified": layout_rescues, "unresolved": uncertain,
            "complete": sum(x["covered"] for x in coverage.values()), "registered": n,
            "bounds": [layout_rescues / n, (layout_rescues + uncertain) / n],
            "iid_upper95_on_verified": (float(beta.ppf(.95, layout_rescues+1, n-layout_rescues))
                                       if layout_rescues < n else 1.),
            "rescue_families": [k for k,v in groups.items() if v["rescues"]],
            "missing_evidence_by_kind": dict(Counter(x["missing_rescue_evidence"] for x in coverage.values()
                                                     if x["missing_rescue_evidence"] is not None)),
            "evidence": [{"lineage": key[0], "seed": key[1], **row} for key, row in coverage.items()],
        },
        "recoveries": {"attempted": sum("recovery_start" in t for t in recovery),
                       "attached": sum(bool(t.get("recovered")) for t in recovery),
                       "extra_ticks": sum(t.get("recovery_ticks", 0) for t in recovery)},
        "public_predictor": predictions, "factorial": factorial,
        "checker": {
            "terminal": six_cells(natural, "protocol", "online"),
            "protection": six_cells([r for r in natural if r.get("protection_required")],
                                   "protected", "online_protected"),
        },
        "handoff_and_timing": {
            "bottom_error_n": len(handoff_residuals),
            "median_signed_bottom_error_m": float(np.median(handoff_residuals)) if handoff_residuals else None,
            "p90_absolute_bottom_error_m": float(np.quantile(np.abs(handoff_residuals), .9))
            if handoff_residuals else None,
            "successful_timed_n": len(phase_lengths),
            "observed_segment_median_ticks": dict(zip(
                ("grasp", "pre_release_transfer", "release_and_retreat"), np.median(phase_lengths, axis=0).tolist(),
            )) if phase_lengths else None,
        },
        "provider_recovery": recovery_receipts,
        "lineages": groups, "calibration": calibration,
        "runs": [{"lineage": key[0], "seed": key[1], "arms": {
            a: {k: v for k,v in o.items() if k not in ("layout", "decision_layout", "native_prefix")}
            for a, o in layout.items()}
        } for key, layout in rows.items()],
    }


def deployment_sizing(root):
    registration = read_json(root / "registration.json")
    panel = defaultdict(dict)
    calibration = defaultdict(list)
    for group in registration:
        family, strategy = group["family"], group["mode"]
        seeds = set(group["seeds"])
        runs = root / "main" / family / group["caller"] / strategy
        observed = {}
        for path in runs.rglob("outcome.json"):
            seed = read_json(path.parent / "run.json")["seed"]
            if seed not in seeds or seed in observed:
                raise ValueError(f"unregistered or duplicate deployment receipt: {path}")
            observed[seed] = path.parent
        for seed in sorted(seeds):
            path = observed.get(seed)
            if path is None:
                panel[family, seed][strategy] = {}
                calibration[strategy].append({"layout": f"{family}:{seed}", "action": None})
                continue
            row = load_receipt(path)
            manifest = row["manifest"]
            if manifest["requested_mode"] is not None or manifest["strategy"] != strategy:
                raise ValueError("sizing requires actual deployment dispatch")
            panel[family, seed][strategy] = data(path)
            mode = row.get("mode")
            requirement = Requirement(**row["requirement"]) if row.get("requirement") else None
            calibration[strategy].append({
                "layout": f"{family}:{seed}", "action": mode, "terminal": row.get("evaluation_terminal"),
                "implementation": manifest[f"{mode}_implementation"] if mode else None,
                "suffix": requirement.target_relation if requirement else None,
                "accepted": requirement.acceptable(row) if requirement else None,
            })
    a = [r["reference"] for r in panel.values()]
    b = [r["forelook"] for r in panel.values()]
    return {
        "H": .90, "delta": .03, "gamma": .05,
        "family_weighting": "equal", "familiar": paired(a, b),
        "familiar_by_family": {
            family: paired([row["reference"] for (f, _), row in panel.items() if f == family],
                           [row["forelook"] for (f, _), row in panel.items() if f == family])
            for family in sorted({key[0] for key in panel})
        },
        "unseen_layouts": 0, "protection_population_sized": False,
        "calibration": {key: deployment_risk(rows) for key, rows in calibration.items()},
        "noninferiority_scenarios_at_zero_true_difference": {
            str(q): int(np.ceil(6.19 * q / .03**2)) for q in (.05, .10, .20)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deployment", type=Path)
    parser.add_argument("--recovery", type=Path)
    args = parser.parse_args()
    report = panel_report(args.root, args.recovery)
    if args.deployment is not None:
        report["sizing"] = deployment_sizing(args.deployment)
    atomic_json(args.out, report)


if __name__ == "__main__":
    main()
