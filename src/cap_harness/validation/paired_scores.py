"""Count two arms over their registered keys, retaining incomplete outcomes."""

from collections import Counter


def compare_registered_scores(keys, reference, candidate):
    """Report each planned pair, endpoint changes, and overlap with protection failures."""
    keys = tuple(keys)
    registered = set(keys)
    if len(keys) != len(registered) or (reference.keys() | candidate.keys()) - registered:
        raise ValueError("scores and unique keys must belong to the registered panel")

    def side(source, key):
        if key not in source:
            return {"score_status": "not_started", "independent_success": None, "program_status": "not_started"}
        return source[key]

    def endpoint(left, right):
        if type(left) is not bool or type(right) is not bool:
            return "unresolved"
        return {(False, False): "double_failure", (False, True): "rescue",
                (True, False): "loss", (True, True): "double_success"}[left, right]

    score_counts = {"reference": Counter(), "candidate": Counter()}
    program_counts = {"reference": Counter(), "candidate": Counter()}
    zero_actions = Counter()
    delta = {"native_stop": Counter(), "independent": Counter()}
    rows = []
    for key in keys:
        old, new = side(reference, key), side(candidate, key)
        for arm, evidence in (("reference", old), ("candidate", new)):
            score_counts[arm][evidence["score_status"]] += 1
            program_counts[arm][evidence.get("program_status") or "unknown"] += 1
            zero_actions[arm] += bool(evidence.get("zero_actions"))
        native = endpoint(old.get("strategy_native_at_stop"), new.get("strategy_native_at_stop"))
        independent = endpoint(old.get("independent_success"), new.get("independent_success"))
        delta["native_stop"][native] += 1
        delta["independent"][independent] += 1
        old_protections = old.get("protection", {})
        failures = [name for name, record in new.get("protection", {}).items()
                    if record["satisfied"] is False and old_protections.get(name, {}).get("satisfied") is True]
        rows.append({"key": key, "native_stop": native, "independent": independent,
                     "new_protection_failures": failures, "reference": old, "candidate": new})
    return {
        "registered": len(keys), "rows": rows, "score_counts": score_counts,
        "program_counts": program_counts, "zero_actions": zero_actions, "delta": delta,
    }
