"""Development-only layout stratification, selection and factorial contrasts."""

from collections import Counter
from math import dist

from .learning import decide_pool, screening_keys, verdict

ARMS = ("paired_00", "paired_10", "paired_01", "paired_11")
DIAGNOSTICS = ("regrasp", "landing")
TASKS = ("libero_90-28", "libero_90-40", "libero_90-63", "libero_90-8")


def partition(name, task, layouts):
    """Reproduce v1 exactly. In scene 1, q[16] is the plate, not the fixed cabinet."""
    metric = {
        "libero_90-8": lambda q: abs(q[9] - q[16]),
        "libero_90-28": lambda q: -q[-3],
        "libero_90-40": lambda q: abs(q[16] - 0.05),
        "libero_90-63": lambda q: dist(q[16:18], q[37:39]),
    }[name]
    keys = task["development"]
    if len(keys) != 36 or len(set(keys)) != 36:
        raise ValueError("need four ordinary and 32 reserve resets")
    eligible = [k for k in keys[4:] if not layouts[k]["goal"]]
    ranked = sorted(eligible, key=lambda k: (-metric(layouts[k]["qpos"]), k))
    if len(ranked) < 4 or any(layouts[k]["goal"] for k in keys[:4]):
        raise ValueError("insufficient unsolved development layouts")
    screen = dict(ordinary=keys[:4], stress=ranked[:4])
    screening_keys(task | {"screen": screen})
    return screen


def restore_screen(name, task, layouts, package):
    """Validate a fresh process's partition against the actual reset ledger and lock."""
    if (
        package["screen"] != partition(name, task, layouts)
        or package["validation"] != task["validation"]
        or len(package["validation"]) != 6
        or len(set(package["validation"])) != 6
    ):
        raise ValueError("registered screen or validation set changed")
    expected = ("parent", *ARMS, *(DIAGNOSTICS if name == "libero_90-63" else ()))
    if tuple(package["bindings"]) != expected:
        raise ValueError("missing, reordered or extra treatment")
    return task | {"screen": package["screen"]}


def contrast(old, new):
    if len(old) != len(new) or not old:
        raise ValueError("unaligned rows")
    counts = Counter()
    for a, b in zip(old, new, strict=True):
        if (a["task"], a["seed"]) != (b["task"], b["seed"]):
            raise ValueError("different layout")
        x, y = verdict(a), verdict(b)
        counts["unknown" if None in (x, y) else f"{int(x)}{int(y)}"] += 1
    return {key: counts[key] for key in ("00", "01", "10", "11", "unknown")}


def screen_pool(task, pool):
    """Only the three complete changes compete. Never elect a diagnostic intervention."""
    if set(pool) != set(ARMS):
        raise ValueError("missing or extra arm")
    keys = screening_keys(task)
    split = len(task["screen"]["ordinary"])
    parent = ARMS[0]
    vote = decide_pool(pool, parent, keys)
    pairs = {}
    eligible = []
    for arm in ARMS[1:]:
        groups = [
            contrast(pool[parent][s], pool[arm][s]) for s in (slice(split), slice(split, None))
        ]
        pairs[arm] = dict(zip(("ordinary", "stress"), groups, strict=True))
        gains = tuple(g["01"] - g["10"] for g in groups)
        if arm in vote["eligible"] and min(gains) >= 0 and sum(gains) > 0:
            eligible.append((gains, -ARMS.index(arm), arm))
    selected = max(eligible)[2] if eligible else None
    return dict(
        keys=keys,
        pairs=pairs,
        eligible=vote["eligible"],
        finalist=selected,
        status="advance" if selected else "retained" if parent in vote["eligible"] else "abstain",
        votes={k: vote[k] for k in ("native", "physical", "guarded")},
    )
