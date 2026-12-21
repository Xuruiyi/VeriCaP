"""Evaluator-only self-built scene assignments for native and independent replay."""

import json
from pathlib import Path

import numpy as np


def parameters(platforms, kind):
    matches = [(group, data) for group, data in platforms.items() if kind in data["cases"]]
    if len(matches) != 1:
        raise ValueError("missing or duplicate platform case")
    group, data = matches[0]
    index = data["cases"].index(kind)

    def vector(v, size):
        if len(v) != size or not all(type(x) in (int, float) and np.isfinite(x) for x in v):
            raise ValueError("invalid platform coordinates")
        return list(v)

    if group == "mobile" and kind in ("start_a", "start_b"):
        cfg = data["poses"][index]
        if type(cfg["seed"]) is not int:
            raise ValueError("missing kitchen seed")
        return dict(
            seed=cfg["seed"],
            **{k: vector(cfg[k], 2) for k in ("base_init_xy", "block_init_xy", "pad_init_xy")},
        )
    if group == "handover" and kind.startswith("dual_handover"):
        return dict(start=vector(data["bar_center"], 3), handover=vector(data["handover_pos"], 3))
    if group == "insertion" and kind.startswith("Panda_socket"):
        offset = vector(data["center_offsets_m"][index], 2)
        return dict(start=vector(data["cube"], 3), target=vector(data["target"], 3), offset=offset)
    if group == "transfer" and kind in ("Panda", "IIWA", "UR5e", "PhysX"):
        return dict(start=vector(data["cube"], 3), target=vector(data["target"], 3))
    raise ValueError("case assigned to wrong platform family")


def assignment(path: Path, kind: str, replay: bool):
    source = path.parent / "plan.json"
    if not source.is_file():
        return None
    plan = json.loads(source.read_text())
    if "platforms" not in plan and plan.get("stage") != "5-platform-panel":
        return None
    if (
        path.name != kind
        or kind not in plan["kinds"]
        or plan["version"] != path.parent.name
        or plan["official"]
        or not plan["rule_only"]
    ):
        raise ValueError("unregistered platform")
    cfg = parameters(plan["platforms"], kind)
    if replay and json.loads((path / "native.json").read_text())["assignment"] != cfg:
        raise ValueError("native and replay assignments differ")
    return cfg


def check_xyz(actual, expected):
    if not np.allclose(actual, expected, atol=1e-6, rtol=0):
        raise ValueError("measured start differs from registration")
