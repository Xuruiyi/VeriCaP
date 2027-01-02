"""Direct workspace placement checks for registered, single-box developer scenes."""

import re

import numpy as np

from cap_harness.validation.evaluators.bddl_declarations import parse_bddl_text

TOLERANCE_M = 2e-6


def _array(values, shape):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("invalid workspace geometry")
    return a.astype(float)


def _same(values, expected):
    if not np.allclose(_array(values, expected.shape), expected, rtol=0, atol=1e-10):
        raise ValueError("workspace geometry differs from registration")


def _region(text, spec):
    # Only the direct-table, one-rectangle grammar is supported. A second
    # rectangle or an object-relative site must not silently use index zero.
    region, target = map(re.escape, (spec["region"], spec["target"]))
    pattern = rf"\({region}\s+\(:target\s+{target}\)\s+\(:ranges\s*\(\s*\(([^()]+)\)\s*\)\s*\)"
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1 or len(re.findall(rf"\({region}\s+", text)) != 1:
        raise ValueError("expected one direct workspace rectangle")
    match = matches[0]
    coordinates = _array(list(map(float, match[1].split())), (4,)).reshape(2, 2).T
    return match.span(1), coordinates


def _geometry(spec):
    center = _array(spec["center_xy"], (2, 2))
    if np.any(center[:, 0] >= center[:, 1]):
        raise ValueError("empty workspace center interval")
    radius = spec["radius_m"]
    if (type(radius) not in (float, int) or not np.isfinite(radius) or radius < 0
            or type(spec["boundary_inset"]) is not bool):
        raise ValueError("invalid workspace radius or inset")
    inset = radius if spec["boundary_inset"] else 0.
    return center, center + np.array([-inset, inset])


def expand_center_regions(text: str, specs: dict) -> str:
    """Convert intended center intervals to sampler input bounds before any reset."""
    for spec in specs.values():
        (lo, hi), values = _region(text, spec)
        center, box = _geometry(spec)
        _same(values, center)
        text = text[:lo] + " ".join(format(x, ".15g") for x in box.T.flat) + text[hi:]
    verify_regions(text, specs)
    return text


def _inventory(rows, specs):
    by_name = {row["instance"]: row for row in rows}
    if len(by_name) != len(rows) or by_name.keys() != specs.keys():
        raise ValueError("incomplete or ambiguous workspace inventory")
    return by_name


def verify_regions(text: str, specs: dict, receipt: dict | None = None) -> None:
    """Verify the authored bounds and, if provided, the uncorrected sample in its own frame."""
    scene = parse_bddl_text(text)
    if not specs or specs.keys() != scene.objects.keys():
        raise ValueError("register every workspace object")
    if len({s["region"] for s in specs.values()}) != len(specs):
        raise ValueError("shared workspace region")
    if receipt is not None:
        sampled = _inventory(receipt["workspace_sampling"], specs)
        positions = _inventory(receipt["panel_references"]["positions"], specs)
        raw = receipt["state"]["placement"]["sampled_qpos"]
        qpos = _array(raw, (len(receipt["state"]["qpos"]),))
        used = set()
    for name, spec in specs.items():
        target = spec["target"]
        source = [p for p in scene.init_predicates if len(p) >= 2 and p[0] in ("on", "in") and p[1] == name]
        if target not in scene.fixtures or source != [("on", name, target + "_" + spec["region"])]:
            raise ValueError("not a direct registered workspace placement")
        origin = _array(spec["reference_xyz"], (3,))
        center, box = _geometry(spec)
        _, actual = _region(text, spec)
        _same(actual, box)
        if receipt is None:
            continue
        row = sampled[name]
        address = positions[name]["qpos_index"]
        if (type(address) is not int or address < 9 or address + 7 > len(qpos)
                or type(row["qpos_index"]) is not int or row["qpos_index"] != address
                or not used.isdisjoint(range(address, address + 7))):
            raise ValueError("invalid workspace joint binding")
        used.update(range(address, address + 7))
        if (row["sampler"] != spec["sampler"] or row["boundary_inset"] is not spec["boundary_inset"]
                or row["inverted"] is not False or type(row["range_index"]) is not int or row["range_index"] != 0):
            raise ValueError("wrong workspace sampler, range or inset")
        _same(row["radius_m"], np.asarray(spec["radius_m"]))
        _same(row["reference_xyz"], origin)
        _same(row["ranges_xy"], box)
        _same(row["effective_ranges_xy"], center)
        world = qpos[address:address+2]
        local = world - origin[:2]
        _same(row["sampled_world_xy"], world)
        _same(row["sampled_local_xy"], local)
        if np.any(local < center[:, 0]-TOLERANCE_M) or np.any(local > center[:, 1]+TOLERANCE_M):
            raise ValueError("raw sample outside registered local center interval")
