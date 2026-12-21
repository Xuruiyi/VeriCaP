"""Evaluator-only reset relations and independent monitoring of free bystanders."""

import math
import re

import numpy as np


def _family(name):
    return re.sub(r"_\d+$", "", name)


def spatial_precondition(instruction, positions, item):
    """Validate a settled planar referent, including competing instances."""
    text = " ".join(instruction.lower().split())
    between = re.search(r"\bbetween (?:the )?(plate|ramekin) and (?:the )?(plate|ramekin)\b", text)
    beside = re.search(r"\b(?:next to|beside) (?:the )?(plate|ramekin|cookies(?: box)?)\b", text)
    if not between and not beside:
        if re.search(r"\b(?:between|next to|beside)\b", text):
            return dict(valid=False, reason="unsupported_reference")
        return dict(valid=True, predicate=None)
    if len(re.findall(r"\b(?:between|next to|beside)\b", text)) != 1:
        return dict(valid=False, reason="multiple_references")
    anchors = between.groups() if between else beside.groups()
    if len(set(anchors)) != len(anchors):
        return dict(valid=False, reason="non_distinct_anchors")
    def xy_point(value):
        try:
            pose = np.asarray(value, dtype=float)
        except (ValueError, TypeError, OverflowError):
            return None
        if pose.ndim != 1 or pose.size < 2 or not np.isfinite(pose).all():
            return None
        return pose[:2]

    points = []
    for anchor in anchors:
        label = anchor.removesuffix(" box")
        matches = [p for n, p in positions.items() if _family(n).endswith(label)]
        if len(matches) != 1:
            return dict(valid=False, missing_or_ambiguous=anchor)
        points.append(xy_point(matches[0]))
    candidates = {n: xy_point(v) for n, v in positions.items()
                  if _family(n) == _family(item)}
    if item not in candidates or any(v is None for v in (*points, *candidates.values())):
        return dict(valid=False, reason="missing_or_nonfinite_pose")
    result = dict(predicate="between" if between else "next_to")
    matches = []
    for name, xy in candidates.items():
        if between:
            axis = points[1] - points[0]
            if np.linalg.norm(axis) < 1e-6:
                return dict(valid=False, reason="coincident_anchors")
            fraction = float((xy - points[0]) @ axis / (axis @ axis))
            residual = float(np.linalg.norm(xy - points[0] - fraction * axis))
            if name == item:
                result.update(fraction=fraction, offset=residual)
            qualifies = 0 < fraction < 1 and residual < 0.08
        else:
            gap = float(np.linalg.norm(xy - points[0]))
            if name == item:
                result.update(distance_m=gap)
            qualifies = gap < 0.21
        if qualifies:
            matches.append(name)
    return dict(result, valid=matches == [item], matches=sorted(matches))


def free_joints(model):
    """Index the object poses by joint address, independent of compacted name lists."""
    joints = {}
    for name in model.joint_names:
        if not name:
            continue
        addr = model.get_joint_qpos_addr(name)
        if isinstance(addr, tuple) and addr[1] - addr[0] == 7:
            role = name.removesuffix("_joint0")
            if role in joints:
                raise ValueError(f"ambiguous free-joint identity: {role}")
            joints[role] = addr[0]
    return joints


def _pose(qpos, start):
    v = np.asarray(qpos[start:start + 7], dtype=float)
    if v.shape != (7,) or not np.isfinite(v).all():
        return None
    norm = np.linalg.norm(v[3:])
    if norm < 1e-8:
        return None
    w, x, y, z = v[3:] / norm
    axis = np.array([2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)])
    return v[:3].copy(), axis


class BystanderAudit:
    """Diagnostic only. Never substitute a shadow result for a registered verdict."""

    def __init__(self, joints, declaration, initial):
        involved = set(declaration["released"])
        involved.update(s["item"] for s in declaration["support"])
        involved.update(s["body"] for s in declaration["support"] if s["body"])
        involved.update(v for k, v in declaration["roles"].items() if k.startswith("receiver"))
        protected = {s.get("object") for s in declaration["protect"].values()}
        self.joints = {k: i for k, i in joints.items() if k not in involved}
        self.initial = {k: _pose(initial, i) for k, i in self.joints.items()}
        self.rows = {k: dict(declared=k in protected, max_m=0.0, max_rad=0.0,
                             first_lost=None, first_missing=None) for k in self.joints}
        self.samples = 0
        self.observe(initial)

    def observe(self, qpos):
        for name, index in self.joints.items():
            current, origin = _pose(qpos, index), self.initial[name]
            row = self.rows[name]
            if current is None or origin is None:
                if row["first_missing"] is None:
                    row["first_missing"] = self.samples
                continue
            drift = float(np.linalg.norm(current[0] - origin[0]))
            angle = math.acos(float(np.clip(current[1] @ origin[1], -1, 1)))
            row["max_m"] = max(drift, row["max_m"])
            row["max_rad"] = max(angle, row["max_rad"])
            if row["first_lost"] is None and (drift > 0.020 or angle > math.radians(15)):
                row["first_lost"] = self.samples
        self.samples += 1

    def report(self, expected):
        complete = self.samples == expected and all(r["first_missing"] is None for r in self.rows.values())
        lost = any(r["first_lost"] is not None for r in self.rows.values())
        # Store instance names as values. Names such as cookies_1 are valid
        # object labels but would be redacted by the generic secret-key filter.
        records = [dict(instance=k, **row) for k, row in sorted(self.rows.items())]
        return dict(samples=self.samples, expected=expected, objects=records,
                    intact=False if lost else True if complete else None)


class FixtureAudit:
    """Capture each non-robot scalar joint through settlement, without assigning new verdicts."""

    def __init__(self, model, initial):
        self.axes = []
        for name in model.joint_names:
            if not name or name.startswith(("robot", "gripper")):
                continue
            index = model.get_joint_qpos_addr(name)
            if isinstance(index, tuple):
                continue
            self.axes.append(dict(joint=name, index=int(index), samples=[]))
        self.observe(initial)

    def observe(self, qpos):
        for axis in self.axes:
            value=float(qpos[axis["index"]])
            axis["samples"].append(value if math.isfinite(value) else None)

    def report(self, expected):
        return [dict(axis, complete=len(axis["samples"])==expected and None not in axis["samples"])
                for axis in self.axes]
