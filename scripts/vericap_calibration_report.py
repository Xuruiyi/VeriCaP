"""Audit logged Cartesian errors, control continuity and object displacement."""

import json

import numpy as np
from vericap_calibrate import ROOT


def audit(folder, recovery=None):
    plan = json.loads((folder / "plan.json").read_text())
    for kind in plan["kinds"]:
        path = folder / kind
        replay = (recovery if kind == "dual" and recovery else folder) / kind
        a, b = [json.loads(f.read_text()) for f in (path / "native.json", replay / "replay.json")]
        u, v = [
            [json.loads(line) for line in f.read_text().splitlines()]
            for f in (path / "native.jsonl", replay / "replay.jsonl")
        ]
        if not (
            len(u) == len(v) == a["steps"] == b["steps"]
            and a["jaw"] == b["jaw"]
            and all(x["u"] == y["u"] for x, y in zip(u, v, strict=True))
        ):
            raise ValueError("trace mismatch")
        delta = max(
            np.linalg.norm(np.subtract(x["cube"], y["cube"])) for x, y in zip(u, v, strict=True)
        )
        if not np.isclose(delta, b["replay_error"]):
            raise ValueError("object replay mismatch")
        rec = dict(
            kind=kind,
            passed=a["passed"] and b["passed"],
            steps=len(u),
            channels=a["jaw"],
            reset=b["reset_error"],
            replay_mm=1000 * delta,
            projection_mm=1000 * a["projection_error"],
            stroke=a["opened"] - a["closed"],
            hold_mm=1000 * a["hold_error"],
            max_tcp_mm=1000 * max(r["error"] for r in a["route"]),
            delta_mm=1000 * np.subtract(a["end"], a["start"]),
            native_s=a["seconds"],
            replay_s=b["seconds"],
        )
        if kind == "dual":
            rec.update(
                held_by=a["owner"],
                rejected=a["denied"],
                other_hold_mm=a["secondary_hold"] * 1000,
                other_motion_mm=1000
                * np.linalg.norm(np.subtract(u[31]["secondary"], u[0]["secondary"])),
            )
        yield rec


if __name__ == "__main__":
    rows = []
    for name in ("ref3a", "ref3ms2"):
        for row in audit(ROOT / name, ROOT / "ref3dual"):
            rows.append(row)
    print(json.dumps(rows, default=lambda v: v.tolist(), indent=2))
