"""Keep physical layout identities on the host, separate from policy inputs."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path

from vericap_aspire_worker import matching_layout

from cap_harness.artifacts import atomic_json

BASE = Path("validation-artifacts/libero40").resolve()
PRIOR = BASE / "prior-layouts.json"


def coordinates(entry):
    """The first seven arm and two finger coordinates are not scene diversity."""
    qpos = entry["qpos"][9:]
    if not qpos or (not entry.get("layout_state") and entry.get("qpos_only") is not True):
        raise ValueError("missing physical layout evidence")
    return qpos


def same_placement(a, b):
    """Robot and velocity noise cannot make a repeated object layout fresh."""
    left, right = coordinates(a), coordinates(b)
    if len(left) != len(right) or any(abs(x - y) > 1e-6 for x, y in zip(left, right, strict=True)):
        return False
    # Wave 0 archived qpos without model fields. A complete external-coordinate
    # match to such a reset excludes the proposed layout even if fixtures differ.
    if a.get("qpos_only") is True or b.get("qpos_only") is True:
        return True
    # Placement of fixed cabinets and other fixtures lives in the model.
    for field in ("body_pos", "body_quat"):
        x, y = a["layout_state"][field], b["layout_state"][field]
        if len(x) != len(y) or any(
            abs(i - j) > 1e-6
            for xs, ys in zip(x, y, strict=True)
            for i, j in zip(xs, ys, strict=True)
        ):
            return False
    return True


def previous_exposures(base=BASE):
    """Index original-suite historical resets, including unused candidate layouts."""
    tasks = json.loads(Path("results/libero40/tasks.json").read_text())
    task_names = {f"{task['suite']}-{task['task_id']}" for task in tasks}
    rows = []
    paths = set()
    for glob in ("*/campaign/*/frame/layout*.json", "*/*/frames/*/layout*.json"):
        for path in base.parent.glob(glob):
            if not task_names.intersection(path.parts) or path.name not in (
                "layouts.json",
                "layout.json",
            ):
                continue
            paths.add(path)
    for path in sorted(paths):
        data = json.loads(path.read_text())
        entries = data.get("entries", [data])
        for item in entries:
            rows.append(
                dict(
                    seed=item["seed"],
                    qpos=item["qpos"],
                    source=str(path.relative_to(base.parent)),
                    layout_state={
                        key: item["layout_state"][key] for key in ("body_pos", "body_quat")
                    },
                )
            )
    # Keep original candidate panels, including their repeated public references.
    # For newly discovered sources store one witness per key and placement.
    def add(path, key, seed, item, *, line=None, mode="seeded"):
        fields = item.get("layout_fields", item.get("layout_state"))
        row = dict(
            source=str(path.relative_to(base.parent)), task=key, seed=seed, mode=mode,
            qpos=item["qpos"],
        )
        if line is not None:
            row["line"] = line
        if fields is None:
            row["qpos_only"] = True
        else:
            row["layout_state"] = {k: fields[k] for k in ("body_pos", "body_quat")}
        coordinates(row)
        for old in rows:
            if old["seed"] == seed and same_placement(old, row):
                if row.get("qpos_only") and not old.get("qpos_only"):
                    # A separate historical run can share the same coordinates
                    # without recording the fixture arrays. Keep the stricter
                    # exclusion together with the original full witness.
                    old.update(qpos_only=True, qpos_only_source=row["source"])
                return
        rows.append(row)

    # The four-policy study stored selected frames, all restored historical
    # resets, and preparatory controller probes under separate schemas.
    shapes = {}
    for path in sorted(base.parent.glob("*/private/layouts/*/seed-*.json")):
        key = path.parent.name
        if key in task_names:
            frame = json.loads(path.read_text())
            add(path, key, int(path.stem.removeprefix("seed-")), frame)
            shapes[key] = len(frame["state"]), len(frame["qpos"])
    for path in sorted(base.parent.glob("*/private/layouts/*/scan.jsonl")):
        with path.open() as stream:
            for number, raw in enumerate(stream, 1):
                item = json.loads(raw)
                if item.get("event") == "reset_returned" and item["scope"] in task_names:
                    add(path, item["scope"], item["seed"], item["frame"],
                        line=number, mode=item["mode"])
    for pattern in ("*/preparation/episodes/*/native/events.jsonl",
                    "*/preparation/probes/*/attempt/native.jsonl"):
        for path in sorted(base.parent.glob(pattern)):
            with path.open() as stream:
                request, reset = json.loads(stream.readline()), json.loads(stream.readline())
            episode = request.get("episode", {})
            key = f"{episode.get('suite')}-{episode.get('task_id')}"
            if key not in task_names or reset.get("kind", reset.get("phase")) != "reset_returned":
                continue
            if "qpos" not in reset:
                # Their state vector concatenates qpos and qvel. Derive the
                # split from a full archived frame of the exact same scope.
                size, nq = shapes[key]
                if len(reset["state"]) != size:
                    raise ValueError(f"unexpected preparation state dimension: {path}")
                reset["qpos"] = reset["state"][:nq]
            add(path, key, episode["seed"], reset, line=2)

    for archive in sorted(base.parent.glob("vericap-framework-aspire-*")):
        for path in sorted(archive.glob("**/libero-pro/*/*/*/*/evaluation/replay-state.json")):
            meta = json.loads((path.parents[1] / "run.json").read_text())
            key = f"{meta['suite']}-{meta['task_id']}"
            if key in task_names:
                add(path, key, meta["seed"], json.loads(path.read_text())["initial"],
                    mode=meta["init_mode"])
    return rows


def prepare_history(base=BASE, *, refresh=False):
    path = base / PRIOR.name
    if refresh or not path.exists():
        rows = previous_exposures(base)
        if path.exists():
            previous = json.loads(path.read_text())
            if previous == rows:
                return previous
            if rows[:len(previous)] != previous:
                raise ValueError("refresh would remove or reorder archived exposures")
            backup = path.with_name(f"prior-layouts-initial-{len(previous)}.json")
            if not backup.exists():
                with backup.open("xb") as stream:
                    stream.write(path.read_bytes())
            if backup.read_bytes() != path.read_bytes():
                raise ValueError("history backup differs from the existing index")
        atomic_json(path, rows)
    return json.loads(path.read_text())


def _prior_files(base):
    yield from base.glob("layouts/*/*.json")
    yield from base.glob("scenes/*/private.json")


# Each process keeps a cache of immutable physical keys; newly recorded keys
# are discovered under the interprocess reservation lock on every new episode.
_CACHE = {}


def _load(path):
    if path not in _CACHE:
        item = json.loads(path.read_text())
        _CACHE[path] = {
            "qpos": item["qpos"],
            "seed": item["seed"],
            "layout_state": {k: item["layout_state"][k] for k in ("body_pos", "body_quat")},
        }
    return _CACHE[path]


def reserve(header, folder, ep, index, stage, *, base=BASE):
    """Run before a public observation or a policy control can leave the host."""
    if header["seed"] != ep.seed:
        raise ValueError("unregistered reset key")
    key = base / "layouts" / f"{index:02d}"
    key.mkdir(parents=True, exist_ok=True)
    with (base / "layouts" / "reservation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dest = key / f"{ep.seed}.json"
        if dest.exists():
            old = json.loads(dest.read_text())
            if (
                old["stage"] != stage
                or stage != "dev"
                or not matching_layout(header, old, tolerance=0.0)
                or old["controller"] != header["controller"]
            ):
                raise ValueError("layout reuse or inconsistent physical reset")
            return
        for path in _prior_files(base):
            old = _load(path)
            if (
                stage == "dev"
                and path == base / "scenes" / f"{index:02d}" / "private.json"
                and old["seed"] == ep.seed
            ):
                if not same_placement(old, header):
                    raise ValueError("development first frame changed")
                continue
            if old["seed"] == ep.seed or same_placement(old, header):
                raise ValueError(f"duplicate initial scene or key: {path}")
        if stage != "dev":
            for old in prepare_history(base):
                if old["seed"] == ep.seed or same_placement(old, header):
                    raise ValueError(f"historical scene reused: {old['source']}")
        atomic_json(dest, {**header, "stage": stage, "first": str(folder.relative_to(base))})


def audit_layouts(base=BASE):
    """Check already consumed layouts without sampling any new states."""
    history = prepare_history(base)
    seen = {}
    for file in sorted(_prior_files(base)):
        old = _load(file)
        if old["seed"] in seen:
            # The authoring frame and development slot zero are the same scene.
            if file.name != "private.json" or not same_placement(old, seen[old["seed"]]):
                raise ValueError(f"repeated key: {file}")
            continue
        if any(same_placement(old, previous) for previous in seen.values()):
            raise ValueError(f"physical duplicate: {file}")
        if any(
            same_placement(old, previous) or old["seed"] == previous["seed"] for previous in history
        ):
            raise ValueError(f"prior exposure: {file}")
        seen[old["seed"]] = old
    return dict(
        unique_layouts=len(seen),
        archived_records_compared=len(history),
        archived_sources=sorted({old["source"] for old in history}),
    )


if __name__ == "__main__":
    print(json.dumps(audit_layouts(), indent=2))
