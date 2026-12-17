"""Check camera metadata and decode the original MP4s, without rerunning a trial."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess

from vericap_aspire_author import read
from vericap_next import video_evidence
from vericap_panel import effective_receipt, immutable


def count_frames(path):
    from imageio_ffmpeg import get_ffmpeg_exe

    cmd = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-vsync",
        "0",
        "-progress",
        "pipe:1",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, timeout=180)
    values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if values.get("progress") != "end":
        raise ValueError(f"video decode incomplete: {path}")
    return int(values["frame"])


def audit(root, file, *, decoder=count_frames):
    folder = file.parent
    row = effective_receipt(root, folder, read(file))
    run = Path(row["native_run"])
    stats = video_evidence(run, row["steps"])
    with Path(row["native_journal"]).open() as f:
        controller = json.loads(f.readline())["controller"]
    if stats["fps"] != controller["control_frequency_hz"] or {
        x["camera"] for x in stats["cameras"]
    } != set(controller["camera_names"]):
        raise ValueError("camera or control frequency changed")
    if stats != read(folder / "videos.json"):
        raise ValueError(f"unregistered recording: {folder}")
    stored = root / "video-audit" / file.relative_to(root)
    records = []
    previous = read(stored) if stored.is_file() else None
    for entry in stats["cameras"]:
        path = Path(entry["file"])
        attrs = dict(
            camera=entry["camera"],
            frames=entry["frames"],
            bytes=entry["bytes"],
            path=str(path.relative_to(root)),
            mtime_ns=path.stat().st_mtime_ns,
        )
        data = dict(
            task=row["task"], seed=row["seed"], steps=row["steps"], fps=stats["fps"], **attrs
        )
        if previous is None:
            if decoder(path) != entry["frames"]:
                raise ValueError(f"wrong decoded frame count: {path}")
        records.append(data)
    immutable(stored, records)
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = ap.parse_args()
    root = args.root.resolve()
    if read(root / "registration.json")["runtime"].get("record_video") is not True:
        raise ValueError("not registered for video")
    dev = sorted((root / "study").glob("*/*/*/*/row.json"))
    tests = sorted((root / "campaign").glob("*/confirm/key-*/vericap/row.json"))
    if args.final:
        spec = read(root / "confirmation.json")
        expected = {(task, key) for task, x in spec["tasks"].items() for key in x["keys"]}
        if len(tests) != 150 or {(read(x)["task"], read(x)["seed"]) for x in tests} != expected:
            raise ValueError("incomplete confirmation panel")
        for base, rows in (("study", dev), ("campaign", tests)):
            seen = {f.parent for f in rows}
            started = {p.parent.parent for p in (root / base).rglob("native/process-start.json")}
            if seen != started:
                raise ValueError(f"orphan or missing execution in {base}")
    files = [p for p in dev + tests if args.final or (p.parent / "videos.json").is_file()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = [r for group in pool.map(lambda f: audit(root, f), files) for r in group]
    info = {
        "trials": len(files),
        "videos": len(records),
        "frames": sum(x["frames"] for x in records),
        "bytes": sum(x["bytes"] for x in records),
    }
    print(json.dumps(info))
    if args.final:
        dst = root / "video-index.csv"
        with dst.with_suffix(".tmp").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        dst.with_suffix(".tmp").replace(dst)


if __name__ == "__main__":
    main()
