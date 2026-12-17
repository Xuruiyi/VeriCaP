"""New-layout VeriCaP campaign. One process per native trial and one independent replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vericap_aspire_author import read, save
from vericap_aspire_batch import Campaign
from vericap_aspire_compare import now
from vericap_aspire_worker import matching_layout


def tool_profile(plan, task, version):
    """Match a fixed tool profile to a frozen proposal, never to a layout."""
    panel = plan["tasks"][task]["panel"]
    if panel == "source" and task.startswith("libero_novel-") and version != "parent":
        return "calibrated"
    if panel == "unfamiliar":
        if version != "draft1":
            raise ValueError("only the independently submitted draft is allowed")
        return "calibrated"
    return (
        "calibrated"
        if version in {"calibrated", "identity", "engage", "reobserve", "aligned", "coupled"}
        else "legacy"
    )


def video_evidence(run, steps):
    """Return all finalized native camera recordings, including the initial frame."""
    media = Path(run) / "media"
    index = read(media / "video-index.json")
    reset = read(Path(run) / "episode/reset.json")
    required = set(reset["observation"]["cameras"])
    if not required or set(index["frames"]) != required or index["fps"] != 20:
        raise ValueError("native recording must cover every reset camera at 20 Hz")
    if read(Path(run) / "run.json")["capture"]["videos"] is not True:
        raise ValueError("run did not enable video")
    if {p.name for p in (media / "videos").glob("*.mp4")} != {name + ".mp4" for name in required}:
        raise ValueError("unexpected or missing video camera file")
    files = []
    for camera, frames in index["frames"].items():
        file = media / "videos" / (camera + ".mp4")
        if frames != steps + 1 or not file.is_file() or not file.stat().st_size:
            raise ValueError(f"incomplete recording for {camera} at {run}")
        files.append(dict(camera=camera, frames=frames, file=str(file), bytes=file.stat().st_size))
    return {"fps": index["fps"], "cameras": files}


class Panel(Campaign):
    def __init__(self, root):
        self.checkout = Path(__file__).resolve().parents[1]
        self.root = root.resolve()
        self.run_root = self.root / "campaign"
        self.plan = read(self.root / "registration.json")
        if self.plan.get("protocol") in {"familiar-mechanisms-v2", "familiar-dual-v3", "familiar-contact-v4"}:
            self.plan["runtime"]["environment"]["VERICAP_CONTACT_DIAGNOSTICS"] = "1"
        self.install = Path(self.plan["installation"])
        self.hosts = {"vericap": self.checkout / "src"}
        self.worker_script = self.checkout / "scripts/vericap_aspire_worker.py"
        self.tasks = self.plan["tasks"]
        self.history = Path(self.plan["historical"])

    def native_arguments(self, host, arguments):
        if host != "vericap":
            raise ValueError(host)
        argv = [*arguments, "--host", host, "--contract", "host"]
        profile = self.plan.get("runtime", {}).get("confirmation_capture")
        if self.plan.get("runtime", {}).get("record_video"):
            if profile == "slim_eval":
                raise ValueError("video recording requires full capture")
            if "--video" not in argv:
                argv.append("--video")
        if self.plan.get("integrated") and "--episode" in arguments:
            request = Path(arguments[arguments.index("--episode") + 1])
            path = request.relative_to(self.root).parts
            if path[0] == "campaign" and path[2] == "confirm":
                version = read(self.root / "confirmation.json")["tasks"][path[1]]["candidate"][
                    "name"
                ]
            elif path[0] == "study":
                version = path[2]
            else:
                raise ValueError("unregistered integrated trial")
            argv.extend(("--tool-profile", tool_profile(self.plan, path[1], version)))
        if profile is not None and "--episode" in arguments:
            request = Path(arguments[arguments.index("--episode") + 1])
            if request.parent.parent.parent.name == "confirm":
                if profile not in ("full", "slim_eval"):
                    raise ValueError("unknown confirmation capture profile")
                argv.extend(("--capture-profile", profile))
        return argv

    def prepare(self, name, *, verify_only=False):
        spec = self.tasks[name]
        folder = self.run_root / name
        if not verify_only:
            folder.mkdir(exist_ok=True)
        request = folder / "frame-request.json"
        reserved = spec["development"] + spec["validation"]
        data = dict(
            episode=spec["episode"],
            public_seed=spec["public_seed"],
            seeds=reserved + spec["candidates"],
        )
        if self.plan.get("protocol") == "familiar-mechanisms-v2" or (
            self.plan.get("protocol") == "familiar-dual-v3" and spec["development"]
        ):
            data["named_geometry"] = True
        if request.exists() and read(request) != data:
            raise ValueError("layout request changed")
        if verify_only:
            if read(request) != data:
                raise ValueError("request changed")
            frame = folder / "frame"
        else:
            if not request.exists():
                save(request, data)
            frame = self.stage(name, "layouts", folder / "frame", request)
        occupied = []
        if self.plan.get("integrated"):
            for prior in spec["history_roots"]:
                previous = Path(prior) / "campaign" / name / "frame"
                occupied.extend(read(previous / "layouts.json")["entries"])
                occupied.append(read(previous / "layout.json"))
        elif self.plan.get("schema") == "adaptive-1":
            if spec["panel"] != "unfamiliar":
                previous = Path(self.plan["previous"]) / "campaign" / name / "frame"
                occupied.extend(read(previous / "layouts.json")["entries"])
                occupied.append(read(previous / "layout.json"))
        if (self.plan.get("schema") != "adaptive-1" or spec["panel"] != "unfamiliar") and not (
            self.plan.get("integrated") and name.startswith("libero_novel-")
        ):
            old = self.history / "frames" / name
            occupied.extend(read(old / "layouts.json")["entries"])
            history_frame = Path(read(self.history / "registration.json")["tasks"][name]["frame"])
            if (history_frame / "layout.json").exists():
                occupied.append(read(history_frame / "layout.json"))
        entries = read(frame / "layouts.json")["entries"]
        if [e["seed"] for e in entries] != data["seeds"]:
            raise ValueError("unexpected layout order")
        unique = [read(frame / "layout.json")]
        regressions = set()
        if self.plan.get("protocol") == "familiar-contact-v4":
            regressions = set(spec["regressions"])
            if not regressions <= set(spec["development"]) or regressions.intersection(spec["candidates"]):
                raise ValueError("exposed keys must stay in development")
        keys = []
        for e in entries:
            reused = any(matching_layout(e, h, tolerance=1e-6) for h in occupied)
            duplicate = any(matching_layout(e, h, tolerance=1e-6) for h in unique)
            if duplicate != (e["duplicate_of_seed"] is not None):
                raise ValueError("recorded duplicate classification changed")
            if not duplicate:
                unique.append(e)
            if e["seed"] in regressions:
                if duplicate or not any(
                    h.get("seed") == e["seed"] and matching_layout(e, h, tolerance=1e-6)
                    for h in occupied
                ):
                    raise ValueError("regression does not reproduce the registered prior layout")
                continue
            if reused or duplicate:
                if e["seed"] in reserved:
                    raise ValueError(f"{name} repeated development layout")
                continue
            if e["seed"] in spec["candidates"]:
                keys.append(e["seed"])
        if len(keys) < spec["quota"]:
            raise ValueError(f"{name} insufficient new layouts")
        result = dict(
            keys=keys[: spec["quota"]], frame=str(frame), historical_checked=len(occupied)
        )
        dst = folder / "keys.json"
        if not verify_only and not dst.exists():
            save(dst, result)
        if read(dst) != result:
            raise ValueError("existing layout registration changed")
        if not verify_only:
            print(now(), name, len(result["keys"]), "new layouts", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("layouts",))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tasks", nargs="+")
    args = ap.parse_args()
    panel = Panel(args.root)
    if not 1 <= args.workers <= panel.plan["limits"]["workers"]:
        raise ValueError("worker limit exceeded")
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(panel.prepare, args.tasks or panel.tasks))


if __name__ == "__main__":
    main()
