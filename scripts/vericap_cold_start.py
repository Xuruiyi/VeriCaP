"""Restricted one-frame task package. Contains no development results or evaluator state."""

import argparse
import json
from pathlib import Path

from vericap_adaptive import Adaptive
from vericap_aspire_author import AUTHOR_PROTOCOL_V2, read
from vericap_aspire_compare import describe_static_contract
from vericap_aspire_worker import Binding, signatures, static_check
from vericap_confirm import digest
from vericap_panel import immutable

from cap_harness import runtime


def prepare(panel, name):
    spec = panel.tasks[name]
    if spec["panel"] != "unfamiliar" or spec["development"] or spec["validation"]:
        raise ValueError("not a zero-shot task")
    if (panel.root / "confirmation.json").exists():
        raise ValueError("already frozen")
    folder = panel.root / "actors" / name
    folder.mkdir(parents=True, exist_ok=True)
    ep = spec["episode"]
    observation = panel.run_root / name / "frame"
    public = read(observation / "public.json")
    if (
        set(public) - {"arms", "benchmark", "camera", "camera_names", "frame", "instruction"}
        or public["frame"] != "agentview.png"
    ):
        raise ValueError("unexpected public frame metadata")
    immutable(folder / "public.json", public)
    contract = describe_static_contract(
        panel.hosts,
        "vericap",
        scope="host",
        python=panel.python(name),
        benchmark=ep["benchmark"],
        suite=ep["suite"],
        task=ep["task_id"],
        author_protocol=AUTHOR_PROTOCOL_V2,
    )
    immutable(folder / "api.json", contract)
    for source in (observation / "agentview.png", panel.checkout / "docs/api-reference.md"):
        dest = folder / source.name
        if not dest.exists():
            with dest.open("xb") as out:
                out.write(source.read_bytes())
        if dest.read_bytes() != source.read_bytes():
            raise ValueError("public materials changed")
    allow = ["public.json", "api.json", "agentview.png", "api-reference.md"]
    immutable(
        panel.inputs / name / "author-view.json",
        dict(
            materials={n: digest(folder / n) for n in allow},
            budget=ep["max_steps"],
            source_programs=0,
            episodes=0,
            submissions=1,
            scope="fresh-author",
        ),
    )
    return folder


def preflight(source):
    """Run the public checker on an in-progress author file, without a benchmark reset."""
    sig = signatures("libero-pro", "host", Binding(), host="vericap")
    static_check(source, runtime, sig, common=False, author_protocol=AUTHOR_PROTOCOL_V2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        preflight(args.path.read_text())
        print(json.dumps(dict(valid=True)))
    else:
        panel = Adaptive(args.path)
        for name, t in panel.tasks.items():
            if t["panel"] == "unfamiliar":
                print(prepare(panel, name))


if __name__ == "__main__":
    main()
