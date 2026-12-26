"""Development scenes and isolated policy and replay workers for the LIBERO 40."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from vericap_aspire_worker import Episode, initial_state, new_adapter, seed_reset

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.libero40.vision import Frame

ROOT = Path("validation-artifacts/libero40").resolve()
TASKS = json.loads(Path("results/libero40/tasks.json").read_text())


def development_seed(index, slot):
    if not 0 <= index < 40 or not 0 <= slot < 10000:
        raise ValueError("development key outside reservation")
    return 20400000 + 10000 * index + slot


def make_episode(index, seed):
    spec = TASKS[index]
    if spec["index"] != index:
        raise ValueError("out-of-order task list")
    return Episode(spec["task_id"], seed, suite=spec["suite"], max_steps=2200)


def reset(adapter, index, ep):
    seed_reset(ep.seed)
    obs = adapter.reset((ep.suite, ep.task_id), ep.seed)
    if obs.task_context.language != TASKS[index]["language"] or not str(
        adapter.task_metadata.bddl_path
    ).endswith("/" + TASKS[index]["bddl"]):
        raise ValueError("mapping mismatch")
    return obs


def scene(index):
    folder = ROOT / "scenes" / f"{index:02d}"
    if (folder / "scene.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    ep = make_episode(index, development_seed(index, 0))
    start = time.monotonic()
    adapter = new_adapter(ep, replaying=True)
    try:
        observation = reset(adapter, index, ep)
        initial = initial_state(adapter, ep)
        atomic_json(folder / "private.json", initial)
        for name, camera in observation.cameras.items():
            Image.fromarray(camera.rgb).save(folder / (name + ".png"))
        frame = Frame.project(observation.cameras["agentview"])
        np.savez(folder / "frame.npz", rgb=frame.rgb, xyz=frame.xyz, depth=frame.depth)
        robot = observation.robot_state
        entry = dict(
            index=index,
            episode=ep.identity(),
            q=robot.joint_positions["primary"].tolist(),
            tcp=robot.end_effector_poses["primary"].as_matrix().tolist(),
            aperture=robot.gripper_positions["primary"],
            reset_ticks=ep.reset_ticks,
            wall_s=time.monotonic() - start,
        )
        atomic_json(folder / "scene.json", entry)
        print(index, ep.scope, round(entry["wall_s"], 2), flush=True)
    finally:
        adapter.close()


def main():
    from vericap_libero40_batch import batch_path, launch, register

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "scenes",
            "dev",
            "resume",
            "ablate",
            "validate",
            "freeze",
            "final",
            "adjudicate",
            "prefix",
            "contacts",
        ],
    )
    parser.add_argument("--proposal", choices=["inclined"])
    parser.add_argument("--tasks", type=int, nargs="+")
    parser.add_argument("--slots", type=int, nargs="+")
    parser.add_argument("--phase", choices=("dev", "validation", "final"), default="dev")
    parser.add_argument("--label")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 13))
    parser.add_argument("--gpu", choices=("0", "1", "both"), default="0")
    args = parser.parse_args()
    if args.mode not in ("dev", "prefix", "contacts") and args.slots is not None:
        parser.error("fixed counts and fresh keys are enforced outside development")
    if args.mode not in ("scenes", "dev", "validate", "prefix") and args.tasks is not None:
        parser.error("this command always uses the complete registered panel")
    args.tasks = args.tasks or list(range(40))
    args.slots = args.slots or [0]
    if args.gpu != "both":
        args.gpu = int(args.gpu)
    if not set(args.tasks) <= set(range(40)) or len(set(args.tasks)) != len(args.tasks):
        parser.error("bad task index or duplicate task")
    if len(set(args.slots)) != len(args.slots):
        parser.error("duplicate slot")
    if args.proposal and (args.mode != "dev" or args.tasks != [2]):
        parser.error("the cup experiment is development-only")
    if args.mode == "ablate":
        from vericap_libero40_transfer import register_ablation

        register_ablation()
        return
    if args.mode == "scenes":
        for index in args.tasks:
            scene(index)
        return
    if args.mode == "contacts":
        from vericap_libero40_contact import diagnose

        diagnose(args.label, args.slots, args.jobs)
        return
    if args.mode == "prefix":
        from vericap_libero40_interrupted import replay_prefix

        if len(args.tasks) != 1 or len(args.slots) != 1:
            parser.error("specify one interrupted task and slot")
        replay_prefix(batch_path(args.phase, args.label), args.tasks[0], args.slots[0])
        return
    if args.mode not in ("dev", "resume"):
        from vericap_libero40_gate import adjudicate_batch, final, freeze, validate

        if args.mode == "freeze":
            print(freeze(args.label))
            return
        if args.mode == "validate":
            report = validate(args.label, args.tasks, args.jobs, args.gpu)
        elif args.mode == "final":
            report = final(args.label, args.jobs, args.gpu)
        else:
            report = adjudicate_batch(batch_path(args.phase, args.label))
        print(json.dumps({k: v for k, v in report.items() if k not in ("identities", "integrity")}))
        return
    root = batch_path(args.phase if args.mode == "resume" else "dev", args.label)
    if args.mode == "dev":
        episodes = {
            i: [(k, make_episode(i, development_seed(i, k))) for k in args.slots]
            for i in args.tasks
        }
        if args.proposal:
            import hashlib

            from vericap_libero40_batch import read, snapshot, verify
            from vericap_libero40_gate import LIBRARY, program_files

            parent = verify(batch_path("dev", "kitchen21"))
            root.mkdir(parents=True)
            bundle = snapshot(root)
            manifest = read(root / "sources.json")
            alternative = Path(__file__).with_name("vericap_libero40_proposals") / f"{args.proposal}.py"
            for target, source in (
                ("oven_support.py", parent / LIBRARY / "kitchen_oven.py"),
                ("kitchen_oven.py", alternative),
            ):
                content = source.read_bytes()
                (bundle / LIBRARY / target).write_bytes(content)
                manifest[LIBRARY + target] = hashlib.sha256(content).hexdigest()
            program_files(bundle, "kitchen_oven")
            atomic_json(root / "sources.json", manifest)
            register(
                root,
                "dev",
                args.jobs,
                args.gpu,
                episodes,
                prepared=True,
                evidence=dict(proposal=args.proposal, support="kitchen21"),
            )
        else:
            register(root, "dev", args.jobs, args.gpu, episodes)
    launch(root)
    if args.mode == "resume" and args.phase != "dev":
        from vericap_libero40_gate import adjudicate_batch

        adjudicate_batch(root)


if __name__ == "__main__":
    main()
