"""Capture the registered public RGB-D observation, with no goal, object state or controller access."""

import json
from pathlib import Path
import sys

import numpy as np
from vericap_aspire_worker import episode_from_json, new_adapter, seed_reset


def capture(root, task):
    registry = root / "registration.json"
    entry = json.loads(registry.read_text())["tasks"][task]
    episode = episode_from_json(registry, dict(**entry["episode"], seed=entry["public_seed"]))
    destination = root / "public-probes" / task
    destination.mkdir(parents=True, exist_ok=False)
    adapter = new_adapter(episode)
    try:
        seed_reset(episode.seed)
        observation = adapter.reset((episode.suite, episode.task_id), episode.seed)
        camera = observation.cameras[episode.camera]
        np.savez_compressed(
            destination / "frame.npz",
            rgb=camera.rgb,
            depth_m=camera.depth_m,
            intrinsics=camera.intrinsics,
            base_from_camera=camera.camera_pose.as_matrix(),
        )
        (destination / "receipt.json").write_text(
            json.dumps(
                dict(
                    task=task,
                    reset_ticks=episode.reset_ticks,
                    camera=episode.camera,
                    camera_frame=camera.camera_pose.frame,
                    strategy_steps=0,
                    instruction=observation.task_context.language,
                )
            )
        )
    finally:
        adapter.close()


if __name__ == "__main__":
    capture(Path(sys.argv[1]), sys.argv[2])
