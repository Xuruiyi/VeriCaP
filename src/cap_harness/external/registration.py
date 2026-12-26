"""Cross-check the fixed external plans without creating an environment."""

from __future__ import annotations

from collections import Counter
import inspect
from itertools import product
from pathlib import Path

PANELS = {"cross_benchmark": 28, "cross_engine": 20, "cross_embodiment": 12}
INDICES = list(range(5))
SOURCES = ("robosuite", "robocasa365", "maniskill3", "robosuite/IIWA", "robosuite/UR5e")


def external_rows(config):
    bench = config["cross_benchmark"]
    single = bench["robosuite_single"]
    casa = bench["robocasa365"]
    arms = config["cross_embodiment"]["paired_arms_on_robosuite_single"]
    sections = [
        ("cross_benchmark", "robosuite", single + bench["robosuite_dual"]),
        ("cross_benchmark", "robocasa365", casa["atomic"] + casa["composite"]),
        ("cross_engine", "maniskill3", config["cross_engine"]["maniskill3"]),
        *(("cross_embodiment", f"robosuite/{arm}", single) for arm in arms),
    ]
    if (config["init_mode"] != "saved" or config["saved_indices"] != INDICES
            or any(type(i) is not int for i in config["saved_indices"])
            or tuple(s for _, s, _ in sections) != SOURCES
            or [len(ts) for _, _, ts in sections] != [8, 20, 20, 6, 6]
            or len(casa["atomic"]) != 10):
        raise ValueError("changed external design")
    rows = [(panel, source, task) for panel, source, tasks in sections for task in tasks]
    if len(set(rows)) != len(rows) or Counter(p for p, _, _ in rows) != PANELS:
        raise ValueError("repeated or missing task")
    return rows


def reconcile(config, baseline, plan):
    rows = external_rows(config)
    old = baseline["external"]
    if [(r["panel"], r["source"], r["task"]) for r in old] != rows:
        raise ValueError("R5 mapping mismatch")
    if any(r["saved_indices"] != INDICES or any(type(i) is not int for i in r["saved_indices"])
           for r in old):
        raise ValueError("R5 indices mismatch")
    expected = {p: [] for p in PANELS}
    for (panel, source, task), i in product(rows, INDICES):
        expected[panel].append(dict(source=source, task=task, saved_index=i))
    if plan["external_slots"] != expected or any(
        type(r["saved_index"]) is not int for slots in plan["external_slots"].values() for r in slots
    ):
        raise ValueError("frozen slot mismatch")
    return old


def mani_assets(task):
    from mani_skill.utils import assets
    from mani_skill.utils.registration import REGISTERED_ENVS

    spec = REGISTERED_ENVS[task]
    groups = list(spec.asset_download_ids or ())
    # OpenCabinetDoor inherits its scene loader but the decorator omits asset_download_ids.
    if task == "OpenCabinetDoor-v1" and not groups:
        groups = ["partnet_mobility_cabinet"]
    required = sorted({item for g in groups for item in (
        assets.expand_data_group_into_individual_data_source_ids(g) if g in assets.DATA_GROUPS else [g]
    )})
    def present(item):
        dst = assets.DATA_SOURCES[item]
        path = Path(dst.output_dir) / dst.target_path
        if item == "assembling_kits":
            return ((path / "episodes.json").is_file() and (path / "kits").is_dir()
                    and (path / "models").is_dir())
        if item.startswith("partnet_mobility/"):
            return any((path / name).is_file() for name in ("mobility_cvx.urdf", "mobility_fixed.urdf"))
        return assets.is_data_source_downloaded(item)

    return dict(groups=groups, required=len(required), missing=[item for item in required if not present(item)])


def inspect_binding(source, task, config):
    """Resolve native class, task parameters and declared assets in the installed engine."""
    if source not in SOURCES or not any((s, t) == (source, task) for _, s, t in external_rows(config)):
        raise ValueError("unregistered external task")
    if source == "maniskill3":
        import mani_skill.envs  # noqa: F401
        from mani_skill.utils.registration import REGISTERED_ENVS

        spec = REGISTERED_ENVS[task]
        cls = spec.cls
        binding = dict(native_limit=spec.max_episode_steps, assets=mani_assets(task))
    elif source == "robocasa365":
        from robocasa.utils.dataset_registry import TARGET_TASKS
        from robosuite.environments.base import REGISTERED_ENVS

        cls = REGISTERED_ENVS[task]
        groups = [group for group, names in TARGET_TASKS.items() if task in names]
        atom = task in config["cross_benchmark"]["robocasa365"]["atomic"]
        if len(groups) != 1 or groups[0].startswith("atomic") != atom:
            raise ValueError(f"wrong target split {task}")
        binding = dict(target_group=groups[0], robot="PandaOmron")
    else:
        from robosuite.environments.base import REGISTERED_ENVS

        from cap_harness.robosuite.registry import RobosuiteTaskRegistry

        reg = RobosuiteTaskRegistry.formal(source.partition("/")[2] or "Panda")
        meta = reg.resolve_environment(task)
        cls = REGISTERED_ENVS[task]
        if task == "Door" and "use_latch" not in inspect.signature(cls).parameters:
            raise ValueError("no latch option")
        binding = meta.to_manifest_record()
    return dict(source=source, task=task, native_class=f"{cls.__module__}.{cls.__name__}",
                implementation=str(Path(inspect.getfile(cls)).resolve()), binding=binding)
