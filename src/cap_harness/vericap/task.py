"""Frozen public scene roles and separate native audit declarations."""

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Scene:
    embodiment: str
    target: str
    receiver: str
    protected: str
    max_error_m: float
    height_anchor: str
    x_quantile: float
    contact_depths_m: tuple[float, float]
    approach_heights_m: tuple[float, float]
    lifts_m: tuple[tuple[float, ...], ...]
    receiver_offset_m: tuple[float, float, float]
    placement: str
    midway: bool
    table_offset_m: tuple[float, float, float]


STAGE_FIELDS = {"name", "op", "role", "after", "protect"}
PICK_VARIANT_FIELDS = {"lift_height_m", "grip_depth_m", "grasp_yaw_deg", "handle_height_offset_m",
                       "suffix_transfer_clearance_m"}
OP_FIELDS = {
    "pick": PICK_VARIANT_FIELDS | {"grasp", "handle", "near_relation", "approaches", "align_grasp",
                                   "contact_precision_m", "retry_grip_depths_m", "empty_gripper_aperture",
                                   "candidates", "requirement"},
    "place": {"receiver", "near_relation", "quantiles", "center_bbox", "surface_height_role", "offset_m",
              "relative_goal_m", "park_offset_m", "rotation", "yaw_deg", "gap_m", "insertion_m",
              "lift_before_transfer", "precision_m", "verify", "witness_bottom_m", "witness_xy_m",
              "support_footprint", "insertion_clearance_m"},
    "articulate": {"direction", "travel_m", "tip_deg", "contact_offset_m", "close", "quantiles",
                   "travel_precision_m", "front_reference_m", "front_tolerance_m", "minimum_displacement_m"},
}


def declaration_path(scope: str, directory: str) -> Path:
    parts = scope.split(":")
    if len(parts) != 3 or not all(part and part.replace("_", "").replace("-", "").isalnum() for part in parts):
        raise ValueError(f"invalid VeriCaP task scope: {scope!r}")
    path = Path(__file__).resolve().parents[1] / "configs" / directory / ("-".join(parts) + ".json")
    if not path.is_file():
        raise ValueError(f"no VeriCaP task declaration for {scope!r}")
    return path


def task_declaration(scope: str) -> dict:
    path = declaration_path(scope, "vericap")
    declaration = json.loads(path.read_text(encoding="utf-8"))
    policy = declaration["policy"]
    stages = {stage["name"]: stage for stage in policy.get("stages", ())}
    for stage in stages.values():
        fields = set(stage) - STAGE_FIELDS - OP_FIELDS.get(stage["op"], set())
        if fields or stage["op"] not in OP_FIELDS:
            raise ValueError(f"invalid stage declaration for {stage['name']!r}: {sorted(fields)}")
        if "candidates" in stage:
            variants = stage["candidates"]
            if set(variants) != {"old", "new"} or any(
                set(variant) - PICK_VARIANT_FIELDS for variant in variants.values()
            ):
                raise ValueError(f"invalid old/new candidates for {stage['name']!r}")
    for caller, changes in policy.get("caller_stages", {}).items():
        if any(
            name not in stages or stages[name]["op"] != "place" or set(overrides) - OP_FIELDS["place"]
            for name, overrides in changes.items()
        ):
            raise ValueError(f"invalid placement override for {caller!r}")
    return declaration


class StageGraph:
    """Track completed dependencies and the public relations they established."""

    dependencies = {
        "grasp": (),
        "transport": ("grasp",),
        "release": ("transport",),
        "settle": ("release",),
    }

    def __init__(self, dependencies=None) -> None:
        self.dependencies = dict(self.dependencies if dependencies is None else dependencies)
        ordered = []
        pending = dict(self.dependencies)
        while pending:
            ready = [node for node, parents in pending.items() if all(parent in ordered for parent in parents)]
            if not ready:
                raise ValueError("stage graph has a cycle or missing dependency")
            ordered.extend(ready)
            for node in ready:
                del pending[node]
        self.order = tuple(ordered)
        self.completed: set[str] = set()
        self.relations: dict[tuple[str, str], bool | None] = {}

    def ready(self, node: str, *relations: tuple[str, str]) -> bool:
        return (
            node not in self.completed
            and all(parent in self.completed for parent in self.dependencies[node])
            and all(self.relations.get(relation) is True for relation in relations)
        )

    def commit(self, node: str) -> None:
        self.completed.add(node)

    def reopen(self, node: str) -> None:
        affected = {node}
        for child in self.order:
            if affected.intersection(self.dependencies[child]):
                affected.add(child)
        self.completed.difference_update(affected)
