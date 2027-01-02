"""Opt-in seeded development only: interpret direct workspace rectangles as center domains."""

from __future__ import annotations

from copy import deepcopy
from inspect import signature
from unittest.mock import patch

import numpy as np

from .seeded_placement import SeededClearanceAdapter

VERSION = "center-workspace-v1"


def _declarations(host):
    """Mirror BDDLBaseDomain's direct On branch, excluding fixtures and conditional placements."""
    regions = host.parsed_problem["regions"]
    direct = {}
    for fact in host.parsed_problem["initial_state"]:
        if len(fact) != 3 or fact[0] != "on":
            continue
        _, name, region = fact
        if name not in host.objects_dict or region in host.objects_dict or region not in regions:
            continue
        target = regions[region]["target"]
        if target in host.objects_dict or target in host.fixtures_dict:
            continue
        if name in direct:
            raise ValueError("duplicate workspace placement")
        direct[name] = regions[region]["ranges"]
    return direct


def _domains(host, initializer):
    from libero.envs.regions.workspace_region_sampler import (
        Libero100TableRegionSampler,
        TableRegionSampler,
    )

    declared = _declarations(host)
    occupied = set()
    domains = []
    if list(initializer.samplers) != list(initializer.sample_args):
        raise ValueError("misaligned workspace sampler options")
    for key, sampler in initializer.samplers.items():
        options = initializer.sample_args[key] or {}
        if options.get("reference") is not None:
            continue
        obj, = sampler.mujoco_objects
        name = obj.name
        if name in host.fixtures_dict and obj is host.fixtures_dict[name]:
            continue
        if (name not in declared or host.objects_dict[name] is not obj
                or type(sampler) not in (TableRegionSampler, Libero100TableRegionSampler)
                or sampler.ensure_valid_placement is not True):
            raise ValueError("unexpected workspace sampler or disabled collision check")

        # LIBERO writes the native placement to the object's last joint.
        address = host.sim.model.get_joint_qpos_addr(obj.joints[-1])
        if not isinstance(address, tuple) or len(address) != 2 or address[1] - address[0] != 7:
            raise ValueError("workspace placement needs a free joint")
        start = int(address[0])
        if start < 0 or start + 7 > host.sim.model.nq or occupied.intersection(range(start, start + 7)):
            raise ValueError("invalid or overlapping workspace joint address")
        occupied.update(range(start, start + 7))

        origin = np.asarray(sampler.reference_pos, dtype=float)
        radius = float(obj.horizontal_radius)
        rectangles = np.asarray(declared.pop(name), dtype=float)
        if (origin.shape != (3,) or not np.isfinite(origin).all()
                or not np.array_equal(origin, host.workspace_offset)
                or not np.isfinite(radius) or radius <= 0):
            raise ValueError("invalid workspace origin or radius")
        if (not sampler.num_ranges or rectangles.shape != (sampler.num_ranges, 4)
                or not np.isfinite(rectangles).all() or (rectangles[:, :2] >= rectangles[:, 2:]).any()
                or not np.array_equal(sampler.x_ranges, rectangles[:, [0, 2]])
                or not np.array_equal(sampler.y_ranges, rectangles[:, [1, 3]])):
            raise ValueError("invalid workspace rectangles")
        if type(sampler.ensure_object_boundary_in_range) is not bool:
            raise ValueError("invalid workspace boundary semantics")
        domains.append((sampler, obj, start, origin, radius, rectangles))
    if declared:
        raise ValueError("missing direct workspace sampler")
    return domains


def _record(domains, placements):
    rows = []
    for sampler, obj, start, origin, radius, rectangles in domains:
        index = sampler.idx
        if (not isinstance(index, (int, np.integer)) or isinstance(index, bool)
                or not 0 <= index < len(rectangles)):
            raise ValueError("invalid workspace selection")
        box = rectangles[index].reshape(2, 2).T
        pos, _, placed = placements[obj.name]
        world = np.asarray(pos, dtype=float)
        if (placed is not obj or world.shape != (3,) or not np.isfinite(world).all()
                or (world[:2] < box[:, 0] + origin[:2]).any()
                or (world[:2] > box[:, 1] + origin[:2]).any()):
            raise ValueError("workspace draw outside selected center domain")
        original = sampler._original_boundary_inset
        inset = box + (np.array([radius, -radius]) if original else 0.)
        rows.append(dict(instance=obj.name, sampler=type(sampler).__name__, qpos_index=start,
                         reference_xyz=origin.tolist(), range_index=int(index), ranges_xy=box.tolist(),
                         sampled_world_xy=world[:2].tolist(), sampled_local_xy=(world[:2]-origin[:2]).tolist(),
                         radius_m=radius, boundary_inset=False, effective_ranges_xy=box.tolist(), inverted=False,
                         original_boundary_inset=original, original_effective_ranges_xy=inset.tolist(),
                         original_inverted=bool(np.any(inset[:, 0] > inset[:, 1]))))
    return rows


def workspace_rows(host, raw_qpos):
    """Return the original direct draws, only if the pre-intervention qpos confirms them."""
    rows = getattr(host, "_center_workspace_rows", None)
    if rows is None:
        raise ValueError("missing center workspace evidence")
    qpos = np.asarray(raw_qpos, dtype=float)
    if qpos.shape != (host.sim.model.nq,) or not np.isfinite(qpos).all():
        raise ValueError("invalid raw workspace state")
    for row in rows:
        start = row["qpos_index"]
        if not np.array_equal(qpos[start:start+2], row["sampled_world_xy"]):
            raise ValueError("workspace draw differs from raw position")
    return deepcopy(rows)


def _new_domain(domain_type, bddl_file_name, **kwargs):
    # The constructor itself calls _reset_internal. Install on this instance before __init__,
    # after which every hard reset constructs a fresh placement_initializer.
    host = domain_type.__new__(domain_type)
    reset = host._reset_internal

    def reset_internal():
        host._center_workspace_rows = None
        initializer = host.placement_initializer
        native_sample = initializer.sample

        def sample():
            if host._center_workspace_rows is not None:
                raise ValueError("repeated workspace draw")
            domains = _domains(host, initializer)
            for sampler, *_ in domains:
                if not hasattr(sampler, "_original_boundary_inset"):
                    sampler._original_boundary_inset = sampler.ensure_object_boundary_in_range
                sampler.ensure_object_boundary_in_range = False
            placements = native_sample()
            host._center_workspace_rows = _record(domains, placements)
            return placements

        with patch.object(initializer, "sample", sample):
            result = reset()
        workspace_rows(host, host.sim.data.qpos)
        return result

    host._reset_internal = reset_internal
    domain_type.__init__(host, bddl_file_name, **kwargs)
    return host


def _center_environment(**kwargs):
    from libero.envs import env_wrapper as native

    class CenterOffScreen(native.OffScreenRenderEnv):
        def __init__(self):
            # Keep ControlEnv's argument defaults, task dispatch and metadata local to this wrapper.
            bound = signature(native.ControlEnv.__init__).bind(
                self, **kwargs, has_renderer=False, has_offscreen_renderer=True
            )
            bound.apply_defaults()
            args = bound.arguments
            del args["self"]
            args.update(args.pop("kwargs"))
            path = args.pop("bddl_file_name")
            controller = native.suite.load_controller_config(default_controller=args.pop("controller"))
            info = native.BDDLUtils.get_problem_info(path)
            self.problem_name = info["problem_name"]
            self.domain_name = info["domain_name"]
            self.language_instruction = info["language_instruction"]
            self.env = _new_domain(native.TASK_MAPPING[self.problem_name], path,
                                   controller_configs=controller, **args)

        def reset(self):
            # ControlEnv's unconditional finally/continue also suppresses validation failures.
            return self.env.reset()

    return CenterOffScreen()


class CenterWorkspaceAdapter(SeededClearanceAdapter):
    """Seeded host with native placement rejection and unmodified downstream clearance checks."""

    def __init__(self, **kwargs):
        if kwargs.get("env_factory") is not None:
            raise ValueError("center workspace requires the native development factory")
        super().__init__(**{**kwargs, "env_factory": _center_environment})
