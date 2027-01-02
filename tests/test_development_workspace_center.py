"""Real LIBERO region samplers on synthetic inputs. No task model, simulator or reset."""
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

from cap_harness.libero.seeded_placement import SeededClearanceAdapter
from cap_harness.libero.workspace_center import CenterWorkspaceAdapter, _new_domain, workspace_rows

# LIBERO prompts interactively when no config exists. Use the project config if available.
config = Path(os.environ.get("LIBERO_CONFIG_PATH", Path(__file__).resolve().parents[1] / ".libero"))
if not (config / "config.yaml").exists():
    pytest.skip("requires a configured LIBERO development runtime", allow_module_level=True)
with patch.dict(os.environ, LIBERO_CONFIG_PATH=str(config)):
    regions = pytest.importorskip("libero.envs.regions")
objects = pytest.importorskip("robosuite.models.objects")
samplers = pytest.importorskip("robosuite.utils.placement_samplers")

RECTANGLES = [[-.005, .04, .006, .05], [.1, -.2, .3, -.02]]
ORIGIN = [.25, -.125, .9]


@pytest.fixture(autouse=True)
def restore_random_state():
    state = np.random.get_state()
    try:
        np.random.seed(712)
        yield
    finally:
        np.random.set_state(state)


class SyntheticDomain:
    """Only model the native initializer lifecycle, retaining native sampler.sample calls."""

    def __init__(self, path, *, sampler=regions.TableRegionSampler, adjust=None, **options):
        self.options = (path, options)
        self.sampler_class = sampler
        self.adjust = adjust
        self.workspace_offset = list(ORIGIN)
        self.parsed_problem = dict(
            initial_state=[("on", "box", "area"), ("on", "base", "fixture_area"),
                           ("on", "on_stack", "box"), ("on", "on_site", "site"),
                           ("in", "inside", "site")],
            regions=dict(area=dict(target="desk", ranges=deepcopy(RECTANGLES)),
                         fixture_area=dict(target="desk"), site=dict(target="base")),
        )
        self.objects_dict = {name: objects.BoxObject(name=name, size=[.01, .015, .01])
                             for name in ("box", "on_stack", "on_site", "inside")}
        self.fixtures_dict = {"base": objects.BoxObject(name="base", size=[.01]*3, joints=None)}
        self.sim = NS(model=NS(nq=12, get_joint_qpos_addr=lambda k: {"box_joint0": (3, 10)}[k]),
                      data=NS(qpos=np.zeros(12)))
        self.build()

    def build(self):
        rect = np.array(self.parsed_problem["regions"]["area"]["ranges"])
        self.direct = self.sampler_class("box", self.objects_dict["box"], rotation=.2,
                                         reference_pos=list(ORIGIN), x_ranges=rect[:, [0, 2]].tolist(),
                                         y_ranges=rect[:, [1, 3]].tolist())
        self.placement_initializer = samplers.SequentialCompositeSampler("primary")
        self.placement_initializer.append_sampler(self.direct)
        self.conditional_placement_initializer = NS(samplers={"site": NS(ensure_object_boundary_in_range=True)})
        self.conditional_placement_on_objects_initializer = NS(
            samplers={"on_stack": NS(ensure_object_boundary_in_range=True)})
        if self.adjust:
            self.adjust(self)
        self._reset_internal()

    def _reset_internal(self):
        placed = self.placement_initializer.sample()
        if "box" in placed:
            pos, quat, _ = placed["box"]
            self.sim.data.qpos[3:10] = np.r_[pos, quat]

    def reset(self):
        self.build()
        return {"fixture_only": True}


def rows(host):
    return workspace_rows(host, host.sim.data.qpos)


@pytest.mark.parametrize("kind", [regions.TableRegionSampler, regions.Libero100TableRegionSampler])
def test_direct_draws_equal_uniform_reference_without_rng_shift(kind):
    rng = np.random.RandomState(712)
    host = _new_domain(SyntheticDomain, "offline", sampler=kind)
    counts = [0, 0]
    for i in range(256):
        if i:
            host._reset_internal()
        j = rng.randint(2)
        rect = RECTANGLES[j]
        xy = [rng.uniform(rect[k], rect[k + 2]) + ORIGIN[k] for k in (0, 1)]
        row, = rows(host)
        counts[j] += 1
        assert row["range_index"] == j and row["sampled_world_xy"] == xy
        assert row["sampled_local_xy"] == (np.array(xy)-ORIGIN[:2]).tolist()
        assert row["instance"] == "box" and row["qpos_index"] == 3
        assert row["reference_xyz"] == ORIGIN and row["radius_m"] == host.objects_dict["box"].horizontal_radius
        assert row["ranges_xy"] == row["effective_ranges_xy"] == [rect[::2], rect[1::2]]
        assert not row["boundary_inset"] and not row["inverted"]
        assert row["original_boundary_inset"] == (kind is regions.TableRegionSampler)
        assert row["original_inverted"] == (j == 0 and kind is regions.TableRegionSampler)
    assert all(counts) and rng.uniform() == np.random.uniform()
    assert host.parsed_problem["regions"]["area"]["ranges"] == RECTANGLES


def test_constructor_rebuild_endpoints_and_original_evidence():
    with patch.object(np.random, "randint", return_value=0), patch.object(
        np.random, "uniform", side_effect=lambda *, low, high: low
    ):
        host = _new_domain(SyntheticDomain, "offline")
        assert rows(host)[0]["sampled_world_xy"] == [ORIGIN[0]-.005, ORIGIN[1]+.04]
    old = host.direct
    with patch.object(np.random, "randint", return_value=1), patch.object(
        np.random, "uniform", side_effect=lambda *, low, high: high
    ):
        host.build()
        assert rows(host)[0]["sampled_world_xy"] == [ORIGIN[0]+.3, ORIGIN[1]-.02]
    assert host.direct is not old and host.direct.ensure_valid_placement
    assert rows(host)[0]["original_boundary_inset"]
    assert host.conditional_placement_initializer.samplers["site"].ensure_object_boundary_in_range
    assert host.conditional_placement_on_objects_initializer.samplers["on_stack"].ensure_object_boundary_in_range
    assert SyntheticDomain("unmodified").direct.ensure_object_boundary_in_range
    raw = host.sim.data.qpos.copy()
    host.sim.data.qpos[3] += .002
    with pytest.raises(ValueError, match="raw position"):
        rows(host)
    saved = workspace_rows(host, raw)
    saved[0]["sampled_world_xy"][0] = 0.
    assert workspace_rows(host, raw)[0]["sampled_world_xy"][0] == raw[3]


def test_fixture_only_no_direct_rows():
    def fixture_only(h):
        h.parsed_problem["initial_state"].pop(0)
        h.placement_initializer = samplers.SequentialCompositeSampler("fixtures")
        h.fixture = regions.MultiRegionRandomSampler(
            "base", h.fixtures_dict["base"], x_ranges=[[0., 1.]], y_ranges=[[0., 1.]],
            ensure_object_boundary_in_range=True, ensure_valid_placement=False,
        )
        h.placement_initializer.append_sampler(h.fixture)

    host = _new_domain(SyntheticDomain, "offline", adjust=fixture_only)
    assert rows(host) == []
    assert host.fixture.ensure_object_boundary_in_range and not host.fixture.ensure_valid_placement


@pytest.mark.parametrize("fault", ["reverse", "point", "nan", "origin", "mismatch", "collision",
                                    "radius", "joint", "missing", "reference"])
def test_invalid_domain_before_any_draw(fault):
    def bad(h):
        if fault in {"reverse", "point", "nan"}:
            x = {"reverse": .32, "point": .3, "nan": np.nan}[fault]
            h.parsed_problem["regions"]["area"]["ranges"][1][0] = x
            h.direct.x_ranges[1][0] = x
        if fault == "origin":
            h.direct.reference_pos[0] += .1
        if fault == "mismatch":
            h.direct.y_ranges[1][1] += .02
        if fault == "collision":
            h.direct.ensure_valid_placement = False
        if fault == "radius":
            h.objects_dict["box"] = NS(name="box", horizontal_radius=-.01, joints=["box_joint0"])
            h.direct.mujoco_objects = [h.objects_dict["box"]]
        if fault == "joint":
            h.sim.model.get_joint_qpos_addr = lambda _: 3
        if fault == "missing":
            h.placement_initializer = samplers.SequentialCompositeSampler("empty")
        if fault == "reference":
            h.placement_initializer.sample_args["box"] = dict(reference="base")

    with (
        patch.object(np.random, "randint", side_effect=AssertionError("late validation")),
        pytest.raises(ValueError, match="workspace"),
    ):
        _new_domain(SyntheticDomain, "offline", adjust=bad)


def test_native_collision_rejection_is_unchanged():
    def add_obstacle(h):
        fixture = regions.MultiRegionRandomSampler(
            "base", h.fixtures_dict["base"], x_ranges=[[0., 0.]], y_ranges=[[.045, .045]],
            reference_pos=list(ORIGIN), rotation=.2, z_offset=.01,
            ensure_object_boundary_in_range=False, ensure_valid_placement=False)
        h.placement_initializer = samplers.SequentialCompositeSampler("collision")
        h.placement_initializer.append_sampler(fixture)
        h.placement_initializer.append_sampler(h.direct)

    with patch.object(np.random, "randint", side_effect=[0, 0, 1]) as choose:
        host = _new_domain(SyntheticDomain, "offline", adjust=add_obstacle)
    assert choose.call_count == 3 and rows(host)[0]["range_index"] == 1


def test_adapter_defaults_and_exception_delivery(monkeypatch):
    from libero.envs import env_wrapper

    with pytest.raises(ValueError, match="seeded"):
        CenterWorkspaceAdapter(init_mode="saved")
    with pytest.raises(ValueError, match="factory"):
        CenterWorkspaceAdapter(init_mode="seeded", env_factory=object())
    adapter = CenterWorkspaceAdapter(init_mode="seeded", registry=object())
    assert adapter._settle.__func__ is SeededClearanceAdapter._settle
    info = dict(problem_name="fake", language_instruction="offline", domain_name="synthetic")
    monkeypatch.setattr(env_wrapper.BDDLUtils, "get_problem_info", lambda _: info)
    monkeypatch.setattr(env_wrapper.suite, "load_controller_config", lambda default_controller: default_controller)
    monkeypatch.setitem(env_wrapper.TASK_MAPPING, "fake", SyntheticDomain)
    args = dict(bddl_file_name=__file__, controller="JOINT_POSITION", camera_names=["fake"], horizon=28)
    ordinary = env_wrapper.OffScreenRenderEnv(**args)
    modified = adapter._env_factory(**args)
    assert modified.env.options == ordinary.env.options
    assert ordinary.env.direct.ensure_object_boundary_in_range
    assert modified.language_instruction == "offline" and modified.reset() == {"fixture_only": True}
    assert not modified.env.direct.ensure_object_boundary_in_range
    modified.env.adjust = lambda host: setattr(host.direct, "ensure_valid_placement", False)
    with pytest.raises(ValueError, match="collision"):
        modified.reset()


@pytest.mark.parametrize("problem", sorted(regions.REGION_SAMPLERS))
def test_native_dispatch_including_site_stack_and_fixture(problem):
    from libero.envs.bddl_base_domain import BDDLBaseDomain

    def dispatch(h):
        surface, = regions.REGION_SAMPLERS[problem]
        h.parsed_problem.update(problem_name=problem, objects={"cube": list(h.objects_dict)},
                                fixtures={surface: ["desk"], "support": ["base"]})
        h.parsed_problem["regions"]["area"].update(yaw_rotation=0.)
        h.parsed_problem["regions"]["fixture_area"].update(
            target="desk", ranges=[[.6, .6, .61, .61]], yaw_rotation=0.)
        h.parsed_problem["regions"]["site"].update(ranges=[[0., 0., .1, .1]], yaw_rotation=0.)
        h.object_sites_dict = dict(site=NS(size=[.1, .1, .1]))
        h.z_offset = .01
        h.is_fixture = lambda name: name in h.fixtures_dict
        for obj in h.objects_dict.values():
            obj.rotation = .2
            obj.rotation_axis = "z"
        h._add_placement_initializer = lambda: BDDLBaseDomain._add_placement_initializer(h)
        BDDLBaseDomain._setup_placement_initializer(h, None)

    h = _new_domain(SyntheticDomain, "offline", adjust=dispatch)
    row, = rows(h)
    kind, = regions.REGION_SAMPLERS[problem].values()
    assert row["sampler"] == kind.__name__
    assert row["original_boundary_inset"] == (kind is regions.TableRegionSampler)
    assert not h.placement_initializer.samplers["box"].ensure_object_boundary_in_range
    fixture = h.placement_initializer.samplers["base_sampler"]
    assert not fixture.ensure_valid_placement and not fixture.ensure_object_boundary_in_range
    assert all(s.ensure_object_boundary_in_range for s in h.conditional_placement_initializer.samplers.values())
    stack, = h.conditional_placement_on_objects_initializer.samplers.values()
    assert not stack.ensure_object_boundary_in_range and not stack.ensure_valid_placement


def test_bad_draw_rejected_before_placement():
    with (
        patch.object(np.random, "uniform", side_effect=lambda *, low, high: high + .1),
        pytest.raises(ValueError, match="outside selected"),
    ):
        _new_domain(SyntheticDomain, "offline")


def test_missing_sample_index():
    def invalidate(h):
        original = h.direct.sample

        def sampler(**kwargs):
            placed = original(**kwargs)
            h.direct.idx = None
            return placed

        h.direct.sample = sampler

    with pytest.raises(ValueError, match="invalid workspace selection"):
        _new_domain(SyntheticDomain, "offline", adjust=invalidate)
