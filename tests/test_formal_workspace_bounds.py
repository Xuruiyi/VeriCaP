"""Independent direct-workspace sampling checks, no simulator or sealed data."""

import numpy as np
import pytest
from vericap_stage5_preflight import _verify_workspace
from vericap_workspace_bounds import expand_center_regions, verify_regions

SOURCE = """(define (problem LIBERO_Tabletop_Manipulation)
(:regions (tray (:target main_table) (:ranges ((0.0415 -0.03 0.0615 -0.01)))))
(:fixtures
main_table - table
)
(:objects
a - mug
)
(:init (On a main_table_tray))
(:goal (And (On a plate_1))))"""


def spec():
    return dict(a=dict(region="tray", target="main_table", sampler="TableRegionSampler",
                       reference_xyz=[-.2, .1, .9], radius_m=.025, boundary_inset=True,
                       center_xy=[[.0415, .0615], [-.03, -.01]]))


def evidence(x=.055):
    point = [x-.2, .08]
    row = dict(instance="a", sampler="TableRegionSampler", qpos_index=9, range_index=0,
               radius_m=.025, boundary_inset=True, reference_xyz=[-.2, .1, .9],
               ranges_xy=[[.0165, .0865], [-.055, .015]], sampled_world_xy=point,
               sampled_local_xy=[x, -.02], effective_ranges_xy=spec()["a"]["center_xy"], inverted=False)
    return dict(workspace_sampling=[row], panel_references=dict(positions=[dict(instance="a", qpos_index=9)]),
                state=dict(placement=dict(sampled_qpos=[0.]*9+point+[0.]*5), qpos=[0.]*16))


def test_round_trip_and_raw_origin():
    text = expand_center_regions(SOURCE, spec())
    assert "(0.0165 -0.055 0.0865 0.015)" in text
    verify_regions(text, spec(), evidence())
    verify_regions(text, spec(), evidence(.061501))
    for bad in (.061503, .041497):
        with pytest.raises(ValueError, match="outside"):
            verify_regions(text, spec(), evidence(bad))
    with pytest.raises(ValueError):
        verify_regions(SOURCE, spec())
    with pytest.raises(ValueError):
        expand_center_regions(text, spec())


def test_direct_workspace_preflight_and_reopen(tmp_path):
    row = {"variant_v5": {"bddl_relpath": "scene.bddl"}}
    plan = {"stage": "5-selection", "workspace_specs": spec()}
    scene = tmp_path / "scene.bddl"
    assert _verify_workspace(tmp_path, {}, row) is None
    scene.write_text(SOURCE)
    with pytest.raises(ValueError, match="geometry"):
        _verify_workspace(tmp_path, plan, row)
    scene.write_text(expand_center_regions(SOURCE, spec()))
    assert _verify_workspace(tmp_path, plan, row) == scene.read_text()
    _verify_workspace(tmp_path, plan, row, evidence())
    with pytest.raises(ValueError, match="outside"):
        _verify_workspace(tmp_path, plan, row, evidence(.075))
    with pytest.raises(ValueError, match="panel"):
        _verify_workspace(tmp_path, dict(plan, stage="other"), row)


@pytest.mark.parametrize("field,value", [
    ("radius_m", .03), ("range_index", 1), ("inverted", True),
    ("qpos_index", 10), ("sampler", "relative"), ("instance", "b"),
    ("boundary_inset", False), ("reference_xyz", [0, 0, .9]), ("sampled_local_xy", [.053, -.02]),
    ("sampled_world_xy", [0, .1]), ("effective_ranges_xy", [[.0665, .0365], [-.005, -.035]]),
    ("ranges_xy", [[.0415, .0615], [-.03, -.01]]),
])
def test_reject_changed_runtime(field, value):
    record = evidence()
    record["workspace_sampling"][0][field] = value
    with pytest.raises(ValueError):
        verify_regions(expand_center_regions(SOURCE, spec()), spec(), record)


def test_no_inset_and_non_workspace_exclusions():
    specs = spec()
    specs["a"]["boundary_inset"] = False
    rec = evidence()
    rec["workspace_sampling"][0].update(boundary_inset=False, ranges_xy=specs["a"]["center_xy"])
    verify_regions(SOURCE, specs, rec)
    for bad in [SOURCE.replace("main_table_tray", "object_site"),
                SOURCE.replace("-0.01)", "-0.01) (0 0 1 1)"),
                SOURCE.replace("On a main_table", "In a main_table")]:
        with pytest.raises(ValueError):
            verify_regions(bad, specs)
    rec["state"]["placement"]["sampled_qpos"][9] = np.nan
    with pytest.raises(ValueError):
        verify_regions(SOURCE, specs, rec)


@pytest.mark.parametrize("field", ["workspace_sampling", "panel_references"])
def test_empty_inventory(field):
    rec = evidence()
    rec[field] = [] if field == "workspace_sampling" else {"positions": []}
    with pytest.raises(ValueError):
        verify_regions(expand_center_regions(SOURCE, spec()), spec(), rec)


def test_no_empty_or_reversed_center_intervals():
    for right in (.0415, .041, np.nan):
        specs = spec()
        specs["a"]["center_xy"][0][1] = right
        with pytest.raises(ValueError):
            expand_center_regions(SOURCE, specs)
