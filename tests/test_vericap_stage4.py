"""Regressions for the shared contact primitive and paired score interval."""

from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from cap_harness.api import CapApi
from cap_harness.artifacts import RunRecorder
from cap_harness.contracts import CameraObservation, PointCloud, Pose, Segmentation, SegmentationSet
from cap_harness.validation.evaluators.vericap_contact import ContactAudit
from cap_harness.vericap.evidence import visible_surface_fraction
from cap_harness.vericap.primitives import PrimitiveSession, held_bounds
from cap_harness.vericap.release import Manifest


def box(low, high):
    points = np.stack(np.meshgrid(*(np.linspace(a, b, 8) for a, b in zip(low, high)), indexing="ij"), axis=-1)
    return PointCloud(points.reshape(-1, 3), frame="robot_base")


@pytest.fixture
def session():
    home = Pose((.25, 0., .40), (0., 1., 0., 0.), "robot_base")
    return SimpleNamespace(
        home=home, wrist=lambda: home,
        across=lambda xy: PrimitiveSession.across(SimpleNamespace(home=home), xy),
        poses=lambda points, orientation: tuple(Pose(point, orientation, home.frame) for point in points),
    )


@pytest.mark.parametrize("relation", ("on", "in", "shelf", "under", "front_of", "right_of"))
def test_receiving_relation_accepts_supported_load_and_rejects_wrong_side_or_rim(session, relation):
    source = box((.48, -.21, 0), (.53, -.16, .037))
    receiver = box((.55, -.20, 0), (.75, -.04, .12))
    region = PrimitiveSession.target(session, relation, receiver, source)
    if relation == "front_of":
        assert region.center[0] > region.high[0]
    elif relation == "right_of":
        assert region.center[1] > region.high[1]
    elif relation == "on":
        assert region.center[2] == pytest.approx(.12)
    else:
        assert region.center[2] < .04
    if relation in {"shelf", "under"}:
        assert region.entry[1] > 0 and region.entry[0] == 0
    load = box(region.center + (-.018, -.018, 0.), region.center + (.018, .018, .038))
    wrong = box(region.center + (-.27, -.27, .08), region.center + (-.23, -.23, .12))
    assert region.witness(relation, load) is True
    assert region.witness(relation, wrong) is False
    assert region.witness(relation, None) is None
    if relation in {"shelf", "under", "in"}:
        rim = box((*region.center[:2] - .018, .12), (*region.center[:2] + .018, .15))
        assert region.witness(relation, rim) is False


@pytest.mark.parametrize("mode", ("top", "rim", "side", "edge", "handle"))
def test_contact_routes_construct_distinct_grasps(session, mode):
    source = box((.45, -.06, 0.), (.51, -.02, .09))
    handle = box((.47, .02, .02), (.49, .11, .045))
    path, *_ = PrimitiveSession.routes(session, mode, source, handle)
    assert path[-1].position[2] > path[-2].position[2] + .08
    if mode == "side":
        assert len(path) == 5
        assert path[0].quaternion_wxyz @ path[-2].quaternion_wxyz < .98
        assert path[1].position[2] > path[2].position[2] > path[-2].position[2]
    elif mode == "handle":
        assert path[-2].position[1] > 0
        assert PrimitiveSession.routes(session, mode, source, None) == ()


def test_rgbd_protection_distinguishes_still_visible_shifted_and_occluded():
    rgb = np.full((16, 16, 3), 80, dtype=np.uint8)
    intrinsics = np.array(((100., 0., 8.), (0., 100., 8.), (0., 0., 1.)))
    pose = Pose((0., 0., 0.), (1., 0., 0., 0.), "robot_base")
    x, y = np.meshgrid(np.arange(2, 14), np.arange(2, 14))
    cloud = PointCloud(np.column_stack(((x.ravel() - 8) / 100, (y.ravel() - 8) / 100, np.ones(x.size))),
                       frame="robot_base", colors=np.full((x.size, 3), 80))
    for depth, expected in ((1., (1., 1.)), (1.15, (0., 1.)), (.85, (0., 0.))):
        camera = CameraObservation(rgb, np.full((16, 16), depth), intrinsics, "camera/test", pose)
        assert visible_surface_fraction(cloud, camera) == expected
    assert visible_surface_fraction(cloud, camera, exclude_near=(0, 0, .85)) == (0., 0.)


def test_tango_uses_observed_disagreement_and_has_nonzero_zero_flip_interval(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from vericap_stage3_report import tango_interval

    assert tango_interval(0, 1, 96) == pytest.approx((-.056666, .028460), abs=1e-6)
    assert tango_interval(0, 0, 36) == pytest.approx((-.096419, .096419), abs=1e-6)
    assert tango_interval(8, 0, 8) == pytest.approx((.351185, 1.), abs=1e-6)


def test_deferred_camera_rendering_is_an_explicit_libero_option():
    fields = {"version": "camera-pair", "scope": "libero-pro:libero_90:55", "execution_profile": "stage4"}
    assert Manifest(**fields).defer_images is False
    assert Manifest(**fields, defer_images=True).defer_images is True
    with pytest.raises(ValueError, match="invalid VeriCaP manifest"):
        Manifest(**(fields | {"scope": "robosuite:cube_stack:0"}), defer_images=True)


def test_slim_control_steps_only_render_when_snapshot_is_due():
    captured = []
    rec = SimpleNamespace(slim_eval=True, step_video=True, capture_videos=False,
                          _last_window_step=0, _record_step=lambda *_: None)
    for tick in range(1, 11):
        rec.step_count = tick - 1
        if RunRecorder.control_frame_due(rec):
            captured.append(tick)
    assert captured == [10]


def test_text_cache_requires_same_camera_pixels_and_tick():
    calls = []

    def segment(_frame, text):
        calls.append(text)
        mask = Segmentation(mask=np.ones((5, 5), dtype=bool), score=.9, frame="camera/test",
                            label=text, camera_name="test")
        return SegmentationSet(ok=True, segmentations=(mask,))

    api = CapApi(SimpleNamespace(), segmentation_provider=SimpleNamespace(segment_text=segment),
                 home_joint_positions=np.zeros(7), cache_text_results=True)
    for tick, value in ((1., 4), (1., 4), (1., 5), (2., 5)):
        frame = SimpleNamespace(timestamp_s=tick, rgb=np.full((5, 5, 3), value))
        result = api._segment_text("test", "can", SimpleNamespace(cameras={"test": frame}))
        assert result.ok
    assert calls == ["can", "can", "can"]


def test_held_bounds_rejects_background_plane_without_filtering_global_geometry():
    load = box((.49, -.02, .12), (.53, .02, .20))
    table = box((.47, -.03, -.01), (.54, .03, 0.))
    sample = PointCloud(np.vstack((load.points, table.points)), frame=load.frame)
    measured = held_bounds(sample, np.array((.51, 0, .16)), np.array((.04, .04, .08)))
    assert measured[0][2] == pytest.approx(.12)
    assert held_bounds(table, np.array((.51, 0, .16)), np.array((.04, .04, .08))) is None


def test_required_contact_checks_ignore_omitted_program_protection_and_release(monkeypatch):
    poses = {"keeper": np.eye(4)}
    monkeypatch.setattr(ContactAudit, "pose", lambda self, role: poses[role].copy())
    state = SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(2))))
    adapter = SimpleNamespace(native_env=SimpleNamespace(env=state), _base_from_world=lambda: np.eye(4),
                              check_success=lambda: True)
    declaration = {"bindings": {"load": "load", "keeper": "keeper"},
                   "required": {"released": ["load"], "preserve_position": ["keeper"]}}
    audit = ContactAudit(adapter, declaration, open_program=True)
    audit.released = lambda label: label == "load"
    for tick in range(1, 4):
        audit.after_step(tick)
    assert audit.report()["protocol_success"] is True
    audit.mark("preserve_end:keeper", 3)
    poses["keeper"][0, 3] = .05
    audit.after_step(4)
    assert audit.report()["episode_protected"] is False
    assert audit.report()["protocol_success"] is False
    managed = ContactAudit(adapter, declaration)
    managed.released = audit.released
    for tick in range(1, 4):
        managed.after_step(tick)
    assert managed.report()["released_at_settlement_and_final"] == {"load": False}


def test_short_gate_needs_distinct_physical_layouts_and_both_protection_classes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import vericap_stage4_gate as gate

    specs = gate.specification("gate")
    contacts = {family.lineage: family.contacts for family, _, _ in specs}
    completed = {f"{family.lineage}:{arm}": {"runs": [f"{family.lineage}/{arm}/{seed}" for seed in seeds]}
                 for family, arm, seeds in specs}
    monkeypatch.setattr(gate, "read_json", lambda path: {"seed": int(path.parent.name)})

    def receipt(path, *, duplicate=False):
        lineage, arm, seed = path.parts
        terminal = (lineage, arm, seed) != (specs[0][0].lineage, "A", "451")
        return {"layout": [0 if duplicate else int(seed)], "decision_layout": [0], "native_prefix": [],
                "mode": contacts[lineage][arm == "force_second"], "protocol": terminal, "online": terminal}

    monkeypatch.setattr(gate, "data", receipt)
    probes = ({"protected": True, "online_protected": True}, {"protected": False, "online_protected": False})
    assert gate.summary(specs, completed)["short_gate_passed"] is False
    assert gate.summary(specs, completed, probes)["short_gate_passed"] is True
    monkeypatch.setattr(gate, "data", lambda path: receipt(path, duplicate=True))
    assert gate.summary(specs, completed, probes)["short_gate_passed"] is False
