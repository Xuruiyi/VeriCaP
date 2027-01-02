"""In-memory single-scene drawing fixtures. No engine, real task or policy."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
from multiprocessing import get_context
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

from cap_harness.external import drawing, worker
from cap_harness.external.replay import read_new, write_new

POINTS = [[0., 0.], [.016, 0.], [.016, .016]]
PATH = [[0., 0., 0.], [.004, 0., 0.], [.008, 0., 0.], [.012, 0., 0.],
        [.016, 0., 0.], [.016, .008, 0.], [.016, .016, 0.]]
CLOSED = [*PATH, [.008, .008, 0.], [0., 0., 0.]]


@dataclass(frozen=True)
class Slot:
    task: str = "DrawSVG-v1"
    seed: int = 0
    saved_index: int = 0
    panel: str = "synthetic"
    engine: str = "maniskill3"
    width: int = 3
    height: int = 2
    frequency: int = 20
    max_steps: int = 12

    def validate(self, config):
        assert config == {"synthetic": True}


TRIANGLE = Slot(task="DrawTriangle-v1")


class Tensor(np.ndarray):
    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def tensor(value):
    return np.array([value]).view(Tensor)


class Body:
    def __init__(self, matrix):
        self.matrix = matrix
        self.entity = NS(pose=NS(to_transformation_matrix=lambda: self.matrix))


class Fixture:
    engine = "maniskill3"
    segments = ()
    physx = True

    def __init__(self, slot, flags, restore=None):
        self.configuration = asdict(slot)
        self.flags = flags
        self.restore = restore
        self.steps = 0
        self.xyz = np.array([0., 0., .01])
        self.env = NS(control_freq=20, _sim_steps_per_control=5, num_envs=1, gpu_sim_enabled=False,
                      elapsed_steps=np.array(0), _after_simulation_step=lambda: None, get_obs=self.raw,
                      scene=NS(px=NS(timestep=.01), step=self.advance, get_contacts=self.contacts),
                      points=tensor(POINTS), triangles=tensor(POINTS))
        self.bind_bodies()

    def bind_bodies(self):
        self.hand = Body(np.diag([1., -1., -1., 1.]))
        self.board = Body(np.eye(4))
        self.board.matrix[2, 3] = -.01
        self.shape = NS(half_size=[.10, .10, .01], local_pose=Body(np.eye(4)).entity.pose)
        self.board.get_collision_shapes = lambda: [self.shape]
        self.env.canvas = NS(_bodies=[self.board])
        self.update_robot()

    def capture(self, folder):
        write_new(folder / "configuration.json", dict(configuration=self.configuration))

    def reset_from(self, folder, tolerance):
        if self.restore:
            self.restore(self)
        return 0., 0.

    def action(self, goal):
        return np.array(goal, dtype=float)

    def state(self):
        return self.xyz.copy()

    def raw(self):
        return dict(sensor_data={"main": dict(rgb=tensor(np.zeros((2, 3, 3), dtype=np.uint8)),
                                              depth=tensor(np.ones((2, 3, 1))), target="private")},
                    sensor_param={"main": dict(intrinsic_cv=tensor(np.eye(3)), extrinsic_cv=tensor(np.eye(4)))},
                    success=True, judge="private", slot=self.configuration, points=self.env.points)

    def step(self, goal):
        for point in np.linspace(self.xyz, goal, 6)[1:]:
            self.next_point = point
            self.env.scene.step()
            self.env._after_simulation_step()
        self.steps += 1
        self.env.elapsed_steps += 1
        flag = self.flags(self.steps)
        return self.raw(), {} if flag is None else dict(success=tensor(flag))

    def advance(self):
        self.xyz = self.next_point
        self.update_robot()

    def update_robot(self):
        self.hand.matrix[:3, 3] = self.xyz + [0., 0., .15]
        pose = self.hand.matrix.copy()
        pose[:3, 3] = self.xyz
        xyz = tensor(self.xyz)
        robot = NS(links_map={"panda_hand": NS(_bodies=[self.hand])},
                   get_qpos=lambda: xyz, get_qvel=lambda: tensor([0., 0., 0.]))
        tcp = NS(pose=NS(p=xyz, to_transformation_matrix=lambda: tensor(pose)))
        arm = NS(config=NS(use_delta=False, normalize_action=False), qpos=xyz)
        controller = NS(action_mapping={"arm": (0, 3)}, controllers={"arm": arm})
        self.env.agent = NS(robot=robot, tcp=tcp, controller=controller, control_mode="pd_joint_pos")

    def contacts(self):
        if self.xyz[2] > 0.:
            return []
        point = NS(position=self.xyz, normal=np.array([0., 0., 1.]), impulse=np.array([0., 0., .002]))
        return [NS(bodies=(self.hand, self.board), points=[point])]


@contextmanager
def scene(folder, sim):
    @contextmanager
    def factory(slot, config):
        slot.validate(config)
        yield sim, ("main",), sim.raw()

    with patch.object(worker, "open_slot", factory), patch.object(worker, "CONFIG", folder / "cfg.json"):
        yield


def record(folder):
    write_new(folder / "cfg.json", dict(synthetic=True))
    interrupted = [*PATH[:2], [.008, 0., .008], *PATH[3:]]
    for name, slot, path, flags in (
        ("trace", Slot(), PATH, lambda i: i == 1),
        ("gap", Slot(), interrupted, lambda _: False),
        ("missing", Slot(), PATH, lambda i: None if i == 1 else True),
        ("hold", Slot(), PATH, lambda i: i == 17),
        ("partial", TRIANGLE, PATH, lambda _: True),
        ("triangle", TRIANGLE, CLOSED, lambda _: False),
        ("reverse", TRIANGLE, CLOSED[::-1], lambda _: True),
    ):
        root = folder / name
        root.mkdir()
        with scene(folder, Fixture(slot, flags)):
            worker.capture_initial(slot, root / "saved")
        with scene(folder, Fixture(slot, flags)):
            worker.verify_initial(slot, root / "saved")
        incoming = iter(path)

        def exchange(packet, commands=incoming):
            assert set(packet) == {"cameras", "robot"}
            assert set(packet["cameras"]["main"]) == {
                "rgb", "depth_m", "world_from_camera", "intrinsics", "timestamp_s"}
            assert set(packet["robot"][0]) == {"joints", "velocities", "tcp"}
            assert "private" not in repr(packet)
            return next(commands, None)

        with scene(folder, Fixture(slot, flags)):
            worker.run_controls(slot, root / "saved", root / "native", exchange, lambda p: p[0]["joints"])


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    folder = tmp_path_factory.mktemp("drawing")
    child = get_context("spawn").Process(target=record, args=(folder,))
    child.start()
    child.join()
    assert child.exitcode == 0
    return folder


def run(folder, output, scene_sim, name="trace"):
    root = folder / name
    slot = Slot(**scene_sim.configuration)
    with scene(folder, scene_sim):
        return worker.replay_registered(slot, root / "saved", root / "native", output)


@pytest.mark.parametrize("change", ["path", "width", "height", "depth"])
def test_rebind_before_first_action(evidence, tmp_path, change):
    def restore(sim):
        if change == "path":
            sim.env.points[0, 2, 1] = .046
        else:
            sim.shape.half_size[["width", "height", "depth"].index(change)] *= .5

    sim = Fixture(Slot(), lambda _: False, restore)
    with pytest.raises(ValueError, match="target changed"):
        run(evidence, tmp_path / "out", sim)
    assert sim.steps == 0


def test_fresh_bodies_and_independent_flags(evidence, tmp_path):
    sim = Fixture(Slot(), lambda _: False, Fixture.bind_bodies)
    out = tmp_path / "out"
    result = run(evidence, out, sim)
    assert result["physical"] and result["ticks"] == 85
    rows = (evidence / "trace/native/returned.jsonl").read_text().splitlines()
    assert [json.loads(row)["native_success"] for row in rows] == [True] + [False] * 16
    assert result["native_first_hit"] == 1 and result["replay_native_first_hit"] is None
    assert result["native"] == [True] + [False] * 16 and result["replay_native"] == [False] * 17
    proof = read_new(out / "physical.json")
    assert proof["replay"]["pid"] != proof["replay"]["native_pid"]
    assert proof["strict_pass"] is None


@pytest.mark.parametrize(("name", "physical", "first"), [("gap", False, None), ("hold", True, 17),
                                                         ("missing", True, None)])
def test_status_including_settlement(evidence, tmp_path, name, physical, first):
    result = run(evidence, tmp_path / "out", Fixture(Slot(), lambda _: True), name)
    assert result["physical"] is physical
    assert result["native_first_hit"] == first
    assert result["replay_native_first_hit"] == 1
    if name == "missing":
        assert result["native"] == [None] + [True] * 16


@pytest.mark.parametrize(("name", "expected"), [("partial", False), ("triangle", True), ("reverse", False)])
def test_all_three_edges_required_in_order(evidence, tmp_path, name, expected):
    result = run(evidence, tmp_path / "out", Fixture(TRIANGLE, lambda _: False), name)
    assert result["physical"] is expected
    assert read_new(evidence / name / "saved/initial.json")["private_target"]["outline"] == [*POINTS, POINTS[0]]


def test_triangle_representation():
    sim = Fixture(TRIANGLE, lambda _: False)
    sim.env.triangles = tensor([*POINTS, POINTS[0]])
    target, _ = drawing.bind_target(sim.env, sim.configuration)
    assert target["outline"] == [*POINTS, POINTS[0]]
    for bad in ([*POINTS, POINTS[1]], [*POINTS, POINTS[0], POINTS[1]], [[0., 0.], [.01, 0.], [.02, 0.]]):
        sim.env.triangles = tensor(bad)
        with pytest.raises(ValueError, match="triangle"):
            drawing.bind_target(sim.env, sim.configuration)


def test_old_fields_are_unverified(evidence, tmp_path):
    from shutil import copytree

    root = tmp_path / "trace"
    copytree(evidence / "trace", root)
    write_new(tmp_path / "cfg.json", dict(synthetic=True))
    original = root / "native/returned.jsonl"
    receipts = [json.loads(r) for r in original.read_text().splitlines()]
    for row in receipts:
        row.pop("native_success")
    original.write_text("".join(json.dumps(r) + "\n" for r in receipts))
    result = run(tmp_path, tmp_path / "out", Fixture(Slot(), lambda _: True))
    assert result["native"] == [None] * 17 and result["native_first_hit"] is None
    assert result["replay_native_first_hit"] == 1 and result["physical"]
    initial = root / "saved/initial.json"
    metadata = read_new(initial)
    target = metadata["private_target"]
    target["half_z"] = target.pop("half_size")[2]
    target.pop("points")
    initial.write_text(json.dumps(metadata))
    sim = Fixture(Slot(), lambda _: True)
    with pytest.raises(ValueError, match="unverified drawing geometry"):
        run(tmp_path, tmp_path / "old", sim)
    assert sim.steps == 0


def test_changed_hold_rejected(evidence, tmp_path):
    from shutil import copytree

    root = tmp_path / "trace"
    copytree(evidence / "trace", root)
    write_new(tmp_path / "cfg.json", dict(synthetic=True))
    for key in ("issued", "returned"):
        original = root / "native" / (key + ".jsonl")
        receipts = [json.loads(r) for r in original.read_text().splitlines()]
        receipts[-1]["action"][0] += .001
        original.write_text("".join(json.dumps(r) + "\n" for r in receipts))
    with pytest.raises(ValueError, match="settlement drift"):
        run(tmp_path, tmp_path / "out", Fixture(Slot(), lambda _: True))


@pytest.mark.parametrize(("indices", "valid"), [([0, 0, 0, 0], False), ([0, 1, 2], False),
                                               ([0, 2, 1, 0], False), ([0, 1, 2, 0], True)])
def test_small_triangle_needs_actual_motion(indices, valid):
    sim = Fixture(TRIANGLE, lambda _: None)
    vertices = [[0., 0., 0.], [.006, 0., 0.], [.006, .006, 0.]]
    sim.env.triangles = tensor(vertices)
    target, read = drawing.bind_target(sim.env, sim.configuration)
    frames = []
    for i, vertex in enumerate(indices + [indices[-1]] * 10, 1):
        _, samples = drawing.sample_step(sim.env, i, lambda v=vertex: sim.step(vertices[v]), read)
        frames.append(samples)
    assert drawing.assess(target, frames, len(indices))["physical"] is valid


def sampled_triangle():
    sim = Fixture(TRIANGLE, lambda _: None)
    vertices = np.array([[-.04, -.02, .02], [0., -.02, .02], [.025, .03, .02]])
    sim.env.vertices = tensor(vertices)
    t = np.linspace(0., 1., 52, dtype=np.float32)[:-1, None]
    xy = vertices[:, :2]
    sim.env.triangles = tensor(np.vstack([(1-t)*xy[i] + t*xy[(i+1)%3] for i in range(3)]))
    return sim


@pytest.mark.parametrize("change", ("none", "short", "swap", "closed", "missing", "conflict"))
def test_actual_shape(change):
    sim = sampled_triangle()
    env = sim.env
    if change == "none":
        target, _ = drawing.bind_target(env, sim.configuration)
        assert len(target["points"]) == 153
        assert target["outline"][0] == target["outline"][-1]
        assert len(target["vertices"]) == 3
        return
    if change == "short":
        env.triangles = env.triangles[:, :-1]
    if change == "swap":
        env.triangles[0, [36, 80]] = env.triangles[0, [80, 36]]
    if change == "closed":
        env.triangles[0, -1] = env.triangles[0, 0]
    if change == "missing":
        del env.vertices
    if change == "conflict":
        env.vertices[0, 0, 0] += .002
    with pytest.raises(ValueError, match="sampled"):
        drawing.bind_target(env, sim.configuration)


def test_sampled_target_rejects_inconsistent_closure():
    sim = sampled_triangle()
    sim.env.triangles[0, 101, 0] += .0001
    with pytest.raises(ValueError, match="sampled"):
        drawing.bind_target(sim.env, sim.configuration)


def test_discontinuous_svg_cannot_be_scored_as_one_stroke():
    sim = Fixture(Slot(), lambda _: None)
    sim.env.continuous = False
    with pytest.raises(ValueError, match="multiple strokes"):
        drawing.bind_target(sim.env, sim.configuration)
