"""External worker API for a host-authorized saved slot. Keep native objects evaluator-side."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import random
from unittest.mock import patch

import numpy as np

from .obligations import SETTLE
from .registration import INDICES, external_rows, mani_assets
from .replay import ExternalSim

KITCHEN_CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")


@dataclass(frozen=True)
class ExternalSlot:
    panel: str
    source: str
    task: str
    saved_index: int
    seed: int
    width: int
    height: int
    frequency: int
    max_steps: int

    @property
    def engine(self):
        return self.source.split("/")[0]

    def validate(self, config):
        if (self.panel, self.source, self.task) not in external_rows(config):
            raise ValueError("unregistered panel, platform or task")
        if type(self.saved_index) is not int or self.saved_index not in INDICES:
            raise ValueError("saved index outside registration")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("invalid evaluator seed")
        if any(type(n) is not int or n <= 0 for n in (self.width, self.height, self.frequency, self.max_steps)):
            raise ValueError("invalid camera, timebase or horizon")
        if self.engine == "robosuite" and self.max_steps != 2000:
            raise ValueError("changed Robosuite horizon")
        dot_slots = {"DrawTriangle-v1": 300, "DrawSVG-v1": 500}.get(self.task)
        if dot_slots is not None and self.max_steps + SETTLE > dot_slots:
            raise ValueError("drawing horizon leaves no room for settlement")
        return self


@contextmanager
def isolated_robot_rng(seed):
    """Keep the legacy placement stream independent of the robot's DOF, even at zero noise.

    Called in the dedicated single-environment evaluator process, across construction and reset.
    """
    from robosuite.robots.robot import Robot

    original = Robot.reset
    motor_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])
    motor = np.random.RandomState(motor_seed)
    python_motor = random.Random(motor_seed)

    def reset(robot, *args, **kwargs):
        external = np.random.get_state(), random.getstate()
        np.random.set_state(motor.get_state())
        random.setstate(python_motor.getstate())
        try:
            return original(robot, *args, **kwargs)
        finally:
            motor.set_state(np.random.get_state())
            python_motor.setstate(random.getstate())
            np.random.set_state(external[0])
            random.setstate(external[1])

    with patch.object(Robot, "reset", reset):
        yield


def _robosuite(slot):
    from cap_harness.robosuite.adapter import RobosuiteAdapter
    from cap_harness.robosuite.registry import RobosuiteTaskRegistry

    reg = RobosuiteTaskRegistry.formal(slot.source.partition("/")[2] or "Panda")
    meta = reg.resolve_environment(slot.task)
    adapter = RobosuiteAdapter(registry=reg, control_frequency=slot.frequency,
                               camera_height=slot.height, camera_width=slot.width, horizon=slot.max_steps + 11)
    env = adapter._make_environment(meta)
    return env, meta.camera_names


def _kitchen(slot):
    from robocasa.utils.env_utils import create_env

    env = create_env(slot.task, robots="PandaOmron", split="target", seed=slot.seed,
                     camera_names=list(KITCHEN_CAMERAS), camera_depths=True,
                     camera_widths=slot.width, camera_heights=slot.height,
                     horizon=slot.max_steps + 11, control_freq=slot.frequency)
    return env, KITCHEN_CAMERAS


def _maniskill(slot):
    import mani_skill.envs  # noqa: F401
    from mani_skill.utils.registration import make

    missing = mani_assets(slot.task)["missing"]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} required assets for {slot.task}")
    # No automatic download or Gym wrapper truncation. The host enforces the registered horizon.
    env = make(slot.task, num_envs=1, obs_mode="rgbd", sim_backend="physx_cpu",
               render_backend="sapien_cuda", control_mode="pd_joint_pos",
               sensor_configs=dict(width=slot.width, height=slot.height))
    return env, ()


@contextmanager
def open_slot(slot, config):
    """Instantiate only after the caller has verified its stage, signature and sample authority."""
    slot.validate(config)
    random.seed(slot.seed)
    np.random.seed(slot.seed)
    factory = {"robosuite": _robosuite, "robocasa365": _kitchen, "maniskill3": _maniskill}[slot.engine]
    if slot.engine == "robosuite":
        with isolated_robot_rng(slot.seed):
            env, cameras = factory(slot)
            try:
                raw = env.reset()
            except BaseException:
                env.close()
                raise
    else:
        env, cameras = factory(slot)
    try:
        if env.control_freq != slot.frequency:
            raise ValueError("native timebase differs from registration")
        if slot.engine == "maniskill3":
            raw, _ = env.reset(seed=slot.seed)
            cameras = tuple(raw["sensor_data"])
            if env.gpu_sim_enabled or env.num_envs != 1:
                raise ValueError("ManiSkill requires one CPU PhysX scene")
        elif slot.engine == "robocasa365":
            raw = env.reset()
        if slot.engine == "robocasa365" and not (1 <= env.layout_id <= 10 and env.layout_id == env.style_id):
            raise ValueError("unexpected RoboCasa target layout or style")
        if slot.engine == "robosuite":
            if any(type(robot.gripper).__name__ != "PandaGripper" for robot in env.robots):
                raise ValueError("formal gripper differs from registration")
            if slot.task == "Door" and env.use_latch:
                raise ValueError("formal Door must be unlocked")
        sim = ExternalSim(env, engine=slot.engine, configuration=asdict(slot))
        yield sim, tuple(cameras), raw
    finally:
        env.close()


def public_frames(sim, cameras, raw):
    """Whitelist only RGB-D and calibration. No object observations, status, task IDs or evaluator data."""
    frames = {}
    for camera in cameras:
        if sim.physx:
            data, params = raw["sensor_data"][camera], raw["sensor_param"][camera]
            rgb = data["rgb"][0].detach().cpu().numpy().copy()
            depth = data["depth"][0, :, :, 0].detach().cpu().numpy() * .001
            intrinsics = params["intrinsic_cv"][0].detach().cpu().numpy().copy()
            extrinsic = params["extrinsic_cv"][0].detach().cpu().numpy()
            pose = np.linalg.inv(np.vstack([extrinsic[:3], [0., 0., 0., 1.]]))
        else:
            native = sim.env.sim
            rgb = np.ascontiguousarray(raw[camera + "_image"][::-1])
            raw_depth = np.asarray(raw[camera + "_depth"])[::-1]
            extent = native.model.stat.extent
            near = native.model.vis.map.znear * extent
            far = native.model.vis.map.zfar * extent
            depth = near / (1. - raw_depth.reshape(rgb.shape[:2]).astype(float) * (1. - near / far))
            height, width = depth.shape
            fovy = native.model.cam_fovy[native.model.camera_name2id(camera)]
            f = .5 * height / np.tan(np.deg2rad(fovy) / 2.)
            intrinsics = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.]])
            pose = np.eye(4)
            pose[:3, :3] = native.data.get_camera_xmat(camera).reshape(3, 3) @ np.diag([1., -1., -1.])
            pose[:3, 3] = native.data.get_camera_xpos(camera)
        if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != depth.shape
                or not np.any(depth > 0.) or not np.isfinite(depth).all()
                or intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
                or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0.
                or not np.isfinite(pose).all()):
            raise ValueError("invalid public RGB-D or calibration")
        frames[camera] = dict(rgb=rgb, depth_m=depth, intrinsics=intrinsics,
                              world_from_camera=pose, timestamp_s=sim.steps / sim.env.control_freq)
    if not frames:
        raise ValueError("missing public camera")
    return frames


def external_layout(env):
    """Measure the external scene in world coordinates, excluding arm-specific joints and mounts."""
    model, data = env.sim.model, env.sim.data
    result = {}
    for i, name in enumerate(model.body_names):
        if not name or name.startswith(("robot", "gripper", "mount")):
            continue
        key = str(name)
        if key in result:
            raise ValueError("ambiguous body name")
        jids = np.flatnonzero(np.asarray(model.jnt_bodyid) == i)
        result[key] = dict(pos=data.body_xpos[i].copy(), quat=data.body_xquat[i].copy(),
                           joints={model.joint_names[j]: np.array(data.get_joint_qpos(model.joint_names[j]))
                                   for j in jids})
    return result


def matching_external_layout(reference, alternate, tolerance=1e-8):
    """Compare every non-robot body, including hinged mechanisms, at one paired index."""
    if not reference or set(reference) != set(alternate):
        return False
    for name in reference:
        a, b = reference[name], alternate[name]
        if a["joints"].keys() != b["joints"].keys():
            return False
        for left, right in [(a["pos"], b["pos"]), (a["quat"], b["quat"]),
                     *((a["joints"][j], b["joints"][j]) for j in a["joints"])]:
            u, v = np.asarray(left), np.asarray(right)
            if (u.shape != v.shape or not u.size or not np.isfinite(u).all() or not np.isfinite(v).all()
                    or not np.allclose(u, v, rtol=0., atol=tolerance)):
                return False
    return True
