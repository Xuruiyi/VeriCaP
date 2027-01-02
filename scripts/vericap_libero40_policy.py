"""Fresh strategy process. The channel carries RGB-D and proprioception only."""

from __future__ import annotations

from importlib import import_module
from multiprocessing.connection import Connection
import sys
import traceback
from types import SimpleNamespace

from cap_harness.vericap.libero40.motion import BudgetReached, Robot
from cap_harness.vericap.libero40.vision import Frame


def family(index):
    if index in (8, 10, 12, 17, 18, 19) or 30 <= index < 40:
        return "bowls"
    dedicated = {2: "kitchen_oven", 9: "kitchen_book", 15: "kitchen_slide"}
    if index in dedicated:
        return dedicated[index]
    if index in (0, 1, 3, 6, 11, 14, 16):
        return "kitchen"
    if index in (4, 5, 7, 13) or 20 <= index < 30:
        return "groceries"
    raise ValueError("unknown task")


def connected_robot(channel, max_steps=2200, *, robot_type=Robot):
    """Give either policy entry the same camera and proprioception channel."""
    def state():
        q, dq, matrix, width = channel.recv()
        return SimpleNamespace(
            joint_positions={"primary": q},
            joint_velocities={"primary": dq},
            end_effector_poses={"primary": SimpleNamespace(as_matrix=lambda: matrix)},
            gripper_positions={"primary": width},
        )

    def step(q, grip):
        channel.send(("step", q, grip))
        return state()

    def observe(camera):
        channel.send(("observe", camera))
        rgb, depth, K, T = channel.recv()
        return Frame.project(
            SimpleNamespace(
                rgb=rgb,
                depth_m=depth,
                intrinsics=K,
                camera_pose=SimpleNamespace(as_matrix=lambda: T),
            )
        )

    def emit(event):
        channel.send(("event", event))

    def clearance():
        channel.send(("clearance",))
        return channel.recv()

    bot = robot_type(state(), step, observe, emit, max_steps=max_steps)
    bot.entry_clear = clearance
    return bot


def main(channel, index):
    try:
        module = import_module("cap_harness.vericap.libero40." + family(index))
        bot = connected_robot(channel)
        module.run(bot, index)
        channel.send(("end", "ok", None))
    except BudgetReached:
        channel.send(("end", "step_limit", None))
    except Exception:
        channel.send(("end", "error", traceback.format_exc()))


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        main(channel, int(sys.argv[2]))
