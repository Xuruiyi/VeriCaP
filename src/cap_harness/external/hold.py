"""Encode a stopped strategy's measured pose and latched gripper command for settlement."""

from __future__ import annotations

import numpy as np


def settlement_action(sim, previous):
    """Construct a native hold action once at the stop. Preserve gripper polarity and both arms."""
    sent = sim.action(previous)
    action = np.zeros_like(sent)
    env = sim.env
    if sim.engine == "robosuite":
        offset = 0
        for robot in env.robots:
            count = len(robot._ref_joint_pos_indexes)
            if (robot.controller_config["type"] != "JOINT_POSITION" or robot.action_dim != count + 1
                    or robot.controller_config.get("control_delta", True) is not True):
                raise ValueError("unknown joint hold layout")
            action[offset + count] = sent[offset + count]
            offset += robot.action_dim
        if offset != len(action):
            raise ValueError("incomplete arm mapping")
    elif sim.engine == "robocasa365":
        robot, = env.robots
        layout = robot.composite_controller._action_split_indexes
        if (set(layout) != {"right", "right_gripper", "base", "torso"}
                or robot.part_controller_config["right"]["type"] != "OSC_POSE"
                or max(stop for _, stop in layout.values()) + 1 != len(sent)):
            raise ValueError("unknown mobile hold layout")
        grip = slice(*layout["right_gripper"])
        action[grip] = sent[grip]
        action[-1] = -1.
    elif sim.engine == "maniskill3":
        agents = env.agent.agents_dict if sim.segments else {None: env.agent}
        offset = 0
        for key, width in sim.segments or [(None, len(action))]:
            agent = agents[key]
            if agent.control_mode != "pd_joint_pos":
                raise ValueError("unsupported PhysX position controller")
            mapping = agent.controller.action_mapping
            if "arm" not in mapping or not set(mapping) <= {"arm", "gripper", "body", "base"}:
                raise ValueError("unknown PhysX controller parts")
            used = []
            for name, (a, b) in mapping.items():
                used.extend(range(a, b))
                section = slice(offset + a, offset + b)
                if name == "arm":
                    controller = agent.controller.controllers[name]
                    if controller.config.use_delta or controller.config.normalize_action:
                        raise ValueError("unverified PhysX arm hold mode")
                    positions = controller.qpos[0].cpu().numpy()
                    if positions.shape != (b - a,):
                        raise ValueError("arm position width mismatch")
                    action[section] = positions
                elif name == "gripper":
                    action[section] = sent[section]
                elif name == "body" and not agent.controller.controllers[name].config.use_delta:
                    raise ValueError("unsupported mobile body hold mode")
            if sorted(used) != list(range(width)):
                raise ValueError("incomplete PhysX segment mapping")
            offset += width
        if offset != len(sent):
            raise ValueError("incomplete PhysX agent mapping")
    else:
        raise ValueError("unsupported hold controller")
    return sim.action(action)
