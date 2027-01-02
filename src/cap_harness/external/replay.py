"""Evaluator-only initial state and issued-control evidence for external engines."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
import os
from pathlib import Path
import time

import numpy as np


def _encode(value):
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"unsupported simulator metadata {type(value)}")


def _json(data):
    return json.dumps(data, default=_encode, sort_keys=True, allow_nan=False)


def write_new(path, data):
    with path.open("x") as stream:
        stream.write(_json(data) + "\n")


def read_new(path):
    return json.loads(path.read_text())


def error(left, right):
    a, b = (np.asarray(x, dtype=float) for x in (left, right))
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("incomplete state or nonfinite data")
    return float(np.max(np.abs(a - b)))


def checked_actions(issued, returned, count):
    if type(count) is not int or count < 1 or len(issued) != count or len(returned) != count:
        raise ValueError("incomplete issued/returned controls")
    for i, (sent, ack) in enumerate(zip(issued, returned, strict=True), 1):
        if (sent["step"] != i or ack["step"] != i or type(sent["step"]) is not int
                or type(ack["step"]) is not int or error(sent["action"], ack["action"]) != 0):
            raise ValueError(f"invalid action receipt at step {i}")
    return [r["action"] for r in issued]


def _layout(value):
    if isinstance(value, dict):
        return [[k, _layout(v)] for k, v in value.items()]
    return [str(value.dtype), list(value.shape)]


def _controller(value):
    if isinstance(value, dict):
        return {k: _controller(v) for k, v in value.items() if k != "sim"}
    return value


class ExternalSim:
    """Single evaluator-side CPU simulation with a fresh controller at t=0."""

    def __init__(self, env, *, engine, configuration):
        self.env = env
        self.engine = engine
        self.configuration = configuration
        self.physx = engine == "maniskill3"
        self.steps = 0
        self.restored = False
        if self.physx:
            space = env.single_action_space
            if hasattr(space, "spaces"):
                self.segments = [(key, sub.shape[0]) for key, sub in space.spaces.items()]
                self.low, self.high = (np.concatenate([getattr(sub, k) for sub in space.spaces.values()])
                                       for k in ("low", "high"))
            else:
                self.segments = []
                self.low, self.high = space.low, space.high
        else:
            self.low, self.high = env.action_spec

    def state(self):
        if self.physx:
            return self.env.get_state().detach().cpu().numpy().copy()
        import mujoco

        sim = self.env.sim
        fields = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(sim.model._model, fields))
        mujoco.mj_getState(sim.model._model, sim.data._data, state, fields)
        return state

    def restore(self, initial):
        if self.steps or self.restored:
            raise RuntimeError("only one initial restore is permitted")
        self.restored = True
        if self.physx:
            import torch

            self.env.set_state(torch.as_tensor(initial, device=self.env.device))
        else:
            import mujoco

            sim = self.env.sim
            exact = np.array_equal(self.state(), initial)
            args = sim.model._model, sim.data._data, initial, mujoco.mjtState.mjSTATE_INTEGRATION
            mujoco.mj_setState(*args)
            # An extra forward on an already identical reset advances the solver's
            # contact warm start. Preserve the native pre-control derived state.
            if not exact:
                sim.forward()
                mujoco.mj_setState(*args)
        return error(initial, self.state())

    def metadata(self):
        env = self.env
        result = dict(engine=self.engine, configuration=self.configuration, control_freq=env.control_freq,
                      bounds=[self.low, self.high], environment=type(env).__qualname__)
        if self.physx:
            import mani_skill
            import sapien

            result.update(mani_skill=mani_skill.__version__, sapien=sapien.__version__,
                          sim_config=env.sim_config, gpu_sim=env.gpu_sim_enabled,
                          controller=env.control_mode, state_layout=_layout(env.get_state_dict()),
                          action_segments=self.segments)
        else:
            import mujoco
            import robosuite

            mobile = self.engine == "robocasa365"
            controllers = [_controller(robot.part_controller_config if mobile else robot.controller_config)
                           for robot in env.robots]
            result.update(mujoco=mujoco.__version__, robosuite=robosuite.__version__,
                          model_timestep=env.sim.model.opt.timestep, controllers=controllers)
            if "saved_index" in self.configuration:
                # Door and other fixtures can change model arrays after MJCF compilation.
                result["layout"] = {key: getattr(env.sim.model, key) for key in
                                    ("body_pos", "body_quat", "geom_pos", "geom_quat", "geom_size")}
            if mobile:
                result.update(kitchen=env.get_ep_meta(),
                              action_segments=env.robots[0].composite_controller._action_split_indexes)
        return json.loads(_json(result))

    def capture(self, folder):
        if self.steps:
            raise RuntimeError("late snapshot")
        write_new(folder / "configuration.json", self.metadata())
        if not self.physx:
            with (folder / "model.xml").open("x") as out:
                out.write(self.env.model.get_xml())
        with (folder / "initial.npy").open("xb") as out:
            np.save(out, self.state(), allow_pickle=False)

    def reset_from(self, folder, tolerance):
        if read_new(folder / "configuration.json") != self.metadata():
            raise ValueError("reconstructed configuration mismatch")
        if not self.physx and (folder / "model.xml").read_text() != self.env.model.get_xml():
            raise ValueError("reconstructed model XML mismatch")
        initial = np.load(folder / "initial.npy", allow_pickle=False)
        reset_error = error(initial, self.state())
        restored_error = self.restore(initial)
        if max(reset_error, restored_error) > tolerance:
            raise ValueError(f"reset drift {reset_error} or restore drift {restored_error}")
        return reset_error, restored_error

    def action(self, value):
        a = np.asarray(value, dtype=np.float32 if self.physx else np.float64)
        if (a.shape != self.low.shape or not np.isfinite(a).all()
                or np.any(a < self.low) or np.any(a > self.high)):
            raise ValueError("out of bounds action")
        return a

    def step(self, value):
        a = self.action(value)
        if self.physx and self.segments:
            stop = 0
            segments = {}
            for name, width in self.segments:
                segments[name] = a[stop:stop + width]
                stop += width
            a = segments
        result = self.env.step(a)
        self.steps += 1
        return result


def _append(stream, data):
    stream.write(_json(data) + "\n")
    stream.flush()


def _rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


class Journal:
    """Preserve issued actions separately from returned raw states, even on interruption."""

    def __init__(self, folder, sim, *, success=None):
        self.success = success
        self.sim = sim
        self.folder = folder
        self.started = time.monotonic()

    def __enter__(self):
        self.issued = (self.folder / "issued.jsonl").open("x")
        self.returned = (self.folder / "returned.jsonl").open("x")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.issued.close()
        self.returned.close()
        if exc_type is None:
            write_new(self.folder / "native.json", dict(pid=os.getpid(), steps=self.sim.steps,
                      seed=self.sim.configuration["seed"],
                      elapsed_s=time.monotonic() - self.started))

    def step(self, action):
        row = dict(step=self.sim.steps + 1, action=self.sim.action(action).copy())
        _append(self.issued, row)
        result = self.sim.step(row["action"].copy())
        receipt = dict(**row, state=self.sim.state())
        if self.success is not None:
            receipt["native_success"] = self.success(result)
        _append(self.returned, receipt)
        return result


def replay(folder, sim, *, tolerance, expected_steps, observe=None, output=None, initial_folder=None):
    """Re-apply only recorded native controls. Call observe on the reset and every resulting state."""
    started = time.monotonic()
    output = folder if output is None else output
    native = read_new(folder / "native.json")
    if (native["pid"] == os.getpid() or native["steps"] != expected_steps
            or type(native["pid"]) is not int or native["pid"] < 1
            or native.get("seed") != sim.configuration["seed"]):
        raise ValueError("replay requires an independent process and a complete native trace")
    issued, returned = (_rows(folder / name) for name in ("issued.jsonl", "returned.jsonl"))
    actions = checked_actions(issued, returned, expected_steps)
    initial_error, restored_error = sim.reset_from(folder if initial_folder is None else initial_folder, tolerance)
    maximum = 0.0
    with (output / "replay.jsonl").open("x") as stream:
        if observe:
            observe(sim, None)
        for i, action in enumerate(actions, 1):
            result = sim.step(action)
            state = sim.state()
            delta = error(state, returned[i - 1]["state"])
            _append(stream, dict(step=i, state=state, max_error=delta))
            maximum = max(maximum, delta)
            if delta > tolerance:
                raise ValueError(f"state divergence at step {i}: {delta}")
            if observe:
                observe(sim, result)
    receipt = dict(native_pid=native["pid"], pid=os.getpid(), steps=sim.steps,
                   seed=sim.configuration["seed"],
                   initial_error=initial_error, restored_error=restored_error, max_error=maximum,
                   tolerance=tolerance, elapsed_s=time.monotonic() - started)
    write_new(output / "replay.json", receipt)
    return receipt
