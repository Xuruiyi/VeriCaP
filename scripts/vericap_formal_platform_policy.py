"""Public-only rule policy. No environment code, physical verdicts or task identifiers."""

from base64 import b64decode
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from vericap_formal_marker import bind_target, pregrasp_reference, release_evidence

from cap_harness.arm_spec import ArmSpec
from cap_harness.vericap.programs.author_backend import RuleAuthorBackend
from cap_harness.vericap.programs.capabilities import EmbodimentCapability
from cap_harness.vericap.programs.solver_v5 import solve_v5


def read(i):
    msg = json.loads(sys.stdin.buffer.readline())
    if msg["id"] != i:
        raise ValueError("out of order")
    return msg["value"]


class RemoteArm:
    def __init__(self, initial):
        self.limit = initial["limit"]
        self.steps = self.number = 0
        self.public_measurements = {}
        if "retreat_query" in initial:
            if initial["retreat_query"] != "arm-kinematics-v1":
                raise ValueError("unsupported arm capability")
            self.is_reachable = self._retreat_reachable
        self.sample = None
        self.pending_reference = None
        fields = initial["spec"]
        for field in ("joints", "limits", "gripper_indices"):
            fields[field] = tuple(fields[field])
        self.capability = EmbodimentCapability(
            ArmSpec(**fields), .055, ik_solver=self.goal, base_xy=tuple(initial["base_xy"]),
            envelope_source="unified_panda_gripper")

    def call(self, op, value=None):
        self.number += 1
        print(json.dumps(dict(id=self.number, op=op, value=value), allow_nan=False), flush=True)
        if op != "stop":
            return read(self.number)
        return None

    def observe(self, camera="bench"):
        data = self.call("observe")
        shape = tuple(data["shape"])
        frame = SimpleNamespace(rgb=np.frombuffer(b64decode(data["rgb"]), np.uint8).reshape(*shape, 3),
                                depth=np.frombuffer(b64decode(data["depth"]), "<f4").reshape(shape),
                                K=np.array(data["K"]), T=np.array(data["T"]))
        if self.pending_reference is not None:
            check = pregrasp_reference(frame, self.pending_reference)
            self.public_measurements["pregrasp"] = dict(check, step=self.steps)
            self.pending_reference = None
        return frame

    def state(self):
        if self.sample is None:
            self.sample = self.call("robot")
        return self.sample

    @property
    def p(self):
        return self.tcp()

    @property
    def R(self):
        return np.asarray(self.state()["R"])

    @property
    def q(self):
        return np.asarray(self.state()["q"])

    @property
    def width(self):
        return self.aperture()

    def tcp(self, arm_i=0):
        return np.array(self.state()["xyz"])

    def aperture(self, arm_i=0):
        return self.state()["opening"]

    def goal(self, target):
        return self.call("ik", np.asarray(target).tolist())

    def _retreat_reachable(self, target):
        value=self.call("retreat_reachable", np.asarray(target).tolist())
        if type(value) is not bool:
            raise ValueError("unexpected reachability answer")
        return value

    def move(self, q, grip):
        if self.pending_reference is not None:
            raise ValueError("missing empty-hand confirmation")
        if self.steps >= self.limit:
            raise RuntimeError("step limit")
        self.steps = self.call("move", [*q, float(grip)])
        self.sample = None

    def drive(self, target, grip, *, arm_i=0, tol=.004, max_iters=220):
        for _ in range(max_iters):
            if np.linalg.norm(self.tcp() - target) < tol:
                return True
            self.move(self.goal(target), grip)
        if np.linalg.norm(self.tcp() - target) > .012:
            raise RuntimeError("pose not reached")
        return True

    def hold_arm(self, *, grip0, ticks):
        q = self.state()["q"]
        for _ in range(ticks):
            self.move(q, grip0)

    def event(self, name, **kw):
        if name == "transfer_stage":
            self.public_measurements.setdefault("stages", []).append([self.steps, kw["stage"]])


def main():
    if any(Path(path).exists() for path in ("/policy/cap_harness/external", "/policy/cap_harness/validation",
                                            "/home", "/results", "/validation-artifacts")):
        raise RuntimeError("unexpected mount")
    initial = read(0)
    bot = RemoteArm(initial)
    ok, reason = False, "unconfirmed"
    try:
        bound = bind_target(bot)
        bot.pending_reference = bound
        ok = solve_v5(bot, initial["instruction"], RuleAuthorBackend(), capability=bot.capability,
                      allow_model_recovery=False, local_only=True)
        bot.public_measurements["transfer_solver_ok"] = bool(ok)
        bot.public_measurements["arm"] = bot.capability.to_public_dict()
        if ok:
            marker_check = release_evidence(bot.observe(), bound)
            bot.public_measurements["marker_check"] = marker_check
            ok = marker_check["confirmed"]
            bot.public_measurements["marker_retained"] = bool(ok)
            reason = "confirmed" if ok else "release marker inconsistent"
    except (ValueError, RuntimeError) as exc:
        reason = str(exc)
    bot.call("stop", dict(ok=bool(ok), reason=reason, steps=bot.steps, public=bot.public_measurements))


if __name__ == "__main__":
    main()
