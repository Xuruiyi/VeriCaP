"""Read-only policy namespace with a bounded public message channel and no inherited environment."""

from __future__ import annotations

from base64 import b64encode
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
POLICY = SOURCE.parents[1] / "scripts" / "vericap_formal_platform_policy.py"
MODULES = {
    "": "__init__ arm_spec artifacts contracts errors geometry panda_tools progress",
    "vericap": "__init__",
    "vericap/libero40": ("__init__ bowls bowls_reacquire bowls_vision contact_state experience finger_sweep groceries "
                         "kitchen kitchen_book kitchen_common kitchen_oven kitchen_slide kitchen_vision motion vision"),
    "vericap/programs": ("__init__ author_backend author_settings calibration capabilities carried_planner "
                         "caddy_support landmark_profile "
                         "contact_state execution geometry insertion lesson program public_binding recovery_policy relations "
                         "semantics skills solver_v5 transfer_evidence"),
}
DEPS = ("numpy", "numpy.libs", "PIL", "pillow.libs", "scipy", "scipy.libs", "imageio", "cv2",
        "opencv_python_headless.libs")


def command(site):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise FileNotFoundError("policy namespace requires bubblewrap")
    python = Path(sys.executable).resolve()
    cmd = [
        bwrap, "--unshare-all", "--new-session", "--die-with-parent",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--ro-bind", str(python.parents[1]), "/python", "--ro-bind", str(POLICY), "/policy/runner.py",
        "--ro-bind", str(POLICY.with_name("vericap_formal_marker.py")), "/policy/vericap_formal_marker.py",
        "--setenv", "PYTHONPATH", "/policy:/deps", "--setenv", "HOME", "/tmp",
        "--setenv", "LANG", "C.UTF-8", "--setenv", "OPENBLAS_NUM_THREADS", "1",
        "--setenv", "OMP_NUM_THREADS", "1", "--chdir", "/policy",
    ]
    metadata, = site.glob("imageio-*.dist-info")
    for package in (*DEPS, metadata.name):
        cmd.extend(("--ro-bind", str(site / package), "/deps/" + package))
    for directory, modules in MODULES.items():
        for name in modules.split():
            rel = Path(directory) / (name + ".py")
            cmd.extend(("--ro-bind", str(SOURCE / rel), "/policy/cap_harness/" + rel.as_posix()))
    return [*cmd, "/python/bin/" + python.name, "-B", "-S", "-u", "/policy/runner.py"]


def public_frame(frame):
    rgb, depth, k, pose = frame
    rgb = np.asarray(rgb)
    depth = np.asarray(depth, dtype="<f4")
    if (depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8
            or np.shape(k) != (3, 3) or np.shape(pose) != (4, 4)
            or not all(np.isfinite(v).all() for v in (depth, k, pose))):
        raise ValueError("invalid sensor packet")
    return dict(shape=depth.shape, rgb=b64encode(rgb.tobytes()).decode(),
                depth=b64encode(depth.tobytes()).decode(), K=k.tolist(), T=pose.tolist())


def _vector(value, size):
    if not isinstance(value, list) or len(value) != size or any(type(v) not in (int, float) for v in value):
        raise ValueError("invalid control vector")
    data = np.asarray(value, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("nonfinite control vector")
    return data


def _parse(line, expected):
    if not line.endswith(b"\n") or len(line) > 65536:
        raise ValueError("incomplete policy message")
    message = json.loads(line)
    if (not isinstance(message, dict) or type(message.get("id")) is not int
            or message["id"] != expected or set(message) != {"id", "op", "value"}):
        raise ValueError("invalid or out-of-order policy message")
    return message["op"], message["value"]


def exchange(*, site, spec, base_xy, instruction, limit, robot, observe, ik, act, audit, replies=None, reachable=None):
    """Serve only RGB-D, proprioception, robot-only IK, one issued action and stop."""
    if type(limit) is not int or limit < 1 or len(base_xy) != 2 or not np.isfinite(base_xy).all():
        raise ValueError("invalid capability")
    count = len(spec.joints)
    bounds = np.asarray(spec.limits)
    if spec.gripper_indices != (count,):
        raise ValueError("expected a single controllable gripper")
    with subprocess.Popen(command(site), stdin=subprocess.PIPE, stdout=subprocess.PIPE, env={}) as child:
        def respond(number, value):
            data = json.dumps(dict(id=number, value=value), allow_nan=False).encode() + b"\n"
            if replies is not None:
                replies.write(data)
                replies.flush()
            child.stdin.write(data)
            child.stdin.flush()

        try:
            opening = dict(spec=asdict(spec), base_xy=base_xy, instruction=instruction, limit=limit)
            if reachable is not None:
                opening["retreat_query"] = "arm-kinematics-v1"
            respond(0, opening)
            steps = 0
            queries = 0
            for i in range(1, limit * 5 + 100):
                op, value = _parse(child.stdout.readline(65537), i)
                audit.write(json.dumps(dict(id=i, step=steps, op=op, value=value), allow_nan=False) + "\n")
                audit.flush()
                if op == "observe" and value is None:
                    respond(i, public_frame(observe()))
                elif op == "robot" and value is None:
                    q, xyz, width, rotation = robot()
                    if (np.shape(rotation) != (3, 3) or not np.isfinite(rotation).all()
                            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                            or np.linalg.det(rotation) < .99999):
                        raise ValueError("invalid TCP rotation")
                    respond(i, dict(q=q.tolist(), xyz=xyz.tolist(), opening=float(width), R=rotation.tolist()))
                elif op == "retreat_reachable" and reachable is not None:
                    if not steps or queries >= 8:
                        raise ValueError("unregistered retreat query")
                    queries += 1
                    xyz = _vector(value,3)
                    initial = [np.array(value,copy=True) for value in robot()]
                    allowed = reachable(xyz)
                    if type(allowed) is not bool or not all(
                            np.array_equal(a,b) for a,b in zip(initial,robot(),strict=True)):
                        raise ValueError("invalid or state-changing retreat query")
                    respond(i,allowed)
                elif op == "ik":
                    xyz = _vector(value, 3)
                    q = np.asarray(ik(xyz), dtype=float)
                    if q.shape != (count,) or not np.isfinite(q).all():
                        raise ValueError("invalid IK response")
                    respond(i, q.tolist())
                elif op == "move" and steps < limit:
                    target = _vector(value, count + 1)
                    q = target[:-1]
                    if (np.any(q < bounds[:, 0]) or np.any(q > bounds[:, 1])
                            or not 0 <= target[-1] <= 1 or np.max(np.abs(q - robot()[0])) > .060001):
                        raise ValueError("unsafe policy target")
                    act(q, float(target[-1]))
                    steps += 1
                    respond(i, steps)
                elif op == "stop":
                    if (not isinstance(value, dict) or set(value) != {"ok", "reason", "steps", "public"}
                            or type(value["ok"]) is not bool or type(value["steps"]) is not int
                            or value["steps"] != steps or (value["ok"] and not steps)):
                        raise ValueError("invalid policy stop")
                    if child.wait(timeout=15) != 0 or child.stdout.read(1):
                        raise ValueError("unexpected policy termination")
                    return dict(**value, policy_pid=child.pid, exchanges=i)
                else:
                    raise ValueError("unsupported policy operation")
            raise ValueError("policy message limit")
        except BaseException:
            if child.poll() is None:
                child.kill()
            raise
