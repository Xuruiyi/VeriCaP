"""Evaluator bridge for the single-arm 5-initial transfer. Only the public IPC is mounted in policy."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .ipc import exchange, public_frame
from .replay import _rows, error, read_new, write_new
from .retreat import reachable

VERSION = "transfer-rgbd-v2"
INSTRUCTION = "Put the red block on the target zone"
JOINTS = {
    "Panda": [f"robot0_joint{i}" for i in range(1, 8)],
    "IIWA": [f"robot0_joint_{i}" for i in range(1, 8)],
    "UR5e": [
        "robot0_" + part + "_joint"
        for part in ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
    ],
    "PhysX": [f"panda_joint{i}" for i in range(1, 8)],
}
LIMIT = 2200
SITE = Path(".venv-libero/lib/python3.11/site-packages").resolve()


def check_spec(case, spec):
    expected = JOINTS[case]
    physx = case == "PhysX"
    if (
        list(spec["joints"]) != expected
        or spec["frame"] != "table"
        or spec["period_s"] != 0.05
        or list(spec["gripper_indices"]) != [len(expected)]
        or spec["tool"] != ("panda_hand_tcp" if physx else "PandaGripper")
        or spec["hold"] != ("absolute_joint_position" if physx else "current_joint_position")
        or [spec["open_command"], spec["closed_command"]] != ([1.0, -1.0] if physx else [-1.0, 1.0])
        or np.shape(spec["limits"]) != (len(expected), 2)
        or not np.isfinite(spec["limits"]).all()
        or any(a >= b for a, b in spec["limits"])
    ):
        raise ValueError("unexpected transfer embodiment, frame or control channels")


def instrumentation(bench, case, cfg):
    """Collect actual model identity and non-colliding marker position outside the policy."""
    env = bench.env
    (spec,) = bench.specs
    check_spec(case, asdict(spec))
    if case == "PhysX":
        mark = env.transfer_marker
        if (
            mark.px_body_type != "static"
            or len(mark._bodies) != 1
            or mark._bodies[0].get_collision_shapes()
        ):
            raise ValueError("expected one static visual marker without collision")
        xyz = mark.pose.p[0].cpu().numpy() - bench.origin
        base = env.agent.robot.pose.p[0].cpu().numpy() - bench.origin
    else:
        model, data = env.sim.model, env.sim.data
        gid = model.geom_name2id("transfer_marker")
        if (
            model.geom_bodyid[gid] != 0
            or model.geom_contype[gid]
            or model.geom_conaffinity[gid]
            or error(model.geom_size[gid], [0.048, 0.048, 0.002]) > 1e-8
        ):
            raise ValueError("expected one visual marker without collision")
        xyz = data.geom_xpos[gid] - bench.origin
        base = data.get_body_xpos(env.robots[0].robot_model.root_body) - bench.origin
    if error(xyz, [*cfg["target"][:2], 0.002]) > 1e-6 or error(bench.block(), cfg["start"]) > 1e-6:
        raise ValueError("incorrect initial transfer geometry")
    return dict(
        version=VERSION,
        visual_marker=xyz.tolist(),
        collision=False,
        initial_q=bench.joints().tolist(),
        base_xy=base[:2].tolist(),
    )


def check_frame(frame, case):
    focal = 160.0 / np.tan(np.deg2rad(49.0) / 2.0)
    k = [[focal, 0.0, 160.0], [0.0, focal, 160.0], [0.0, 0.0, 1.0]]
    t = np.diag([1.0, -1.0, -1.0, 1.0])
    t[:3, 3] = [0.016, -0.118, 0.78] if case == "PhysX" else [0.016, -0.178, 0.76]
    if (
        frame.rgb.shape != (320, 320, 3)
        or frame.depth.shape != (320, 320)
        or error(frame.K, k) > 1e-4
        or error(frame.T, t) > 1e-6
    ):
        raise ValueError("unexpected public transfer camera")


def _name(index):
    return f"observation-{index:03d}.npz" if index else "view.npz"


def native_transfer(folder, bench, case, tick, meta):
    """The evaluator can issue only a bounded command requested by the isolated public solver."""
    (spec,) = bench.specs
    env = bench.env
    frames = []
    step = 0
    public = dict(
        spec=asdict(spec), instruction=INSTRUCTION, limit=LIMIT, base_xy=meta["transfer"]["base_xy"],
        retreat_query="arm-kinematics-v1",
    )
    write_new(folder / "public.json", public)

    def observe():
        frame = bench.observe()
        name = _name(len(frames))
        with (folder / name).open("xb") as file:
            np.savez_compressed(file, rgb=frame[0], depth=frame[1], K=frame[2], T=frame[3])
        frames.append(dict(file=name, step=step))
        check_frame(SimpleNamespace(rgb=frame[0], depth=frame[1], K=frame[2], T=frame[3]), case)
        return frame

    def robot():
        if case == "PhysX":
            R = env.agent.tcp.pose.to_transformation_matrix()[0, :3, :3].cpu().numpy()
        else:
            site = env.robots[0].gripper.important_sites["grip_site"]
            R = env.sim.data.get_site_xmat(site).reshape(3, 3).copy()
        return bench.joints(), bench.tcp(), bench.aperture(), R

    def act(q, grip):
        nonlocal step
        tick(bench.encode(q, grip))
        step += 1

    with (
        (folder / "requests.jsonl").open("x") as requests,
        (folder / "replies.jsonl").open("xb") as replies,
    ):
        result = exchange(
            site=SITE,
            spec=spec,
            base_xy=public["base_xy"],
            instruction=INSTRUCTION,
            limit=LIMIT,
            robot=robot,
            observe=observe,
            ik=bench.goal,
            reachable=lambda xyz: reachable(bench,xyz),
            act=act,
            audit=requests,
            replies=replies,
        )
    if result["steps"] != step:
        raise ValueError("lost public transfer control")
    write_new(folder / "program.json", dict(frames=frames, result=result))
    info = result["public"]
    end = bench.block()
    source = info.get("initial_rgbd_center")
    err = (
        None
        if source is None
        else float(np.linalg.norm(np.subtract(source, meta["assignment"]["start"])))
    )
    delta = float(np.linalg.norm(end[:2] - meta["assignment"]["target"][:2]))
    clear = float(bench.tcp()[2] - end[2])
    released = not bench.grasp(0)
    # Preserve the C14 program and terminal checks independently of the C16 visual decision.
    solved = info.get("transfer_solver_ok") is True
    meta.update(
        solver_ok=solved,
        ipc_ok=result["ok"],
        policy_pid=result["policy_pid"],
        public_measurements=info,
        projection_error=err,
        target_xy_error_m=delta,
        released=released,
        retreat_clearance_m=clear,
        base_xy=public["base_xy"],
        start=meta["assignment"]["start"],
        measured=source,
        route=info.get("stages", []),
        passed=bool(
            solved
            and delta < 0.035
            and end[2] < bench.half_height + 0.020
            and released
            and clear >= 0.08
            and err is not None
            and err <= 0.010
        ),
    )


def _frames(folder, case, program):
    for index, record in enumerate(program["frames"]):
        if record["file"] != _name(index):
            raise ValueError("changed frame ordering")
        with np.load(folder / record["file"], allow_pickle=False) as image:
            if set(image.files) != {"K", "T", "rgb", "depth"}:
                raise ValueError("unexpected public frame fields")
            # Intrinsics and extrinsics cross the wire as JSON float lists.
            # SAPIEN stores K in float32, while RemoteArm decodes the list as float64.
            frame = SimpleNamespace(
                rgb=image["rgb"],
                depth=image["depth"].astype("<f4"),
                K=image["K"].astype(float),
                T=image["T"].astype(float),
            )
        check_frame(frame, case)
        yield record["step"], frame


def _wire(folder, case, program, public, rows, initial_q, stop):
    requests, replies = (_rows(folder / (name + ".jsonl")) for name in ("requests", "replies"))
    result = program["result"]
    if (
        len(requests) != len(replies)
        or len(requests) != result["exchanges"]
        or replies[0] != {"id": 0, "value": public}
        or result["steps"] != stop
        or set(public)-{"retreat_query"} != {"spec", "instruction", "limit", "base_xy"}
        or ("retreat_query" in public and public["retreat_query"] != "arm-kinematics-v1")
        or public["limit"] != LIMIT
        or public["instruction"] != INSTRUCTION
    ):
        raise ValueError("unexpected public transfer transcript")
    q = initial_q
    width = len(q)
    frames = list(_frames(folder, case, program))
    if not frames or frames[0][0] != 0:
        raise ValueError("missing opening")
    step = seen = 0
    queries = []
    first_ik = None
    arm = public["spec"]
    check_spec(case, arm)
    limits = np.asarray(arm["limits"])
    for i, request in enumerate(requests, 1):
        op, value = request["op"], request["value"]
        if (
            request["step"] != step
            or request["id"] != i
            or set(request) != {"id", "step", "op", "value"}
        ):
            raise ValueError("wrong public transfer ordering")
        if i == len(requests):
            if (
                op != "stop"
                or step != stop
                or seen != len(frames)
                or value != {k: result[k] for k in ("steps", "public", "reason", "ok")}
            ):
                raise ValueError("changed IPC stop")
            break
        reply = replies[i]
        if set(reply) != {"id", "value"} or reply["id"] != i:
            raise ValueError("wrong public reply")
        answer = reply["value"]
        if op == "observe":
            at, f = frames[seen]
            expected = public_frame((f.rgb, f.depth, f.K, f.T))
            expected["shape"] = list(expected["shape"])
            if at != step or value is not None or answer != expected:
                raise ValueError("changed camera reply or frame")
            seen += 1
        elif op == "robot":
            if (
                value is not None
                or set(answer) != {"q", "xyz", "R", "opening"}
                or error(answer["q"], q) > 1e-7
                or np.shape(answer["R"]) != (3, 3)
                or error(np.asarray(answer["R"]).T @ answer["R"], np.eye(3)) > 1e-5
                or np.linalg.det(answer["R"]) < 0.99999
                or not np.isfinite(answer["opening"])
                or np.shape(answer["xyz"]) != (3,)
                or not np.isfinite(answer["xyz"]).all()
                or (
                    step
                    and (
                        error(rows[step - 1]["tcp"], answer["xyz"]) > 1e-6
                        or abs(rows[step - 1]["jaw"] - answer["opening"]) > 1e-6
                    )
                )
            ):
                raise ValueError("unexpected public proprioception")
        elif op == "retreat_reachable":
            if ("retreat_query" not in public or not 0 < step <= stop or len(queries)>=8
                    or type(answer) is not bool or not isinstance(value,list) or len(value)!=3
                    or any(type(x) not in (int,float) for x in value) or not np.isfinite(value).all()):
                raise ValueError("invalid retreat preflight transcript")
            queries.append((step,value,answer))
        elif op == "ik":
            if (
                np.shape(value) != (3,)
                or np.shape(answer) != (width,)
                or not np.isfinite(value).all()
                or not np.isfinite(answer).all()
            ):
                raise ValueError("invalid IK packet")
            if first_ik is None:
                first_ik = dict(step=step, target=value, joint_solution=answer)
        elif op == "move":
            target = np.asarray(value[:-1])
            grip = value[-1]
            if (
                target.shape != (width,)
                or not 0 <= grip <= 1
                or np.any(target < limits[:, 0])
                or np.any(target > limits[:, 1])
                or error(target, q) > 0.060001
                or type(answer) is not int
                or answer != step + 1
                or step >= stop
            ):
                raise ValueError("invalid public control")
            if case == "PhysX":
                encoded = np.r_[target, 2.0 * grip - 1.0].astype(np.float32)
            else:
                encoded = np.r_[np.clip((target - q) * 20.0, -1.0, 1.0), 1.0 - 2.0 * grip]
            if error(encoded, rows[step]["u"]) != 0.0:
                raise ValueError("public command differs from physical control")
            q = rows[step]["q"]
            step += 1
        else:
            raise ValueError("unexpected policy operation")
    if "retreat_query" in public:
        verify_retreat(result["public"], queries)
    return frames, first_ik


def verify_retreat(public, queries):
    candidates = public.get("candidates_checked",[])
    if (len(candidates)!=len(queries) or len(queries)>8 or len({step for step,_,_ in queries})>1
            or (public.get("transfer_solver_ok") and not candidates)):
        raise ValueError("unverified retreat alternatives")
    for row,(_,point,answer) in zip(candidates,queries,strict=True):
        if row.get("xyz")!=point or row.get("reachable") is not answer or type(answer) is not bool:
            raise ValueError("retreat alternative differs from robot reply")
    if not candidates:
        return
    possible = [r for r in candidates if r["reachable"]]
    if not possible:
        if public.get("transfer_solver_ok") or public["clear_view_label"]!="fallback_unverified":
            raise ValueError("no certified retreat")
        return
    best = max(possible,key=lambda r:(r["sightline_clearance_m"],r["xy_distance_m"]))
    if public.get("clear_view_label")!=best["label"] or public.get("clear_view_xyz")!=best["xyz"]:
        raise ValueError("retreat selection mismatch")


def _images(frames, public, stop):
    """Recheck the actual wire observations, including pre-grasp identity and the stop."""
    from vericap_formal_marker import compare_views, marker, pregrasp_reference, release_evidence

    ticks = public["survey_ticks"]
    survey = [(step, f) for step, f in frames if step <= ticks]
    complete = [f for step, f in survey if step == ticks]
    if (
        type(ticks) is not int
        or not 0 <= ticks <= min(stop, 360)
        or len(complete) != 3
        or frames[-1][0] != stop
        or not ticks < stop
    ):
        raise ValueError("missing pregrasp or stop observation")
    bound = marker(complete[1])
    target = bound.center()
    history = []
    for _, frame in survey:
        obs = marker(frame)
        for earlier in history:
            compare_views(earlier, obs)
        history.append(obs)
    if (
        error(public["target"], target) > 1e-8
        or public["pregrasp"] != dict(pregrasp_reference(complete[-1], bound), step=ticks)
        or public["marker_check"] != release_evidence(frames[-1][1], bound)
    ):
        raise ValueError("reconstructed public evidence differs from policy result")


def verify_transfer(folder, case, cfg, native, replay, stop):
    model = native["transfer"]
    if (
        model["version"] != VERSION
        or model != replay["transfer"]
        or model["collision"] is not False
        or error(model["visual_marker"], [*cfg["target"][:2], 0.002]) > 1e-6
        or native["specs"] != replay["specs"]
        or len(native["specs"]) != 1
    ):
        raise ValueError("inconsistent transfer model or embodiment")
    instructions = read_new(folder / "public.json")
    result = read_new(folder / "program.json")
    info = result["result"]["public"]
    if (
        instructions.get("retreat_query") != "arm-kinematics-v1"
        or instructions["spec"] != native["specs"][0]
        or instructions["base_xy"] != model["base_xy"]
        or info != native["public_measurements"]
        or result["result"]["policy_pid"] != native["policy_pid"]
        or len({native["pid"], native["policy_pid"], replay["pid"]}) != 3
        or native["ipc_ok"] is not result["result"]["ok"]
    ):
        raise ValueError("unbound public transfer result")
    physical_rows = _rows(folder / "replay.jsonl")
    frames, first_ik = _wire(
        folder, case, result, instructions, _rows(folder / "native.jsonl"), model["initial_q"], stop
    )
    if not info.get("transfer_solver_ok"):
        return dict(passed=False, reason=result["result"]["reason"], first_ik=first_ik)
    _images(frames, info, stop)
    endpoint = info["marker_check"]
    summary = dict(
        version=VERSION,
        first_ik=first_ik,
        observations=len(frames),
        stop=stop,
        survey=info["survey_ticks"],
        program_ok=native["ipc_ok"],
    )
    if not endpoint["confirmed"]:
        return dict(summary, passed=False, reason=endpoint["reason"])
    if (
        any(info["arm"][k] != v for k, v in instructions["spec"].items())
        or info["arm"]["base_xy"] != instructions["base_xy"]
        or info["arm"]["dof"] != len(JOINTS[case])
    ):
        raise ValueError("changed public arm capability")
    before = info["pregrasp"]
    ticks = before["step"]
    actual = physical_rows[stop - 1]["cube"][:2]
    points = {}
    for desc, packet, key, truth in (
        ("pre_source", before, "source", cfg["start"][:2]),
        ("pre_target", before, "target", cfg["target"][:2]),
        ("source", endpoint, "start", cfg["start"][:2]),
        ("target", endpoint, "target", cfg["target"][:2]),
        ("object", endpoint, "end", actual),
    ):
        points[desc] = [
            float(np.linalg.norm(np.subtract(packet[key], truth))),
            packet[key + "_radius"],
        ]
    inside = all(0 <= value <= bound <= 0.010 for value, bound in points.values())
    upper = float(
        np.linalg.norm(np.subtract(endpoint["target"], endpoint["end"]))
        + endpoint["target_radius"]
        + endpoint["end_radius"]
    )
    inside = bool(
        inside
        and abs(upper - endpoint["placement_upper"]) < 1e-8
        and upper < 0.035
        and np.linalg.norm(np.subtract(actual, cfg["target"][:2])) <= upper
        and np.linalg.norm(np.subtract(info["target"][:2], cfg["target"][:2])) <= 0.010
        and np.linalg.norm(np.subtract(info["initial_rgbd_center"], cfg["start"])) <= 0.010
    )
    protected = True
    if ticks:
        timeline = _rows(folder / "substeps.jsonl")[:ticks]
        packets = _rows(folder / "requests.jsonl")
        replies = _rows(folder / "replies.jsonl")
        widths = [
            replies[r["id"]]["value"]["opening"]
            for r in packets
            if r["op"] == "robot" and r["step"] <= ticks
        ]
        protected = bool(
            widths
            and min(widths) >= 0.75
            and all(
                r["value"][-1] == 1.0 for r in packets if r["op"] == "move" and r["step"] < ticks
            )
            and all(row["jaw"] >= 0.75 for row in physical_rows[:ticks])
            and all(
                "giver" not in s["touched"]
                and np.linalg.norm(np.subtract(s["cube"][:2], cfg["start"][:2])) <= 0.010
                and s["tcp"][2] - s["cube"][2] - 0.025 >= 0.08
                for row in timeline
                for s in row["samples"]
            )
        )
    passed = bool(
        inside
        and protected
        and info.get("marker_retained") is True
        and native["ipc_ok"] is True
        and first_ik is not None
    )
    return dict(
        summary,
        passed=passed,
        position_ok=inside,
        protected=protected,
        placement_upper=upper,
        errors=points,
        edges=endpoint["edge_runs"],
        direct=endpoint["direct"],
    )
