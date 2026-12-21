"""Independent, seeded-only admission of Stage 5 development layouts."""

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
import math
import re
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from vericap_aspire_worker import Episode, initial_state, seed_reset
from vericap_program_pilot import development_backend, development_lane

from cap_harness.artifacts import atomic_json
from cap_harness.libero.seeded_placement import horizontal_base
from cap_harness.validation.evaluators.bddl_declarations import parse_bddl_text
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.validation.evaluators.common_physics import physics_env
from cap_harness.validation.evaluators.development import FIXTURE_POLICY, fixture_role
from cap_harness.validation.evaluators.scene_audit import free_joints, spatial_precondition
from cap_harness.vericap.programs.recovery_audit import initial_state_digest


def read(path):
    return json.loads(path.read_text())


def _table_loads(model, data):
    import mujoco

    result = {}
    for i, c in enumerate(data.contact):
        first, second = (int(model.geom_bodyid[g]) for g in c.geom)
        for support, geom, body, direction in (
            (first, c.geom1, second, 1),
            (second, c.geom2, first, -1),
        ):
            if model.body_weldid[support] != 0 or model.body_mass[body] <= 0:
                continue
            if not horizontal_base(model, geom):
                continue
            if direction * c.frame[2] < 0.7:
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, f)
            load = direction * (c.frame.reshape(3, 3)[:, 2] @ f[:3])
            name = model.body(body).name
            weight = model.body_subtreemass[body] * np.linalg.norm(model.opt.gravity)
            result[name] = result.get(name, 0.0) + float(load / weight)
    return result


def inspect_free_bodies(env, header, initial):
    """Require stationary free bodies and independent support for corrected table placements."""
    m, d = env.sim.model._model, env.sim.data._data
    loads = _table_loads(m, d)
    placement = header["placement"]
    corrections = placement["changes"]
    history = np.asarray(placement["reset_qpos"], float)
    if (
        history.shape != (10, m.nq)
        or not np.isfinite(history).all()
        or not np.array_equal(history[-1], header["qpos"])
    ):
        raise ValueError("missing or inconsistent reset window")
    affected = {c["upper"] for c in corrections} | {
        c["lower"] for c in corrections if not c["lower_fixed"]
    }
    table = {
        s[1]
        for s in initial
        if len(s) == 3 and s[0] == "on" and ("table_" in s[2] or s[2].startswith("floor_"))
    }
    records = []
    for name, adr in free_joints(env.sim.model).items():
        j = np.flatnonzero(m.jnt_qposadr == adr).item()
        dof = m.jnt_dofadr[j]
        body = m.body(m.jnt_bodyid[j]).name
        speed = float(np.linalg.norm(d.qvel[dof : dof + 3]))
        omega = float(np.linalg.norm(d.qvel[dof + 3 : dof + 6]))
        xyz = history[-3:, adr : adr + 3]
        rot = Rotation.from_quat(np.roll(history[-3:, adr + 3 : adr + 7], -1, axis=1))
        axes = rot.as_matrix()[:, :, 2]
        drift = float(np.max(np.linalg.norm(xyz - xyz[0], axis=1)))
        tilt = float(np.max(np.arccos(np.clip(axes @ axes[0], -1.0, 1.0))))
        settled = (
            speed <= 0.05
            and omega / 20 <= math.radians(15)
            and drift <= 0.02
            and tilt <= math.radians(15)
        )
        required = body in affected and name in table
        support = loads.get(body, 0.0)
        records.append(
            dict(
                instance=name,
                body=body,
                speed_m_s=speed,
                omega_rad_s=omega,
                final_three_drift_m=drift,
                final_three_tilt_rad=tilt,
                corrected=body in affected,
                stationary=settled,
                table_required=required,
                table_fraction=support,
                valid=bool(settled and (not required or support >= 0.5)),
            )
        )
    if affected - {r["body"] for r in records}:
        raise ValueError("a corrected body is not in the free-body inventory")
    return records


def reference_evidence(env, positions, text, subject, initial):
    if not subject:
        return dict(valid=True, predicate=None)
    spatial = spatial_precondition(text, positions, subject)
    if not spatial["valid"] or spatial.get("predicate"):
        return spatial
    peers = [k for k in positions if k.rpartition("_")[0] == subject.rpartition("_")[0]]
    if len(peers) < 2:
        return spatial
    # The source relation comes only from the independent task design. Do
    # not mistake a planned destination for the subject's initial relation.
    facts = [p for p in initial if len(p) == 3 and p[0] in ("in", "on") and p[1] == subject]
    if len(facts) != 1:
        return dict(valid=False, reason="ambiguous_initial_predicate")
    op, _, ref = facts[0]
    if "table_center" in ref:
        matches = [p for p in peers if np.linalg.norm(np.asarray(positions[p])[:2]) < 0.10]
    elif "table_" in ref:
        return spatial
    else:
        try:
            matches = [p for p in peers if env._eval_predicate((op, p, ref))]
        except (AttributeError, KeyError, TypeError, ValueError):
            return dict(valid=False, reason="unavailable_initial_predicate")
    return dict(valid=matches == [subject], predicate=op, reference=ref, matches=matches)


def initial_visibility(env, ep, decl, camera):
    """Count rendered target pixels in the evaluator process only.

    This is a necessary visibility check, not a policy detection or binding.
    The policy process never receives a segmentation buffer or object IDs.
    """
    import mujoco

    model = env.sim.model._model
    seg = env.sim.render(
        width=ep.width, height=ep.height, camera_name=ep.camera, segmentation=True
    )[::-1]
    if seg.shape != (ep.height, ep.width, 2):
        raise ValueError("invalid independent visibility buffer")
    ids = seg[:, :, 1]
    good = ((seg[:, :, 0] == int(mujoco.mjtObj.mjOBJ_GEOM))
            & (ids >= 0) & (ids < model.ngeom)
            & np.isfinite(camera.depth_m) & (camera.depth_m > 0))
    counts = np.bincount(ids[good], minlength=model.ngeom)
    rows = []
    for name in sorted(set(decl["released"])):
        pixels = sum(int(counts[i]) for i in np.flatnonzero(counts)
                     if model.body(model.geom_bodyid[i]).name.startswith(name + "_"))
        rows.append(dict(instance=name, pixels=pixels))
    return rows


def _role_checks(plan, env, ep, decl, camera):
    from cap_harness.validation.evaluators.scene_audit import FixtureAudit

    if plan["fixture_policy"] != FIXTURE_POLICY:
        raise ValueError("unrecognized fixture policy")
    audit = FixtureAudit(env.sim.model, env.sim.data.qpos)
    roles = [fixture_role(a["joint"], decl["native_goal"]) for a in audit.axes]
    visible = initial_visibility(env, ep, decl, camera)
    return dict(fixture_policy=FIXTURE_POLICY, fixture_roles=roles, visible=visible)


def panel_inventory(body_names, text, decl):
    """Derive physical roles from instance names, including fixed receiver bodies."""
    receivers = {v for k, v in decl["roles"].items() if k.startswith("receiver")}
    receivers.update(s["body"] for s in decl["support"] if s.get("body"))
    surfaces = receivers & {"table", "living_room_table", "main_table", "floor"}
    instances = {name.removesuffix("_main") for name in body_names
                 if name and name.endswith("_main")}
    anchors = set()
    for term in ("plate", "ramekin", "cookies", "stove", "cabinet", "caddy", "rack", "wine bottle", "microwave"):
        if not re.search(rf"\b{term}s?\b", text.lower()):
            continue
        label = term.replace(" ", "_")
        matches = {name for name in instances if re.search(rf"(?:^|_){label}_\d+$", name)}
        if not matches:
            raise ValueError(f"missing reference body: {term}")
        anchors.update(matches)
    required = (receivers - surfaces) | anchors | set(decl["released"])
    return dict(receivers=sorted(receivers), anchors=sorted(anchors), required=sorted(required),
                support_surface_only=sorted(surfaces))


def panel_references(env, positions, text, decl, initial, ep, camera):
    """Record all required identities privately, including both sides of a placement."""
    items = [spec["item"] for spec in decl["support"]]
    if len(set(items)) != len(items) or not set(items) <= positions.keys():
        raise ValueError("missing or repeated placement subject")
    inventory = panel_inventory(env.sim.model.body_names, text, decl)
    visibility = initial_visibility(env, ep, {"released": inventory["required"]}, camera)
    subjects = []
    for name in items:
        evidence = reference_evidence(env, positions, text, name, initial)
        subjects.append(dict(instance=name, evidence=evidence))
    plates = sorted(k for k in inventory["receivers"] if k.startswith("plate_"))
    if len(plates) == 2:
        if not all(k in positions for k in plates) or positions[plates[1]][1] - positions[plates[0]][1] < .035:
            raise ValueError("ambiguous or inverted left and right receivers")
    return dict(subjects=subjects, **inventory,
                bodies=[n for n in env.sim.model.body_names if n and n.endswith("_main")],
                visibility=visibility, positions=[dict(instance=k, xyz=v) for k, v in positions.items()],
                valid=all(s["evidence"]["valid"] for s in subjects)
                and bool(visibility) and all(r["pixels"] > 0 for r in visibility))


def reset_check(folder, plan, row):
    import mujoco

    start = time.monotonic()
    ep = Episode(**row["episode"])
    if (
        ep.init_mode != "seeded"
        or ep.benchmark != "libero-pro"
        or ep.max_steps != 2200
        or plan["phase"] != "dev"
        or plan["mujoco_version"] != mujoco.mj_versionString()
    ):
        raise ValueError("invalid development reset")
    path = folder / "check" / row["case"] / f"{row['slot']:04d}"
    path.mkdir(parents=True)
    cls = development_backend(folder, dict(row, case="check/" + row["case"]), "check", plan)
    sim = cls(
        camera_width=ep.width,
        camera_height=ep.height,
        horizon=ep.horizon,
        init_mode="seeded",
        continue_on_success=True,
        defer_images=True,
    )
    try:
        if v := row.get("variant_v5"):
            decl = read(folder / "dev-declarations.json")["declarations"][v["declaration_scope"]]
            source = folder / v["bddl_relpath"]
        else:
            decl = common_declaration(ep.scope)
            source = sim.registry.resolve((ep.suite, ep.task_id)).bddl_path
        initial = parse_bddl_text(source.read_text()).init_predicates
        seed_reset(ep.seed)
        sim.reset((ep.suite, ep.task_id), ep.seed)
        state = initial_state(sim, ep)
        obs = sim.get_observation()
        camera = obs.cameras[ep.camera]
        Image.fromarray(camera.rgb).save(path / "initial.png")
        text = obs.task_context.language
        expected = (v or row).get("instruction") or text
        depth = int((np.isfinite(camera.depth_m) & (camera.depth_m > 0)).sum())
        env = physics_env(sim)
        positions = {k: state["qpos"][i : i + 3] for k, i in free_joints(env.sim.model).items()}
        subject = (decl["support"] or [{}])[0].get("item")
        spatial = reference_evidence(env, positions, text, subject, initial)
        bodies = inspect_free_bodies(env, state, initial)
        checks = dict(
            reference=spatial["valid"],
            not_yet_solved=not sim.check_success(),
            instruction=text == expected,
            depth=depth > 0,
            procedural=state["selected_init_state_index"] is None,
            finite=bool(np.isfinite(state["qpos"] + state["qvel"]).all()),
            bodies=all(b["valid"] for b in bodies),
        )
        extra = {}
        if "fixture_policy" in plan:
            extra = _role_checks(plan, env, ep, decl, camera)
            checks["visibility"] = bool(extra["visible"]) and all(
                v["pixels"] > 0 for v in extra["visible"]
            )
        if plan.get("stage") == "5-initial":
            refs = panel_references(env, positions, text, decl, initial, ep, camera)
            extra["panel_references"] = refs
            checks["panel_references"] = refs["valid"]
        record = dict(
            mujoco_version=mujoco.mj_versionString(),
            episode=ep.identity(),
            instruction=text,
            expected_instruction=expected,
            case=row["case"],
            checks=checks,
            spatial=spatial,
            valid=all(checks.values()),
            free_bodies=bodies,
            digest=initial_state_digest(state),
            valid_depth=depth,
            state=state,
            elapsed_s=time.monotonic() - start,
            **extra,
        )
        atomic_json(path / "initial.json", record)
        return record
    finally:
        sim.close()


def check_group(folder, plan):
    """Bind each planned episode to a reset. Retain rejected cases before controls."""
    if not 1 <= plan["jobs"] <= 8:
        raise ValueError("invalid preflight parallelism")
    atomic_json(folder / "design.json", plan)
    groups = {}
    for row in plan["rows"]:
        key = json.dumps(
            [row["episode"], row.get("variant_v5"), row.get("instruction")], sort_keys=True
        )
        groups.setdefault(key, []).append(row)
    unique = [g[0] for g in groups.values()]
    with development_lane(), ProcessPoolExecutor(min(plan["jobs"], len(unique))) as pool:
        results = list(pool.map(_attempt_reset, repeat(folder), repeat(plan), unique))
    summary = []
    for group, record in zip(groups.values(), results, strict=True):
        if "reset_error" in record:
            summary.append(dict(record, cases=[r["case"] for r in group]))
            continue
        for row in group:
            row["expected_initial"] = record["digest"]
            row["reset_check"] = record["case"]
            if "fixture_policy" in plan:
                row["fixture_policy"] = record["fixture_policy"]
                row["fixture_roles"] = record["fixture_roles"]
        summary.append(
            dict(
                cases=[r["case"] for r in group],
                valid=record["valid"],
                checks=record["checks"],
                initial=record["digest"],
                spatial=record["spatial"],
                elapsed_s=record["elapsed_s"],
                free_bodies=record["free_bodies"],
                placement=record["state"].get("placement"),
            )
        )
    atomic_json(folder / "preflight.json", summary)
    return summary


def _attempt_reset(folder, plan, row):
    """A rejected geometry must leave its own receipt and keep the other denominators."""
    start = time.monotonic()
    try:
        return reset_check(folder, plan, row)
    except ValueError as exc:
        failure = dict(
            case=row["case"], episode=row["episode"], valid=False, reset_error=str(exc),
            checks={"reset": False}, spatial=None, elapsed_s=time.monotonic() - start,
        )
        path = folder / "check" / row["case"] / f"{row['slot']:04d}"
        path.mkdir(parents=True, exist_ok=True)
        atomic_json(path / "rejected.json", failure)
        return failure


def verify_reset(folder, plan, row):
    """Reopen the independent reset before allowing a registered native worker."""
    if not row.get("expected_initial") or not row.get("reset_check"):
        raise ValueError("missing independent reset")
    path = folder / "check" / row["reset_check"] / f"{row['slot']:04d}" / "initial.json"
    receipt = read(path)
    state = receipt["state"]
    text = row.get("variant_v5", row).get("instruction")
    checks = {"reference", "not_yet_solved", "instruction", "depth", "procedural", "finite", "bodies"}
    if plan.get("stage") == "5-initial":
        checks.add("panel_references")
        refs = receipt["panel_references"]
        if v := row.get("variant_v5"):
            decl = read(folder / "dev-declarations.json")["declarations"][v["declaration_scope"]]
        else:
            decl = common_declaration(Episode(**row["episode"]).scope)
        inventory = panel_inventory(refs["bodies"], receipt["instruction"], decl)
        if (refs["valid"] is not True or not refs["visibility"]
                or any(refs[k] != val for k, val in inventory.items())
                or [v["instance"] for v in refs["visibility"]] != inventory["required"]
                or [s["instance"] for s in refs["subjects"]] != [s["item"] for s in decl["support"]]
                or any(v["pixels"] <= 0 for v in refs["visibility"])
                or any(s["evidence"]["valid"] is not True for s in refs["subjects"])):
            raise ValueError("missing panel reference")
    if "fixture_policy" in plan or "fixture_policy" in row or "fixture_policy" in receipt:
        checks.add("visibility")
        if (
            not plan.get("fixture_policy") == receipt.get("fixture_policy") == row.get("fixture_policy") == FIXTURE_POLICY
            or receipt.get("fixture_roles") != row["fixture_roles"]
            or not receipt.get("visible")
            or any(v["pixels"] <= 0 for v in receipt["visible"])
        ):
            raise ValueError("unverified fixture obligations or visibility")
    if (
        receipt["episode"] != row["episode"]
        or receipt["case"] != row["reset_check"]
        or receipt["mujoco_version"] != plan["mujoco_version"]
        or state["placement"]["version"] != plan["placement_version"]
        or receipt["digest"] != row["expected_initial"]
        or initial_state_digest(state) != receipt["digest"]
        or (text is not None and text != receipt["instruction"])
        or state["selected_init_state_index"] is not None
        or state["reset_ticks"] != 10
        or receipt["valid"] is not True
        or set(receipt["checks"]) != checks
        or not all(v is True for v in receipt["checks"].values())
        or not all(b["valid"] is True for b in receipt["free_bodies"])
    ):
        raise ValueError("unverified independent reset")
