"""Independent, seeded-only admission of Stage 5 development layouts."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
import math
import os
import re
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from vericap_aspire_worker import Episode, initial_state, seed_reset
from vericap_program_pilot import development_backend, development_lane

from cap_harness.artifacts import atomic_json
from cap_harness.libero.seeded_placement import PlacementConflict, horizontal_base
from cap_harness.validation.evaluators.bddl_declarations import parse_bddl_text
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.validation.evaluators.common_physics import physics_env
from cap_harness.validation.evaluators.development import FIXTURE_POLICY, fixture_role
from cap_harness.validation.evaluators.scene_audit import free_joints, spatial_precondition
from cap_harness.vericap.programs.recovery_audit import initial_state_digest


def read(path):
    return json.loads(path.read_text())


def workspace_sampling(env, state, addresses):
    """Record the sampler frame on the evaluator side, without changing any admission rule."""
    raw = (state.get("placement") or {}).get("sampled_qpos")
    initializer = getattr(env, "placement_initializer", None)
    if raw is None or initializer is None:
        return []
    records = []
    for name, sampler in getattr(initializer, "samplers", {}).items():
        options = getattr(initializer, "sample_args", {}).get(name) or {}
        if options.get("reference") is not None:
            continue
        number = getattr(sampler, "idx", None)
        if not isinstance(number, (int, np.integer)) or isinstance(number, bool):
            continue
        ranges = [getattr(sampler, axis, ()) for axis in ("x_ranges", "y_ranges")]
        if any(axis is None or not 0 <= number < len(axis) for axis in ranges):
            continue
        box = np.asarray([axis[number] for axis in ranges], float)
        origin = np.asarray(getattr(sampler, "reference_pos", None), float)
        if box.shape != (2, 2) or origin.shape != (3,) or not np.isfinite(np.r_[box.ravel(), origin]).all():
            continue
        for obj in getattr(sampler, "mujoco_objects", ()):
            key = obj.name
            if key not in addresses:
                continue
            address = int(addresses[key])
            pos = np.asarray(raw[address:address+2], float)
            inset = bool(sampler.ensure_object_boundary_in_range)
            radius = float(obj.horizontal_radius)
            if pos.shape != (2,) or not np.isfinite(np.r_[pos, radius]).all():
                continue
            effective = box + (np.array([radius, -radius]) if inset else 0.)
            records.append(dict(instance=key, sampler=type(sampler).__name__, qpos_index=address,
                                reference_xyz=origin.tolist(), range_index=int(number),
                                ranges_xy=box.tolist(), sampled_world_xy=pos.tolist(),
                                sampled_local_xy=(pos-origin[:2]).tolist(), radius_m=radius,
                                boundary_inset=inset, effective_ranges_xy=effective.tolist(),
                                inverted=bool(np.any(effective[:,0] > effective[:,1]))))
    return records


def _table_loads(model, data, *, surfaces=None):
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
            if (not horizontal_base(model, geom)
                    and model.body(support).name not in {"study_table", "kitchen_table"}):
                continue
            if direction * c.frame[2] < 0.7:
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, f)
            load = direction * (c.frame.reshape(3, 3)[:, 2] @ f[:3])
            name = model.body(body).name
            weight = model.body_subtreemass[body] * np.linalg.norm(model.opt.gravity)
            fraction = float(load / weight)
            result[name] = result.get(name, 0.0) + fraction
            if surfaces is not None:
                key = model.body(support).name
                row = surfaces.setdefault(name, {})
                row[key] = row.get(key, 0.) + fraction
    return result


def inspect_free_bodies(env, header, initial):
    """Require stationary free bodies and independent support for corrected table placements."""
    m, d = env.sim.model._model, env.sim.data._data
    surfaces = {}
    loads = _table_loads(m, d, surfaces=surfaces)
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
                table_loads=surfaces.get(body, {}),
                valid=bool(settled and (not required or support >= 0.5)),
            )
        )
    if affected - {r["body"] for r in records}:
        raise ValueError("a corrected body is not in the free-body inventory")
    return records


def _pot_sides(text):
    matches = list(re.finditer(r"\b(left|right)(?:most)?\s+(?:moka|coffee)\s+pot\b", text.lower()))
    sides = [m.group(1) for m in matches]
    if len(matches) > 1 and (len(matches) != 2 or len(set(sides)) != 2
            or not re.search(r"\bthen\b", text[matches[0].end():matches[1].start()].lower())):
        raise ValueError("ambiguous side-qualified pots")
    return sides


def _pot_reference(positions, subject, side):
    peers = {k: np.asarray(v, float) for k, v in positions.items() if re.fullmatch(r"moka_pot_\d+", k)}
    if (len(peers) != 2 or subject not in peers
            or any(p.ndim != 1 or p.size < 2 or not np.isfinite(p).all() for p in peers.values())):
        return dict(valid=False, reason="incomplete_pot_pair")
    left, right = sorted(peers, key=lambda k: peers[k][1])
    gap = float(peers[right][1] - peers[left][1])
    selected = left if side == "left" else right
    return dict(valid=gap >= .035 and selected == subject, predicate=side,
                y_gap_m=gap, matches=[selected] if gap >= .035 else [], peers=[left, right])


def reference_evidence(env, positions, text, subject, initial, *, subjects=None):
    if sides := _pot_sides(text):
        if len(sides)>1 and (subjects is None or len(set(subjects))!=2 or subject not in subjects):
            return dict(valid=False, reason="incomplete_ordered_pair")
        return _pot_reference(positions, subject, sides[subjects.index(subject) if len(sides)>1 else 0])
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
    surfaces = receivers & {"table", "living_room_table", "main_table", "floor", "study_table", "kitchen_table"}
    instances = {name.removesuffix("_main") for name in body_names
                 if name and name.endswith("_main")}
    anchors = set()
    if sides := _pot_sides(text):
        pots = {n for n in instances if re.fullmatch(r"moka_pot_\d+", n)}
        targets = [s["item"] for s in decl["support"]]
        if (len(pots)!=2 or len(targets)!=len(sides) or len(set(targets))!=len(targets)
                or not set(targets)<=pots):
            raise ValueError("selected pots need two distinct visible instances and bound placements")
        if len(sides)==1 and not any(p.get("object") in pots-{targets[0]}
                                    for p in decl.get("protect", {}).values()):
            raise ValueError("missing protection for the other pot")
        if len(sides)==2:
            actual = [p[1] for p in decl["native_goal"] if p[0]=="on"]
            if (actual != targets or "stove_on" not in decl["protect"]
                    or any("placed_"+name not in decl["protect"] for name in targets)):
                raise ValueError("missing ordered pot support or continuous protection")
        anchors.update(pots)
    terms = re.sub(r"\bcooktop\b", "stove", text.lower())
    for term in ("plate", "ramekin", "cookies", "stove", "cabinet", "caddy", "rack", "wine bottle", "microwave"):
        if not re.search(rf"\b{term}s?\b", terms):
            continue
        label = term.replace(" ", "_")
        matches = {name for name in instances if re.search(rf"(?:^|_){label}_\d+$", name)}
        if not matches:
            raise ValueError(f"missing reference body: {term}")
        anchors.update(matches)
    required = (receivers - surfaces) | anchors | set(decl["released"])
    return dict(receivers=sorted(receivers), anchors=sorted(anchors), required=sorted(required),
                support_surface_only=sorted(surfaces))


def _panel_support_valid(text, decl, anchors, bodies):
    # These transfers start on a worktop. Visibility of a named table mesh
    # cannot establish that the item is independently supported.
    required = {s["item"]: s["body"] for s in decl["support"] if s.get("body") in ("study_table", "kitchen_table")}
    if _pot_sides(text):
        required.update({k: "kitchen_table" for k in anchors if re.fullmatch(r"moka_pot_\d+", k)})
    records = {b["instance"]: b for b in bodies}
    for name, surface in required.items():
        loads = records.get(name, {}).get("table_loads", {})
        # The kitchen model names the static body "table" and the BDDL
        # names the workspace "kitchen_table". A floor contact cannot qualify.
        candidates = ("table", "kitchen_table") if surface == "kitchen_table" else (surface,)
        if not any(np.isfinite(f := loads.get(k, 0.)) and f >= .5 for k in candidates):
            return False
    return True


def panel_references(env, positions, text, decl, initial, ep, camera):
    """Record all required identities privately, including both sides of a placement."""
    items = [spec["item"] for spec in decl["support"]]
    if len(set(items)) != len(items) or not set(items) <= positions.keys():
        raise ValueError("missing or repeated placement subject")
    inventory = panel_inventory(env.sim.model.body_names, text, decl)
    visibility = initial_visibility(env, ep, {"released": inventory["required"]}, camera)
    subjects = []
    for name in items:
        evidence = reference_evidence(env, positions, text, name, initial, subjects=items)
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


def _initial_panel(plan):
    stage = plan.get("stage")
    if isinstance(stage, str) and stage.startswith("5-initial") and stage != "5-initial":
        raise ValueError("use stage 5-initial for panel reference checks")
    return stage in ("5-initial", "5-selection", "5-ordered-regression") or plan.get("channel") == "codex_subscription"


def verify_order_binding(variant, decl):
    """Catch a split order registration before spending a reset or control."""
    design = variant.get("design_obligations", {})
    if "required_order" not in variant and "required_order" not in design:
        return
    order = variant.get("required_order")
    if not isinstance(order, list) or order != design.get("required_order"):
        raise ValueError("placement order differs from design")
    from vericap_formal_variants import ordered_obligations

    expected = ordered_obligations(decl, order)
    if any(design.get(k) != v for k, v in expected.items()):
        raise ValueError("ordered obligations differ from declaration")


def _verify_workspace(folder, plan, row, receipt=None):
    if "workspace_specs" not in plan:
        return None
    if not _initial_panel(plan) or not row.get("variant_v5"):
        raise ValueError("direct workspace binding requires a registered panel variant")
    from vericap_workspace_bounds import verify_regions

    text = (folder / row["variant_v5"]["bddl_relpath"]).read_text()
    verify_regions(text, plan["workspace_specs"], receipt)
    return text


def reset_check(folder, plan, row):
    import mujoco

    panel = _initial_panel(plan)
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
    workspace = _verify_workspace(folder, plan, row)
    v = row.get("variant_v5")
    if v:
        decl = read(folder / "dev-declarations.json")["declarations"][v["declaration_scope"]]
        verify_order_binding(v, decl)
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
        if v:
            source = folder / v["bddl_relpath"]
        else:
            decl = common_declaration(ep.scope)
            source = sim.registry.resolve((ep.suite, ep.task_id)).bddl_path
        initial = parse_bddl_text(source.read_text()).init_predicates
        seed_reset(ep.seed)
        center = plan.get("workspace_sampling") == "center-workspace-v1"
        if center:
            from cap_harness.libero.workspace_center import workspace_rows

            sim.trace_development_geometry = True
        try:
            sim.reset((ep.suite, ep.task_id), ep.seed)
        except PlacementConflict as exc:
            if center and exc.evidence and "raw_sample" in exc.evidence:
                exc.evidence["workspace"] = workspace_rows(
                    physics_env(sim), exc.evidence["raw_sample"]["qpos"]
                )
                if (plan.get("geometry_policy") == "mechanical-first-v1"
                        and exc.evidence["reason"] == "constrained"):
                    from cap_harness.libero.fixture_sample import fixture_sample

                    exc.evidence["fixture"] = fixture_sample(physics_env(sim), exc.evidence)
            raise
        state = initial_state(sim, ep)
        obs = sim.get_observation()
        camera = obs.cameras[ep.camera]
        Image.fromarray(camera.rgb).save(path / "initial.png")
        text = obs.task_context.language
        expected = (v or row).get("instruction") or text
        depth = int((np.isfinite(camera.depth_m) & (camera.depth_m > 0)).sum())
        env = physics_env(sim)
        addresses = free_joints(env.sim.model)
        positions = {k: state["qpos"][i : i + 3] for k, i in addresses.items()}
        subject = (decl["support"] or [{}])[0].get("item")
        spatial = reference_evidence(env, positions, text, subject, initial,
                                     subjects=[s["item"] for s in decl["support"]])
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
        if panel:
            if center:
                raw = getattr(sim, "_original_placement", {}).get("qpos", state["placement"]["sampled_qpos"])
                extra["raw_sample_qpos"] = raw
                extra["workspace_sampling"] = workspace_rows(env, raw)
            else:
                extra["workspace_sampling"] = workspace_sampling(env, state, addresses)
            refs = panel_references(env, positions, text, decl, initial, ep, camera)
            refs["valid"] &= _panel_support_valid(text, decl, refs["anchors"], bodies)
            for point in refs["positions"]:
                point["qpos_index"] = int(addresses[point["instance"]])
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
        if workspace is not None:
            from vericap_workspace_bounds import verify_regions

            try:
                verify_regions(workspace, plan["workspace_specs"], record)
                checks["workspace_bounds"] = True
            except (KeyError, ValueError, TypeError) as exc:
                checks["workspace_bounds"] = False
                record.update(valid=False, workspace_rejection=str(exc))
        atomic_json(path / "initial.json", record)
        return record
    finally:
        sim.close()


def check_group(folder, plan, *, persist=True, lane=None):
    """Bind each planned episode to a reset. Retain rejected cases before controls."""
    if not 1 <= plan["jobs"] <= 8:
        raise ValueError("invalid preflight parallelism")
    _initial_panel(plan)
    if persist:
        atomic_json(folder / "design.json", plan)
    groups = {}
    for row in plan["rows"]:
        key = json.dumps(
            [row["episode"], row.get("variant_v5"), row.get("instruction")], sort_keys=True
        )
        groups.setdefault(key, []).append(row)
    unique = [g[0] for g in groups.values()]
    with development_lane(inherited=lane), ProcessPoolExecutor(min(plan["jobs"], len(unique))) as pool:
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
    if persist:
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
        if isinstance(exc, PlacementConflict) and exc.evidence:
            # Only the independent preflight side retains raw rejected coordinates.
            evidence = json.dumps(exc.evidence, allow_nan=False, sort_keys=True).encode() + b"\n"
            target = path / "placement-conflict.json"
            with os.fdopen(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
                stream.write(evidence)
                stream.flush()
                os.fsync(stream.fileno())
            failure["placement_conflict_sha256"] = hashlib.sha256(evidence).hexdigest()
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
    if v := row.get("variant_v5"):
        decl = read(folder / "dev-declarations.json")["declarations"][v["declaration_scope"]]
        verify_order_binding(v, decl)
    if "workspace_specs" in plan:
        _verify_workspace(folder, plan, row, receipt)
        checks.add("workspace_bounds")
    if _initial_panel(plan):
        checks.add("panel_references")
        refs = receipt.get("panel_references")
        if not refs or not refs.get("positions"):
            raise ValueError("missing panel reference")
        points = refs["positions"]
        if ([p["instance"] for p in points] != [b["instance"] for b in receipt["free_bodies"]]
                or len({p["qpos_index"] for p in points}) != len(points)
                or any(type(i := p["qpos_index"]) is not int or i < 9 or i+7 > len(state["qpos"])
                       or state["qpos"][i:i+3] != p["xyz"] for p in points)):
            raise ValueError("inconsistent panel position")
        if not v:
            decl = common_declaration(Episode(**row["episode"]).scope)
        inventory = panel_inventory(refs["bodies"], receipt["instruction"], decl)
        if sides := _pot_sides(receipt["instruction"]):
            poses = {p["instance"]: p["xyz"] for p in points}
            evidence = [_pot_reference(poses, spec["item"], side)
                        for spec,side in zip(decl["support"],sides,strict=True)]
            if not all(e["valid"] for e in evidence) or [s["evidence"] for s in refs["subjects"]] != evidence:
                raise ValueError("inconsistent selected pot reference")
        if (refs["valid"] is not True or not refs["visibility"]
                or not _panel_support_valid(receipt["instruction"], decl, inventory["anchors"], receipt["free_bodies"])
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
