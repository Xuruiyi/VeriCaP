"""Run and read the common ten-tick evaluator outside the strategy process."""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.release import is_technical_receipt, score_run_receipt

from .evaluators.common_declarations import DECLARATION_VERSION, common_declaration
from .evaluators.common_physics import PhysicsSamples, physics_env, score_protection
from .evaluators.contact_score import SETTLEMENT_TICKS, conjunction

LEGACY_PROTOCOL = "vericap-common-ten-v1"
PROTOCOL = "vericap-common-ten-v2"
STATE_TOLERANCE = 1e-6
LAYOUT_FIELDS = ("body_pos", "body_quat", "geom_pos", "geom_quat", "geom_size")
_UNSPECIFIED = object()


def capture_replay_state(adapter, *, include_layout=True):
    """Capture exact endpoints in the evaluator-only state file."""
    sim = physics_env(adapter).sim
    state = {"qpos": sim.data.qpos.tolist(), "qvel": sim.data.qvel.tolist()}
    model = getattr(sim, "model", None)
    if include_layout and all(hasattr(model, field) for field in LAYOUT_FIELDS):
        state["layout_state"] = {field: getattr(model, field).tolist() for field in LAYOUT_FIELDS}
    return state


def _state_error(observed, recorded, phase):
    if not isinstance(recorded, dict):
        raise ValueError(f"missing source {phase} state")
    errors = {}
    for field in ("qpos", "qvel"):
        actual, expected = np.asarray(observed[field]), np.asarray(recorded.get(field), dtype=float)
        if actual.ndim != 1 or not actual.size or actual.shape != expected.shape:
            raise ValueError(f"source {phase} {field} is missing or has a different shape")
        error = float(np.max(np.abs(actual - expected)))
        errors[field] = error
        if not np.isfinite(error):
            raise ValueError(f"source {phase} {field} is nonfinite")
    return errors


def _check_initial_layout(observed, recorded):
    actual = observed.get("layout_state")
    expected = recorded.get("layout_state")
    if not isinstance(actual, dict) or not isinstance(expected, dict) or expected.keys() != set(LAYOUT_FIELDS):
        raise ValueError("source or replay initial model layout is missing")
    for field in LAYOUT_FIELDS:
        before, after = np.asarray(expected[field], dtype=float), np.asarray(actual[field], dtype=float)
        if not before.size or not np.all(np.isfinite(before)) or not np.array_equal(before, after):
            raise ValueError(f"replay initial model layout differs from the source at {field}")


def _declaration_protocol(declaration):
    version = (declaration or {}).get("declaration_version", 1)
    return f"vericap-common-ten-v{version}"


def _check_declaration(declaration):
    protocol = _declaration_protocol(declaration)
    if declaration["window_ticks"] != SETTLEMENT_TICKS or declaration["goal"] != "native":
        raise ValueError("unsupported common score declaration")
    if protocol == PROTOCOL and declaration != common_declaration(declaration["scope"]):
        raise ValueError("common score declaration differs from the registered version")
    if protocol not in (LEGACY_PROTOCOL, PROTOCOL):
        raise ValueError("unsupported common score declaration version")


def _first(goals, offset=0):
    return next((step for step, verdict in enumerate(goals, offset) if verdict is True), None)


def _label(record, key):
    value = record.get(key)
    if value is not None and type(value) is not bool:
        raise ValueError(f"{key} must be Boolean or null")
    return value


def _allowed_support(row, spec):
    sample = row["support"].get(spec["item"], {})
    value = sample.get("weight_fraction")
    if value is None:
        result = None
    elif type(value) not in (float, int) or not np.isfinite(value):
        raise ValueError("invalid support weight fraction")
    else:
        result = value >= spec["minimum_weight_fraction"]
    if _label(sample, "supported") is not result:
        raise ValueError("support verdict disagrees with measured weight fraction")
    return result


def _score_wipe(samples, strategy_steps, markers):
    if markers is None:
        return None
    if not isinstance(markers, list) or not markers or any(not isinstance(name, str) for name in markers):
        raise ValueError("invalid initial spill regions")
    required = set(markers)
    if len(required) != len(markers):
        raise ValueError("duplicate initial spill regions")
    previous = set()
    witnessed = set()
    unknowable = set()
    contiguous = True
    for step, row in enumerate(samples):
        if row is None:
            contiguous = False
            continue
        names = row["cleared_regions"]
        cleared = set(names)
        if len(cleared) != len(names) or not cleared <= required or not previous <= cleared:
            raise ValueError("invalid or nonmonotone wiped region evidence")
        contact = _label(row, "tool_surface_contact")
        if step == 0 and cleared:
            raise ValueError("wipe regions were already cleared at reset")
        if 0 < step <= strategy_steps:
            newly_cleared = cleared - previous
            if not contiguous or contact is None:
                unknowable.update(newly_cleared)
            elif contact is True:
                witnessed.update(newly_cleared)
        previous = cleared
        contiguous = True
    if witnessed == required:
        return True
    if samples[strategy_steps] is not None and required - (witnessed | unknowable):
        return False
    return None


def _score_handover(samples, strategy_steps, clearance):
    def grasp_state(row):
        if row is None:
            return None, None, None
        height = row["clearance_m"]
        if type(height) not in (int, float) or not np.isfinite(height):
            raise ValueError("invalid hammer clearance")
        return _label(row, "primary_grasp"), _label(row, "secondary_handle_grasp"), height > clearance

    states = [grasp_state(row) for row in samples]
    lift = _first([conjunction((giver, receiving is False if receiving is not None else None, raised))
                   for giver, receiving, raised in states[:strategy_steps + 1]])
    overlap = None if lift is None else _first(
        [conjunction(state) for state in states[lift + 1:strategy_steps + 1]], lift + 1,
    )
    stop = conjunction(
        conjunction((giver is False if giver is not None else None, receiving, raised))
        for giver, receiving, raised in states[strategy_steps:]
    )
    incomplete = any(None in state for state in states[:strategy_steps + 1])
    transferred = (overlap is not None and overlap < strategy_steps) or (None if incomplete else False)
    return conjunction((transferred, stop))


def _score_physics(receipt, declaration, strategy_steps):
    trace = receipt["physical_trace"]
    if len(trace) != strategy_steps + SETTLEMENT_TICKS + 1:
        raise ValueError("incomplete physical obligation evidence")
    values = {}
    for name, spec in declaration["physical"].items():
        if name == "seated_square_nut":
            values[name] = conjunction(_label(row, name) for row in trace[strategy_steps:])
        elif name == "wiped_by_tool":
            values[name] = _score_wipe([row.get(name) for row in trace], strategy_steps, receipt.get("spill_regions"))
        elif name == "handed_over_handle":
            values[name] = _score_handover([row.get(name) for row in trace], strategy_steps, spec["clearance_m"])
    return values


def frozen_stage_anchors(declaration, audit):
    """Extract frozen DAG boundaries. Replay must still corroborate the relation."""
    starts = {}
    for name, spec in declaration["protect"].items():
        stage = spec.get("stage")
        if stage is None:
            continue
        relation = stage["dag_relation"]
        boundary = f"stage_end:{stage['dag_stage']}"
        start = audit["protection_start"].get(relation)
        starts[name] = start
        if start is None:
            continue
        samples = [row for row in audit["boundaries"] if row["boundary"] == boundary]
        if (len(samples) != 1 or samples[0]["step"] != start
                or samples[0]["native_relations"].get(relation) is not True
                or audit["window_ticks"] != spec["establish_ticks"]):
            raise ValueError(f"frozen stage boundary conflicts with its obligation for {name}")
    return starts


def score_common_receipt(receipt):
    """Derive the endpoints from complete stored evidence rather than cached labels."""
    if receipt["scoring_protocol"] not in (LEGACY_PROTOCOL, PROTOCOL):
        raise ValueError("unsupported common scoring protocol")
    if receipt.get("replay_status") != "complete":
        return {"independent_success": None, "score_status": receipt["replay_status"]}

    declaration = receipt["declaration"]
    _check_declaration(declaration)
    if receipt["scoring_protocol"] != _declaration_protocol(declaration):
        raise ValueError("common receipt protocol differs from the declaration version")
    current = receipt["scoring_protocol"] == PROTOCOL
    strategy_steps = receipt["strategy_steps"]
    goals = receipt["strategy_native_trace"]
    endpoint = receipt["endpoints"]
    protections = receipt["protection_trace"]
    if (type(strategy_steps) is not int or strategy_steps < 1 or len(goals) != strategy_steps + 1
            or len(protections) != strategy_steps + SETTLEMENT_TICKS + 1):
        raise ValueError("incomplete strategy or protection evidence")
    if [row["step"] for row in endpoint] != list(range(strategy_steps, strategy_steps + SETTLEMENT_TICKS + 1)):
        raise ValueError("stop and ten consecutive scoring samples are required")
    if any(type(goal) is not bool for goal in goals):
        raise ValueError("strategy native trace must be Boolean")
    window = [_label(row, "native_goal") for row in endpoint]
    if goals[-1] is not window[0]:
        raise ValueError("strategy and endpoint evidence disagree at stop")

    release = {role: conjunction(_label(row["released"], role) for row in endpoint)
               for role in declaration["released"]}
    support = {spec["item"]: conjunction(_allowed_support(row, spec) for row in endpoint)
               for spec in declaration["support"]}
    stages = anchors = None
    physical = {}
    if current:
        if (receipt["replay_steps"] != strategy_steps or receipt["scoring_steps"] != SETTLEMENT_TICKS
                or receipt["initial_layout_matches"] is not True
                or any(receipt["initial_state_max_error"].values())
                or max(receipt["stop_state_max_error"].values()) > STATE_TOLERANCE):
            raise ValueError("common receipt has incomplete or inconsistent replay evidence")
        stages = receipt["protection_stage_trace"]
        if len(stages) != strategy_steps + 1:
            raise ValueError("incomplete stage-boundary evidence")
        anchors = receipt.get("protection_stage_anchors")
        physical = _score_physics(receipt, declaration, strategy_steps)
    protection = score_protection(protections, declaration["protect"], strategy_steps, stages=stages, anchors=anchors)
    stable = conjunction(window)
    verdict = conjunction((stable, *release.values(), *support.values(), *physical.values(),
                           *(row["satisfied"] for row in protection.values())))
    return {
        "strategy_native_first_success_step": _first(goals),
        "strategy_native_at_stop": window[0],
        "scoring_native_first_success_step": _first(window[1:], strategy_steps + 1),
        "scoring_native_final": window[-1],
        "scoring_native_ten_ticks": conjunction(window[1:]),
        "native_stable_at_stop_and_ten_ticks": stable,
        "released": release,
        "protection": protection,
        "allowed_support": support,
        **({"physical_obligations": physical, "not_applicable": declaration["not_applicable"]} if current else {}),
        "independent_success": verdict,
        "score_status": "unknown" if verdict is None else "true" if verdict else "false",
    }


def score_protection_sensitivity(receipt, audit):
    """Recompute historical anchors alongside the original common-ten verdict."""
    original = score_common_receipt(receipt)
    if receipt["scoring_protocol"] != LEGACY_PROTOCOL or receipt["replay_status"] != "complete":
        raise ValueError("protection sensitivity requires a complete historical common-ten receipt")
    declaration = common_declaration(receipt["declaration"]["scope"])
    anchors = frozen_stage_anchors(declaration, audit)
    if not anchors:
        raise ValueError("receipt has no registered frozen stage obligations")
    protection = score_protection(
        receipt["protection_trace"], declaration["protect"], receipt["strategy_steps"], anchors=anchors,
    )
    verdict = conjunction((original["native_stable_at_stop_and_ten_ticks"], *original["released"].values(),
                           *original["allowed_support"].values(), *(row["satisfied"] for row in protection.values())))
    return {"historical": original, "stage_window": {"protection": protection, "independent_success": verdict}}


def _receipt(declaration, *, program_status, strategy_steps, native_at_stop, native_first_step):
    return {
        "scoring_protocol": _declaration_protocol(declaration),
        "declaration": declaration,
        "program_status": program_status,
        "strategy_steps": strategy_steps,
        "strategy_native_at_stop": native_at_stop,
        "strategy_native_first_success_step": None if native_first_step is _UNSPECIFIED else native_first_step,
        "replay_steps": 0,
        "scoring_steps": 0,
        "replay_status": "unknown",
    }


def _finish(receipt, begin, *, status, issue=None):
    receipt["replay_status"] = status
    receipt["technical_missing"] = status == "technical_missing"
    receipt["issue"] = issue
    receipt["score_wall_s"] = time.monotonic() - begin
    receipt.update(score_common_receipt(receipt))
    return receipt


def score_native_replay(
    adapter, declaration, actions, *, initial_state, stop_state, native_at_stop=None,
    native_first_step=_UNSPECIFIED, program_status=None, expected_ticks=None, frozen_audit=None,
    contact_diagnostics=False, support_audit=False,
):
    """Replay recorded vectors on a freshly reset adapter and score the unchanged jaw hold.

    Optional expected_ticks are the source step records when the original host
    captured them. V2 requires reset layout, native first hit and stop evidence.
    Initial state and stop are checked before the scoring controls are issued.
    """
    begin = time.monotonic()
    actions = list(actions)
    receipt = _receipt(declaration, program_status=program_status, strategy_steps=len(actions),
                       native_at_stop=native_at_stop, native_first_step=native_first_step)
    if program_status == "not_started":
        return _finish(receipt, begin, status="not_started")
    if not actions:
        receipt["zero_actions"] = True
        return _finish(receipt, begin, status="unknown", issue="no strategy actions")

    try:
        _check_declaration(declaration)
        current = receipt["scoring_protocol"] == PROTOCOL
        if current and (type(native_at_stop) is not bool or native_first_step is _UNSPECIFIED):
            raise ValueError("source native first hit or stop predicate is missing")
        if type(native_first_step) is int:
            if not 0 <= native_first_step <= len(actions):
                raise ValueError("source native first hit lies outside the strategy")
        elif native_first_step is not None and native_first_step is not _UNSPECIFIED:
            raise ValueError("source native first hit must be a step or null")
        is_libero = declaration["scope"].split(":", 1)[0] == "libero-pro"
        expected_step_count = len(actions)
        native = adapter.native_env
        physics = PhysicsSamples(physics_env(adapter), declaration)
        if contact_diagnostics:
            receipt["contact_samples"] = [physics.contact_sample()]
        from cap_harness.robosuite.codec import gripper_offsets as jaw_channels
        gripper_offsets = [7] if is_libero else jaw_channels(physics.env.robots)
        low, high = map(np.asarray, adapter.action_bounds)
        replay_initial = capture_replay_state(adapter, include_layout=current)
        initial_errors = _state_error(replay_initial, initial_state, "initial")
        receipt["initial_state_max_error"] = initial_errors
        if any(initial_errors.values()):
            raise ValueError("replay initial state differs from the source")
        if current:
            _check_initial_layout(replay_initial, initial_state)
            receipt["initial_layout_matches"] = True
        if expected_ticks is not None and len(expected_ticks) != expected_step_count:
            raise ValueError("source per-step state count differs from its control count")
        anchors = frozen_stage_anchors(declaration, frozen_audit) if current and frozen_audit is not None else {}

        windows = {spec["item"]: [] for spec in declaration["support"]}
        bystanders = None
        if support_audit and declaration["scope"].startswith(("dev-variant:", "libero-pro:")):
            from .evaluators.scene_audit import BystanderAudit, FixtureAudit, free_joints

            bystanders = BystanderAudit(free_joints(physics.model), declaration, physics.data.qpos)
            fixtures = FixtureAudit(physics.model, physics.data.qpos)

        def advance(action, *, audit=False):
            vector = np.asarray(action, dtype=float)
            if (vector.shape != low.shape or not np.all(np.isfinite(vector))
                    or np.any(vector < low) or np.any(vector > high)):
                raise ValueError("native action shape, values or bounds differ from the replay host")
            if audit and support_audit and windows:
                from .evaluators.support_impulse import capture

                with capture(physics) as samples:
                    native.step(vector)
                for role, periods in windows.items():
                    periods.append(samples[role])
            else:
                native.step(vector)
            if bystanders is not None:
                bystanders.observe(physics.data.qpos)
                fixtures.observe(physics.data.qpos)
            if contact_diagnostics:
                receipt["contact_samples"].append(physics.contact_sample())
            return bool(adapter.check_success())

        goals = [bool(adapter.check_success())]
        protection = [physics.protection()]
        stages = [physics.protection_stages(protection[-1])] if current else []
        physical = [physics.physical(endpoint=False)] if current else []
        for index, action in enumerate(actions, 1):
            expected = expected_ticks[index - 1] if expected_ticks is not None else None
            if current and expected is not None and not np.array_equal(action, expected.get("action")):
                raise ValueError(f"strategy step {index} issued vector differs from the source")
            goals.append(advance(action, audit=index == expected_step_count))
            receipt["replay_steps"] = index
            protection.append(physics.protection())
            if current:
                stages.append(physics.protection_stages(protection[-1]))
                physical.append(physics.physical(endpoint=index == expected_step_count))
            if expected is not None:
                errors = _state_error(capture_replay_state(adapter, include_layout=False), expected, f"strategy step {index}")
                if max(errors.values()) > STATE_TOLERANCE or goals[-1] is not expected["goal"]:
                    raise ValueError(f"strategy step {index} differs from the source")

        errors = _state_error(capture_replay_state(adapter, include_layout=False), stop_state, "stop")
        receipt["stop_state_max_error"] = errors
        if max(errors.values()) > STATE_TOLERANCE:
            raise ValueError("replay stop state differs from the source")
        if native_at_stop is not None and goals[-1] is not native_at_stop:
            raise ValueError("replay native stop predicate differs from the source")
        if native_first_step is not _UNSPECIFIED and _first(goals) != native_first_step:
            raise ValueError("replay native first hit differs from the source")
        if current:
            score_protection(protection, declaration["protect"], expected_step_count, stages=stages, anchors=anchors)
            receipt.update(
                protection_stage_trace=stages, protection_stage_anchors=anchors, physical_trace=physical,
            )
            if "wiped_by_tool" in declaration["physical"]:
                receipt["spill_regions"] = physics.markers

        neutral = np.zeros(low.shape, dtype=float)
        neutral[gripper_offsets] = np.asarray(actions[-1], dtype=float)[gripper_offsets]
        receipt.update(strategy_native_trace=goals, protection_trace=protection, scoring_action=neutral.tolist())
        endpoint = [physics.sample_endpoint(expected_step_count, goals[-1])]
        receipt["endpoints"] = endpoint
        for step in range(expected_step_count + 1, expected_step_count + SETTLEMENT_TICKS + 1):
            goal = advance(neutral, audit=True)
            receipt["scoring_steps"] += 1
            protection.append(physics.protection())
            if current:
                physical.append(physics.physical(endpoint=True))
            endpoint.append(physics.sample_endpoint(step, goal))
        if bystanders is not None:
            receipt["fixture_audit"] = fixtures.report(1 + expected_step_count + SETTLEMENT_TICKS)
            receipt["bystander_audit"] = bystanders.report(1 + expected_step_count + SETTLEMENT_TICKS)
        if support_audit:
            from .evaluators.contact_path import diagnose
            from .evaluators.support_impulse import assess

            receipt["contact_paths"] = [
                dict(instance=role, **diagnose(trace)) for role, trace in windows.items()
            ]

            receipt["support_audit"] = {
                spec["item"]: dict(trace=windows[spec["item"]],
                                   **assess(windows[spec["item"]], spec["minimum_weight_fraction"]))
                for spec in declaration["support"]
            }
        return _finish(receipt, begin, status="complete")
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return _finish(receipt, begin, status="technical_missing", issue=f"{type(exc).__name__}: {exc}")


def read_native_actions(path, strategy_steps):
    """Require a returned observation and exactly one issued action per strategy tick."""
    phases = ("issued", "returned", "observation_ready")
    count = 0
    actions = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("scoring_only") is True:
                continue
            phase, step = row["phase"], row["step"]
            expected_step, expected_phase = divmod(count, len(phases))
            if type(step) is not int or step != expected_step + 1 or phase != phases[expected_phase]:
                raise ValueError("strategy native journal has absent or inconsistent controls")
            action = row["action"]
            if expected_phase == 0:
                actions.append(action)
            elif actions[-1] != action:
                raise ValueError("strategy native journal has absent or inconsistent controls")
            count += 1
    if count != strategy_steps * len(phases):
        raise ValueError("strategy native journal has absent or inconsistent controls")
    return actions


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay_run(run_dir, *, declaration=None, state_path=None, declaration_version=None):
    """Normalize a conventional VeriCaP run directory and launch an independent replay."""
    begin = time.monotonic()
    receipt = _receipt(declaration, program_status=None, strategy_steps=None,
                       native_at_stop=None, native_first_step=_UNSPECIFIED)
    adapter = None
    try:
        run = _read(run_dir / "run.json")
        outcome = _read(run_dir / "outcome.json")
        benchmark, suite, task = run["benchmark"], run["suite"], run["task_id"]
        scope = f"{benchmark}:{suite}:{task}"
        legacy = score_run_receipt(run_dir, outcome)
        if declaration is None:
            if declaration_version is None:
                # Wave 0 callers keep their original common receipt protocol.
                declaration_version = 1 if legacy.protocol == "stage-dag-v1" else DECLARATION_VERSION
            declaration = common_declaration(scope, version=declaration_version)
        if declaration["scope"] != scope:
            raise ValueError("scoring declaration scope differs from the run")
        steps = outcome.get("strategy_steps_executed", outcome["steps_executed"])
        program_status = outcome.get("strategy_program_status", outcome["termination_reason"])
        error = outcome.get("error") or {}
        if not steps and error.get("code") == "invalid_request":
            program_status = "compile_rejected"
        first = outcome.get("strategy_native_first_success_step", outcome.get("success_observed_step", _UNSPECIFIED))
        if type(steps) is not int or steps < 0:
            raise ValueError("invalid strategy step count")
        receipt = _receipt(declaration, program_status=program_status, strategy_steps=steps,
                           native_at_stop=outcome["task_success"], native_first_step=first)
        receipt["original_protocol"] = legacy.fields()
        if is_technical_receipt({}, outcome):
            return _finish(receipt, begin, status="technical_missing", issue=outcome["termination_reason"])
        if steps == 0:
            receipt["zero_actions"] = True
            return _finish(receipt, begin, status="unknown", issue="no strategy actions")

        actions = read_native_actions(run_dir / "episode/native-actions.jsonl", steps)
        states = _read(state_path or run_dir / "evaluation/replay-state.json")
        # Only the original registered DAG writes this evaluator-only declaration.
        dag = run_dir / "evaluation/wave0-declaration.json"
        frozen_audit = None
        if _declaration_protocol(declaration) == PROTOCOL and dag.is_file() and any(
            "stage" in spec for spec in declaration["protect"].values()
        ):
            recorded_dag = _read(dag)
            for name, spec in declaration["protect"].items():
                stage = spec.get("stage")
                if stage and recorded_dag["protection_starts_at"].get(stage["dag_relation"]) != stage["dag_stage"]:
                    raise ValueError(f"source frozen DAG differs from the registered protection for {name}")
            frozen_audit = _read(run_dir / "evaluation/vericap.json")
        capture = run["capture"]
        settings = {"camera_width": capture["camera_width"], "camera_height": capture["camera_height"],
                    "horizon": capture["max_steps"] + SETTLEMENT_TICKS + 1}
        if benchmark == "libero-pro":
            from cap_harness.libero.adapter import RESET_SETTLEMENT_TICKS, LiberoAdapter

            settings["horizon"] += RESET_SETTLEMENT_TICKS
            adapter = LiberoAdapter(**settings, init_mode=run["init_mode"], continue_on_success=True, defer_images=True)
        elif benchmark == "robosuite":
            from cap_harness.robosuite.adapter import RobosuiteAdapter

            adapter = RobosuiteAdapter(**settings)
        else:
            raise ValueError(f"common scoring is unavailable for {benchmark}")
        random.seed(run["seed"])
        np.random.seed(run["seed"])
        adapter.reset((suite, task), run["seed"])
        scored = score_native_replay(
            adapter, declaration, actions, initial_state=states["initial"], stop_state=states["stop"],
            native_at_stop=outcome.get("strategy_native_at_stop", outcome["task_success"]), native_first_step=first,
            program_status=program_status, frozen_audit=frozen_audit,
        )
        scored.update(original_protocol=legacy.fields(), reset_settlement_steps=getattr(adapter, "post_settle_steps", 0),
                      score_wall_s=time.monotonic() - begin)
        return scored
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return _finish(receipt, begin, status="technical_missing", issue=f"{type(exc).__name__}: {exc}")
    finally:
        if adapter is not None:
            adapter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--declaration", type=Path)
    parser.add_argument("--declaration-version", type=int, choices=(1, DECLARATION_VERSION),
                        help="Wave 0 defaults to its original version 1; use 2 for the new panel")
    parser.add_argument("--state", type=Path, help="External initial and stop qpos/qvel for a frozen host")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    receipt = replay_run(args.run_dir, declaration=_read(args.declaration) if args.declaration else None,
                         state_path=args.state, declaration_version=args.declaration_version)
    atomic_json(args.output, {"source_run": str(args.run_dir.resolve()), **receipt})


if __name__ == "__main__":
    main()
