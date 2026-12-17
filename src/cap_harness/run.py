"""Orchestrate one recorded Code-as-Policy episode."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path

from .api import CapApi
from .artifacts import RunRecorder, StepLimitReached, TracedProvider, atomic_json, redact
from .libero.adapter import RESET_SETTLEMENT_TICKS, LiberoAdapter
from .libero.registry import LiberoSuiteRegistry
from .providers.curobo.client import DEFAULT_CUROBO_URL, CuRoboProvider
from .providers.graspnet.client import ContactGraspNetProvider
from .providers.pyroki.client import PyRokiProvider
from .providers.sam3.client import DEFAULT_SAM3_URL, Sam3Provider
from .registry import SHARED_PUBLIC_TOOL_NAMES, ToolRegistry
from .runtime import ProgramExecutionResult, ProgramExecutor, definition_only
from .vericap.release import CONTACT_SCORING_PROTOCOL, Manifest, ReleaseStore

DEFAULT_MAX_STEPS = 1000

_CLOSE_AFTER_RECORDING = frozenset({"behavior"})
"""Benchmarks whose simulator must outlive artifact finalization (Isaac Sim ends the process)."""
BEHAVIOR_VIDEO_FRAME_STRIDE = 3


@dataclass(frozen=True, slots=True)
class RunOutcome:
    run_dir: Path
    program_ok: bool
    task_success: bool | None
    protocol_success: bool | None
    termination_reason: str


def run_program_with_api(
    *,
    api: CapApi,
    program_path: Path,
    extension_allowlist: frozenset[str] | None = None,
    recorder: RunRecorder | None = None,
    managed_session: object | None = None,
) -> ProgramExecutionResult:
    """Execute a program against a caller-owned API without owning its environment.

    ``recorder`` is optional so a caller that owns its embodiment -- one that runs
    the program inside its own control loop -- can still get the run trace that
    `run_program` produces. Without it a failed program leaves nothing but stdout,
    and "failure_stage: perception" cannot be told apart from a provider outage.
    """
    path = Path(program_path).expanduser().resolve()
    source = path.read_text(encoding="utf-8")
    if not source.strip():
        raise ValueError("program file must contain non-empty Python source")
    registry_options = {}
    if extension_allowlist is not None:
        registry_options["public_extension_allowlist"] = extension_allowlist
    if managed_session is not None:
        from .vericap.session import PUBLIC_NAMES

        registry_options["shared_public_names"] = PUBLIC_NAMES
    registry = ToolRegistry(**registry_options)
    tools = api.register_tools(registry)
    if recorder is not None:
        recorder.save_program(path)
    executor = (
        managed_session.executor(tools) if managed_session is not None
        else ProgramExecutor(tools, recorder=recorder)
    )
    return executor.execute_program(source)


def run_program(
    *,
    benchmark: str,
    suite: str,
    task_id: int,
    seed: int,
    program_path: Path,
    output_root: Path,
    max_steps: int | None = None,
    camera_width: int = 800,
    camera_height: int = 512,
    model_trace: Path | None = None,
    init_mode: str = "saved",
    flat_layout: bool = False,
    capture_videos: bool = True,
    station: str = "yam-example",
    station_config_root: Path | None = None,
    allow_motion: bool = False,
    vericap_manifest: Path | None = None,
    vericap_release: Path | None = None,
    vericap_wave0_checkout: Path | None = None,
    vericap_open_library: Path | None = None,
    capture_profile: str | None = None,
) -> RunOutcome:
    """Run an episode, using its task horizon when max_steps is not supplied."""
    if benchmark not in {"behavior", "libero-pro", "robosuite", "yam_real"}:
        raise ValueError("benchmark must be behavior, libero-pro, robosuite, or yam_real")
    if init_mode not in {"saved", "seeded"}:
        raise ValueError("init_mode must be 'saved' or 'seeded'")
    if init_mode != "saved" and benchmark != "libero-pro":
        raise ValueError("init_mode 'seeded' is only supported for the libero-pro benchmark")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if camera_width <= 0 or camera_height <= 0:
        raise ValueError("camera dimensions must be positive")
    source = program_path.read_text(encoding="utf-8")
    if not source.strip():
        raise ValueError("program file must contain non-empty Python source")
    if vericap_manifest is not None and vericap_release is not None:
        raise ValueError("choose either a frozen manifest or a release store")
    if vericap_open_library is not None and (
        benchmark not in {"libero-pro", "robosuite"}
        or any(x is not None for x in (vericap_manifest, vericap_release, vericap_wave0_checkout))
    ):
        raise ValueError("open library requires an unbound LIBERO or Robosuite simulation")
    if vericap_wave0_checkout is not None and (
        benchmark not in {"libero-pro", "robosuite"} or vericap_manifest is not None or vericap_release is not None
    ):
        raise ValueError("choose Wave 0 or a manifest/release, using either LIBERO or Robosuite for Wave 0")
    if capture_profile not in (None, "full", "slim_eval"):
        raise ValueError("unknown capture profile")
    manifest = wave0 = None
    if vericap_wave0_checkout is not None:
        from .vericap.wave0 import bind_wave0

        wave0 = bind_wave0(vericap_wave0_checkout, f"{benchmark}:{suite}:{task_id}", program_path)
        manifest = Manifest(**asdict(wave0.manifest))
    elif vericap_manifest is not None:
        manifest = Manifest.load(vericap_manifest)
    elif vericap_release is not None:
        manifest = ReleaseStore(vericap_release).active()
    if manifest is not None and manifest.scope != f"{benchmark}:{suite}:{task_id}":
        raise ValueError("VeriCaP manifest is out of scope for this episode")
    if capture_profile == "slim_eval" and benchmark not in {"libero-pro", "robosuite"}:
        raise ValueError("slim_eval is supported only for VeriCaP simulation hosts")

    if benchmark == "libero-pro":
        registry = LiberoSuiteRegistry()
        metadata = registry.resolve(suite, task_id)
        adapter_type = LiberoAdapter
        extension_allowlist = None
    elif benchmark == "behavior":
        from .behavior.adapter import BehaviorAdapter
        from .behavior.registry import BehaviorTaskRegistry
        from .registry import BEHAVIOR_PUBLIC_TOOL_NAMES

        registry = BehaviorTaskRegistry()
        metadata = registry.resolve(suite, task_id)
        adapter_type = BehaviorAdapter
        extension_allowlist = BEHAVIOR_PUBLIC_TOOL_NAMES
    elif benchmark == "yam_real":
        from .registry import YAM_REAL_PUBLIC_TOOL_NAMES
        from .yam_real.adapter import YamRealAdapter
        from .yam_real.registry import YamRealTaskRegistry

        registry = YamRealTaskRegistry()
        metadata = registry.resolve(suite, task_id)
        adapter_type = YamRealAdapter
        extension_allowlist = YAM_REAL_PUBLIC_TOOL_NAMES
    else:
        from cap_harness.registry import ROBOSUITE_PUBLIC_TOOL_NAMES
        from cap_harness.robosuite.adapter import RobosuiteAdapter
        from cap_harness.robosuite.registry import RobosuiteTaskRegistry

        registry = RobosuiteTaskRegistry()
        metadata = registry.resolve(suite, task_id)
        adapter_type = RobosuiteAdapter
        extension_allowlist = ROBOSUITE_PUBLIC_TOOL_NAMES
    if max_steps is None:
        stated = getattr(metadata, "horizon", None)
        max_steps = int(stated) if stated else DEFAULT_MAX_STEPS

    if benchmark == "behavior":
        # Motion is planned in-process on the simulator's own robot model and world geometry.
        provider_capabilities: dict[str, object] = {
            "segmentation": "sam3",
            "grasping": ("contact-graspnet",),
            "ik": ("curobo",),
            "trajectory_planning": ("interpolation", "curobo"),
            "pose_planning": ("curobo-integrated",),
        }
    else:
        provider_capabilities = {
            "segmentation": "sam3",
            "grasping": ("contact-graspnet",),
            "ik": ("mink", "curobo") if benchmark == "yam_real" else ("pyroki", "curobo"),
            "trajectory_planning": ("interpolation", "curobo"),
            "pose_planning": ("composed", "curobo-integrated"),
        }
    recorder = RunRecorder(
        output_root=output_root,
        benchmark=benchmark,
        suite=metadata.suite_name,
        task_id=metadata.task_id,
        task_name=metadata.task_name,
        seed=seed,
        max_steps=max_steps,
        camera_width=camera_width,
        camera_height=camera_height,
        init_mode=init_mode,
        flat_layout=flat_layout,
        capture_videos=capture_videos,
        providers=provider_capabilities,
        # Isaac renders at 30 Hz; every third frame keeps videos at 10 fps.
        video_frame_stride=BEHAVIOR_VIDEO_FRAME_STRIDE if benchmark == "behavior" else 1,
        step_video=benchmark != "yam_real",
        slim_eval=capture_profile == "slim_eval",
    )
    adapter: object | None = None
    execution: ProgramExecutionResult | None = None
    task_success: bool | None = None
    protocol_success: bool | None = None
    protocol_evaluator: object | None = None
    protocol_saved = False
    termination_reason = "harness_error"
    adapter_closed = False
    cleanup_errors: list[str] = []
    managed = oracle = open_evidence = None
    contact_audit = bool(manifest and manifest.contact_arm is not None)
    open_skill_versions = {}
    open_skill_calls = []
    replay_state = {} if wave0 is not None or contact_audit else None

    def save_replay_state(phase: str) -> None:
        if replay_state is None or phase in replay_state:
            return
        from .validation.common_replay import capture_replay_state

        try:
            replay_state[phase] = capture_replay_state(adapter)
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            replay_state[phase] = None
            replay_state[f"{phase}_error"] = type(exc).__name__
        atomic_json(recorder.root / "evaluation/replay-state.json", replay_state)

    def save_vericap() -> None:
        nonlocal protocol_success
        if vericap_open_library is not None and open_evidence is not None:
            atomic_json(recorder.root / "source/vericap.json", {
                "scope": f"{benchmark}:{suite}:{task_id}", "caller": "open",
                "protocol": "vericap-public-library-v1", "skill_versions": open_skill_versions,
                "skill_calls": open_skill_calls, **open_evidence.report(),
            })
        if oracle is not None:
            audit = oracle.report()
            if contact_audit:
                audit["scoring_protocol"] = CONTACT_SCORING_PROTOCOL
            protocol_success = audit["protocol_success"]
            if managed is not None:
                if contact_audit:
                    managed.receipt["scoring_protocol"] = CONTACT_SCORING_PROTOCOL
                managed.save(audit)
            else:
                atomic_json(recorder.root / "evaluation/vericap.json", audit)
                public = open_evidence.report() if open_evidence is not None else {"terminal": None}
                atomic_json(recorder.root / "source/vericap.json", {
                    "scope": manifest.scope, "manifest": asdict(manifest), "arm": manifest.contact_arm,
                    "caller": "open", "protocol": "vericap-open-v3" if open_evidence is not None else "vericap-open-v1",
                    "scoring_protocol": CONTACT_SCORING_PROTOCOL,
                    **public, "skill_versions": open_skill_versions,
                    "origin": "constructed_probe" if manifest.contact_arm == "open-geometry" else "native",
                })

    def close_adapter() -> None:
        nonlocal adapter_closed
        if adapter is None or adapter_closed:
            return
        adapter_closed = True
        try:
            adapter.close()  # type: ignore[attr-defined]
        # Record teardown errors without discarding the episode evidence.
        except Exception as exc:
            cleanup_errors.append(f"adapter close: {type(exc).__name__}: {exc}")

    def close_before_recording() -> None:
        # Stop any episode sampler first. It writes its arrays on finalize, and
        # the run manifest hashes whatever exists when it is built -- so a
        # sampler still running here leaves files that appear after the manifest
        # is sealed, unlisted, next to an mp4 whose recorded sha256 is of a
        # partial file. Embodiments in _CLOSE_AFTER_RECORDING keep their simulator
        # alive until the artifacts are finalized: tearing Isaac down can end the
        # process before outcome.json is written.
        finish_episode = getattr(adapter, "finish_episode_recording", None)
        if callable(finish_episode):
            try:
                finish_episode()
            # Record teardown errors without discarding the episode evidence.
            except Exception as exc:
                cleanup_errors.append(f"episode recording: {type(exc).__name__}: {exc}")
        if benchmark not in _CLOSE_AFTER_RECORDING:
            close_adapter()

    def save_protocol_evidence(final_native_success: bool) -> None:
        nonlocal protocol_saved, protocol_success
        if protocol_evaluator is None or protocol_saved:
            return
        try:
            evidence = protocol_evaluator.evidence(  # type: ignore[attr-defined]
                final_native_success=final_native_success
            )
        # Record teardown errors without discarding the episode evidence.
        except Exception as exc:
            evidence = {
                "schema_version": 1,
                "task": metadata.task_name,
                "protocol_success": False,
                "checks": {},
                "witness_steps": {},
                "final_native_success": bool(final_native_success),
                "evaluator_errors": (type(exc).__name__,),
            }
        recorder.save_protocol_evidence(evidence)
        protocol_success = evidence["protocol_success"] if type(evidence["protocol_success"]) is bool else None
        protocol_saved = True

    try:
        recorder.save_program(program_path)
        recorder.import_model_trace(model_trace)
        if wave0 is not None:
            atomic_json(recorder.root / "source/wave0-binding.json", wave0.record())
            atomic_json(recorder.root / "evaluation/wave0-declaration.json", wave0.audit_declaration)
        with recorder.timing.measure("setup"):
            adapter_kwargs: dict[str, object] = {
                "registry": registry,
                "run_observer": recorder,
                "camera_width": camera_width,
                "camera_height": camera_height,
                "horizon": max_steps,
            }
            if benchmark == "libero-pro":
                adapter_kwargs["init_mode"] = init_mode
                adapter_kwargs["continue_on_success"] = manifest is not None
                adapter_kwargs["defer_images"] = manifest is not None and manifest.defer_images
                if contact_audit:
                    from .validation.evaluators.vericap_contact import SETTLEMENT_TICKS

                    # LIBERO counts the ten reset settling ticks in its native horizon.
                    adapter_kwargs["horizon"] = max_steps + SETTLEMENT_TICKS + RESET_SETTLEMENT_TICKS + 1
            if (benchmark == "robosuite" and manifest is not None and manifest.execution_profile == "stage3"
                    and manifest.scope == "robosuite:cube_stack:0"):
                adapter_kwargs["auxiliary_camera"] = "sideview"
            if benchmark == "yam_real":
                from .yam_real.station import build_real_station

                adapter = adapter_type(
                    build_real_station(station, config_root=station_config_root),
                    registry=registry,
                    run_observer=recorder,
                    allow_physical_motion=allow_motion,
                )
                recorder.frequency = adapter.control_frequency
            else:
                adapter = adapter_type(**adapter_kwargs)
        with recorder.timing.measure("reset"):
            if wave0 is not None:
                import random

                import numpy as np

                # Wave 0 was originally run through the batch worker.
                random.seed(seed)
                np.random.seed(seed)
            adapter.reset(metadata, seed)
        if replay_state is not None:
            save_replay_state("initial")
            recorder.enable_native_trace(adapter.check_success)
            if adapter.check_success():
                recorder.native_success_step = 0
        # Take the embodiment's real control rate before anything is recorded:
        # RunRecorder defaults to 20 Hz, and an adapter that knows its own rate
        # exposes control_frequency. Probed after reset, not before, because an
        # adapter can only know its rate once its environment exists; frequency
        # is read only at finalization, so this ordering is safe.
        rate = getattr(adapter, "control_frequency", None)
        if rate:
            recorder.frequency = float(rate)
        if benchmark == "robosuite" and metadata.task_name in {
            "two_arm_lift",
            "two_arm_handover",
        }:
            from cap_harness.validation.evaluators.robosuite_bimanual import (
                RobosuiteBimanualProtocolEvaluator,
            )

            protocol_evaluator = RobosuiteBimanualProtocolEvaluator(
                metadata.task_name,
                adapter.native_env,
            )
            adapter.bind_protocol_evaluator(protocol_evaluator)
            recorder.protocol_expected = True
        elif benchmark == "behavior":
            from .validation.evaluators.behavior_pickup import BehaviorPickupWitness

            protocol_evaluator = BehaviorPickupWitness(
                metadata.task_name,
                adapter.native_env,
                target_scope=metadata.target_scope,
            )
            adapter.bind_protocol_evaluator(protocol_evaluator)
            recorder.protocol_expected = True
        # Service URLs are overridable so a run can point at a private, freshly
        # started service (CAP_HARNESS_SAM3_URL, CAP_HARNESS_CUROBO_URL) instead
        # of the shared stack.
        segmentation = TracedProvider(
            Sam3Provider(base_url=os.environ.get("CAP_HARNESS_SAM3_URL", DEFAULT_SAM3_URL)),
            recorder,
            "sam3",
        )
        graspnet_url = os.environ.get("CAP_HARNESS_GRASPNET_URL")
        contact_graspnet = TracedProvider(
            ContactGraspNetProvider(base_url=graspnet_url) if graspnet_url else ContactGraspNetProvider(),
            recorder, "contact_graspnet",
        )
        if benchmark == "behavior":
            from .contracts import MotionStrategy

            planner = TracedProvider(adapter.planner(), recorder, "curobo")  # type: ignore[attr-defined]
            api = CapApi(
                adapter,
                segmentation_provider=segmentation,
                grasp_providers={"contact-graspnet": contact_graspnet},
                ik_providers={"curobo": planner},
                trajectory_planning_providers={"curobo": planner},
                integrated_pose_planning_providers={"curobo-integrated": planner},
                default_camera="head",
                default_motion_strategy=MotionStrategy(
                    ik_solver="curobo",
                    trajectory_planner="curobo",
                    pose_planner="curobo-integrated",
                ),
                recorder=recorder,
            )
        else:
            pyroki_url = os.environ.get("CAP_HARNESS_PYROKI_URL")
            pyroki = TracedProvider(
                PyRokiProvider(base_url=pyroki_url) if pyroki_url else PyRokiProvider(), recorder, "pyroki",
            )
            curobo = TracedProvider(
                CuRoboProvider(
                    base_url=os.environ.get("CAP_HARNESS_CUROBO_URL", DEFAULT_CUROBO_URL),
                    **(
                        {"control_period_s": adapter.control_period_s}
                        if benchmark == "yam_real"
                        else {}
                    ),
                ),
                recorder,
                "curobo",
            )
            ik_providers = {"pyroki": pyroki, "curobo": curobo}
            if benchmark == "yam_real":
                from .providers.yam_kinematics import YamKinematicsIKProvider
                from .yam_real.kinematics import YamKinematics

                ik_providers = {
                    "mink": TracedProvider(
                        YamKinematicsIKProvider(YamKinematics(adapter.native_env.config.model_xml)),
                        recorder,
                        "mink",
                    ),
                    "curobo": curobo,
                }
            api_type = wave0.api if wave0 is not None else CapApi
            api_options = {} if wave0 is not None else {"cache_text_results": benchmark == "libero-pro"}
            api = api_type(
                adapter,
                segmentation_provider=segmentation,
                grasp_providers={"contact-graspnet": contact_graspnet},
                ik_providers=ik_providers,
                trajectory_planning_providers={"curobo": curobo},
                integrated_pose_planning_providers={"curobo-integrated": curobo},
                default_camera=adapter.native_env.config.camera.role
                if benchmark == "yam_real"
                else "agentview",
                recorder=recorder,
                **api_options,
            )
        if manifest is not None and manifest.contact_arm is not None:
            from .validation.evaluators.vericap_contact import ContactAudit
            from .vericap.primitives import PrimitiveSession
            from .vericap.release import read_json

            declaration = read_json(Path(manifest.contact_audit_file))
            if declaration["scope"] != manifest.scope:
                raise ValueError("contact audit scope differs from the run")
            required = declaration.get("required", {})
            required_fields = {"released", "preserve_position"}
            if not required_fields <= set(required) <= required_fields | {"preserve_tilt_rad", "preserve_joint_range"}:
                raise ValueError("contact evaluation needs explicit independent obligations")
            atomic_json(recorder.root / "source/contact-audit.json", declaration)
            open_program = manifest.contact_arm in {"open", "open-geometry"}
            oracle = ContactAudit(
                adapter, declaration, open_program=open_program, settlement_ticks=SETTLEMENT_TICKS,
            )
            recorder.audit_step = oracle.after_step
            recorder.audit_gap = oracle.observation_gap

            def contact_boundary(boundary: str, step: int) -> None:
                oracle.mark(boundary, step)
                recorder.stage_frame(boundary)

            if open_program:
                contact_boundary("decision", recorder.step_count)
                if manifest.contact_arm == "open-geometry":
                    from .contracts import LocalizationResult

                    public_localize = api.localize_object
                    aliases = declaration.get("localization_probe", {})

                    def diagnostic_localize(query, **kwargs):
                        role = aliases.get(query)
                        if role is None:
                            return public_localize(query, **kwargs)
                        cloud = oracle.cloud(role)
                        oracle.localizations.append({"role": role, "step": recorder.step_count,
                                                     "available": cloud is not None})
                        if cloud is None:
                            raise ValueError(f"missing diagnostic geometry for {role!r}")
                        return LocalizationResult(ok=True, point_cloud=cloud, geometry=api.estimate_geometry(cloud))

                    api.localize_object = diagnostic_localize
                names = SHARED_PUBLIC_TOOL_NAMES | {"vericap_check", "vericap_skill"}
                tools = api.register_tools(ToolRegistry(shared_public_names=names))
                executor = ProgramExecutor(tools, recorder=recorder, check_public_names=True)
                if manifest.open_evidence:
                    from .vericap.open_evidence import OpenEvidence

                    open_evidence = OpenEvidence(executor.public_namespace(), lambda: recorder.step_count)

                    def check(kind, label, *, camera="agentview", receiver=None):
                        """Measure a caller-declared physical relation from public RGB-D."""
                        public = open_evidence.check(kind, label, camera=camera, receiver=receiver)
                        oracle.open_checkpoint(
                            kind, label, public["step"], receiver=receiver, camera=camera,
                            event_id=public["event_id"], anchor_event_id=public["anchor_event_id"],
                        )
                        return public

                    tools.add("vericap_check", check, layer="vericap_stage", capability="vericap", public=True)
                if manifest.open_skillset is not None:
                    from .vericap.open_skills import bind_open_skills

                    open_skill_versions = bind_open_skills(manifest.open_skillset, executor, tools, recorder.root / "source")
            else:
                managed = PrimitiveSession(
                    manifest, declaration, recorder, max_steps, contact_boundary, diagnostic=oracle,
                )
                tools = api.register_tools(ToolRegistry(
                    shared_public_names=SHARED_PUBLIC_TOOL_NAMES | {"vericap_transfer", "vericap_fixture"},
                    public_extension_allowlist=extension_allowlist,
                ))
                executor = managed.executor(tools)
        elif manifest is not None:
            from .validation.evaluators.vericap import (
                ContractAuditOracle,
                SubgoalAuditOracle,
                audit_declaration,
            )
            from .vericap.contract_session import ContractSession
            from .vericap.evidence import DAG_CHECKER, LEGACY_DAG_CHECKER
            from .vericap.session import PUBLIC_NAMES, ManagedSession
            from .vericap.task import task_declaration

            policy_manifest = manifest
            if wave0 is not None:
                ContractAuditOracle, SubgoalAuditOracle = wave0.contract_audit, wave0.subgoal_audit
                ContractSession, ManagedSession = wave0.contract_session, wave0.managed_session
                PUBLIC_NAMES, DAG_CHECKER = wave0.public_names, wave0.dag_checker
                policy_manifest = wave0.manifest
                declaration, evaluator_declaration = wave0.declaration, wave0.audit_declaration
            else:
                declaration = task_declaration(manifest.scope)
                evaluator_declaration = audit_declaration(manifest.scope)
            graph = "stages" in declaration["policy"]
            if not graph and manifest.checker in {DAG_CHECKER, LEGACY_DAG_CHECKER}:
                raise ValueError("the DAG checker requires a graph declaration")
            oracle = (
                ContractAuditOracle(adapter, evaluator_declaration) if graph
                else SubgoalAuditOracle(adapter.native_env, evaluator_declaration)
            )
            recorder.audit_step = oracle.after_step
            if wave0 is None:
                recorder.enable_native_trace(adapter.check_success)

            def audit_boundary(boundary: str, step: int) -> None:
                oracle.mark(boundary, step)
                recorder.stage_frame(boundary)

            options = {"diagnostic_pose": oracle.diagnostic_pose} if manifest.diagnostic_handoff_pose else {}
            managed = (
                ContractSession(policy_manifest, declaration, recorder, max_steps, audit_boundary, **options)
                if graph else ManagedSession(
                    policy_manifest, recorder, max_steps=max_steps, audit_boundary=audit_boundary,
                )
            )
            tools = api.register_tools(ToolRegistry(
                shared_public_names=PUBLIC_NAMES | {"vericap_run"}, public_extension_allowlist=extension_allowlist,
            ))
            executor = managed.executor(tools)
        elif vericap_open_library is not None:
            # Public tools only. The independent replay owns the scoring window.
            from .vericap.open_evidence import OpenEvidence
            from .vericap.open_skills import bind_open_skills

            tools = api.register_tools(ToolRegistry(
                shared_public_names=SHARED_PUBLIC_TOOL_NAMES | {"vericap_check", "vericap_skill"},
                public_extension_allowlist=extension_allowlist,
            ))
            executor = ProgramExecutor(tools, recorder=recorder, check_public_names=True)
            open_evidence = OpenEvidence(executor.public_namespace(), lambda: recorder.step_count, track_holding=True)
            tools.add("vericap_check", open_evidence.check, layer="vericap_stage", capability="vericap", public=True)
            open_skill_versions = bind_open_skills(
                vericap_open_library, executor, tools, recorder.root / "source",
                usage=open_skill_calls, step=lambda: recorder.step_count,
            )
        else:
            tools = api.register_tools(
                ToolRegistry(public_extension_allowlist=extension_allowlist)
                if extension_allowlist is not None else ToolRegistry()
            )
            executor = ProgramExecutor(tools, recorder=recorder)
        execution = executor.execute_program(source)
        save_replay_state("stop")
        sanitized_stdout = redact(execution.stdout)
        (recorder.root / "logs/program.stdout").write_text(str(sanitized_stdout), encoding="utf-8")
        (recorder.root / "logs/program.stderr").write_text("", encoding="utf-8")
        task_success = adapter.check_success()  # type: ignore[attr-defined]
        strategy_terminated, strategy_truncated = recorder.terminated, recorder.truncated
        if contact_audit:
            recorder.settlement_started = recorder.step_count
            recorder.settlement_budget = SETTLEMENT_TICKS
            recorder.strategy_status = {
                "scoring_protocol": CONTACT_SCORING_PROTOCOL,
                "strategy_max_steps": max_steps,
                "scoring_step_budget": SETTLEMENT_TICKS,
                "strategy_native_first_success_step": recorder.native_success_step,
                "strategy_native_at_stop": task_success,
                "strategy_program_returned": execution.ok,
                "strategy_program_status": (
                    "definition_only" if execution.ok and definition_only(source)
                    else "completed" if execution.ok
                    else "compile_rejected" if execution.error and execution.error.code.value == "invalid_request"
                    else "runtime_error"
                ),
                "strategy_environment_terminated": strategy_terminated,
                "strategy_environment_truncated": strategy_truncated,
            }
            if open_program:
                try:
                    observation = adapter.get_observation()
                except Exception as exc:
                    # A diagnostic rendering error does not change the physics score.
                    recorder.strategy_status["strategy_stop_frame_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    recorder.last_observation = observation
                    if recorder.slim_eval:
                        recorder.stage_frame("policy-stop")
                    else:
                        recorder.keyframe("policy-stop")
            oracle.begin_settlement()
            if recorder.step_count == 0:
                settlement_status = "no_strategy_steps"
            elif strategy_terminated or strategy_truncated:
                settlement_status = "environment_stopped"
            elif recorder.observation_missing_steps:
                settlement_status = "observation_missing"
            else:
                settlement_status = "complete"
                with recorder.timing.measure("contact_settlement"):
                    for _tick in range(SETTLEMENT_TICKS):
                        scoring_tick = adapter.settlement_tick()
                        if not scoring_tick.ok:
                            settlement_status = "observation_missing" if (
                                recorder.observation_missing_steps
                            ) else "native_step_failed"
                            break
                        if scoring_tick.terminated or scoring_tick.truncated:
                            settlement_status = "environment_stopped"
                            break
            oracle.finish_settlement(settlement_status)
            recorder.strategy_status.update(
                scoring_status=settlement_status, scoring_native_final=adapter.check_success(),
                scoring_native_first_success_step=oracle.settlement["first_success_step"],
            )
        save_vericap()
        save_protocol_evidence(bool(task_success))
        if recorder.terminal_reason == "step_limit":
            termination_reason = "step_limit"
        elif (
            oracle is not None and protocol_success is not True
            and any(call.failure_code == "provider_unavailable" for call in execution.calls)
        ):
            termination_reason = "provider_error"
        elif not execution.ok:
            termination_reason = "program_error"
        elif task_success:
            termination_reason = "task_succeeded"
        elif strategy_terminated:
            termination_reason = "environment_terminated"
        elif strategy_truncated:
            termination_reason = "environment_truncated"
        else:
            termination_reason = "program_completed"
        program_ok = execution.ok and termination_reason != "step_limit"
        error = execution.error if not execution.ok else None
        close_before_recording()
        recorder.finalize(
            program_ok=program_ok,
            task_success=task_success,
            protocol_success=protocol_success,
            termination_reason=termination_reason,
            program_result=execution,
            error=error,
            cleanup_errors=tuple(cleanup_errors),
            success_observed_step=getattr(adapter, "success_observed_step", None),
        )
    except KeyboardInterrupt:
        save_replay_state("stop")
        if adapter is not None:
            try:
                task_success = adapter.check_success()  # type: ignore[attr-defined]
            # Record teardown errors without discarding the episode evidence.
            except Exception:
                task_success = None
        save_protocol_evidence(bool(task_success))
        save_vericap()
        close_before_recording()
        recorder.finalize(
            program_ok=False,
            task_success=task_success,
            protocol_success=protocol_success,
            termination_reason="user_interrupt",
            program_result=execution,
            error={"type": "KeyboardInterrupt", "message": "execution interrupted"},
            cleanup_errors=tuple(cleanup_errors),
        )
        raise
    except StepLimitReached as exc:
        save_replay_state("stop")
        # Hitting the step budget says nothing about the task: a program that
        # completed the task and kept stepping still succeeded. Ask the adapter,
        # as the interrupt branch does, instead of asserting failure.
        termination_reason = "step_limit"
        task_success = None
        if adapter is not None:
            try:
                task_success = adapter.check_success()  # type: ignore[attr-defined]
            except Exception:
                task_success = None
        save_protocol_evidence(bool(task_success))
        save_vericap()
        close_before_recording()
        recorder.finalize(
            program_ok=False,
            task_success=task_success,
            protocol_success=protocol_success,
            termination_reason=termination_reason,
            program_result=execution,
            error={"type": type(exc).__name__, "message": str(exc)},
            cleanup_errors=tuple(cleanup_errors),
            success_observed_step=getattr(adapter, "success_observed_step", None),
        )
    except Exception as exc:
        save_replay_state("stop")
        save_protocol_evidence(False)
        save_vericap()
        close_before_recording()
        recorder.close_incomplete(exc, cleanup_errors=tuple(cleanup_errors))
        raise
    finally:
        close_adapter()
    return RunOutcome(
        run_dir=recorder.root,
        program_ok=bool(execution and execution.ok and termination_reason != "step_limit"),
        task_success=task_success,
        protocol_success=protocol_success,
        termination_reason=termination_reason,
    )


__all__ = ["RunOutcome", "run_program", "run_program_with_api"]
