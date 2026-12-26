"""One isolated comparison worker for public frames, static checks, native runs and replay."""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass, replace
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import symtable
from unittest.mock import patch

from vericap_aspire_author import AUTHOR_PROTOCOL_V1, AUTHOR_PROTOCOL_V2, AUTHOR_PROTOCOLS
from vericap_aspire_public import CAMERA_FIELDS, PUBLIC_RETURNS, TOOLS, lines, read
from vericap_aspire_static import unknown_camera_field

ASPIRE_COMMIT = "fa00f0ef2bc1d91d594b9aa502c22133c9f538f7"
WIDTH = 800
HEIGHT = 512
STEP_LIMIT = 1500
RESET_TICKS = 10
SCORING_TICKS = 10
STEP_LIMITS = {"libero-pro": 2200, "robosuite": 2000}
LAYOUT_FIELDS = ("body_pos", "body_quat", "geom_pos", "geom_quat", "geom_size")
PUBLIC_FRAME = "agentview.png"
PRIVATE_LAYOUT_FIELDS = {"seed", "init_state_index", "layout_key", "layout_id"}


@dataclass(frozen=True)
class Episode:
    task_id: int
    seed: int
    benchmark: str = "libero-pro"
    suite: str = "libero_90"
    init_mode: str = "seeded"
    max_steps: int = STEP_LIMIT
    camera: str = "agentview"
    width: int = WIDTH
    height: int = HEIGHT
    role_declaration: str | None = None
    expected_layout: str | None = None
    declaration_version: int | None = None

    def __post_init__(self):
        if self.benchmark not in STEP_LIMITS or not self.suite or not self.camera:
            raise ValueError("comparison needs a valid benchmark, suite and camera")
        modes = ("seeded", "saved") if self.benchmark == "libero-pro" else ("saved",)
        if self.init_mode not in modes:
            raise ValueError(f"{self.benchmark} reset mode must be one of {modes}")
        if self.declaration_version not in (None, 1, 2):
            raise ValueError("comparison declaration version must be 1 or 2")
        for name, low, high in (
            ("task_id", 0, None), ("seed", 0, 2**32 - 1),
            ("max_steps", 1, STEP_LIMITS[self.benchmark]), ("width", 1, None), ("height", 1, None),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < low or (high is not None and value > high):
                raise ValueError(f"invalid comparison {name}")

    @property
    def reset_ticks(self):
        return RESET_TICKS if self.benchmark == "libero-pro" else 0

    @property
    def horizon(self):
        return self.max_steps + self.reset_ticks + SCORING_TICKS + 1

    @property
    def scope(self):
        return f"{self.benchmark}:{self.suite}:{self.task_id}"

    def identity(self):
        return {key: value for key, value in asdict(self).items()
                if key not in {"role_declaration", "expected_layout", "declaration_version"}}


@dataclass(frozen=True)
class Binding:
    manifest: Path | None = None
    release: Path | None = None
    wave0: Path | None = None
    open_library: Path | None = None

    def runner_arguments(self):
        options = {"vericap_manifest": self.manifest, "vericap_release": self.release,
                   "vericap_wave0_checkout": self.wave0, "vericap_open_library": self.open_library}
        chosen = {name: value for name, value in options.items() if value is not None}
        if len(chosen) > 1:
            raise ValueError("choose one VeriCaP manifest, release, Wave 0 or public library binding")
        return chosen


def episode_from_json(path, value=None):
    fields = dict(read(path) if value is None else value)
    benchmark = fields.get("benchmark", "libero-pro")
    if benchmark == "robosuite" and "suite" not in fields:
        raise ValueError("Robosuite requires an episode suite")
    fields.setdefault("init_mode", "saved" if benchmark == "robosuite" else "seeded")
    fields.setdefault("max_steps", STEP_LIMITS.get(benchmark))
    for name in ("role_declaration", "expected_layout"):
        if fields.get(name) is not None:
            fields[name] = str((path.parent / fields[name]).resolve())
    return Episode(**fields)


def adapter_type(benchmark):
    if benchmark == "libero-pro":
        from cap_harness.libero import adapter
    else:
        from cap_harness.robosuite import adapter
    name = "LiberoAdapter" if benchmark == "libero-pro" else "RobosuiteAdapter"
    return adapter, name


def native_environment(adapter):
    native = adapter.native_env
    return getattr(native, "env", native)


def state(adapter, *, layout=False):
    env = native_environment(adapter)
    data = env.sim.data
    sample = {"qpos": data.qpos.tolist(), "qvel": data.qvel.tolist(), "goal": bool(adapter.check_success())}
    if layout:
        sample["layout_state"] = {name: getattr(env.sim.model, name).tolist() for name in LAYOUT_FIELDS}
    return sample


def initial_state(adapter, episode):
    env = native_environment(adapter)
    reset_ticks = getattr(adapter, "post_settle_steps", 0)
    if reset_ticks != episode.reset_ticks or int(env.horizon) < episode.horizon:
        raise ValueError("native reset or horizon differs from the comparison registration")
    controller = json.loads(json.dumps(dict(adapter.get_controller_metadata()), allow_nan=False))
    if controller["controller"] != "JOINT_POSITION":
        raise ValueError("comparison requires the registered JOINT_POSITION controller")
    return {
        **state(adapter, layout=True),
        **({"placement": adapter.placement_evidence} if hasattr(adapter, "placement_evidence") else {}),
        "seed": episode.seed,
        "internal_timestep": int(env.timestep),
        "internal_horizon": int(env.horizon),
        "reset_ticks": reset_ticks,
        "controller": controller,
        "contact_graspnet_adapter_hand_to_tcp_m": getattr(adapter, "contact_graspnet_hand_to_tcp_m", None),
        "selected_init_state_index": getattr(adapter, "_selected_init_state_index", None),
    }


def matching_layout(left, right, *, tolerance):
    import numpy as np

    def matches(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return a.shape == b.shape and bool(np.allclose(a, b, rtol=0, atol=tolerance))

    for field in ("qpos", "qvel"):
        if not matches(left[field], right[field]):
            return False
    return set(left["layout_state"]) == set(right["layout_state"]) and all(
        matches(left["layout_state"][name], right["layout_state"][name]) for name in left["layout_state"]
    )


def new_adapter(episode, *, replaying=False):
    module, name = adapter_type(episode.benchmark)
    kind = getattr(module, name)
    options = {"camera_width": episode.width, "camera_height": episode.height, "horizon": episode.horizon}
    if episode.benchmark == "libero-pro":
        options["init_mode"] = episode.init_mode
        if replaying:
            options.update(continue_on_success=True, defer_images=True)
    return kind(**options)


def seed_reset(seed):
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)


def reset_layout(directory, episode, *, public, named_geometry=False):
    from cap_harness.artifacts import atomic_json

    adapter = new_adapter(episode)
    try:
        seed_reset(episode.seed)
        observation = adapter.reset((episode.suite, episode.task_id), episode.seed)
        header = initial_state(adapter, episode)
        if named_geometry and not public:
            from cap_harness.validation.evaluators.common_physics import named_layout

            header["private_geometry"] = named_layout(native_environment(adapter), episode.scope)
        if public:
            from PIL import Image

            directory.mkdir(parents=True, exist_ok=True)
            Image.fromarray(observation.cameras[episode.camera].rgb).save(directory / PUBLIC_FRAME)
            atomic_json(directory / "public.json", {
                "instruction": observation.task_context.language, "benchmark": episode.benchmark,
                "camera_names": list(observation.cameras), "camera": episode.camera,
                "arms": list(observation.robot_state.joint_positions), "frame": PUBLIC_FRAME,
            })
            atomic_json(directory / "layout.json", header)
        return header
    finally:
        adapter.close()


def frame(directory, task, seed):
    return reset_layout(directory, Episode(task, seed), public=True)


def layouts(directory, request):
    from cap_harness.artifacts import atomic_json

    data = read(request)
    public_seed, seeds = data["public_seed"], data["seeds"]
    if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or public_seed in seeds:
        raise ValueError("register one public seed and a nonempty list of distinct private seeds")
    episode = episode_from_json(request, {**data["episode"], "seed": public_seed})
    candidates = [replace(episode, seed=seed) for seed in seeds]
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    with (directory / "layout-resets.jsonl").open("x", buffering=1, encoding="utf-8") as journal:
        def reset(candidate, *, public):
            journal.write(json.dumps({"seed": candidate.seed, "phase": "started",
                                      "registered_reset_ticks": candidate.reset_ticks}) + "\n")
            options = {"named_geometry": True} if data.get("named_geometry") is True else {}
            result = reset_layout(directory, candidate, public=public, **options)
            journal.write(json.dumps({"seed": candidate.seed, "phase": "complete",
                                      "reset_ticks": result["reset_ticks"]}) + "\n")
            return result

        public = reset(episode, public=True)
        unique = [public]
        for candidate in candidates:
            row = reset(candidate, public=False)
            row["duplicate_of_seed"] = next(
                (other["seed"] for other in unique if matching_layout(row, other, tolerance=1e-6)), None
            )
            if row["duplicate_of_seed"] is None:
                unique.append(row)
            entries.append(row)
    identity = episode.identity()
    del identity["seed"]
    atomic_json(directory / "layouts.json", {
        "episode": identity, "public_seed": public_seed, "entries": entries,
        "reset_count": 1 + len(entries), "reset_ticks": public["reset_ticks"] + sum(row["reset_ticks"] for row in entries),
    })


def source_host(runtime, host=None):
    actual = "vericap" if Path(runtime.__file__).with_name("vericap").is_dir() else "aspire"
    if host is not None and host != actual:
        raise ValueError(f"requested {host} but PYTHONPATH loaded the {actual} runtime")
    return actual


def verify_aspire(source, root=None):
    root = (root or Path(source).resolve().parents[2]).resolve()
    top, commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "--show-toplevel", "HEAD"], text=True,
    ).splitlines()
    if (Path(top).resolve() != root or commit != ASPIRE_COMMIT
            or not Path(source).resolve().is_relative_to(root / "src" / "cap_harness")
            or subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True)):
        raise ValueError("ASPIRE execution requires the clean fa00f0e native runner checkout")
    return commit


def resolve_public_binding(binding, scope, program=None):
    from cap_harness.vericap.release import Manifest, ReleaseStore

    wave0 = None
    if binding.wave0 is not None:
        from cap_harness.vericap.wave0 import WAVE0_PROGRAM, bind_wave0

        if scope is None:
            raise ValueError("a Wave 0 binding needs a benchmark, suite and task")
        wave0 = bind_wave0(binding.wave0, scope, program or binding.wave0 / WAVE0_PROGRAM)
        manifest = wave0.manifest
    elif binding.manifest is not None:
        manifest = Manifest.load(binding.manifest)
    else:
        manifest = ReleaseStore(binding.release).active()
    if scope is not None and manifest.scope != scope:
        raise ValueError("VeriCaP binding scope differs from the registered task")
    if (getattr(manifest, "diagnostic_handoff_pose", False)
            or getattr(manifest, "contact_arm", None) in {"open-geometry", "B", "BC"}):
        raise ValueError("comparison bindings must provide policy geometry through the public API")
    return manifest, wave0


_EMPTY_BINDING = Binding()
_SKILL_SIGNATURE = inspect.Signature([
    inspect.Parameter("name", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL),
    inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD),
])


def signatures(benchmark, contract, binding, *, host, suite=None, task_id=None, library_info=None):
    from cap_harness.api import CapApi
    from cap_harness.registry import (
        ROBOSUITE_PUBLIC_TOOL_NAMES,
        SHARED_PUBLIC_TOOL_NAMES,
        ToolRegistry,
    )

    options = binding.runner_arguments()
    if options and (host != "vericap" or contract != "host"):
        raise ValueError("VeriCaP bindings require the VeriCaP host contract")
    shared = SHARED_PUBLIC_TOOL_NAMES
    extensions = None if benchmark == "libero-pro" else ROBOSUITE_PUBLIC_TOOL_NAMES
    api_type = CapApi
    extra = {}

    if binding.open_library is not None:
        shared = shared | {"vericap_check", "vericap_skill"}
    elif options:
        scope = f"{benchmark}:{suite}:{task_id}" if suite is not None and task_id is not None else None
        manifest, wave0 = resolve_public_binding(binding, scope)
        if wave0 is not None:
            declared = wave0.declaration
            api_type = wave0.api
            managed_class, graph_class = wave0.managed_session, wave0.contract_session
            shared = wave0.public_names | {"vericap_run"}
        contact_arm = getattr(manifest, "contact_arm", None)
        if contact_arm in {"open", "open-geometry"}:
            from cap_harness.vericap.open_evidence import OpenEvidence

            extensions = frozenset()
            if manifest.open_evidence:
                extra["vericap_check"] = method_signature(OpenEvidence.check)
            if manifest.open_skillset is not None:
                extra["vericap_skill"] = _SKILL_SIGNATURE
        elif contact_arm is not None:
            from cap_harness.vericap.primitives import PrimitiveSession

            extra.update(vericap_transfer=method_signature(PrimitiveSession.transfer),
                         vericap_fixture=method_signature(PrimitiveSession.fixture))
        else:
            if binding.wave0 is None:
                from cap_harness.vericap.contract_session import ContractSession
                from cap_harness.vericap.session import PUBLIC_NAMES, ManagedSession
                from cap_harness.vericap.task import task_declaration

                shared = PUBLIC_NAMES | {"vericap_run"}
                declared = task_declaration(manifest.scope)
                managed_class, graph_class = ManagedSession, ContractSession
            if "stages" in declared["policy"]:
                extra["vericap_run"] = method_signature(graph_class.run)
            else:
                witness = inspect.getmodule(managed_class).geometry_witness
                extra.update(vericap_grasp=method_signature(managed_class.grasp),
                             vericap_place=method_signature(managed_class.place),
                             vericap_point_bounds=inspect.signature(witness))

    module, adapter_name = adapter_type(benchmark)
    kind = getattr(module, adapter_name)
    api = api_type.__new__(api_type)
    api._adapter = kind.__new__(kind)
    registry = api.register_tools(ToolRegistry(shared_public_names=shared, public_extension_allowlist=extensions))
    if binding.open_library is not None:
        from cap_harness.runtime import ProgramExecutor
        from cap_harness.vericap.open_evidence import OpenEvidence
        from cap_harness.vericap.open_skills import library_contract

        executor = ProgramExecutor(registry)
        evidence = OpenEvidence(executor.public_namespace(), lambda: 0, track_holding=True)
        registry.add("vericap_check", evidence.check, layer="vericap_stage", capability="vericap", public=True)
        description = library_contract(binding.open_library, executor)
        if library_info is not None:
            library_info.update(description)
        extra["vericap_skill"] = _SKILL_SIGNATURE
    found = {spec.name: spec.signature for spec in registry.all_specs(public_only=True)}
    if contract == "common":
        found = {
            name: found[name].replace(parameters=[parameter for parameter in found[name].parameters.values()
                                                 if parameter.name in fields])
            for name, fields in TOOLS.items()
        }
    return found | extra


def method_signature(method):
    signature = inspect.signature(method)
    return signature.replace(parameters=list(signature.parameters.values())[1:])


def public_signatures(found):
    return {
        name: name + str(signature.replace(
            parameters=[parameter.replace(annotation=inspect.Parameter.empty)
                        for parameter in signature.parameters.values()],
            return_annotation=inspect.Signature.empty,
        ))
        for name, signature in sorted(found.items())
    }


class StaticRejection(ValueError):
    def __init__(self, rule, message, *, node=None, line=None, column=None):
        super().__init__(message)
        self.rule = rule
        self.line = getattr(node, "lineno", line)
        offset = getattr(node, "col_offset", None)
        self.column = offset + 1 if offset is not None else column


def unresolved_names(code, runtime, root_names):
    table = symtable.symtable(code, "<candidate>", "exec")
    bindings = set(runtime._SAFE_BUILTINS) | set(runtime._SAFE_CONSTRUCTORS) | root_names
    bindings.update(symbol.get_name() for symbol in table.get_symbols() if symbol.is_assigned() or symbol.is_imported())

    def names(scope):
        for symbol in scope.get_symbols():
            if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in bindings:
                yield symbol.get_name()
        for child in scope.get_children():
            yield from names(child)

    return set(names(table))


def call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def static_check(code, runtime, found, *, common, author_protocol=AUTHOR_PROTOCOL_V1):
    if not code.strip():
        raise StaticRejection("empty_program", "policy has no executable module entry", line=1, column=1)
    class LocatedValidator(runtime._ProgramValidator):
        def visit(self, node):
            try:
                return super().visit(node)
            except StaticRejection:
                raise
            except ValueError as exc:
                raise StaticRejection("restricted_python", str(exc), node=node) from exc

    root_names = {name.split(".", 1)[0] for name in found}

    def check_unavailable_names(tree):
        missing = unresolved_names(code, runtime, root_names)
        if missing:
            node = min((node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id in missing),
                       key=lambda node: (node.lineno, node.col_offset), default=None)
            raise StaticRejection("unavailable_name", f"unavailable global names: {', '.join(sorted(missing))}", node=node)

    try:
        tree = ast.parse(code, mode="exec")
        if hasattr(runtime, "compile_program"):
            try:
                runtime.compile_program(code, public_names=frozenset(root_names))
            except ValueError as exc:
                LocatedValidator().visit(tree)
                check_unavailable_names(tree)
                raise StaticRejection("host_contract", str(exc)) from exc
        else:
            LocatedValidator().visit(tree)
            compile(tree, "<candidate>", "exec")
            check_unavailable_names(tree)
    except SyntaxError as exc:
        raise StaticRejection("python_syntax", exc.msg, line=exc.lineno, column=exc.offset) from exc
    entries = (ast.Assign, ast.Expr, ast.If, ast.For, ast.While, ast.Try)
    if not any(isinstance(statement, entries) and not (
        isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
    ) for statement in tree.body):
        raise StaticRejection("module_entry", "policy has no executable module entry",
                              node=tree.body[0] if tree.body else None)

    allowed_values = {
        "generate_grasps": ("backend", {"contact-graspnet"}),
        "solve_ik": ("backend", {"pyroki", None}),
        "select_grasp": ("strategy", {"top_down", "highest_score"}),
    }
    local_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    local_names.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
    local_names.update(node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef))
    dotted_roots = {name.split(".", 1)[0] for name in found if "." in name}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = call_name(node.func)
        if name is None or name.split(".", 1)[0] in local_names:
            continue
        if name.split(".", 1)[0] in dotted_roots and name not in found:
            raise StaticRejection("unavailable_tool", f"tool {name} is unavailable", node=node.func)
        if name not in found:
            continue
        signature = found[name]
        unpacking = any(isinstance(arg, ast.Starred) for arg in node.args) or any(
            keyword.arg is None for keyword in node.keywords
        )
        keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg is not None}
        if common and any(keyword.arg is None for keyword in node.keywords):
            raise StaticRejection("opaque_keywords", f"spell out public keyword arguments to {name}", node=node)
        try:
            bound = (signature.bind_partial(**keywords) if unpacking
                     else signature.bind(*node.args, **keywords))
        except TypeError as exc:
            raise StaticRejection("tool_signature", f"{name}: {exc}", node=node) from exc
        if common and name in allowed_values:
            parameter, allowed = allowed_values[name]
            value = bound.arguments.get(parameter)
            if value is not None and (
                not isinstance(value, ast.Constant) or not any(value.value == item for item in allowed)
            ):
                values = ", ".join(sorted(map(repr, allowed)))
                raise StaticRejection("tool_option", f"{name} {parameter} must be one of {values}", node=value)
    if author_protocol == AUTHOR_PROTOCOL_V2 and "get_observation" in found:
        field = unknown_camera_field(tree)
        if field is not None:
            hint = " Use .depth_m for optical-axis depth in metres." if field.attr == "depth" else ""
            raise StaticRejection("public_return_field", f"CameraObservation has no .{field.attr} field.{hint} "
                                  f"Available fields: {', '.join(CAMERA_FIELDS)}.", node=field)


def read_candidate(raw):
    text = raw.read_text(encoding="utf-8")
    stripped = text.strip()
    offset = len(text) - len(text.lstrip())
    start_line = text[:offset].count("\n")
    if stripped.startswith("```") and stripped.endswith("```"):
        return "\n".join(stripped.splitlines()[1:-1]), start_line + 1
    return text, 0


def freeze(raw, program, *, host=None, contract="common", diagnostic=None, benchmark="libero-pro",
           suite=None, task_id=None, binding=_EMPTY_BINDING, author_protocol=AUTHOR_PROTOCOL_V1):
    from cap_harness import runtime
    from cap_harness.artifacts import atomic_json

    actual = source_host(runtime, host)
    found = signatures(benchmark, contract, binding, host=actual, suite=suite, task_id=task_id)
    report = {"accepted": True, "kind": "accepted", "rule": None, "line": None, "column": None,
              "message": "policy passed the selected static contract",
              "allowed_signatures": public_signatures(found), "host": actual, "contract": contract}
    if author_protocol == AUTHOR_PROTOCOL_V2:
        report.update(author_protocol=author_protocol, public_returns=PUBLIC_RETURNS)
    code, offset = read_candidate(raw)
    try:
        static_check(code, runtime, found, common=contract == "common", author_protocol=author_protocol)
    except StaticRejection as exc:
        report.update(accepted=False, kind="static_rejected", rule=exc.rule, message=str(exc),
                      line=exc.line + offset if exc.line is not None else None, column=exc.column)
        if diagnostic is None:
            raise
    else:
        with program.open("x", encoding="utf-8") as output:
            output.write(code.rstrip() + "\n")
    if diagnostic is not None:
        atomic_json(diagnostic, report)
    return report


def registered_layout(episode):
    if episode.expected_layout is None:
        return None
    expected = read(Path(episode.expected_layout))
    if "entries" not in expected:
        if expected.get("seed", episode.seed) != episode.seed:
            raise ValueError("registered initial state belongs to a different seed")
        return expected
    identity = episode.identity()
    del identity["seed"]
    if identity != expected["episode"]:
        raise ValueError("registered initial bundle belongs to a different comparison episode")
    row = next((entry for entry in expected["entries"] if entry["seed"] == episode.seed), None)
    if row is None or row["duplicate_of_seed"] is not None:
        raise ValueError("registered initial bundle lacks this distinct seed")
    return row


def journal_adapter(base, episode, write_tick, write_issued, expected):
    class JournalAdapter(base):
        def __init__(self, **arguments):
            super().__init__(**{**arguments, "horizon": episode.horizon})

        def get_task_context(self):
            context = super().get_task_context()
            return replace(context, metadata={key: value for key, value in context.metadata.items()
                                              if key not in PRIVATE_LAYOUT_FIELDS})

        def get_task_metadata(self):
            return {key: value for key, value in super().get_task_metadata().items()
                    if key not in PRIVATE_LAYOUT_FIELDS}

        def reset(self, task, seed):
            seed_reset(seed)
            observation = super().reset(task, seed)
            native = self.native_env
            env = native_environment(self)
            step = native.step
            header = initial_state(self, episode)
            write_tick(header)
            if expected is not None and (
                not matching_layout(header, expected, tolerance=0)
                or header["controller"] != expected.get("controller", header["controller"])
            ):
                raise ValueError("native initial state or controller differs from the registered episode")

            def recorded_step(action):
                vector = action.tolist()
                write_issued({"action": vector, "before_timestep": int(env.timestep)})
                result = step(action)
                sample = state(self)
                sample.update(action=vector, internal_timestep=int(env.timestep), host_done=bool(result[2]))
                write_tick(sample)
                # Legacy LIBERO reports done as soon as its goal predicate fires.
                # Preserve real termination while giving both policies their release suffix.
                if (episode.benchmark == "libero-pro" and len(result) == 4
                        and result[2] and sample["goal"] and not env.done):
                    return result[0], result[1], False, result[3]
                return result

            native.step = recorded_step
            return observation

    return JournalAdapter


def run_episode(directory, episode, program, capture_video, *, host=None, aspire_root=None, contract="common",
                binding=_EMPTY_BINDING, capture_profile=None):
    from contextlib import ExitStack

    from cap_harness import run as runner
    from cap_harness import runtime
    from cap_harness.artifacts import atomic_json

    actual = source_host(runtime, host)
    runner_source = Path(inspect.getfile(runner.run_program)).resolve()
    if actual == "aspire":
        commit = verify_aspire(runner_source, aspire_root)
        if binding.runner_arguments() or capture_profile is not None:
            raise ValueError("stock ASPIRE takes its native bindings and capture options")
    else:
        commit = None
        if "vericap_manifest" not in inspect.signature(runner.run_program).parameters:
            raise ValueError("PYTHONPATH did not load a VeriCaP native runner")

    options = binding.runner_arguments()
    if options:
        if contract != "host":
            raise ValueError("a bound VeriCaP program must use its host contract")
        if binding.open_library is None:
            resolve_public_binding(binding, episode.scope, program)
    if capture_profile is not None:
        options["capture_profile"] = capture_profile
    expected = registered_layout(episode)
    module, name = adapter_type(episode.benchmark)
    base = getattr(module, name)

    class PublicExecutor(runner.ProgramExecutor):
        def public_namespace(self):
            return {name: tool for name, tool in super().public_namespace().items() if name in TOOLS}

    def write_row(stream, row):
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")

    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        journal = stack.enter_context((directory / "native.jsonl").open("x", buffering=1, encoding="utf-8"))
        issued = stack.enter_context((directory / "issued-native-actions.jsonl").open("x", buffering=1, encoding="utf-8"))
        wrapped = journal_adapter(base, episode, lambda row: write_row(journal, row),
                                  lambda row: write_row(issued, row), expected)
        # run_program uses a module import for LIBERO and a local import for Robosuite.
        owner = runner if episode.benchmark == "libero-pro" else module
        stack.enter_context(patch.object(owner, name, wrapped))
        if contract == "common":
            stack.enter_context(patch.object(runner, "ProgramExecutor", PublicExecutor))
        outcome = runner.run_program(
            benchmark=episode.benchmark, suite=episode.suite, task_id=episode.task_id, seed=episode.seed,
            init_mode=episode.init_mode, program_path=program, output_root=directory / "runs",
            max_steps=episode.max_steps, camera_width=episode.width, camera_height=episode.height,
            capture_videos=capture_video, **options,
        )

    terminal = read(outcome.run_dir / "outcome.json")
    api_source = (binding.wave0.resolve() / "src/cap_harness/api.py" if binding.wave0 is not None
                  else Path(inspect.getfile(runner.CapApi)).resolve())
    atomic_json(directory / "receipt.json", {
        "run": str(outcome.run_dir.resolve()), "runner": str(runner_source), "host": actual,
        "tool_profile": os.environ.get("CAP_HARNESS_TOOL_PROFILE", "legacy"), "capture_video": capture_video,
        "stock_commit": commit, "contract": contract, "episode": episode.identity(),
        "adapter": str(Path(inspect.getfile(base)).resolve()), "api": str(api_source),
        "contact_graspnet_client": str(Path(inspect.getfile(runner.ContactGraspNetProvider)).resolve()),
        "registered_strategy_steps": episode.max_steps,
        "strategy_steps": terminal.get("strategy_steps_executed", terminal["steps_executed"]),
        "bindings": {key: str(path) for key, path in options.items()},
        "program": str(program.resolve()), "executed_source": str((outcome.run_dir / "source/program.py").resolve()),
    })


def run_native(directory, task, seed, program, capture_video):
    run_episode(directory, Episode(task, seed), program, capture_video)


def replay_episode(directory, episode, native_directory):
    from cap_harness.artifacts import atomic_json
    from cap_harness.validation.common_replay import common_declaration, score_native_replay
    from cap_harness.vericap.release import is_technical_receipt

    source = read(native_directory / "receipt.json")
    if "episode" in source and source["episode"] != episode.identity():
        raise ValueError("replay parameters differ from the registered run")
    receipt = Path(source["run"])
    outcome = read(receipt / "outcome.json")
    run = read(receipt / "run.json")
    if (run["benchmark"], run["suite"], run["task_id"], run["seed"], run["init_mode"]) != (
        episode.benchmark, episode.suite, episode.task_id, episode.seed, episode.init_mode
    ):
        raise ValueError("native receipt belongs to a different episode")
    if is_technical_receipt(run, outcome):
        raise RuntimeError("original strategy ended without a physical terminal")
    header, *native_ticks = lines(native_directory / "native.jsonl")
    strategy_steps = outcome.get("strategy_steps_executed", outcome["steps_executed"])
    if strategy_steps > episode.max_steps:
        raise ValueError("strategy exceeded its registered step limit")
    if len(native_ticks) != strategy_steps + outcome.get("scoring_steps_executed", 0):
        raise ValueError("original strategy action count disagrees with the outcome")
    ticks = native_ticks[:strategy_steps]
    last = ticks[-1] if ticks else header
    first_hit = next((step for step, tick in enumerate([header, *ticks]) if tick["goal"]), None)
    if last["goal"] is not outcome["task_success"]:
        raise ValueError("original strategy stop predicate disagrees with the outcome")
    if any(tick["internal_timestep"] != header["internal_timestep"] + step for step, tick in enumerate(ticks, 1)):
        raise ValueError("native strategy timesteps are discontinuous")
    if "episode" in source:
        issued = lines(native_directory / "issued-native-actions.jsonl")
        if len(issued) != len(native_ticks) or any(
            command["action"] != tick["action"] or command["before_timestep"] + 1 != tick["internal_timestep"]
            for command, tick in zip(issued, native_ticks, strict=True)
        ):
            raise ValueError("issued actions differ from the returned native step log")
        actions = [command["action"] for command in issued[:strategy_steps]]
    else:
        actions = [tick["action"] for tick in ticks]

    if episode.role_declaration is not None:
        declaration = read(Path(episode.role_declaration))
    elif episode.declaration_version is not None:
        declaration = common_declaration(episode.scope, version=episode.declaration_version)
    elif "episode" not in source and "layout_state" not in header:
        declaration = common_declaration(episode.scope, version=1)
    else:
        declaration = common_declaration(episode.scope)
    if declaration["scope"] != episode.scope:
        raise ValueError("independent role declaration belongs to a different task")
    adapter = new_adapter(episode, replaying=True)
    try:
        seed_reset(episode.seed)
        adapter.reset((episode.suite, episode.task_id), episode.seed)
        independent = initial_state(adapter, episode)
        if header.get("controller", independent["controller"]) != independent["controller"]:
            raise ValueError("independent replay controller differs from the source")
        error = outcome.get("error") or {}
        program_status = ("ok" if outcome["program_ok"] else "compile_rejected"
                          if not ticks and error.get("code") == "invalid_request" else "error")
        audit_path = receipt / "evaluation/vericap.json"
        frozen_audit = read(audit_path) if "vericap_wave0_checkout" in source.get("bindings", {}) and audit_path.is_file() else None
        result = score_native_replay(
            adapter, declaration, actions, initial_state=header, stop_state=last,
            native_at_stop=outcome["task_success"], native_first_step=first_hit,
            program_status=program_status, expected_ticks=ticks, frozen_audit=frozen_audit,
            contact_diagnostics=(os.environ.get("VERICAP_CONTACT_DIAGNOSTICS") == "1"
                                 and episode.scope in ("libero-pro:libero_90:8", "libero-pro:libero_90:28",
                                                       "libero-pro:libero_90:63")),
        )
        result.update(native_run=str(receipt), reset_steps=independent["reset_ticks"],
                      internal_horizon=independent["internal_horizon"], episode=episode.identity())
        atomic_json(directory / "common-score.json", result)
    finally:
        adapter.close()


def replay(directory, task, seed, native_directory):
    replay_episode(directory, Episode(task, seed), native_directory)


def add_binding_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--vericap-manifest", type=Path)
    group.add_argument("--vericap-release", type=Path)
    group.add_argument("--wave0-checkout", type=Path)
    group.add_argument("--vericap-open-library", type=Path)


def add_contract_arguments(parser):
    parser.add_argument("--host", choices=("aspire", "vericap"))
    parser.add_argument("--aspire-root", type=Path)
    parser.add_argument("--contract", choices=("common", "host"), default="common")
    add_binding_arguments(parser)


def cli_binding(args):
    return Binding(args.vericap_manifest, args.vericap_release, args.wave0_checkout, args.vericap_open_library)


def add_episode_arguments(parser):
    parser.add_argument("directory", type=Path)
    parser.add_argument("task", type=int, nargs="?")
    parser.add_argument("seed", type=int, nargs="?")
    parser.add_argument("--episode", type=Path)
    parser.add_argument("--benchmark", choices=STEP_LIMITS)
    parser.add_argument("--suite")
    parser.add_argument("--reset", "--init-mode", dest="init_mode", choices=("seeded", "saved"))
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--camera")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--declaration", dest="role_declaration", type=Path)
    parser.add_argument("--declaration-version", type=int, choices=(1, 2))
    parser.add_argument("--expected-layout", type=Path)


def cli_episode(args):
    fields = ("benchmark", "suite", "init_mode", "max_steps", "camera", "width", "height",
              "role_declaration", "expected_layout", "declaration_version")
    options = {name: getattr(args, name) for name in fields if getattr(args, name) is not None}
    if args.episode is not None:
        if args.task is not None or args.seed is not None or options:
            raise ValueError("use either --episode or the positional task/seed and episode flags")
        return episode_from_json(args.episode)
    if args.task is None or args.seed is None:
        raise ValueError("supply TASK and SEED or an episode JSON")
    benchmark = options.setdefault("benchmark", "libero-pro")
    if benchmark == "robosuite" and "suite" not in options:
        raise ValueError("Robosuite requires --suite")
    options.setdefault("init_mode", "saved" if benchmark == "robosuite" else "seeded")
    current_protocol = benchmark == "robosuite" or any(
        getattr(args, name) is not None for name in ("benchmark", "suite", "init_mode")
    )
    options.setdefault("max_steps", STEP_LIMITS[benchmark] if current_protocol else STEP_LIMIT)
    for name in ("role_declaration", "expected_layout"):
        if name in options:
            options[name] = str(options[name].resolve())
    return Episode(args.task, args.seed, **options)


def cli_static(args):
    from cap_harness import runtime

    if args.aspire_root is not None:
        verify_aspire(runtime.__file__, args.aspire_root)
    options = {"host": args.host, "contract": args.contract, "benchmark": args.benchmark,
               "suite": args.suite, "task_id": args.task, "binding": cli_binding(args)}
    if args.command == "freeze":
        result = freeze(args.raw, args.program, diagnostic=args.diagnostic, author_protocol=args.author_protocol,
                        **options)
        return 0 if result["accepted"] else 2
    options["host"] = source_host(runtime, args.host)
    library_info = {}
    found = signatures(options.pop("benchmark"), options.pop("contract"), options.pop("binding"),
                       library_info=library_info, **options)
    report = {"allowed_signatures": public_signatures(found), "host": options["host"], "contract": args.contract}
    if library_info:
        report["open_library"] = library_info
    if args.author_protocol == AUTHOR_PROTOCOL_V2:
        report.update(author_protocol=args.author_protocol, public_returns=PUBLIC_RETURNS)
    print(json.dumps(report, ensure_ascii=False))
    return 0


def main(argv=None):
    # Preserve the historical comparison CLI and its LIBERO/Robosuite adapter assumptions.
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "external-inventory":
        from vericap_formal_platform_inventory import main as inventory

        return inventory(argv[1:])
    if argv and argv[0] == "external-replay":
        from cap_harness.external.worker import main as external_replay

        return external_replay(argv[1:])
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("frame", "native", "replay"):
        command = commands.add_parser(name)
        add_episode_arguments(command)
    native = commands.choices["native"]
    native.add_argument("legacy_program", type=Path, nargs="?")
    native.add_argument("--program", type=Path)
    native.add_argument("--video", action="store_true")
    native.add_argument("--tool-profile", choices=("legacy", "calibrated"))
    native.add_argument("--capture-profile", choices=("full", "slim_eval"))
    add_contract_arguments(native)
    replay_command = commands.choices["replay"]
    replay_command.add_argument("legacy_native_directory", type=Path, nargs="?")
    replay_command.add_argument("--native-directory", type=Path)
    layout_command = commands.add_parser("layouts")
    layout_command.add_argument("directory", type=Path)
    layout_command.add_argument("request", type=Path)

    for name in ("freeze", "static-contract"):
        command = commands.add_parser(name)
        add_contract_arguments(command)
        command.add_argument("--author-protocol", choices=AUTHOR_PROTOCOLS, default=AUTHOR_PROTOCOL_V1)
        command.add_argument("--benchmark", choices=STEP_LIMITS, default="libero-pro")
        command.add_argument("--suite")
        command.add_argument("--task", type=int)
    compile_command = commands.choices["freeze"]
    compile_command.add_argument("raw", type=Path)
    compile_command.add_argument("program", type=Path)
    compile_command.add_argument("--diagnostic", type=Path)

    args = parser.parse_args(argv)
    if args.command in {"freeze", "static-contract"}:
        return cli_static(args)
    if args.command == "layouts":
        layouts(args.directory, args.request)
        return 0

    episode = cli_episode(args)
    if args.command == "frame":
        reset_layout(args.directory, episode, public=True)
    elif args.command == "native":
        if args.tool_profile:
            os.environ["CAP_HARNESS_TOOL_PROFILE"] = args.tool_profile
        program = args.program or args.legacy_program
        if program is None or (args.program is not None and args.legacy_program is not None):
            parser.error("supply one program path")
        run_episode(args.directory, episode, program, args.video, host=args.host, aspire_root=args.aspire_root,
                    contract=args.contract, binding=cli_binding(args), capture_profile=args.capture_profile)
    else:
        source = args.native_directory or args.legacy_native_directory
        if source is None or (args.native_directory is not None and args.legacy_native_directory is not None):
            parser.error("supply one original native worker directory")
        replay_episode(args.directory, episode, source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
