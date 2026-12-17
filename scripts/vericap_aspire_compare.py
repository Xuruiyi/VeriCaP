"""Prepare and execute the registered two-task, two-host, two-tier development comparison."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

from vericap_aspire_author import (
    AUTHOR_PROTOCOL_V1,
    AUTHOR_PROTOCOL_V2,
    AUTHOR_PROTOCOLS,
    asset_index,
    author,
    preflight,
    save,
)
from vericap_aspire_public import (
    CONTRACT,
    SKILLS,
    V2_CONTRACT,
    copy_asset,
    export_trajectory,
    first_api_error,
    lines,
    public_data,
    read,
    save_text,
    strategy_steps,
)

REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).with_name("vericap_aspire_worker.py").resolve()
PYTHON = REPO / ".venv-libero/bin/python"
NATIVE_COMMIT = "fa00f0ef2bc1d91d594b9aa502c22133c9f538f7"
ARMS = ("aspire", "vericap")
TASKS = (32, 42)
TIERS = {"zero": 1, "debug": 2}
PHASES = ("frames", "zero", "debug-1", "debug-2", "selection", "confirmation")


def now():
    return datetime.now(timezone.utc).isoformat()


def git(directory, *arguments):
    return subprocess.check_output(["git", "-C", str(directory), *arguments], text=True).strip()


def static_arguments(host, scope, benchmark, suite, task, freeze_args, author_protocol):
    if freeze_args and (host != "vericap" or scope != "host"):
        raise ValueError("static bindings require the VeriCaP host contract")
    arguments = ["--host", host, "--contract", scope, "--benchmark", benchmark]
    if suite is not None:
        arguments += ["--suite", suite]
    if task is not None:
        arguments += ["--task", str(task)]
    if author_protocol not in AUTHOR_PROTOCOLS:
        raise ValueError(f"unknown author protocol: {author_protocol}")
    if author_protocol != AUTHOR_PROTOCOL_V1:
        arguments += ["--author-protocol", author_protocol]
    return arguments + list(map(str, freeze_args))


def static_environment(source):
    return {"PATH": os.defpath, "PYTHONPATH": str(Path(source).resolve()), "PYTHONDONTWRITEBYTECODE": "1"}


def describe_static_contract(hosts, arm, *, scope="common", python=PYTHON, benchmark="libero-pro",
                             suite=None, task=None, freeze_args=(), author_protocol=AUTHOR_PROTOCOL_V1):
    arguments = static_arguments(arm, scope, benchmark, suite, task, freeze_args, author_protocol)
    result = subprocess.run([str(python), str(SCRIPT), "static-contract", *arguments],
                            env=static_environment(hosts[arm]), check=True, capture_output=True, timeout=10)
    return public_data(json.loads(result.stdout))


def compile_policy(hosts, arm, raw, directory, *, scope="common", python=PYTHON, benchmark="libero-pro",
                   suite=None, task=None, freeze_args=(), author_protocol=AUTHOR_PROTOCOL_V1):
    """Freeze the candidate through the runtime selected for its registered contract."""
    if arm not in ARMS or scope not in {"common", "host"}:
        raise ValueError("unregistered host or contract scope")
    freeze_args = list(map(str, freeze_args))
    arguments_by_host = {host: static_arguments(host, scope, benchmark, suite, task, freeze_args, author_protocol)
                         for host in (("vericap", "aspire") if scope == "common" else (arm,))}
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "compile.json"
    policy = directory / "policy.py"
    if receipt.is_file():
        previous = read(receipt)
        if previous.get("host") != arm or previous.get("scope") != scope:
            raise ValueError("compiler receipt belongs to a different host contract")
        if previous.get("author_protocol", AUTHOR_PROTOCOL_V1) != author_protocol:
            raise ValueError("compiler receipt belongs to a different author protocol")
        if author_protocol == AUTHOR_PROTOCOL_V2 and previous.get("freeze_args", []) != freeze_args:
            raise ValueError("compiler receipt has a different static binding")
        if previous["status"] == "accepted" and not policy.is_file():
            raise ValueError("accepted compiler receipt is missing its frozen policy")
        return previous
    result = {"status": "accepted", "host": arm, "scope": scope, "diagnostics": []}
    if author_protocol != AUTHOR_PROTOCOL_V1:
        result["author_protocol"] = author_protocol
        if freeze_args:
            result["freeze_args"] = freeze_args
    outputs = {}
    for host, arguments in arguments_by_host.items():
        stage = directory / f"compile-{host}"
        compiled, diagnostic = stage / "policy.py", stage / "diagnostic.json"
        argv = [str(python), str(SCRIPT), "freeze", str(raw), str(compiled), "--diagnostic", str(diagnostic),
                *arguments]
        try:
            completed = process(stage, argv, static_environment(hosts[host]), 10)
        except (RuntimeError, OSError):
            completed = {}
        if not diagnostic.is_file():
            result["status"] = "technical_missing"
            result["diagnostics"].append({"host": host, "kind": "technical",
                                          "message": "The compiler did not return a diagnostic."})
            break
        detail = public_data(read(diagnostic))
        result["diagnostics"].append({**detail, "host": host})
        if detail.get("accepted") is False and detail.get("kind") != "technical":
            result["status"] = "static_rejected"
            break
        if completed.get("returncode") != 0 or detail.get("accepted") is not True or not compiled.is_file():
            result["status"] = "technical_missing"
            break
        outputs[host] = compiled
    if result["status"] == "accepted":
        temporary = policy.with_suffix(".pending")
        shutil.copyfile(outputs[arm], temporary)
        temporary.replace(policy)
    save(receipt, result)
    return result


def make_static_checker(hosts, arm, **options):
    def check(code):
        with TemporaryDirectory(prefix="vericap-static-") as directory:
            root = Path(directory)
            raw = root / "candidate.py"
            raw.write_text(code)
            try:
                result = compile_policy(hosts, arm, raw, root, **options)
                result.pop("freeze_args", None)
                return result
            except (OSError, ValueError):
                return {"status": "technical_missing", "message": "The static compiler did not return a diagnostic."}

    return check


def copy_public_source(source, packet, assets):
    for name, info in asset_index(source).items():
        if name.split("/")[0] == "development" or name in {"assets.json", "prompt.txt", "target-start.png", "static-contract.json"}:
            raise ValueError(f"reserved author packet asset: {name}")
        if name in assets:
            raise ValueError(f"duplicate author packet asset: {name}")
        path = packet / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, path)
        assets[name] = public_data({key: value for key, value in info.items() if key != "attach"})


def build_author_packet(source, destination, frame, arm, *, previous_draft=None, development_row=None,
                        scope="common", max_steps=1500, shared_overlay=None, static_contract=None,
                        author_protocol=AUTHOR_PROTOCOL_V1):
    """Build one role's read-only mount from indexed material and its own development."""
    if arm not in ARMS or scope not in {"common", "host"}:
        raise ValueError("unregistered host or contract scope")
    if development_row is not None and previous_draft is None:
        raise ValueError("development feedback needs the owning draft")
    if author_protocol not in AUTHOR_PROTOCOLS:
        raise ValueError(f"unknown author protocol: {author_protocol}")
    if (static_contract or {}).get("author_protocol", AUTHOR_PROTOCOL_V1) != author_protocol:
        raise ValueError("static contract belongs to a different author protocol")
    if (destination / "prompt.txt").is_file():
        existing = asset_index(destination)
        if existing.get("static-contract.json", {}).get("author_protocol", AUTHOR_PROTOCOL_V1) != author_protocol:
            raise ValueError("author packet belongs to a different protocol")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".author-packet-", dir=destination.parent) as scratch:
        packet = Path(scratch) / "public"
        packet.mkdir()
        assets = {}
        copy_public_source(source, packet, assets)
        if shared_overlay is not None:
            copy_public_source(shared_overlay, packet, assets)
        visible = read(frame / "public.json")
        image = visible.get("frame", "agentview.png")
        if Path(image).name != image:
            raise ValueError("expected a public first frame in the frame directory")
        camera = visible.get("camera", "agentview")
        arms = visible.get("arms", ["primary"])
        cameras = visible.get("camera_names", [camera, "robot0_eye_in_hand"])
        assets.update(copy_asset(packet, "target-start.png", frame / image, attach=True, step=0,
                                 kind="common_target_frame", camera=camera))
        if static_contract:
            metadata = {"author_protocol": author_protocol} if author_protocol != AUTHOR_PROTOCOL_V1 else {}
            assets.update(save_text(packet, "static-contract.json", json.dumps(
                public_data(static_contract), indent=2, ensure_ascii=False), kind="static_contract", **metadata))
        prior = "Write a fresh candidate from the shared source materials and the single target image."
        if previous_draft is not None:
            rows = development_row if isinstance(development_row, (list, tuple)) else (development_row,)
            prior = write_development_feedback(packet, assets, arm, previous_draft, [row for row in rows if row is not None])
        save(packet / "assets.json", assets)
        signatures = " Read static-contract.json for the registered tool signatures." if static_contract else ""
        if author_protocol == AUTHOR_PROTOCOL_V2:
            if "experience/development.md" in assets:
                signatures += " Read experience/development.md for source procedures and observed limitations."
            if (static_contract or {}).get("open_library"):
                signatures += (" See open_library in the static contract for available skills and local checks."
                               " Use them only at a matching stage. Resolve uncertain evidence before acting.")
        author_instructions = V2_CONTRACT if author_protocol == AUTHOR_PROTOCOL_V2 else CONTRACT
        (packet / "prompt.txt").write_text(
            f"{author_instructions}\nHost: {arm}. Restricted contract scope: {scope}. Strategy tick limit: {max_steps}.{signatures}\n"
            f"Robot arms: {', '.join(arms)}. Public cameras: {', '.join(cameras)}.\n"
            f"Task instruction: {visible['instruction']}\n{prior}\n"
        )
        packet.rename(destination)
    return destination


def write_development_feedback(packet, assets, arm, previous_draft, rows):
    """Place the prior response and eligible rollout evidence in the current author's mount."""
    entries = []
    for source in rows:
        if isinstance(source, Path) and previous_draft.resolve() not in source.resolve().parents:
            raise ValueError("development row is outside the owning draft")
        row = read(source) if isinstance(source, Path) else source
        if row.get("arm") != arm:
            raise ValueError("development feedback belongs to another host")
        entries.append((source, row))
    compile_receipt = previous_draft / "compile.json"
    static = read(compile_receipt) if compile_receipt.is_file() else None
    if static is not None and static.get("host") != arm:
        raise ValueError("previous policy belongs to another host")
    if static is None and not entries:
        raise ValueError("previous policy needs a compile receipt or a development row")
    raw = previous_draft / "author/raw.py"
    if raw.is_file():
        assets.update(save_text(packet, "development/previous-response.py", raw.read_text(), kind="prior_draft"))
    if static is not None:
        static.pop("freeze_args", None)
        assets.update(save_text(packet, "development/static-diagnostic.json",
                                json.dumps(public_data(static), indent=2, ensure_ascii=False), kind="static_diagnostic"))
        if static["status"] == "static_rejected":
            return ("Your first draft was statically rejected. Read development/static-diagnostic.json for the "
                    "actual rejected rule, source line and allowed signature. No strategy ran.")
    feedback = []
    for number, (source, row) in enumerate(entries, 1):
        run = Path(row["native_run"]) if row.get("native_run") else None
        development_root = source.parent if isinstance(source, Path) else previous_draft
        if run is not None and development_root.resolve() not in run.resolve().parents:
            raise ValueError("development trajectory is outside the owning draft")
        has_trace = run is not None and all((run / name).is_file() for name in
                    ("source/program-result.json", "source/program.py", "trace/events.jsonl", "episode/reset.json"))
        if has_trace:
            prefix = "development" if len(rows) == 1 else f"development/rollout-{number}"
            assets.update(export_trajectory(run, packet, prefix, native_first_step=row.get("native_first_step")))
            from cap_harness.vericap.open_evidence import public_symptoms

            result = read(run / "source/program-result.json") or {}
            checks_path = run / "source/vericap.json"
            checks = read(checks_path).get("checks", []) if checks_path.is_file() else []
            symptoms = public_symptoms(result, checks, row.get("steps", 0), row.get("native_stop"))
            feedback.append({"entry": number, "trajectory": prefix, "symptoms": public_data(symptoms)})
        else:
            feedback.append({"entry": number, "status": row["status"]})
    if feedback:
        assets.update(save_text(packet, "development/index.json", json.dumps(feedback, indent=2), kind="development_index"))
    return "Your previous draft and its recorded public diagnostics are in development/. Use the index if present."


def prepare(root, native):
    if git(native, "rev-parse", "HEAD") != NATIVE_COMMIT or git(native, "status", "--porcelain"):
        raise ValueError("prepare requires a clean fa00f0e native checkout")
    sources = root / "source"
    sources.mkdir(parents=True)
    library = native / ".claude/skills/iterative-debugging/skills"
    for name in SKILLS:
        destination = sources / "skills" / f"{name}.md"
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(library / f"{name}.md", destination)
    assets = {f"skills/{name}.md": {"media_type": "text/plain", "kind": "shared_skill"} for name in SKILLS}
    feedback = REPO / "validation-artifacts/vericap-feedback-fixed-budget-20261210"
    inherited = feedback / "packets/soup"
    receipt = Path(read(inherited / "selection.json")["source"])
    assets.update(export_trajectory(receipt, sources, "source-soup"))
    lift = feedback / "sources/lift.py"
    assets.update(save_text(sources, "lift.py", lift.read_text(), kind="shared_source_code"))
    for kind in ("0000", "0553"):
        name = f"step-{kind}-agentview.png"
        if (inherited / name).is_file():
            assets.update(copy_asset(sources, f"source-soup/{name}", inherited / name, kind="source_rgb",
                                     step=int(kind)))
    save(sources / "assets.json", assets)
    save(root / "source-provenance.json", {"created_utc": now(), "upstream": NATIVE_COMMIT,
                                            "native_checkout": str(native), "shared_library": list(SKILLS),
                                            "historical_source": str(receipt), "historical_lift": str(lift),
                                            "source_model_calls_this_batch": 0, "source_sim_starts_this_batch": 0,
                                            "target_historical_programs_shared": []})
    shutil.copyfile(REPO / ".libero/config.yaml", root / "config.yaml")
    shutil.copyfile(REPO / "configs/profiles/rtx4090-dual.json", root / "provider-profile.json")


def choose(arm, candidates):
    eligible = [row for row in candidates if row["native_verified"]]
    if not eligible:
        return None
    def rank(row):
        native_rank = (row["native_stop"] is True, row["native_first_step"] is not None, -row["draft"])
        if arm == "aspire":
            return native_rank
        protections = row["common"].get("protection", {})
        return (row["common"].get("independent_success") is True,
                all(label["satisfied"] is True for label in protections.values()), *native_rank)
    return max(eligible, key=rank)["draft"]


class Campaign:
    def __init__(self, root, registration, auth):
        self.root, self.reg, self.auth = root, registration, auth
        self.runs = root / "campaign"
        self.tasks = registration["layouts"]
        self.hosts = {name: Path(value) for name, value in registration["frozen_host_sources"].items()}
        self.running = TimeLedger(root)
        self.shared_service_fault = Event()

    def check_versions(self):
        native = self.hosts["aspire"].parent
        if git(native, "rev-parse", "HEAD") != NATIVE_COMMIT or git(native, "status", "--porcelain"):
            raise ValueError("registered ASPIRE checkout is not the clean locked revision")
        if set(self.hosts) != set(ARMS) or not all((path / "cap_harness/run.py").is_file() for path in self.hosts.values()):
            raise ValueError("missing frozen CAP source tree")
        for dependency, version in self.reg["vendors"].items():
            root = REPO / "third_party" / dependency
            if git(root, "rev-parse", "HEAD") != version or git(root, "status", "--porcelain"):
                raise ValueError(f"shared dependency changed: {dependency}")

    def worker(self, directory, host, *arguments):
        renderer = self.reg.get("mujoco_gl", "osmesa")
        env = {**os.environ, "PYTHONPATH": str(self.hosts[host]), "PYTHONDONTWRITEBYTECODE": "1",
               "LIBERO_CONFIG_PATH": str(self.root), "MUJOCO_GL": renderer, "PYOPENGL_PLATFORM": renderer,
               "MUJOCO_EGL_DEVICE_ID": "1", "EGL_PLATFORM": "device", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1",
               "HF_HUB_OFFLINE": "1", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "CAP_HARNESS_PROFILE": "rtx4090-dual",
               "CAP_HARNESS_VENDOR_ROOT": str(REPO / "third_party"), "CAP_HARNESS_SAM3_URL": "http://127.0.0.1:8114",
               "CAP_HARNESS_PYROKI_URL": "http://127.0.0.1:8116", "CAP_HARNESS_GRASPNET_URL": "http://127.0.0.1:8115"}
        if shutil.disk_usage(self.root).free < self.reg["limits"]["free_gib"] * 2**30:
            raise RuntimeError("disk below the registered 30 GiB reserve")
        stage = arguments[0]
        values = arguments if stage == "freeze" else (stage, directory, *arguments[1:])
        timeout = 20 if stage == "freeze" else self.reg["limits"]["sim_process_seconds"]
        return process(directory, [str(PYTHON), str(SCRIPT), *map(str, values)], env, timeout)

    def draft(self, task, tier, arm, number):
        return self.runs / str(task) / tier / arm / f"draft-{number}"

    def frame(self, task):
        directory = self.runs / str(task) / "frame"
        seed = self.tasks[str(task)]["public_frame"]
        stage = self.worker(directory, "vericap", "frame", task, seed)
        result = self.recover(directory, stage, "vericap", "frame", task, seed)
        if result is None:
            raise RuntimeError(f"public first frame unavailable for task {task}")
        return result

    def packet(self, task, tier, arm, number):
        draft = self.draft(task, tier, arm, number)
        target = draft / "public"
        if (target / "prompt.txt").is_file():
            return target
        previous = self.draft(task, tier, arm, 1) if tier == "debug" and number == 2 else None
        static_contract = describe_static_contract(self.hosts, arm, suite="libero_90", task=task)
        return build_author_packet(
            self.root / "source", target, self.frame(task), arm, previous_draft=previous,
            development_row=previous / "validation/row.json" if previous is not None else None,
            static_contract=static_contract,
        )

    def model_block(self, task, tier, number):
        aspire_first_for_32 = tier == "zero" or number == 2
        order = ARMS if (task == 32) == aspire_first_for_32 else ARMS[::-1]
        block = self.runs / str(task) / tier / f"model-block-{number}.json"
        if block.is_file():
            return
        attempts = []
        for arm in order:
            draft = self.draft(task, tier, arm, number)
            compiler_options = {"suite": "libero_90", "task": task}
            checker = make_static_checker(self.hosts, arm, **compiler_options)
            attempt = author(self.packet(task, tier, arm, number), draft / "author", self.auth, static_check=checker)
            attempts.append(attempt)
            if attempt["accepted_response"]:
                compile_policy(self.hosts, arm, draft / "author/raw.py", draft, **compiler_options)
        started = min(attempt["started_utc"] for attempt in attempts)
        finished = max(attempt["finished_utc"] for attempt in attempts)
        elapsed = (datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds()
        save(block, {"order": order, "started_utc": started, "finished_utc": finished, "elapsed_s": elapsed,
                     "in_registered_time_block": elapsed <= self.reg["limits"]["paired_author_block_seconds"]})

    def recover(self, directory, first, host, *arguments):
        key = str(directory.relative_to(self.root))
        stage = arguments[0]
        terminal_name = {"frame": "layout.json", "native": "receipt.json", "replay": "common-score.json"}[stage]
        if first["returncode"] == 0 or (directory / terminal_name).is_file():
            return directory
        if first.get("reason") == "deterministic_invalid_input" or not self.running.recovery_permitted(key):
            return None
        retry = directory.with_name(f"{directory.name}-recovery")
        result = self.worker(retry, host, *arguments)
        return retry if result["returncode"] == 0 else None

    def episode(self, task, tier, arm, number, directory, seed, *, development):
        terminal = directory / "row.json"
        if terminal.is_file():
            original = read(terminal)
            if original["status"] != "technical_missing" or not self.running.recovery_under(directory):
                return original
        else:
            original = None
        directory.mkdir(parents=True, exist_ok=True)
        row = {"task": task, "tier": tier, "arm": arm, "draft": number, "seed": seed,
               "status": "not_started", "native_verified": False, "native_first_step": None,
               "native_stop": None, "common": {}}
        if number is not None:
            draft = self.draft(task, tier, arm, number)
            policy = draft / "policy.py"
            if not policy.is_file():
                if (draft / "compile.json").is_file():
                    row["status"] = read(draft / "compile.json")["status"]
                elif (draft / "compile-current/process.json").exists():
                    row["status"] = "static_rejected"
                elif (draft / "author/author.json").is_file():
                    row["status"] = read(draft / "author/author.json").get("status", "not_generated")
                else:
                    row["status"] = "not_generated"
            else:
                if self.shared_service_fault.is_set():
                    raise RuntimeError("shared provider unavailable; inspect service state before resuming dispatch")
                arguments = ("native", task, seed, policy, *(("--video",) if development else ()))
                native = directory / "native"
                initial = self.worker(native, arm, *arguments)
                result = self.recover(native, initial, arm, *arguments)
                if result != native:
                    row["status"] = "technical_missing"
                    row["recovered_native_directory"] = None if result is None else str(result)
                if result is not None:
                    verified = self.evaluate(directory, result, task, seed)
                    if result == native:
                        row.update(verified)
                    else:
                        row["recovered"] = verified
        if original is not None:
            recovered = {key: value for key, value in row.items() if key.startswith("recovered")}
            row = {**original, **recovered}
        save(terminal, row)
        return row

    def evaluate(self, directory, native, task, seed):
        receipt = Path(read(native / "receipt.json")["run"])
        outcome = read(receipt / "outcome.json")
        native_ledger = lines(native / "native.jsonl")
        first_step = next((step for step, tick in enumerate(native_ledger) if tick["goal"]), None)
        row = {"native_run": str(receipt), "native_journal": str(native / "native.jsonl"),
               "native_stop": outcome["task_success"], "native_first_step": first_step,
               "steps": strategy_steps(outcome), "termination": outcome["termination_reason"], "common": {},
               "native_verified": False, "status": "technical_missing"}
        row["strategy_status"] = "moved" if row["steps"] else "zero_action"
        replay = directory / "review"
        arguments = ("replay", task, seed, native)
        initial = self.worker(replay, "vericap", *arguments)
        recovered = self.recover(replay, initial, "vericap", *arguments)
        if (replay / "common-score.json").is_file():
            evidence = read(replay / "common-score.json")
            fields = ("scoring_native_first_success_step", "scoring_native_final", "scoring_native_ten_ticks",
                      "native_stable_at_stop_and_ten_ticks", "released", "protection", "allowed_support",
                      "independent_success", "score_status")
            row.update(status=evidence["replay_status"], common={name: evidence[name] for name in fields if name in evidence},
                       native_verified=evidence["replay_status"] == "complete", independent_receipt=str(replay / "common-score.json"))
        if recovered is not None and recovered != replay and (recovered / "common-score.json").is_file():
            row["recovered_independent_receipt"] = str(recovered / "common-score.json")
        if (receipt / "source/program-result.json").is_file():
            program = read(receipt / "source/program-result.json") or {}
            calls = program.get("calls", [])
            row["first_api_error"] = first_api_error(calls)
            unavailable = [call for call in calls if call.get("failure_code") == "provider_unavailable"]
            if unavailable and row["common"].get("independent_success") is not True:
                row.update(status="technical_missing", native_verified=False, provider_unavailable=len(unavailable))
                self.shared_service_fault.set()
        row["physical_failure"] = (not row["common"]["independent_success"]
                                   if row["native_verified"] and row["steps"]
                                   and row["common"].get("independent_success") is not None else None)
        return row

    def selection(self, task, tier, arm):
        path = self.runs / str(task) / tier / arm / "selection.json"
        if path.is_file():
            return read(path)["selected"]
        candidates = []
        if tier == "zero":
            selected = 1 if (self.draft(task, tier, arm, 1) / "policy.py").is_file() else None
        else:
            candidates = [read(self.draft(task, tier, arm, number) / "validation/row.json") for number in (1, 2)]
            selected = choose(arm, candidates)
        save(path, {"selected": selected, "candidates": candidates, "frozen_utc": now()})
        return selected

    def run(self, stop_after):
        self.check_versions()
        self.runs.mkdir(exist_ok=True)
        with (self.runs / "dispatch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                with ThreadPoolExecutor(max_workers=self.reg["limits"]["workers"]) as pool:
                    self.execute_phases(pool, stop_after)
            except Exception:
                self.report()
                raise

    def execute_phases(self, pool, stop_after):
        for phase in PHASES:
            if phase == "frames":
                list(pool.map(self.frame, TASKS))
            elif phase in {"zero", "debug-1", "debug-2"}:
                tier = "zero" if phase == "zero" else "debug"
                number = int(phase[-1]) if tier == "debug" else 1
                list(pool.map(lambda task: self.model_block(task, tier, number), TASKS))
                if tier == "debug":
                    jobs = [(task, tier, arm, number, self.draft(task, tier, arm, number) / "validation",
                             self.tasks[str(task)]["debug"]) for task in TASKS for arm in ARMS]
                    list(pool.map(lambda job: self.episode(*job, development=True), jobs))
            elif phase == "selection":
                for task in TASKS:
                    for tier in TIERS:
                        for arm in ARMS:
                            self.selection(task, tier, arm)
            else:
                jobs = []
                for task in TASKS:
                    for tier in TIERS:
                        for arm in ARMS:
                            number = self.selection(task, tier, arm)
                            for seed in self.tasks[str(task)]["confirmation"]:
                                directory = self.runs / str(task) / tier / arm / "confirmation" / f"key-{seed}"
                                jobs.append((task, tier, arm, number, directory, seed))
                list(pool.map(lambda job: self.episode(*job, development=False), jobs))
            self.report()
            if phase == stop_after:
                break

    def report(self):
        rows = []
        development = []
        for task in TASKS:
            for tier in TIERS:
                for arm in ARMS:
                    for seed in self.tasks[str(task)]["confirmation"]:
                        path = self.runs / str(task) / tier / arm / "confirmation" / f"key-{seed}/row.json"
                        rows.append(read(path) if path.is_file() else {"task": task, "tier": tier, "arm": arm,
                                                                      "seed": seed, "status": "not_started"})
                    if tier == "debug":
                        for number in (1, 2):
                            path = self.draft(task, tier, arm, number) / "validation/row.json"
                            development.append(read(path) if path.is_file() else {"task": task, "tier": tier, "arm": arm,
                                "seed": self.tasks[str(task)]["debug"], "draft": number, "status": "not_started"})
        paid = 0
        resource = self.running.cost()
        save(self.root / "results.json", {"updated_utc": now(), "registered_confirmation_rows": rows,
                                          "registered_development_rows": development,
                                          "paired_quality": self.paired_quality(rows), "cost": resource,
                                          "new_cash_spend": paid})

    def paired_quality(self, rows):
        groups = []
        for task in TASKS:
            for tier in TIERS:
                pair_rows = [row for row in rows if row["task"] == task and row["tier"] == tier]
                counts = {arm: sum(row["status"] == "complete" and row["common"].get("independent_success") is True
                                   for row in pair_rows if row["arm"] == arm) for arm in ARMS}
                layouts = []
                physical_initial_states = []
                for seed in self.tasks[str(task)]["confirmation"]:
                    matching = [row for row in pair_rows if row["seed"] == seed]
                    states = []
                    for row in matching:
                        if row.get("native_journal"):
                            with Path(row["native_journal"]).open() as journal:
                                header = next(journal, None)
                            if header is not None:
                                state = json.loads(header)
                                states.append((state["qpos"], state["qvel"]))
                    match = states[0] == states[1] if len(states) == 2 else None
                    if match:
                        physical_initial_states.append(states[0])
                    layouts.append({"key": seed, "exact_initial_state": match,
                                    "independent": {row["arm"]: row.get("common", {}).get("independent_success")
                                                    if row["status"] == "complete" else None for row in matching}})
                distinct = physical_initial_states[0] != physical_initial_states[1] if len(physical_initial_states) == 2 else None
                eligible = all(count == 2 for count in counts.values()) and distinct is True
                task_tier = self.runs / str(task) / tier
                groups.append({"task": task, "tier": tier, "quality_counts_out_of_two": counts,
                               "confirmation_layouts_distinct": distinct, "same_quality_cost_eligible": eligible,
                               "cost_by_arm": {arm: self.running.cost(task_tier / arm) for arm in ARMS}, "pairs": layouts})
        return groups


class TimeLedger:
    def __init__(self, root):
        self.root = root

    def recovery_permitted(self, key):
        path = self.root / "recovery-grants.json"
        if not path.is_file():
            return False
        entries = read(path)
        if len(entries) > 2 or len({Path(item).parent for item in entries}) != len(entries):
            raise ValueError("recovery grants exceed the registered total or grant two retries to one cell")
        return bool(entries.get(key))

    def recovery_under(self, directory):
        return any(self.recovery_permitted(str((directory / stage).relative_to(self.root)))
                   for stage in ("native", "review"))

    def cost(self, root=None):
        root = self.root / "campaign" if root is None else root
        starts = Counter()
        wall = Counter()
        ticks = Counter()
        usage = Counter()
        missing_usage = 0
        for path in root.rglob("author.json"):
            row = read(path)
            starts["author"] += 1
            starts["author_process"] += int(row.get("process_started", row.get("started_turns", 0) > 0))
            starts["author_turn"] += row.get("started_turns", 0)
            wall["author"] += row["wall_s"]
            usage.update(row["usage"] or {})
            missing_usage += row["usage"] is None
        for path in root.rglob("started.json"):
            if (path.parent / "author.json").is_file():
                continue
            row = read(path)
            if "model" not in row:
                continue
            starts["author"] += 1
            starts["author_process"] += int("pid" in row)
            wall["author"] += row.get("wall_s", 0.0)
            missing_usage += 1
        for path in root.rglob("process.json"):
            row = read(path)
            phase = row["argv"][2]
            starts[phase] += int("pid" in row)
            wall[phase] += row["wall_s"] or 0
        for path in root.rglob("native.jsonl"):
            rows = lines(path)
            if rows:
                ticks["strategy"] += len(rows) - 1
                ticks["strategy_reset"] += rows[0]["reset_ticks"]
        for path in root.rglob("common-score.json"):
            row = read(path)
            for field in ("reset_steps", "replay_steps", "scoring_steps"):
                ticks[field] += row[field]
        for path in root.rglob("layout.json"):
            ticks["public_reset"] += read(path)["reset_ticks"]
        for path in root.rglob("outcome.json"):
            for name, entry in read(path).get("timing", {}).get("buckets", {}).items():
                if name.startswith("provider."):
                    wall[name] += entry["seconds"]
                    starts[name] += entry["calls"]
        return {"counts": dict(starts), "wall_s": dict(wall), "native_ticks": dict(ticks),
                "observed_author_tokens": dict(usage), "author_usage_missing_count": missing_usage,
                "stored_bytes": sum(path.stat().st_size for path in root.rglob("*") if path.is_file())}


def process(directory, argv, env, limit):
    directory.mkdir(parents=True, exist_ok=True)
    marker, finished = directory / "process-start.json", directory / "process.json"
    if finished.is_file():
        return read(finished)
    if marker.exists():
        raise RuntimeError(f"unresolved worker start, verify PID and evidence: {marker}")
    began = monotonic()
    state = {"argv": argv, "started_utc": now(), "returncode": None}
    save(marker, state)
    with (
        (directory / "stdout").open("xb") as stdout,
        (directory / "stderr").open("xb") as stderr,
        subprocess.Popen(argv, stdout=stdout, stderr=stderr, env=env, start_new_session=True) as job,
    ):
        state["pid"] = job.pid
        save(marker, state)
        try:
            state["returncode"] = job.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(job.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            state.update(reason="worker_wall_limit", returncode=job.wait())
    stderr = (directory / "stderr").read_text(errors="replace")
    if stderr.splitlines() and stderr.splitlines()[-1].startswith(("ValueError:", "TypeError:", "AssertionError:")):
        state["reason"] = "deterministic_invalid_input"
    state.update(wall_s=monotonic() - began, finished_utc=now())
    save(finished, state)
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "preflight", "run", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--auth", type=Path, default=Path.home() / ".codex/auth.json")
    parser.add_argument("--through", choices=PHASES, default="confirmation")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "prepare":
        prepare(root, args.native.resolve())
    elif args.command == "preflight":
        preflight(root / "source", args.auth.resolve())
    else:
        registration = read(args.registration or (root / "registration.json"))
        if registration.get("status") != "authorized" or not registration.get("authorized_utc"):
            raise ValueError("the lead must authorize and finalize the registration before dispatch")
        if len(registration["layouts"]) != len(TASKS) or any(
            len({spec["public_frame"], spec["debug"], *spec["confirmation"]}) != 4
            or len(spec["confirmation"]) != 2 for spec in registration["layouts"].values()
        ):
            raise ValueError("expected a public frame, debug key, and two shared confirmation keys for each task")
        campaign = Campaign(root, registration, args.auth.resolve())
        if args.command == "run":
            campaign.run(args.through)
        else:
            campaign.report()


if __name__ == "__main__":
    main()
