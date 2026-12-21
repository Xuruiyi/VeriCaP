"""Isolated subscription author and read-only access to explicitly staged public evidence."""

import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic

MODEL = "gpt-6.3-astra"
EFFORT = "medium"
WALL_LIMIT = 270
STATIC_REQUEST_BYTES = 262_144
AUTHOR_PROTOCOL_V1 = "public-evidence-v1"
AUTHOR_PROTOCOL_V2 = "public-evidence-v2"
AUTHOR_PROTOCOLS = (AUTHOR_PROTOCOL_V1, AUTHOR_PROTOCOL_V2)
TEXT_PAGE_LINES = 100
CLIENT_FEATURES_OFF = (
    "shell_tool", "unified_exec", "plugins", "apps", "view_image", "image_generation",
    "multi_agent", "multi_agent_v2", "enable_mcp_apps",
)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def asset_index(root):
    entries = read(root / "assets.json")
    for name in entries:
        relative = Path(name)
        if relative.is_absolute() or relative.as_posix() != name or ".." in relative.parts:
            raise ValueError(f"invalid public asset: {name}")
        path = root / name
        if not path.is_file() or path.is_symlink() or root.resolve() not in path.resolve().parents:
            raise ValueError(f"invalid public asset: {name}")
    return entries


def network_environment():
    allowed = {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}
    return {name: value for name, value in os.environ.items() if name.lower() in allowed}


def sandbox(packet, scratch, auth_file, *, output=None, static_socket=None):
    entries = asset_index(packet)
    permitted = set(entries) | {"assets.json", "prompt.txt"}
    for path in packet.rglob("*"):
        if path.is_symlink() or (not path.is_dir() and path.relative_to(packet).as_posix() not in permitted):
            raise ValueError("the author mount contains a file outside the public asset index")
    home = scratch / "home"
    output = scratch / "output" if output is None else output
    home.mkdir(mode=0o700)
    output.mkdir(mode=0o700, exist_ok=True)
    codex_home = home / ".codex"
    codex_home.mkdir(mode=0o700)
    shutil.copyfile(auth_file, codex_home / "auth.json")
    (codex_home / "auth.json").chmod(0o600)
    client_executable = shutil.which("codex")
    bwrap = shutil.which("bwrap")
    if not client_executable or not bwrap:
        raise FileNotFoundError("codex and bwrap are required by the isolated author")
    client = Path(client_executable).resolve()
    command = [
        bwrap, "--unshare-all", "--share-net", "--new-session", "--die-with-parent",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--ro-bind", str(client), "/client/codex",
        "--ro-bind", str(Path(__file__).resolve()), "/client/author.py",
        "--ro-bind", str(packet), "/public", "--bind", str(home), "/author",
        "--bind", str(output), "/output", "--chdir", "/public",
        "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/author",
        "--setenv", "LANG", "C.UTF-8",
    ]
    for name in ("codex-code-mode-host", "codex-exec-server"):
        companion = client.with_name(name)
        if companion.is_file():
            command.extend(("--ro-bind", str(companion), f"/client/{name}"))
    for path in ("/etc/resolv.conf", "/etc/hosts", "/etc/ssl/certs", "/etc/nsswitch.conf"):
        if Path(path).exists():
            command.extend(("--ro-bind", path, path))
    if static_socket is not None:
        command.extend(("--ro-bind", str(static_socket.parent), "/check"))
    if any(info["media_type"] == "video/mp4" for info in entries.values()):
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
        command.extend(("--ro-bind", str(ffmpeg), "/client/ffmpeg"))
    return command, output


def client_command(entries, *, static_check=False, author_protocol=AUTHOR_PROTOCOL_V1):
    server_args = ["/client/author.py", "serve", "/public", "/output/public-tool-calls.jsonl"]
    enabled_tools = ["list_assets", "read_text", "view_frame", "view_replay_frame"]
    if static_check:
        enabled_tools.append("check_python")
        server_args.append("/check/compile.sock")
    if author_protocol == AUTHOR_PROTOCOL_V2:
        enabled_tools.append("submit_python")
        server_args.append(author_protocol)
    command = [
        "/client/codex", "-a", "never", "exec", "--ephemeral", "--ignore-user-config",
        "--ignore-rules", "--skip-git-repo-check", "--sandbox", "read-only", "-C", "/public",
        "--model", MODEL, "-c", f'model_reasoning_effort="{EFFORT}"',
        "-c", 'model_provider="openai"', "-c", 'forced_login_method="chatgpt"',
        "-c", 'web_search="disabled"', "-c", 'cli_auth_credentials_store="file"',
        "--enable", "skip_host_skill_discovery",
        "-c", 'mcp_servers.public_evidence.command="/usr/bin/python3"',
        "-c", f"mcp_servers.public_evidence.args={json.dumps(server_args)}",
        "-c", 'mcp_servers.public_evidence.default_tools_approval_mode="approve"',
        "-c", f"mcp_servers.public_evidence.enabled_tools={json.dumps(enabled_tools)}",
        "--json", "--output-last-message",
        "/output/final-message.txt" if author_protocol == AUTHOR_PROTOCOL_V2 else "/output/policy.py",
    ]
    for flag in CLIENT_FEATURES_OFF:
        command.extend(("--disable", flag))
    for name, descriptor in entries.items():
        if descriptor.get("attach"):
            command.extend(("-i", f"/public/{name}"))
    return command + ["-"]


def preflight(packet, auth_file, *, static_check=None, author_protocol=AUTHOR_PROTOCOL_V1):
    """Check namespace, model argument parsing, and local authentication without a model turn."""
    entries = asset_index(packet)
    validate_author_protocol(entries, author_protocol, static_check)
    host_paths = [str(Path.cwd()), str(auth_file), str(packet), str(Path.home())]
    with TemporaryDirectory(prefix="vericap-aspire-author-preflight-") as directory:
        scratch = Path(directory)
        with static_broker(scratch, static_check) as address:
            command, _ = sandbox(packet, scratch, auth_file, static_socket=address)
            env = network_environment()
            subprocess.run(command + ["/usr/bin/python3", "/client/author.py", "probe", *host_paths],
                           check=True, timeout=20, env=env)
            if address is not None:
                subprocess.run(command + ["/usr/bin/python3", "/client/author.py", "probe-static"],
                               check=True, timeout=25, env=env)
            client = client_command(entries, static_check=address is not None, author_protocol=author_protocol)
            subprocess.run(command + client[:-1] + ["--help"],
                           check=True, stdout=subprocess.DEVNULL, timeout=20, env=env)
            subprocess.run(command + ["/client/codex", "login", "status"], check=True, timeout=20, env=env)


class StaticCheckServer(socketserver.UnixStreamServer):
    """Expose the registered static compiler on a socket inside the actor's mount."""

    def __init__(self, address, checker, submission=None):
        self.checker = checker
        self.submission = submission
        super().__init__(str(address), StaticCheckRequest)


class StaticCheckRequest(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(15)
        try:
            payload = self.rfile.readline(STATIC_REQUEST_BYTES + 1)
            if len(payload) > STATIC_REQUEST_BYTES:
                raise ValueError("Python candidate exceeds the static preflight input limit.")
            request = json.loads(payload)
            submit = isinstance(request, dict) and request.get("operation") == "submit_python"
            code = request.get("code") if submit else request
            if not isinstance(code, str):
                raise ValueError("Provide the Python candidate as text.")
        except (ValueError, OSError):
            result = {"status": "invalid_request", "message": "Provide a Python candidate under 256 KiB."}
        else:
            if not submit:
                result = self.server.checker(code)
            elif self.server.submission is None:
                result = {"status": "invalid_request", "message": "Candidate submission is unavailable."}
            else:
                result = self.server.submission.submit(code, self.server.checker)
        try:
            self.wfile.write(json.dumps(result, ensure_ascii=False).encode("utf-8") + b"\n")
        except OSError:
            pass


class CandidateSubmission:
    def __init__(self, output, started_utc, deadline):
        self.path = output / "submission.json"
        self.started_utc = started_utc
        self.deadline = deadline

    def submit(self, code, checker):
        if self.path.is_file():
            receipt = read(self.path)
            if receipt["code"] == code:
                return {"status": "submitted", "receipt": delivery_receipt(receipt)}
            return {"status": "already_submitted", "message": "The accepted candidate is already sealed."}
        expired = {"status": "submission_deadline", "message": "The author submission window ended."}
        if monotonic() >= self.deadline:
            return expired
        checked = checker(code)
        if checked["status"] != "accepted":
            return checked
        receipt = {"author_protocol": AUTHOR_PROTOCOL_V2, "started_utc": self.started_utc,
                   "submitted_utc": datetime.now(timezone.utc).isoformat(), "code": code,
                   "seconds_remaining": self.deadline - monotonic(), "preflight_status": checked["status"]}
        if receipt["seconds_remaining"] <= 0:
            return expired
        # The author mount exposes only output/reply. This receipt is written by the host broker.
        pending = self.path.with_suffix(".pending")
        pending.write_text(json.dumps(receipt, ensure_ascii=False) + "\n", encoding="utf-8")
        if monotonic() >= self.deadline:
            pending.unlink()
            return expired
        pending.replace(self.path)
        return {"status": "submitted", "receipt": delivery_receipt(receipt)}


def delivery_receipt(receipt):
    return {key: value for key, value in receipt.items() if key != "code"}


@contextmanager
def static_broker(scratch, checker, submission=None):
    if checker is None:
        yield None
        return
    check_dir = scratch / "check"
    check_dir.mkdir(mode=0o700)
    address = check_dir / "compile.sock"
    with StaticCheckServer(address, checker, submission) as broker:
        thread = Thread(target=broker.serve_forever, daemon=True)
        thread.start()
        try:
            yield address
        finally:
            broker.shutdown()
            thread.join()


def run_author(packet, output, auth_file, entries, checker, state, marker, deadline):
    author_protocol = state.get("author_protocol", AUTHOR_PROTOCOL_V1)
    submission = (CandidateSubmission(output, state["started_utc"], deadline)
                  if author_protocol == AUTHOR_PROTOCOL_V2 else None)
    with TemporaryDirectory(prefix="vericap-author-") as directory:
        scratch = Path(directory)
        with static_broker(scratch, checker, submission) as address:
            command, _ = sandbox(packet, scratch, auth_file, output=output / "reply",
                                 static_socket=address)
            with (packet / "prompt.txt").open("rb") as prompt, (output / "events.jsonl").open("xb") as events, (
                output / "stderr.log"
            ).open("xb") as stderr:
                client = client_command(entries, static_check=checker is not None, author_protocol=author_protocol)
                process = subprocess.Popen(command + client,
                                           stdin=prompt, stdout=events, stderr=stderr,
                                           start_new_session=True, env=network_environment())
                state["pid"] = process.pid
                try:
                    save(marker, state)
                    state["returncode"] = process.wait(timeout=max(0.0, deadline - monotonic()))
                except BaseException as error:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    state["returncode"] = process.wait()
                    if not isinstance(error, subprocess.TimeoutExpired):
                        raise
                    state["reason"] = "author_wall_limit"
                save(marker, state)


def validate_author_protocol(entries, author_protocol, static_check):
    if author_protocol not in AUTHOR_PROTOCOLS:
        raise ValueError(f"unknown author protocol: {author_protocol}")
    packet_protocol = entries.get("static-contract.json", {}).get("author_protocol", AUTHOR_PROTOCOL_V1)
    if packet_protocol != author_protocol:
        raise ValueError("author packet belongs to a different protocol")
    if author_protocol == AUTHOR_PROTOCOL_V2 and static_check is None:
        raise ValueError("author protocol v2 requires the registered static compiler")


def author(packet, output, auth_file, *, static_check=None, author_protocol=AUTHOR_PROTOCOL_V1):
    entries = asset_index(packet)
    validate_author_protocol(entries, author_protocol, static_check)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return author_once(packet, output, auth_file, entries, static_check, author_protocol)


def author_once(packet, output, auth_file, entries, static_check, author_protocol=AUTHOR_PROTOCOL_V1):
    marker, finished = output / "started.json", output / "author.json"
    if finished.is_file():
        state = read(finished)
        if state.get("author_protocol", AUTHOR_PROTOCOL_V1) != author_protocol:
            raise ValueError("author attempt belongs to a different protocol")
        return state
    start = monotonic()
    if marker.is_file():
        state = read(marker)
        if state.get("author_protocol", AUTHOR_PROTOCOL_V1) != author_protocol:
            raise ValueError("author attempt belongs to a different protocol")
        state.setdefault("effort", state.get("reasoning_effort", EFFORT))
        state.setdefault("reason", "author_interrupted" if state.get("returncode") is None else None)
    else:
        state = {"model": MODEL, "effort": EFFORT, "wall_limit_s": WALL_LIMIT, "returncode": None,
                 "started_utc": datetime.now(timezone.utc).isoformat()}
        if author_protocol != AUTHOR_PROTOCOL_V1:
            state["author_protocol"] = author_protocol
        save(marker, state)
        try:
            run_author(packet, output, auth_file, entries, static_check, state, marker, start + WALL_LIMIT)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            state["reason"] = "author_launch_error"
            state["launch_error_type"] = type(error).__name__
        state["wall_s"] = monotonic() - start
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save(marker, state)
    copies = [("public-tool-calls.jsonl", "public-tool-calls.jsonl")]
    if author_protocol == AUTHOR_PROTOCOL_V1:
        copies.append(("policy.py", "raw.py"))
    for name, destination in copies:
        source = output / "reply" / name
        if source.is_file():
            shutil.copyfile(source, output / destination)
    state.update(started_turns=0, ended_turns=0, usage=None, public_tool_calls=[], unexpected_item_types=[])
    events = output / "events.jsonl"
    for line in events.read_text(errors="replace").splitlines() if events.is_file() else ():
        try:
            event = json.loads(line)
        except ValueError:
            state["unexpected_item_types"].append("incomplete_event")
            continue
        kind = event.get("type")
        if kind == "turn.started":
            state["started_turns"] += 1
        elif kind == "turn.completed":
            state["ended_turns"] += 1
            usage = event.get("usage", {})
            state["usage"] = {name: count for name, count in usage.items() if type(count) is int} or None
        elif kind in {"item.started", "item.updated", "item.completed"}:
            item = event["item"]
            item_type = item.get("type")
            if item_type == "mcp_tool_call" and item.get("server") == "public_evidence":
                if kind == "item.completed":
                    call = {key: item.get(key) for key in ("tool", "arguments", "status")}
                    if call["tool"] in {"check_python", "submit_python"}:
                        call.pop("arguments")
                    state["public_tool_calls"].append(call)
            elif item_type not in {"agent_message", "reasoning"} and not (
                item_type == "error" and not state["started_turns"] and item.get("message", "").startswith(
                    "Under-development features enabled: skip_host_skill_discovery")
            ):
                state["unexpected_item_types"].append(item_type)
    audit = output / "public-tool-calls.jsonl"
    state["public_access"] = []
    for line in audit.read_text(errors="replace").splitlines() if audit.is_file() else ():
        try:
            state["public_access"].append(json.loads(line))
        except ValueError:
            state["unexpected_item_types"].append("incomplete_public_access")
    state["attached_assets"] = [name for name, descriptor in entries.items() if descriptor.get("attach")]
    state.setdefault("finished_utc", datetime.now(timezone.utc).isoformat())
    state.setdefault("wall_s", (datetime.fromisoformat(state["finished_utc"]) -
                                datetime.fromisoformat(state["started_utc"])).total_seconds())
    state["process_started"] = "pid" in state
    if author_protocol == AUTHOR_PROTOCOL_V1:
        state["accepted_response"] = (state.get("returncode") == 0 and state["started_turns"] == state["ended_turns"] == 1
                                      and not state["unexpected_item_types"] and (output / "raw.py").is_file())
    else:
        receipt_path = output / "submission.json"
        receipt = read(receipt_path) if receipt_path.is_file() else None
        state["accepted_response"] = bool(receipt and receipt["started_utc"] == state["started_utc"]
                                          and receipt["author_protocol"] == author_protocol
                                          and receipt["preflight_status"] == "accepted"
                                          and receipt["seconds_remaining"] > 0
                                          and state["started_turns"] == 1 and state["ended_turns"] <= 1
                                          and not state["unexpected_item_types"])
        state["submission"] = delivery_receipt(receipt) if receipt is not None else None
        if state["accepted_response"]:
            pending = output / "raw.pending"
            pending.write_text(receipt["code"], encoding="utf-8")
            pending.replace(output / "raw.py")
    state["status"] = "technical_missing"
    if state["accepted_response"]:
        state["status"] = "candidate_submitted" if author_protocol == AUTHOR_PROTOCOL_V2 else "response_completed"
    if not state["accepted_response"] and not state.get("reason"):
        state["reason"] = "author_command_failed" if state.get("returncode") else (
            "submission_missing" if author_protocol == AUTHOR_PROTOCOL_V2 else "incomplete_author_response"
        )
    save(finished, state)
    return state


def check_python(address, code, *, submit=False):
    if not isinstance(code, str):
        raise ValueError("Provide the Python candidate as text.")
    request = {"operation": "submit_python", "code": code} if submit else code
    payload = json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\n"
    if len(payload) > STATIC_REQUEST_BYTES:
        raise ValueError("Python candidate exceeds the static preflight input limit.")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(25)
        peer.connect(str(address))
        peer.sendall(payload)
        with peer.makefile("rb") as stream:
            return json.loads(stream.readline())


def serve(root, audit_path=None, static_socket=None, author_protocol=AUTHOR_PROTOCOL_V1):
    """Minimal MCP stdio server for an explicit public asset index."""
    root = root.resolve()
    entries = asset_index(root)
    version_two = author_protocol == AUTHOR_PROTOCOL_V2
    schema = {"type": "object", "properties": {"name": {"type": "string"}},
              "required": ["name"], "additionalProperties": False}
    range_schema = {"type": "object", "properties": {**schema["properties"],
                    "start_line": {"type": "integer", "minimum": 1},
                    "limit": {"type": "integer", "minimum": 1, "maximum": TEXT_PAGE_LINES}},
                    "required": ["name", "start_line", "limit"], "additionalProperties": False}
    if version_two:
        del range_schema["properties"]["limit"]["maximum"]
        range_schema["properties"]["start_line"]["default"] = 1
        range_schema["properties"]["limit"].update(default=TEXT_PAGE_LINES)
        range_schema["required"] = ["name"]
    read_description = "Read lines from a shared skill, policy, or full public trace."
    if version_two:
        read_description += (f" Lines are 1-based. Each page returns at most {TEXT_PAGE_LINES} lines."
                             " Use the returned next_start_line to continue.")
    tool_list = [
        {"name": "list_assets", "description": "List public assets by evidence kind, camera and strategy step.",
         "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
        {"name": "read_text", "description": read_description,
         "inputSchema": range_schema},
        {"name": "view_frame", "description": "Read one original public RGB image by asset name.",
         "inputSchema": schema},
        {"name": "view_replay_frame", "description": "Inspect a camera video at a public strategy step.",
         "inputSchema": {"type": "object", "properties": {**schema["properties"],
                         "step": {"type": "integer", "minimum": 0}},
                         "required": ["name", "step"], "additionalProperties": False}},
    ]
    if static_socket is not None:
        candidate_schema = {"type": "object", "properties": {"code": {"type": "string"}},
                            "required": ["code"], "additionalProperties": False}
        tool_list.append({
            "name": "check_python",
            "description": "Statically validate a candidate against this assignment's Python and public tool contract. "
                           "Returns accepted or the rule, line, column and allowed signature. This sends no robot actions.",
            "inputSchema": candidate_schema,
        })
        if version_two:
            tool_list.append({
                "name": "submit_python",
                "description": "Validate and seal the first accepted Python candidate within this attempt's time limit. "
                               "Returns a submission receipt or a diagnostic. This sends no robot actions.",
                "inputSchema": candidate_schema,
            })
    for tool in tool_list:
        tool["annotations"] = {"readOnlyHint": tool["name"] != "submit_python", "destructiveHint": False,
                               "idempotentHint": True, "openWorldHint": False}
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        response = {"jsonrpc": "2.0", "id": request["id"]}
        method, params = request["method"], request.get("params", {})
        if method == "initialize":
            response["result"] = {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                                  "serverInfo": {"name": "public_evidence", "version": "2" if version_two else "1"}}
        elif method == "ping":
            response["result"] = {}
        elif method == "resources/list":
            response["result"] = {"resources": []}
        elif method == "resources/templates/list":
            response["result"] = {"resourceTemplates": []}
        elif method == "tools/list":
            response["result"] = {"tools": tool_list}
        elif method == "tools/call":
            name, arguments = params["name"], params.get("arguments", {})
            static_tools = {"check_python", "submit_python"} if version_two else {"check_python"}
            access = {"name": name, "arguments": {} if name in static_tools else arguments}
            metadata = None
            try:
                if name == "list_assets":
                    content = {"type": "text", "text": json.dumps(entries, ensure_ascii=False)}
                elif name in static_tools and static_socket is not None:
                    checked = check_python(static_socket, arguments["code"], submit=name == "submit_python")
                    access.update(status=checked["status"], diagnostics=checked.get("diagnostics", ()))
                    if "receipt" in checked:
                        access["receipt"] = checked["receipt"]
                    content = {"type": "text", "text": json.dumps(checked, ensure_ascii=False)}
                else:
                    asset = arguments["name"]
                    info = entries[asset]
                    access["asset_kind"] = info.get("kind")
                    if "version" in info:
                        access["version"] = info["version"]
                    if name == "view_frame" and info["media_type"] == "image/png":
                        encoded = base64.b64encode((root / asset).read_bytes()).decode("ascii")
                        content = {"type": "image", "mimeType": "image/png", "data": encoded}
                    elif name == "view_replay_frame" and info["media_type"] == "video/mp4":
                        step = arguments["step"]
                        if type(step) is not int or not 0 <= step <= info["last_strategy_step"]:
                            raise ValueError("step outside the public strategy window")
                        second = (step // info["step_stride"]) / info["fps"]
                        ffmpeg = "/client/ffmpeg" if Path("/client/ffmpeg").is_file() else shutil.which("ffmpeg")
                        if ffmpeg is None:
                            raise ValueError("public replay decoder unavailable")
                        result = subprocess.run([
                            ffmpeg, "-nostdin", "-loglevel", "error", "-ss", str(second),
                            "-i", str(root / asset), "-frames:v", "1", "-threads", "1",
                            "-c:v", "png", "-f", "image2pipe", "pipe:1",
                        ], check=True, capture_output=True, timeout=10)
                        if not result.stdout:
                            raise ValueError("camera frame unavailable at that step")
                        encoded = base64.b64encode(result.stdout).decode("ascii")
                        content = {"type": "image", "mimeType": "image/png", "data": encoded}
                    elif name == "read_text" and info["media_type"] == "text/plain":
                        if version_two:
                            start, limit = arguments.get("start_line", 1), arguments.get("limit", TEXT_PAGE_LINES)
                        else:
                            start, limit = arguments["start_line"], arguments["limit"]
                        if type(start) is not int or type(limit) is not int or start < 1 or limit < 1:
                            raise ValueError("start_line and limit must be positive integers" if version_two else "invalid line range")
                        if not version_two and limit > TEXT_PAGE_LINES:
                            raise ValueError("invalid line range")
                        lines = (root / asset).read_text().splitlines()
                        selected = lines[start - 1:start - 1 + min(limit, TEXT_PAGE_LINES)]
                        access["returned_lines"] = len(selected)
                        content = {"type": "text", "text": "\n".join(selected)}
                        if version_two:
                            next_line = start + len(selected) if start + len(selected) <= len(lines) else None
                            metadata = {"start_line": start, "returned_lines": len(selected), "next_start_line": next_line}
                            access["next_start_line"] = next_line
                    else:
                        raise ValueError("tool and asset type do not match")
                response["result"] = {"content": [content]}
                if metadata is not None:
                    response["result"]["content"].append({"type": "text", "text": json.dumps(metadata)})
                    response["result"]["structuredContent"] = metadata
            except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
                message = "Static compiler unavailable." if name in static_tools and isinstance(error, OSError) else str(error)
                response["result"] = {"isError": True, "content": [{"type": "text", "text": message}]}
            if audit_path is not None:
                with audit_path.open("a") as audit:
                    access["ok"] = not response["result"].get("isError", False)
                    audit.write(json.dumps(access) + "\n")
        else:
            response["error"] = {"code": -32601, "message": "Method not found"}
        print(json.dumps(response, ensure_ascii=False), flush=True)


def main():
    operation, *arguments = sys.argv[1:]
    if operation == "serve":
        serve(Path(arguments[0]), Path(arguments[1]) if len(arguments) > 1 else None,
              Path(arguments[2]) if len(arguments) > 2 else None,
              arguments[3] if len(arguments) > 3 else AUTHOR_PROTOCOL_V1)
    elif operation == "probe":
        assert not any(Path(name).exists() for name in arguments), "host data visible inside author mount"
        assert Path("/author/.codex/auth.json").is_file() and Path("/public/assets.json").is_file()
        assert not Path("/author/.codex/config.toml").exists()
        print("Public packet and isolated login are mounted. Host workspace, archives, and login path are absent.")
    elif operation == "probe-static":
        result = check_python(Path("/check/compile.sock"), "result = get_robot_state()")
        assert result["status"] == "accepted", result
        print("The isolated author reached the registered static compiler.")
    elif operation == "preflight":
        parser = argparse.ArgumentParser()
        parser.add_argument("packet", type=Path)
        parser.add_argument("--auth", type=Path, default=Path.home() / ".codex/auth.json")
        args = parser.parse_args(arguments)
        preflight(args.packet.resolve(), args.auth.resolve())
    else:
        raise SystemExit(f"unknown operation: {operation}")


if __name__ == "__main__":
    main()
