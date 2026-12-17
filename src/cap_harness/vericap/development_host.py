"""Save the code and local provider configuration for a development invocation."""

from pathlib import Path
import os
import shutil
import subprocess
from tempfile import mkdtemp
from urllib.parse import urlsplit

from cap_harness.artifacts import atomic_json


def freeze_development_host(root: Path, entry: Path) -> Path:
    repo = Path(__file__).resolve().parents[3]
    target = Path(mkdtemp(prefix="host-", dir=root))
    paths = ("src/cap_harness", "configs/profiles", "pyproject.toml", "uv.lock")
    tracked = subprocess.run(
        ["git", "diff", "--binary", "HEAD", "--", *paths], cwd=repo, check=True, capture_output=True,
    ).stdout
    (target / "working-tree.patch").write_bytes(tracked)
    untracked = subprocess.run(
        ["git", "ls-files", "-z", "--others", "--exclude-standard", "--", *paths],
        cwd=repo, check=True, capture_output=True,
    ).stdout.decode().split("\0")
    for name in filter(None, untracked):
        destination = target / "untracked" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / name, destination)
    shutil.copyfile(entry, target / entry.name)
    environment = {
        name: os.environ[name] for name in (
            "CAP_HARNESS_PROFILE", "CUDA_VISIBLE_DEVICES", "MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID",
            "PYOPENGL_PLATFORM", "LIBERO_CONFIG_PATH", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "JAX_PLATFORMS",
        ) if name in os.environ
    }
    provider_ports = {
        "SAM3": 8114, "PYROKI": 8116, "CUROBO": 8118,
    }
    endpoints = {}
    for name, port in provider_ports.items():
        url = urlsplit(os.environ.get(f"CAP_HARNESS_{name}_URL", f"http://127.0.0.1:{port}"))
        endpoints[name.lower()] = {"scheme": url.scheme, "host": url.hostname, "port": url.port, "path": url.path}
    endpoints["contact_graspnet"] = {"scheme": "http", "host": "127.0.0.1", "port": 8115, "path": ""}
    libero_config = Path(environment.get("LIBERO_CONFIG_PATH", repo / ".libero")) / "config.yaml"
    if libero_config.is_file():
        shutil.copyfile(libero_config, target / "libero-config.yaml")
    atomic_json(target / "environment.json", {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "submodules": subprocess.check_output(["git", "submodule", "status"], cwd=repo, text=True).splitlines(),
        "environment": environment, "provider_endpoints": endpoints,
    })
    return target
