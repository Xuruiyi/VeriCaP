"""Bind the frozen Wave 0 policy to a current simulation host."""

from dataclasses import asdict, dataclass
from functools import cache
from importlib import import_module, util
from itertools import count
from pathlib import Path
import subprocess
import sys
from types import ModuleType

from .release import read_json

WAVE0_COMMIT = "c2e7a10ce55b3efbe442803b1fd7e2360e4706e3"
WAVE0_PROGRAM = Path("examples/vericap/stage2a_contract.py")
_package_index = count()


def wave0_checkout(path: Path) -> Path:
    path = path.resolve()
    top, commit = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel", "HEAD"], cwd=path, text=True,
    ).splitlines()
    if Path(top) != path or commit != WAVE0_COMMIT:
        raise ValueError(f"Wave 0 requires a checkout at {WAVE0_COMMIT}")
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--",
         "src/cap_harness", "configs", "examples", "scripts", "pyproject.toml", "uv.lock"],
        cwd=path, text=True,
    )
    if changes:
        raise ValueError("Wave 0 checkout has changes to its program, configuration, or source")
    return path


def wave0_manifest_path(checkout: Path, scope: str) -> Path:
    parts = scope.split(":")
    if len(parts) != 3 or not all(part.replace("_", "").replace("-", "").isalnum() for part in parts):
        raise ValueError(f"invalid frozen Wave 0 task scope: {scope!r}")
    return checkout / "configs/vericap" / f"{'-'.join(parts)}-development.json"


def _load_module(name: str, path: Path, *, package: bool = False) -> ModuleType:
    spec = util.spec_from_file_location(name, path, submodule_search_locations=[str(path.parent)] if package else None)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {path}")
    module = util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


@cache
def _frozen_modules(checkout: Path):
    root = checkout / "src/cap_harness"
    # Relative VeriCaP imports stay frozen. Public contracts, registry, and
    # ProgramExecutor are supplied by the current host.
    name = f"cap_harness._wave0_policy_{next(_package_index)}"
    _load_module(name, root / "vericap/__init__.py", package=True)
    return (
        import_module(f"{name}.task"),
        import_module(f"{name}.release"),
        import_module(f"{name}.contract_session"),
        import_module(f"{name}.session"),
        import_module(f"{name}.evidence"),
        _load_module(f"{name}_api", root / "api.py"),
        _load_module(f"{name}_audit", root / "validation/evaluators/vericap.py"),
    )


@dataclass(frozen=True)
class Wave0Binding:
    manifest: object
    declaration: dict
    audit_declaration: dict
    contract_session: type
    managed_session: type
    public_names: frozenset[str]
    dag_checker: str
    api: type
    contract_audit: type
    subgoal_audit: type

    def record(self) -> dict:
        return {
            "action_commit": WAVE0_COMMIT,
            "program": str(WAVE0_PROGRAM),
            "manifest": asdict(self.manifest),
            "task_declaration": self.declaration,
            "mode": "frozen_actions_current_host",
            "api": "frozen",
        }


def bind_wave0(checkout: Path, scope: str, program: Path) -> Wave0Binding:
    checkout = wave0_checkout(checkout)
    path = wave0_manifest_path(checkout, scope)
    if not path.is_file():
        raise ValueError(f"no frozen Wave 0 manifest for {scope}")
    if program.read_bytes() != (checkout / WAVE0_PROGRAM).read_bytes():
        raise ValueError("Wave 0 requires the frozen stage2a_contract.py caller")
    task, release, contract, session, evidence, api, audit = _frozen_modules(checkout)
    manifest = release.Manifest.load(path)
    if manifest.scope != scope:
        raise ValueError("frozen Wave 0 manifest scope differs from the run")
    declaration = task.task_declaration(scope)
    audit_declaration = {**declaration, "audit": read_json(task.declaration_path(scope, "vericap_audit"))}
    return Wave0Binding(
        manifest, declaration, audit_declaration, contract.ContractSession, session.ManagedSession,
        frozenset(session.PUBLIC_NAMES), evidence.DAG_CHECKER, api.CapApi,
        audit.ContractAuditOracle, audit.SubgoalAuditOracle,
    )
