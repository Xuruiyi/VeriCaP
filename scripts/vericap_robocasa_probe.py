"""Stage 5E-E4 RoboCasa365 isolated preflight & readiness probe.

Never touches or debugs on the 20 official evaluation tasks in program-evaluation.json.
Checks isolated package/asset availability and documents exact missing dependencies
and non-official kitchen scene bring-up contract.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

OFFICIAL_ROBOCASA_TASKS = frozenset(
    {
        "OpenDrawer",
        "OpenCabinet",
        "PickPlaceCounterToCabinet",
        "PickPlaceDrawerToCounter",
        "TurnOnSinkFaucet",
        "CoffeeSetupMug",
        "OpenStandMixerHead",
        "PickPlaceCounterToStove",
        "PickPlaceSinkToCounter",
        "SlideDishwasherRack",
        "ArrangeBreadBasket",
        "CategorizeCondiments",
        "LoadDishwasher",
        "RecycleBottlesByType",
        "WeighIngredients",
        "BreadSelection",
        "GetToastedBread",
        "KettleBoiling",
        "MakeIceLemonade",
        "WashFruitColander",
    }
)

# Verified upstream RoboCasa365 v1.0.1 asset archives (utexas.box.com static zips).
ROBOCASA_ASSET_MANIFEST: dict[str, dict[str, Any]] = {
    "textures": {
        "url": "https://utexas.box.com/shared/static/4i85ileasdvstmlln5sbvzptz7keuoy1.zip",
        "bytes": 543180421,
        "minimal_kitchen": True,
    },
    "fixtures": {
        "url": "https://utexas.box.com/shared/static/zt9vbo38yb9f1alw9iuahck55hoa65y6.zip",
        "bytes": 227181940,
        "minimal_kitchen": True,
    },
    "fixtures_lw": {
        "url": "https://utexas.box.com/shared/static/idbncsadpnaz1jfl4i6m8qejawk7p9pi.zip",
        "bytes": 529745465,
        "minimal_kitchen": True,
    },
    "objects_lw": {
        "url": "https://utexas.box.com/shared/static/vckqvvkh1z8t69k8qcpcmee6k66stii4.zip",
        "bytes": 791939656,
        "minimal_kitchen": False,
    },
    "objaverse": {
        "url": "https://utexas.box.com/shared/static/03eionyo8fk3a9dsksq9jb8du5lqfw8h.zip",
        "bytes": 2163884721,
        "minimal_kitchen": False,
    },
    "aigen_objs": {
        "url": "https://utexas.box.com/shared/static/nwi1vrn5pgbo95kushkasa3nx1i012ff.zip",
        "bytes": 5773223039,
        "minimal_kitchen": False,
    },
}

UPSTREAM_PINS: dict[str, str] = {
    "robocasa": "github.com/robocasa/robocasa (v1.0.1; not on PyPI)",
    "robosuite": "github.com/ARISE-Initiative/robosuite master (>=1.5)",
    "python": ">=3.10 (3.11 recommended)",
    "numpy": "2.2.5",
    "scipy": "1.15.3",
    "mujoco": "3.3.1",
    "tianshou": "0.4.10",
    "lerobot": "0.3.3",
}


def validate_non_official_dev_task(task_name: str) -> None:
    """Hard guard ensuring Stage 5E-E4 bring-up NEVER touches any of the 20 official tasks."""
    if task_name in OFFICIAL_ROBOCASA_TASKS:
        raise ValueError(
            f"Refusing to run RoboCasa365 bring-up on official evaluation task: {task_name}"
        )


def _probe_url_range(url: str, timeout_s: float = 8.0, *, sample_bytes: int = 0) -> dict[str, Any]:
    import time

    headers = {"Range": f"bytes=0-{max(0, sample_bytes - 1)}"} if sample_bytes > 0 else {"Range": "bytes=0-0"}
    req = urlrequest.Request(url, headers=headers)
    t0 = time.monotonic()
    try:
        with urlrequest.urlopen(req, timeout=timeout_s) as resp:
            data = resp.read()
            dt = max(1e-6, time.monotonic() - t0)
            out: dict[str, Any] = {
                "reachable": True,
                "status": getattr(resp, "status", 200),
                "content_range": resp.headers.get("Content-Range"),
                "measured_bytes": len(data),
                "elapsed_s": round(dt, 4),
            }
            if sample_bytes > 0 and len(data) > 0:
                out["measured_throughput_kb_s"] = round((len(data) / 1024.0) / dt, 2)
            return out
    except (urlerror.URLError, TimeoutError, OSError) as exc:
        return {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}


def _discover_upstream_asset_types(robocasa_root: Path | None) -> list[str]:
    if robocasa_root is None:
        return []
    dl_script = robocasa_root / "scripts" / "download_kitchen_assets.py"
    if not dl_script.is_file():
        return []
    import re

    text = dl_script.read_text(encoding="utf-8")
    m = re.search(r"DOWNLOAD_ASSET_REGISTRY\s*=\s*\{(.*?)\n\}", text, re.DOTALL)
    if not m:
        return []
    return re.findall(r'^\s*"([a-zA-Z0-9_]+)"\s*:\s*dict\(', m.group(1), re.MULTILINE)


def probe_robocasa_environment(*, probe_network: bool = False) -> dict[str, Any]:
    """Read-only probe of RoboCasa365 dependencies, assets, and isolation readiness."""
    checks: dict[str, dict[str, Any]] = {}
    for mod in ("robocasa", "robosuite", "mujoco"):
        try:
            m = importlib.import_module(mod)
            checks[mod] = {
                "installed": True,
                "version": getattr(m, "__version__", "unknown"),
                "path": str(Path(getattr(m, "__file__", "")).resolve())
                if getattr(m, "__file__", None)
                else None,
            }
        except Exception as exc:
            checks[mod] = {"installed": False, "error": f"{type(exc).__name__}: {exc}"}

    robocasa_ok = checks["robocasa"]["installed"]
    robosuite_ver = checks["robosuite"].get("version", "")
    # RoboCasa365 requires robosuite >= 1.5 (mobile base PandaOmron / composite controllers),
    # whereas the current calibrated LIBERO/Robosuite env is pinned to robosuite 1.4.0.
    isolation_required = robocasa_ok is False or robosuite_ver.startswith("1.4")
    isolated_venv_path = Path(".venv-robocasa")
    isolated_venv_exists = (isolated_venv_path / "bin" / "python").is_file()

    total_asset_bytes = sum(v["bytes"] for v in ROBOCASA_ASSET_MANIFEST.values())
    minimal_asset_bytes = sum(
        v["bytes"] for v in ROBOCASA_ASSET_MANIFEST.values() if v["minimal_kitchen"]
    )
    disk_free_bytes = shutil.disk_usage(".").free

    blockers: list[str] = []
    if not robocasa_ok:
        blockers.append(
            "robocasa package (github.com/robocasa/robocasa v1.0.1, not published on PyPI) is not installed in workspace virtualenvs"
        )
    if robosuite_ver.startswith("1.4"):
        blockers.append(
            "current .venv-robosuite/.venv-libero pins robosuite 1.4.0 + numpy 1.26; RoboCasa365 requires isolated .venv-robocasa with robosuite master (>=1.5), mujoco==3.3.1, numpy==2.2.5"
        )
    if not isolated_venv_exists:
        blockers.append(
            f"isolated .venv-robocasa and external kitchen asset bundle ({total_asset_bytes / 1e9:.2f} GB full / {minimal_asset_bytes / 1e9:.2f} GB minimal fixtures+textures from utexas.box.com) are not provisioned"
        )

    robocasa_root = (
        Path(checks["robocasa"]["path"]).parent
        if checks["robocasa"].get("path")
        else None
    )
    if robocasa_root is None:
        cand = Path(os.environ.get("ROBOCASA_SRC", "../references/robocasa365-deps/robocasa")) / "robocasa"
        if cand.is_dir():
            robocasa_root = cand
    discovered_asset_types = _discover_upstream_asset_types(robocasa_root)

    network_probe: dict[str, Any] | None = None
    measured_kb_s: float | None = None
    if probe_network:
        box_fix = _probe_url_range(
            ROBOCASA_ASSET_MANIFEST["fixtures_lw"]["url"], timeout_s=15.0, sample_bytes=131072
        )
        network_probe = {
            "github_robocasa": _probe_url_range("https://github.com/robocasa/robocasa"),
            "box_fixtures_lw_128k": box_fix,
            "box_textures": _probe_url_range(ROBOCASA_ASSET_MANIFEST["textures"]["url"]),
        }
        measured_kb_s = box_fix.get("measured_throughput_kb_s")

    return {
        "stage": "5E-E4",
        "platform": "RoboCasa365",
        "status": "blocked" if blockers else "ready_for_dev_bringup",
        "python": sys.version.split()[0],
        "checks": checks,
        "isolated_venv_exists": isolated_venv_exists,
        "isolation_required": isolation_required,
        "disk_free_gb": round(disk_free_bytes / 1e9, 2),
        "upstream_pins": UPSTREAM_PINS,
        "discovered_download_asset_types": discovered_asset_types,
        "asset_bundle": {
            "source": "utexas.box.com",
            "full_compressed_gb": round(total_asset_bytes / 1e9, 2),
            "minimal_kitchen_compressed_gb": round(minimal_asset_bytes / 1e9, 2),
            "measured_host_throughput_kb_s": measured_kb_s,
            "archives": {k: {"bytes": v["bytes"], "minimal_kitchen": v["minimal_kitchen"]} for k, v in ROBOCASA_ASSET_MANIFEST.items()},
        },
        "network_probe": network_probe,
        "blockers": blockers,
        "non_official_dev_policy": {
            "forbidden_official_tasks_count": len(OFFICIAL_ROBOCASA_TASKS),
            "allowed_sandbox_example": "Kitchen (non-official empty/minimal sandbox, strictly excluding all 20 official evaluation tasks)",
            "dev_bringup_requirements": [
                "isolated virtualenv (.venv-robocasa, Python 3.11) preserving existing .venv-libero and .venv-robosuite (robosuite 1.4.0)",
                "non-official kitchen sandbox scene (verified by validate_non_official_dev_task inside env creation)",
                "public RGB-D camera calibration (agentview + mobile base + wrist)",
                "synchronized mobile-base + arm ArmSpec & hold channels",
                "initial state save/restore (layout, style, object instances, controller config) and independent replay",
            ],
        },
        "continuation_commands": [
            "uv venv .venv-robocasa --python python3.11",
            "uv pip install --python .venv-robocasa/bin/python -e /path/to/robosuite -e /path/to/robocasa",
            ".venv-robocasa/bin/python -m robocasa.scripts.setup_macros",
            ".venv-robocasa/bin/python -m robocasa.scripts.download_kitchen_assets --help",
            ".venv-robocasa/bin/python -m robocasa.scripts.download_kitchen_assets --type tex fixtures_lw",
            ".venv-robocasa/bin/python scripts/vericap_robocasa_probe.py --probe-network",
        ],
        "continuation_entry": "scripts/vericap_robocasa_probe.py",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 5E-E4 RoboCasa365 preflight probe")
    parser.add_argument("--probe-network", action="store_true", help="verify upstream GitHub and Box URLs")
    args = parser.parse_args(argv)
    print(json.dumps(probe_robocasa_environment(probe_network=args.probe_network), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
