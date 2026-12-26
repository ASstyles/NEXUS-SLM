"""Runtime environment and hardware discovery (Kaggle or local workstation)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths

TRACKED_LIBRARIES = (
    "torch",
    "transformers",
    "peft",
    "accelerate",
    "datasets",
    "scikit-learn",
    "scipy",
    "numpy",
    "pandas",
    "pydantic",
    "fastapi",
    "uvicorn",
    "httpx",
    "redis",
    "psutil",
    "ruff",
    "mypy",
    "bandit",
    "pip-audit",
    "pytest",
    "onnxruntime",
    "sentencepiece",
)


def _run_short(cmd: list[str], timeout: int = 10) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "").strip()[:4000],
            "stderr": (proc.stderr or "").strip()[:1000],
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {"returncode": -1, "stdout": "", "stderr": str(exc)}


def _probe_internet(timeout: float = 2.0) -> dict[str, Any]:
    """Perform a lightweight TCP probe without downloading remote payloads."""
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=timeout):
            return {"reachable": True, "probe_host": "huggingface.co:443"}
    except OSError as exc:
        return {"reachable": False, "probe_host": "huggingface.co:443", "reason": str(exc)}


def _inspect_gpu() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": False,
        "gpu_count": 0,
        "devices": [],
        "torch_version": None,
        "torch_cuda_version": None,
        "nvidia_smi": _run_short(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used,driver_version", "--format=csv,noheader"])
        if shutil.which("nvidia-smi")
        else {"returncode": -1, "stdout": "", "stderr": "nvidia-smi not found"},
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            cnt = int(torch.cuda.device_count())
            info["gpu_count"] = cnt
            for idx in range(cnt):
                props = torch.cuda.get_device_properties(idx)
                free_b, total_b = torch.cuda.mem_get_info(idx)
                cap = torch.cuda.get_device_capability(idx)
                info["devices"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "compute_capability": f"sm_{cap[0]}{cap[1]}",
                        "total_vram_gb": round(total_b / (1024**3), 3),
                        "free_vram_gb": round(free_b / (1024**3), 3),
                        "multi_processor_count": int(props.multi_processor_count),
                        "native_bf16_supported": bool(cap[0] >= 8 and torch.cuda.is_bf16_supported()),
                        "recommended_precision": (
                            "bf16"
                            if (cap[0] >= 8 and torch.cuda.is_bf16_supported())
                            else ("fp16_gradscaler" if cap[0] >= 7 else "fp32")
                        ),
                    }
                )
    except Exception as exc:
        info["torch_probe_error"] = str(exc)
    return info


def _inspect_packages() -> dict[str, str | None]:
    pkgs: dict[str, str | None] = {}
    for name in TRACKED_LIBRARIES:
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    return pkgs


def collect_environment_report(
    paths: ClosurePaths,
    *,
    probe_network: bool = False,
) -> dict[str, Any]:
    """Collect machine-readable hardware, software, disk, git, and Kaggle path telemetry."""
    paths.ensure_dirs()
    disk = shutil.disk_usage(paths.output_root)
    ram_info: dict[str, Any] = {}
    process_info: dict[str, Any] = {}
    cpu_count_physical = None
    cpu_count_logical = os.cpu_count()
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_info = {
            "total_gb": round(vm.total / (1024**3), 3),
            "available_gb": round(vm.available / (1024**3), 3),
            "percent_used": round(float(vm.percent), 2),
        }
        cpu_count_physical = psutil.cpu_count(logical=False)
        cpu_count_logical = psutil.cpu_count(logical=True)
        proc = psutil.Process(os.getpid())
        process_info = {
            "pid": proc.pid,
            "rss_mb": round(proc.memory_info().rss / (1024**2), 2),
            "cpu_percent": round(float(proc.cpu_percent(interval=0.05)), 2),
        }
    except Exception as exc:
        ram_info = {"error": str(exc)}

    git_available = shutil.which("git") is not None
    git_sha = _run_short(["git", "-C", str(paths.repo_root), "rev-parse", "HEAD"])["stdout"] if git_available else None
    git_branch = (
        _run_short(["git", "-C", str(paths.repo_root), "rev-parse", "--abbrev-ref", "HEAD"])["stdout"]
        if git_available
        else None
    )
    kaggle_inputs: list[str] = []
    if paths.kaggle_input_dir and paths.kaggle_input_dir.exists():
        kaggle_inputs = sorted(p.name for p in paths.kaggle_input_dir.iterdir())

    gpu = _inspect_gpu()
    report: dict[str, Any] = {
        "schema_version": "kaggle_runtime_report_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_environment": "KAGGLE_NOTEBOOK" if paths.is_kaggle else "LOCAL_WORKSTATION",
        "is_kaggle_runtime": paths.is_kaggle,
        "python_version": sys.version,
        "python_version_short": platform.python_version(),
        "python_executable": sys.executable,
        "os": platform.platform(),
        "cpu_model": platform.processor() or "unknown",
        "cpu_cores_physical": cpu_count_physical,
        "cpu_cores_logical": cpu_count_logical,
        "ram": ram_info,
        "disk": {
            "path": str(paths.output_root),
            "total_gb": round(disk.total / (1024**3), 3),
            "used_gb": round(disk.used / (1024**3), 3),
            "free_gb": round(disk.free / (1024**3), 3),
        },
        "gpu": gpu,
        "internet": _probe_internet() if probe_network else {"reachable": None, "note": "probe_skipped_offline_mode"},
        "kaggle_input_dir": str(paths.kaggle_input_dir) if paths.kaggle_input_dir else None,
        "kaggle_input_entries": kaggle_inputs,
        "working_dir": str(paths.output_root),
        "repo_root": str(paths.repo_root),
        "git": {
            "available": git_available,
            "commit_sha": git_sha,
            "branch": git_branch,
        },
        "installed_libraries": _inspect_packages(),
        "process_usage": process_info,
    }
    out_path = paths.environment_dir / "kaggle_runtime_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
