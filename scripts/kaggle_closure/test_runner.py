"""Structured command runner recording exact commands, exit codes, durations, and logs."""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths


def run_logged_command(
    name: str,
    cmd: list[str],
    *,
    cwd: Path,
    logs_dir: Path,
    timeout: int = 300,
) -> dict[str, Any]:
    """Run a verification command, persist combined stdout/stderr, and return structured metrics."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{name}.log"
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        rc = proc.returncode
        out = (proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    except (OSError, subprocess.SubprocessError) as exc:
        rc = -1
        out = f"Execution error: {type(exc).__name__}: {exc}"
    duration_s = round(time.perf_counter() - t0, 3)
    log_path.write_text(out, encoding="utf-8")
    return {
        "name": name,
        "command": " ".join(cmd),
        "returncode": rc,
        "passed": rc == 0,
        "duration_s": duration_s,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "log_path": str(log_path),
        "output_tail": out[-1500:],
    }


def run_quality_suite(paths: ClosurePaths, *, run_pytest: bool = True) -> dict[str, Any]:
    """Execute core lint, type-check, static security, and CPU pytest suite."""
    py = sys.executable
    repo = paths.repo_root
    checks: list[dict[str, Any]] = []
    checks.append(
        run_logged_command(
            "ruff",
            [py, "-m", "ruff", "check", "src", "api", "nexus", "evaluation", "monitoring", "scripts/kaggle_closure"],
            cwd=repo,
            logs_dir=paths.logs_dir,
        )
    )
    checks.append(
        run_logged_command(
            "mypy",
            [
                py,
                "-m",
                "mypy",
                "src",
                "api",
                "nexus",
                "evaluation",
                "monitoring",
                "scripts/kaggle_closure",
                "--explicit-package-bases",
                "--ignore-missing-imports",
                "--follow-imports=silent",
            ],
            cwd=repo,
            logs_dir=paths.logs_dir,
        )
    )
    checks.append(
        run_logged_command(
            "bandit_core",
            [py, "-m", "bandit", "-r", "src", "api", "nexus", "evaluation", "scripts/kaggle_closure", "-ll", "-q"],
            cwd=repo,
            logs_dir=paths.logs_dir,
        )
    )
    if run_pytest:
        checks.append(
            run_logged_command(
                "pytest_cpu_core",
                [
                    py,
                    "-m",
                    "pytest",
                    "--strict-markers",
                    "-m",
                    "not neural and not onnx and not llamacpp and not redis and not gpu",
                    "-q",
                    "--tb=short",
                ],
                cwd=repo,
                logs_dir=paths.logs_dir,
                timeout=600,
            )
        )
    return {
        "schema_version": "quality_suite_results_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_executable": py,
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
