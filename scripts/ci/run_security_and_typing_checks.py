#!/usr/bin/env python3
"""Repeatable security, typing, lint, and configuration validation workflow for NEXUS-SLM."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_TARGETS = ["src", "api", "nexus", "evaluation"]
MYPY_TARGETS = ["src", "api", "nexus", "evaluation", "monitoring"]
SECRET_PATTERNS = [
    re.compile("BEGIN " + "RSA PRIVATE KEY"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"hf_[0-9A-Za-z]{25,}"),
    re.compile(r"ghp_[0-9A-Za-z]{30,}"),
]


def _resolve_tool(name: str) -> List[str]:
    """Resolve an executable in the current Python environment before falling back to PATH."""
    exe_dir = Path(sys.executable).resolve().parent
    for suffix in (".exe", ""):
        candidate = exe_dir / f"{name}{suffix}"
        if candidate.exists():
            return [str(candidate)]
    found = shutil.which(name)
    if found:
        return [found]
    return [sys.executable, "-m", name]


def _run_secret_scan(root: Path) -> Dict[str, Any]:
    """Scan source, scripts, and docs for potential committed secret tokens."""
    matches: List[Dict[str, Any]] = []
    scan_dirs = ["src", "api", "nexus", "evaluation", "monitoring", "scripts", "docs"]
    for rel_dir in scan_dirs:
        base = root / rel_dir
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix.lower() not in {".py", ".md", ".yml", ".yaml", ".json", ".toml", ".sh", ".env"}:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                for pattern in SECRET_PATTERNS:
                    if pattern.search(line):
                        matches.append(
                            {
                                "file": str(path.relative_to(root)),
                                "line": idx,
                                "pattern": pattern.pattern,
                            }
                        )
    return {"passed": len(matches) == 0, "matches": matches}


def _check_config_defaults() -> Dict[str, Any]:
    """Verify safe default network binding when host environment variables are unset."""
    clean_env = {k: v for k, v in os.environ.items() if k not in {"HOST", "NEXUS_HOST", "API_HOST"}}
    clean_env["NEXUS_ENV"] = "development"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json; from src.utils.config import AppConfig; "
                "cfg = AppConfig(); "
                "print(json.dumps({'host': cfg.host, 'port': cfg.port}))"
            ),
        ],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"passed": False, "error": proc.stderr.strip()}
    payload = json.loads(proc.stdout.strip())
    return {
        "passed": payload.get("host") == "127.0.0.1",
        "default_host": payload.get("host"),
        "default_port": payload.get("port"),
    }


def _parse_bandit_json(raw_stdout: str) -> Dict[str, Any]:
    data = json.loads(raw_stdout) if raw_stdout.strip() else {"results": [], "errors": []}
    results = data.get("results", [])
    sev_counts = Counter(item.get("issue_severity", "UNKNOWN") for item in results)
    test_counts = Counter(item.get("test_id", "UNKNOWN") for item in results)
    return {
        "total": len(results),
        "severity_counts": dict(sev_counts),
        "test_id_counts": dict(test_counts),
        "results": results,
        "errors": data.get("errors", []),
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run NEXUS-SLM security and typing validation checks.")
    parser.add_argument("--output", type=Path, help="Optional JSON summary output path.")
    parser.add_argument(
        "--bandit-core-output",
        type=Path,
        help="Optional JSON output path for core Bandit scan (-ll).",
    )
    parser.add_argument(
        "--bandit-core-all-output",
        type=Path,
        help="Optional JSON output path for core Bandit scan including LOW (-l).",
    )
    parser.add_argument(
        "--bandit-scripts-output",
        type=Path,
        help="Optional JSON output path for scripts Bandit scan (-ll).",
    )
    parser.add_argument(
        "--secret-only",
        action="store_true",
        help="Run only the static secret-hygiene scan.",
    )
    args = parser.parse_args(argv)

    secret_report = _run_secret_scan(REPO_ROOT)
    if args.secret_only:
        if not secret_report["passed"]:
            print(json.dumps(secret_report, indent=2), file=sys.stderr)
            return 1
        print("Secret hygiene scan passed (0 matches).")
        return 0

    mypy_cmd = _resolve_tool("mypy") + MYPY_TARGETS
    mypy_proc = subprocess.run(mypy_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)

    ruff_cmd = _resolve_tool("ruff") + [
        "check",
        "src",
        "api",
        "nexus",
        "evaluation",
        "monitoring",
        "scripts/ci",
    ]
    ruff_proc = subprocess.run(ruff_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)

    bandit_core_cmd = _resolve_tool("bandit") + ["-r", *CORE_TARGETS, "-ll", "-f", "json", "-q"]
    bandit_core_proc = subprocess.run(
        bandit_core_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    bandit_core_parsed = _parse_bandit_json(bandit_core_proc.stdout)

    bandit_core_all_cmd = _resolve_tool("bandit") + ["-r", *CORE_TARGETS, "-l", "-f", "json", "-q"]
    bandit_core_all_proc = subprocess.run(
        bandit_core_all_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    bandit_core_all_parsed = _parse_bandit_json(bandit_core_all_proc.stdout)

    bandit_scripts_cmd = _resolve_tool("bandit") + ["-r", "scripts", "-ll", "-f", "json", "-q"]
    bandit_scripts_proc = subprocess.run(
        bandit_scripts_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    bandit_scripts_parsed = _parse_bandit_json(bandit_scripts_proc.stdout)

    if args.bandit_core_output:
        args.bandit_core_output.parent.mkdir(parents=True, exist_ok=True)
        args.bandit_core_output.write_text(bandit_core_proc.stdout, encoding="utf-8")
    if args.bandit_core_all_output:
        args.bandit_core_all_output.parent.mkdir(parents=True, exist_ok=True)
        args.bandit_core_all_output.write_text(bandit_core_all_proc.stdout, encoding="utf-8")
    if args.bandit_scripts_output:
        args.bandit_scripts_output.parent.mkdir(parents=True, exist_ok=True)
        args.bandit_scripts_output.write_text(bandit_scripts_proc.stdout, encoding="utf-8")

    config_report = _check_config_defaults()

    core_med_high = (
        bandit_core_parsed["severity_counts"].get("HIGH", 0)
        + bandit_core_parsed["severity_counts"].get("MEDIUM", 0)
    )
    scripts_high = bandit_scripts_parsed["severity_counts"].get("HIGH", 0)

    overall_passed = (
        mypy_proc.returncode == 0
        and ruff_proc.returncode == 0
        and core_med_high == 0
        and scripts_high == 0
        and secret_report["passed"]
        and config_report["passed"]
    )

    mypy_summary = mypy_proc.stdout.strip() or mypy_proc.stderr.strip()
    summary: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": overall_passed,
        "mypy": {
            "command": " ".join(mypy_cmd),
            "returncode": mypy_proc.returncode,
            "summary": mypy_summary,
        },
        "ruff": {
            "command": " ".join(ruff_cmd),
            "returncode": ruff_proc.returncode,
            "summary": ruff_proc.stdout.strip() or ruff_proc.stderr.strip(),
        },
        "bandit_core_medium_plus": {
            "targets": CORE_TARGETS,
            "total": bandit_core_parsed["total"],
            "severity_counts": bandit_core_parsed["severity_counts"],
            "test_id_counts": bandit_core_parsed["test_id_counts"],
        },
        "bandit_core_all_levels": {
            "targets": CORE_TARGETS,
            "total": bandit_core_all_parsed["total"],
            "severity_counts": bandit_core_all_parsed["severity_counts"],
            "test_id_counts": bandit_core_all_parsed["test_id_counts"],
        },
        "bandit_scripts_medium_plus": {
            "targets": ["scripts"],
            "total": bandit_scripts_parsed["total"],
            "severity_counts": bandit_scripts_parsed["severity_counts"],
            "test_id_counts": bandit_scripts_parsed["test_id_counts"],
        },
        "secret_scan": secret_report,
        "config_defaults": config_report,
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "overall_passed": overall_passed,
                "mypy": mypy_summary,
                "bandit_core_medium_plus": bandit_core_parsed["total"],
                "bandit_core_low": bandit_core_all_parsed["severity_counts"].get("LOW", 0),
                "bandit_scripts_high": scripts_high,
                "bandit_scripts_medium": bandit_scripts_parsed["severity_counts"].get("MEDIUM", 0),
                "config_default_host": config_report.get("default_host"),
            },
            indent=2,
        )
    )
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
