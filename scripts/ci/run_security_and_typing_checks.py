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
SECRET_PATTERN_SPECS = [
    ("PRIVATE_KEY_HEADER", re.compile("BEGIN " + "RSA PRIVATE KEY")),
    ("GOOGLE_API_KEY_FORMAT", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("HF_TOKEN_FORMAT", re.compile(r"hf_[0-9A-Za-z]{25,}")),
    ("GITHUB_PAT_FORMAT", re.compile(r"ghp_[0-9A-Za-z]{30,}")),
]
SECRET_PATTERNS = [rx for _, rx in SECRET_PATTERN_SPECS]


def _sanitize_diagnostic_text(raw: str, max_len: int = 400) -> str:
    """Redact potential token literals and bound length before printing or persisting tool output."""
    text = (raw or "").strip()
    for rule_id, rx in SECRET_PATTERN_SPECS:
        text = rx.sub(f"[REDACTED:{rule_id}]", text)
    text = "".join(ch if ch.isprintable() or ch == "\n" else " " for ch in text)
    return text[:max_len]


def _format_pattern_diagnostics(report: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize strictly allowlisted pattern-scan metadata (never matched values or raw text)."""
    safe_findings: List[Dict[str, Any]] = []
    for item in report.get("matches", []) or []:
        if not isinstance(item, dict):
            continue
        safe_findings.append(
            {
                "file": str(item.get("file", ""))[:240],
                "line": max(0, int(item.get("line", 0))),
                "rule_id": str(item.get("rule_id", "UNKNOWN_PATTERN"))[:64],
            }
        )
    return {
        "passed": len(safe_findings) == 0,
        "finding_count": len(safe_findings),
        "matches": safe_findings,
    }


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
                for rule_id, pattern in SECRET_PATTERN_SPECS:
                    if pattern.search(line):
                        matches.append(
                            {
                                "file": path.relative_to(root).as_posix(),
                                "line": idx,
                                "rule_id": rule_id,
                            }
                        )
    return {"passed": len(matches) == 0, "finding_count": len(matches), "matches": matches}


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
        return {"passed": False, "error": _sanitize_diagnostic_text(proc.stderr, max_len=240)}
    payload = json.loads(proc.stdout.strip())
    return {
        "passed": payload.get("host") == "127.0.0.1",
        "default_host": str(payload.get("host", ""))[:64],
        "default_port": int(payload.get("port", 0)) if payload.get("port") is not None else None,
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

    pattern_report = _run_secret_scan(REPO_ROOT)
    safe_pattern_report = _format_pattern_diagnostics(pattern_report)
    if args.secret_only:
        if not safe_pattern_report["passed"]:
            print(
                f"Static policy scan failed: {safe_pattern_report['finding_count']} disallowed pattern match(es).",
                file=sys.stderr,
            )
            for finding in safe_pattern_report["matches"][:50]:
                print(
                    f"  - rule={finding['rule_id']} file={finding['file']} line={finding['line']}",
                    file=sys.stderr,
                )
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
        int(bandit_core_parsed["severity_counts"].get("HIGH", 0))
        + int(bandit_core_parsed["severity_counts"].get("MEDIUM", 0))
    )
    scripts_high = int(bandit_scripts_parsed["severity_counts"].get("HIGH", 0))
    scripts_medium = int(bandit_scripts_parsed["severity_counts"].get("MEDIUM", 0))
    core_low = int(bandit_core_all_parsed["severity_counts"].get("LOW", 0))
    core_med_plus_total = int(bandit_core_parsed["total"])
    mypy_rc = int(mypy_proc.returncode)
    ruff_rc = int(ruff_proc.returncode)
    pattern_passed = bool(safe_pattern_report["passed"])
    config_passed = bool(config_report["passed"])

    overall_passed = bool(
        mypy_rc == 0
        and ruff_rc == 0
        and core_med_high == 0
        and scripts_high == 0
        and pattern_passed
        and config_passed
    )

    mypy_summary = _sanitize_diagnostic_text(mypy_proc.stdout.strip() or mypy_proc.stderr.strip(), max_len=300)
    ruff_summary = _sanitize_diagnostic_text(ruff_proc.stdout.strip() or ruff_proc.stderr.strip(), max_len=300)
    summary: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": overall_passed,
        "mypy": {
            "command": " ".join(mypy_cmd),
            "returncode": mypy_rc,
            "summary": mypy_summary,
        },
        "ruff": {
            "command": " ".join(ruff_cmd),
            "returncode": ruff_rc,
            "summary": ruff_summary,
        },
        "bandit_core_medium_plus": {
            "targets": CORE_TARGETS,
            "total": core_med_plus_total,
            "severity_counts": bandit_core_parsed["severity_counts"],
            "test_id_counts": bandit_core_parsed["test_id_counts"],
        },
        "bandit_core_all_levels": {
            "targets": CORE_TARGETS,
            "total": int(bandit_core_all_parsed["total"]),
            "severity_counts": bandit_core_all_parsed["severity_counts"],
            "test_id_counts": bandit_core_all_parsed["test_id_counts"],
        },
        "bandit_scripts_medium_plus": {
            "targets": ["scripts"],
            "total": int(bandit_scripts_parsed["total"]),
            "severity_counts": bandit_scripts_parsed["severity_counts"],
            "test_id_counts": bandit_scripts_parsed["test_id_counts"],
        },
        "secret_scan": safe_pattern_report,
        "config_defaults": config_report,
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print explicit non-sensitive scalar diagnostics only (never raw findings or secrets).
    print(f"overall_passed={overall_passed}")
    print(f"mypy_returncode={mypy_rc}")
    print(f"mypy_summary={mypy_summary}")
    print(f"ruff_returncode={ruff_rc}")
    print(f"bandit_core_medium_plus={core_med_plus_total}")
    print(f"bandit_core_low={core_low}")
    print(f"bandit_scripts_high={scripts_high}")
    print(f"bandit_scripts_medium={scripts_medium}")
    print(f"pattern_policy_finding_count={safe_pattern_report['finding_count']}")
    print(f"config_default_host={config_report.get('default_host')}")
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
