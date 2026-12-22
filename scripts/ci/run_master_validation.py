#!/usr/bin/env python3
"""Deterministic local validation orchestrator for NEXUS-SLM.

Runs safe, locally executable verification gates with strict non-zero exit codes on
failure. Never triggers costly training, destructive actions, or unexpected network
downloads. Explicitly reports external prerequisites as BLOCKED_EXTERNAL_DEPENDENCY.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def _run_step(name: str, cmd: List[str], *, allow_fail: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    dt = round(time.perf_counter() - t0, 2)
    status = "PASS" if proc.returncode == 0 else ("WARN" if allow_fail else "FAIL")
    return {
        "name": name,
        "command": " ".join(cmd),
        "exit_code": proc.returncode,
        "duration_s": dt,
        "status": status,
        "stdout_tail": "\n".join(proc.stdout.strip().splitlines()[-8:]),
        "stderr_tail": "\n".join(proc.stderr.strip().splitlines()[-8:]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NEXUS-SLM deterministic local validation suite.")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip full CPU pytest matrix.")
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    args = parser.parse_args()

    steps: List[Dict[str, Any]] = [
        _run_step("dependency_sync", [PY, "scripts/ci/check_dependency_sync.py"]),
        _run_step("ruff_core", [PY, "-m", "ruff", "check", "src", "api", "nexus", "evaluation", "scripts/deployment/run_security_audit.py"]),
        _run_step("mypy_core", [PY, "-m", "mypy", "src", "api", "nexus", "evaluation"]),
        _run_step("bandit_core_medium_high", [PY, "-m", "bandit", "-r", "src", "api", "nexus", "evaluation", "-ll", "-q"]),
        _run_step("security_audit_script", [PY, "scripts/deployment/run_security_audit.py"]),
        _run_step("mlops_verify_all", [PY, "-m", "nexus.mlops", "verify-all"]),
        _run_step("documentation_consistency", [PY, "scripts/evaluation/check_documentation_consistency.py"]),
        _run_step("licensing_isolation_tests", [PY, "-m", "pytest", "tests/test_dataset_licensing_isolation.py", "tests/test_shadow_fail_closed_auth.py", "-q"]),
    ]

    if not args.skip_pytest:
        steps.append(
            _run_step(
                "pytest_cpu_matrix",
                [PY, "-m", "pytest", "--strict-markers", "-m", "not neural and not onnx and not llamacpp and not redis and not gpu", "-q"],
            )
        )

    external_blockers = [
        {"id": "GAP-02", "status": "BLOCKED_EXTERNAL_DEPENDENCY", "reason": "0/600 human submissions, 0/300 pairs; IRB + 6 bilingual reviewers required."},
        {"id": "G8_SHADOW", "status": "BLOCKED_EXTERNAL_DEPENDENCY", "reason": "0/5,000 authorized production shadow tickets; partner DPA/Vault/Redis/TLS required."},
        {"id": "G2_MULTILINGUAL", "status": "FAILED", "reason": "Best verified 5-seed Macro-F1 is 0.7804 (< 0.85); G5 fails on hrc_056 in V1/V2/V3."},
        {"id": "COMMERCIAL_LICENSE", "status": "BLOCKED_EXTERNAL_DEPENDENCY", "reason": "1,476 CC-BY-NC-SA-4.0 + 285 LICENSE_UNVERIFIED rows isolated; commercial HI/HG data needed."},
        {"id": "ONLINE_CI_SECURITY", "status": "BLOCKED_OFFLINE", "reason": "pip-audit PyPI CVE lookup, Trivy container scan, live Redis 7.4, and GitHub CodeQL require connected CI."},
    ]

    failed = [s for s in steps if s["status"] == "FAIL"]
    summary = {
        "schema_version": "nexus_master_validation_1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "local_overall_status": "PASS" if not failed else "FAIL",
        "passed_count": sum(1 for s in steps if s["status"] == "PASS"),
        "failed_count": len(failed),
        "steps": steps,
        "external_blockers": external_blockers,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    for s in steps:
        print(f"[{s['status']}] {s['name']} ({s['duration_s']}s, exit={s['exit_code']})")
    print("\nExternal / Offline Blockers (explicitly NOT marked passed):")
    for b in external_blockers:
        print(f"  - [{b['status']}] {b['id']}: {b['reason']}")

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
