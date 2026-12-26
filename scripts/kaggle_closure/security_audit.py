"""Security register generation, secret hygiene scan, Bandit triage, and HF revision audit."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from scripts.kaggle_closure.checkpoint_manager import atomic_write_json
from scripts.kaggle_closure.paths import ClosurePaths

_SECRET_PATTERNS = {
    "github_token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    "hf_token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "openai_key": re.compile(r"\bsk-(?:proj-|live-)?[A-Za-z0-9_-]{20,}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key_header": re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
}


def scan_for_hardcoded_secrets(paths: ClosurePaths, rel_dirs: tuple[str, ...] = ("api", "src", "nexus", "evaluation", "scripts/kaggle_closure")) -> dict[str, Any]:
    """Scan code directories for accidental hardcoded credential patterns."""
    hits: list[dict[str, str]] = []
    scanned = 0
    for rd in rel_dirs:
        base = paths.repo_root / rd
        if not base.exists():
            continue
        for fp in base.rglob("*.py"):
            if "__pycache__" in fp.parts:
                continue
            scanned += 1
            text = fp.read_text(encoding="utf-8", errors="ignore")
            for pname, pat in _SECRET_PATTERNS.items():
                if pat.search(text):
                    # Skip privacy_redactor/security regex definitions & test fixtures
                    if fp.name in {"privacy_redactor.py", "security.py", "security_audit.py"}:
                        continue
                    hits.append({"file": str(fp.relative_to(paths.repo_root)), "pattern": pname})
    return {"files_scanned": scanned, "secret_hits": hits, "clean": len(hits) == 0}


def run_security_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Build canonical evidence/security/vulnerability_register.json from real pip-audit & Bandit JSON."""
    paths.ensure_dirs()
    pa_path = paths.repo_root / "evidence/security/pip_audit_venv.json"
    bandit_core_path = paths.repo_root / "evidence/security/gap07/bandit_core_post.json"
    bandit_scripts_path = paths.repo_root / "evidence/security/gap07/bandit_scripts_post.json"
    codeql_path = paths.repo_root / "evidence/security/github_ci_and_codeql_status.json"

    findings: list[dict[str, Any]] = []
    if pa_path.exists():
        pa = json.loads(pa_path.read_text(encoding="utf-8"))
        for dep in pa.get("dependencies", []):
            pkg = dep.get("name")
            ver = dep.get("version")
            for v in dep.get("vulns") or []:
                fixes = v.get("fix_versions") or []
                findings.append(
                    {
                        "id": v.get("id"),
                        "aliases": v.get("aliases") or [],
                        "package": pkg,
                        "installed_version": ver,
                        "fixed_version": ", ".join(fixes) if fixes else "No upstream fix on Py 3.10",
                        "affected_runtime": "legacy_python_3.10_venv_only (prod uses Python >=3.11)",
                        "exploitability": "Requires review per code path; core API container runs Python 3.15-slim-trixie",
                        "severity": "REVIEW_ADVISORY_DB",
                        "remediation": (
                            "Upgrade runtime to Python >=3.11 where fixed versions resolve cleanly; "
                            "keep legacy Py 3.10 retired from production."
                        ),
                        "verification": "pip_audit_venv.json (offline snapshot)",
                        "residual_risk": "LOW_ON_PROD_PY311_PLUS / ELEVATED_ON_LEGACY_PY310",
                    }
                )

    bandit_core_counts = {}
    if bandit_core_path.exists():
        bc = json.loads(bandit_core_path.read_text(encoding="utf-8"))
        bandit_core_counts = {"total_issues": len(bc.get("results") or [])}
    bandit_scripts_counts = {}
    if bandit_scripts_path.exists():
        bs = json.loads(bandit_scripts_path.read_text(encoding="utf-8"))
        res = bs.get("results") or []
        bandit_scripts_counts = {
            "total_issues": len(res),
            "b615_count": sum(1 for r in res if r.get("test_id") == "B615"),
        }

    codeql = json.loads(codeql_path.read_text(encoding="utf-8")) if codeql_path.exists() else {}
    secret_scan = scan_for_hardcoded_secrets(paths)

    register = {
        "schema_version": "vulnerability_register_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_dependency_entries": len(findings),
        "unique_vulnerability_ids": len({f["id"] for f in findings}),
        "bandit_core_summary": bandit_core_counts,
        "bandit_scripts_summary": bandit_scripts_counts,
        "codeql_open_alerts": (codeql.get("code_scanning") or {}).get("open_count"),
        "secret_hygiene_scan": secret_scan,
        "note": "Passing CodeQL alone does not constitute complete security closure; live PyPI/OSV refresh required online.",
        "findings": findings,
    }
    out_path = paths.security_dir / "vulnerability_register.json"
    atomic_write_json(out_path, register)
    return {
        "register_path": str(out_path),
        "total_dependency_entries": register["total_dependency_entries"],
        "unique_vulnerability_ids": register["unique_vulnerability_ids"],
        "bandit_core_summary": bandit_core_counts,
        "bandit_scripts_summary": bandit_scripts_counts,
        "codeql_open_alerts": register["codeql_open_alerts"],
        "secret_hygiene_clean": secret_scan["clean"],
    }
