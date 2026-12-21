"""Comprehensive Application Security Audit Suite for NEXUS-SLM (Workstream 8)."""

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import AppConfig
from src.utils.logger import get_logger
from src.utils.security import sanitize_pii

logger = get_logger(__name__)

SECRET_PATTERNS = [
    (r"(?i)(?:api_key|apikey|secret|password|access_token|bearer)\s*[:=]\s*['\"][a-zA-Z0-9_\-]{16,}['\"]", "High-entropy API Key / Secret"),
    (r"sk-[a-zA-Z0-9]{20,}", "OpenAI API Key format"),
    (r"ghp_[a-zA-Z0-9]{20,}", "GitHub Personal Access Token"),
    (r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----", "Private Cryptographic Key"),
]


# Explicitly verified non-production test/dev placeholder literals used in unit test assertions
_ALLOWLISTED_TEST_LITERAL_FRAGMENTS = (
    "short-secret-key-12345",
    "nexus-test-environment-key-min-32-chars-long",
    "nexus-dev-environment-key-min-32-chars-long",
    "security-audit-test-admin-key-min-32-chars",
)


def audit_git_tracked_secrets() -> Dict[str, Any]:
    """Scans source, config, and artifact text files for accidental credential commits."""
    findings = []
    allowlisted_fixture_hits = []
    scan_exts = {".py", ".json", ".yml", ".yaml", ".toml", ".env", ".txt", ".md"}
    skip_dirs = {".git", ".venv", ".venv-gpu", "node_modules", "__pycache__", ".pytest_cache", ".next", "scratch"}
    for root, dirs, files in os.walk(PROJECT_ROOT):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for f in files:
            p = Path(root) / f
            if p.suffix in scan_exts and p.name != ".env.example":
                try:
                    content = p.read_text(encoding="utf-8", errors="ignore")
                    rel = str(p.relative_to(PROJECT_ROOT))
                    for pattern, p_name in SECRET_PATTERNS:
                        for m in re.finditer(pattern, content):
                            matched_str = m.group(0)
                            if any(frag in matched_str for frag in _ALLOWLISTED_TEST_LITERAL_FRAGMENTS):
                                allowlisted_fixture_hits.append({
                                    "file": rel,
                                    "pattern_type": p_name,
                                    "reason": "explicit_non_prod_test_fixture",
                                })
                            else:
                                findings.append({
                                    "file": rel,
                                    "pattern_type": p_name,
                                })
                except Exception:
                    pass
    return {
        "status": "PASS" if not findings else "FAIL",
        "findings_count": len(findings),
        "findings": findings,
        "allowlisted_test_fixture_hits_count": len(allowlisted_fixture_hits),
        "allowlisted_test_fixture_hits": allowlisted_fixture_hits,
    }


def audit_env_and_gitignore() -> Dict[str, Any]:
    gitignore_p = PROJECT_ROOT / ".gitignore"
    env_example_p = PROJECT_ROOT / ".env.example"
    env_real_p = PROJECT_ROOT / ".env"

    is_env_ignored = False
    if gitignore_p.exists():
        lines = [line.strip() for line in gitignore_p.read_text(encoding="utf-8").splitlines()]
        is_env_ignored = any(".env" in line for line in lines)

    env_example_clean = True
    if env_example_p.exists():
        content = env_example_p.read_text(encoding="utf-8")
        for pattern, _ in SECRET_PATTERNS:
            if re.findall(pattern, content):
                env_example_clean = False

    return {
        "is_env_in_gitignore": is_env_ignored,
        "does_real_env_exist": env_real_p.exists(),
        "env_example_has_zero_secrets": env_example_clean,
        "status": "PASS" if (is_env_ignored and env_example_clean) else "FAIL",
    }


def audit_pii_and_prod_config_guards() -> Dict[str, Any]:
    """Verify PII scrubbing helpers and production secret startup enforcement."""
    sample = "Contact alice@example.com or +91-9876543210, card 4111-2222-3333-4444"
    scrubbed = sanitize_pii(sample)
    pii_scrubbed = ("alice@example.com" not in scrubbed) and ("4111-2222-3333-4444" not in scrubbed)

    prod_blocks_weak_key = False
    try:
        AppConfig(env="production", admin_api_key="weak", enforce_admin_auth=True)
    except ValueError:
        prod_blocks_weak_key = True

    prod_blocks_disabled_auth = False
    try:
        AppConfig(env="production", admin_api_key="A" * 40, enforce_admin_auth=False)
    except ValueError:
        prod_blocks_disabled_auth = True

    old_env = os.environ.get("ALLOWED_ORIGINS")
    try:
        os.environ.pop("ALLOWED_ORIGINS", None)
        prod_cfg = AppConfig(env="production", admin_api_key="A" * 40, enforce_admin_auth=True)
        prod_denies_wildcard_cors = (prod_cfg.allowed_origins == [])
    finally:
        if old_env is not None:
            os.environ["ALLOWED_ORIGINS"] = old_env

    return {
        "pii_scrubbing_verified": pii_scrubbed,
        "prod_rejects_weak_admin_key": prod_blocks_weak_key,
        "prod_rejects_disabled_auth": prod_blocks_disabled_auth,
        "prod_denies_wildcard_cors": prod_denies_wildcard_cors,
        "status": "PASS" if (pii_scrubbed and prod_blocks_weak_key and prod_blocks_disabled_auth and prod_denies_wildcard_cors) else "FAIL",
    }


def audit_api_security_controls() -> Dict[str, Any]:
    """Tests API input limits, auth controls, proxy spoofing resistance, CORS, and error hygiene."""
    import tempfile
    from fastapi.testclient import TestClient

    tmp_tel = str(Path(tempfile.mkdtemp(prefix="nexus_sec_audit_")) / "telemetry.jsonl")
    os.environ.setdefault("NEXUS_ENV", "test")
    os.environ.setdefault("NEXUS_ADMIN_KEY", "security-audit-test-admin-key-min-32-chars")
    os.environ.setdefault("NEXUS_TELEMETRY_LOG_FILE", tmp_tel)

    import api.main as api_main
    from api.middleware import resolve_client_ip

    with TestClient(api_main.app) as client:
        r_oversized = client.post("/predict", json={"ticket": "A" * 5000})
        oversized_rejected = r_oversized.status_code == 422

        r_empty = client.post("/predict", json={"ticket": ""})
        empty_rejected = r_empty.status_code == 422

        r_malformed = client.post("/predict", data="invalid json {", headers={"Content-Type": "application/json"})
        malformed_rejected = r_malformed.status_code == 422

        r_unauth = client.post("/model/rollback?target_version=nexus-qlora-v1")
        r_forbid = client.post("/model/rollback?target_version=nexus-qlora-v1", headers={"Authorization": "Bearer wrong-token-123"})
        auth_enforced = (r_unauth.status_code == 401 and r_forbid.status_code == 403)

        error_hygiene_ok = ("Traceback" not in r_oversized.text) and (str(PROJECT_ROOT) not in r_oversized.text)

        r_health = client.get("/health")
        h_str = json.dumps(r_health.json()) if r_health.status_code == 200 else ""
        health_clean = (r_health.status_code == 200) and not any(k in h_str.lower() for k in ["admin_api_key", "secret_key", "password"])

        r_artifacts = client.get("/artifacts/security_audit_report.json")
        artifacts_removed = r_artifacts.status_code == 404

        r_heval_unauth = client.post(
            "/human-eval",
            json={"ticket_id": "t1", "text": "test", "predicted": {}, "human_judgment": "Correct"},
        )
        human_eval_auth_enforced = r_heval_unauth.status_code == 401

    # Verify untrusted peer cannot spoof X-Forwarded-For to bypass rate limiter
    class _Peer:
        def __init__(self, host): self.host = host

    class _Req:
        def __init__(self, host, xff):
            self.client = _Peer(host)
            self.headers = {"X-Forwarded-For": xff}

    spoofed_ip_ignored = resolve_client_ip(_Req("203.0.113.55", "198.51.100.1"), ["127.0.0.1"]) == "203.0.113.55"
    trusted_ip_honored = resolve_client_ip(_Req("10.0.0.2", "198.51.100.1, 10.0.0.2"), ["10.0.0.2"]) == "198.51.100.1"

    controls_pass = all([
        oversized_rejected,
        empty_rejected,
        malformed_rejected,
        auth_enforced,
        error_hygiene_ok,
        health_clean,
        artifacts_removed,
        human_eval_auth_enforced,
        spoofed_ip_ignored,
        trusted_ip_honored,
    ])
    return {
        "oversized_rejected_422": oversized_rejected,
        "empty_rejected_422": empty_rejected,
        "malformed_rejected_422": malformed_rejected,
        "admin_auth_401_403_enforced": auth_enforced,
        "error_messages_sanitized": error_hygiene_ok,
        "health_endpoint_safe": health_clean,
        "artifacts_mount_removed_404": artifacts_removed,
        "human_eval_admin_auth_enforced": human_eval_auth_enforced,
        "untrusted_xff_spoof_blocked": spoofed_ip_ignored,
        "trusted_proxy_xff_honored": trusted_ip_honored,
        "status": "PASS" if controls_pass else "FAIL",
    }


# Explicit denylist preventing accidental persistence/logging of sensitive field names.
_DENIED_REPORT_KEYS = frozenset({
    "secret",
    "secret_value",
    "matched_value",
    "raw_value",
    "credential",
    "token_value",
    "api_key",
    "password",
    "private_key",
    "access_token",
    "bearer",
})


def _safe_rel_path(rel_path: str) -> str:
    """Return a normalized, bounded relative path free of control characters."""
    cleaned = "".join(ch if ch.isprintable() and ch not in "\r\n\t" else " " for ch in str(rel_path))
    return cleaned.strip()[:240]


def _serialize_finding_metadata(entry: Dict[str, Any], *, allow_reason: bool = False) -> Dict[str, str]:
    """Allowlist serializer for static pattern scan findings (never stores matched text)."""
    row: Dict[str, str] = {
        "file": _safe_rel_path(str(entry.get("file", ""))),
        "pattern_type": str(entry.get("pattern_type", "UNKNOWN"))[:80],
    }
    if allow_reason:
        row["reason"] = str(entry.get("reason", ""))[:80]
    return row


def _assert_no_denied_keys(payload: Any) -> None:
    """Fail closed if a report payload ever attempts to serialize a sensitive field name."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k).lower() in _DENIED_REPORT_KEYS:
                raise ValueError(f"Disallowed sensitive field key in security report: {k}")
            _assert_no_denied_keys(v)
    elif isinstance(payload, list):
        for item in payload:
            _assert_no_denied_keys(item)


def _assert_no_pattern_values(payload: Any) -> None:
    """Fail closed if any serialized report value matches a raw secret/key pattern."""
    if isinstance(payload, str):
        for pattern, p_name in SECRET_PATTERNS:
            if re.search(pattern, payload):
                raise ValueError(f"Disallowed raw credential pattern detected in report output: {p_name}")
    elif isinstance(payload, dict):
        for v in payload.values():
            _assert_no_pattern_values(v)
    elif isinstance(payload, list):
        for item in payload:
            _assert_no_pattern_values(item)


def _build_safe_audit_report(
    pattern_res: Dict[str, Any],
    env_res: Dict[str, Any],
    cfg_pii_res: Dict[str, Any],
    api_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Construct the versioned audit report exclusively from allowlisted non-sensitive fields."""
    safe_findings = [
        _serialize_finding_metadata(item)
        for item in (pattern_res.get("findings") or [])
        if isinstance(item, dict)
    ]
    safe_allowlisted = [
        _serialize_finding_metadata(item, allow_reason=True)
        for item in (pattern_res.get("allowlisted_test_fixture_hits") or [])
        if isinstance(item, dict)
    ]
    audits = {
        "secrets_scan": {
            "status": "PASS" if len(safe_findings) == 0 else "FAIL",
            "findings_count": len(safe_findings),
            "findings": safe_findings,
            "allowlisted_test_fixture_hits_count": len(safe_allowlisted),
            "allowlisted_test_fixture_hits": safe_allowlisted,
        },
        "environment_and_gitignore": {
            "is_env_in_gitignore": bool(env_res.get("is_env_in_gitignore", False)),
            "does_real_env_exist": bool(env_res.get("does_real_env_exist", False)),
            "env_example_has_zero_secrets": bool(env_res.get("env_example_has_zero_secrets", False)),
            "status": "PASS" if env_res.get("status") == "PASS" else "FAIL",
        },
        "pii_and_config_guards": {
            "pii_scrubbing_verified": bool(cfg_pii_res.get("pii_scrubbing_verified", False)),
            "prod_rejects_weak_admin_key": bool(cfg_pii_res.get("prod_rejects_weak_admin_key", False)),
            "prod_rejects_disabled_auth": bool(cfg_pii_res.get("prod_rejects_disabled_auth", False)),
            "prod_denies_wildcard_cors": bool(cfg_pii_res.get("prod_denies_wildcard_cors", False)),
            "status": "PASS" if cfg_pii_res.get("status") == "PASS" else "FAIL",
        },
        "api_security_controls": {
            "oversized_rejected_422": bool(api_res.get("oversized_rejected_422", False)),
            "empty_rejected_422": bool(api_res.get("empty_rejected_422", False)),
            "malformed_rejected_422": bool(api_res.get("malformed_rejected_422", False)),
            "admin_auth_401_403_enforced": bool(api_res.get("admin_auth_401_403_enforced", False)),
            "error_messages_sanitized": bool(api_res.get("error_messages_sanitized", False)),
            "health_endpoint_safe": bool(api_res.get("health_endpoint_safe", False)),
            "artifacts_mount_removed_404": bool(api_res.get("artifacts_mount_removed_404", False)),
            "human_eval_admin_auth_enforced": bool(api_res.get("human_eval_admin_auth_enforced", False)),
            "untrusted_xff_spoof_blocked": bool(api_res.get("untrusted_xff_spoof_blocked", False)),
            "trusted_proxy_xff_honored": bool(api_res.get("trusted_proxy_xff_honored", False)),
            "status": "PASS" if api_res.get("status") == "PASS" else "FAIL",
        },
    }
    overall = "PASS" if all(section["status"] == "PASS" for section in audits.values()) else "FAIL"
    report: Dict[str, Any] = {
        "schema_version": "nexus_security_audit_report_v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "overall_security_status": overall,
        "audits": audits,
        "residual_risks": [
            "Production fail-closes ALLOWED_ORIGINS=[] when unset; local dev/test defaults to '*' for dashboard development convenience.",
            "HTTP 429 rate limiting falls back per-worker if Redis is unavailable unless NEXUS_RATE_LIMIT_FAILURE_MODE='strict_reject' and Redis 7+ is reachable.",
            "Medium-severity Bandit advisories (such as dev host 0.0.0.0 B104) are archived in CI artifacts (bandit-medium-report.json); High severity findings remain 0 and hard-fail CI.",
        ],
    }
    _assert_no_denied_keys(report)
    _assert_no_pattern_values(report)
    return report


def write_and_summarize_audit_report(
    report: Dict[str, Any],
    out_file: Path,
) -> str:
    """Persist validated allowlisted report JSON and return a safe non-sensitive stdout summary."""
    _assert_no_denied_keys(report)
    _assert_no_pattern_values(report)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    audits = report.get("audits") or {}
    lines = [
        f"Overall Security Status: {report.get('overall_security_status', 'FAIL')}",
        f"  pattern_scan_status={audits.get('secrets_scan', {}).get('status', 'FAIL')} "
        f"findings={int(audits.get('secrets_scan', {}).get('findings_count', 0))} "
        f"allowlisted_fixtures={int(audits.get('secrets_scan', {}).get('allowlisted_test_fixture_hits_count', 0))}",
        f"  environment_and_gitignore={audits.get('environment_and_gitignore', {}).get('status', 'FAIL')}",
        f"  pii_and_config_guards={audits.get('pii_and_config_guards', {}).get('status', 'FAIL')}",
        f"  api_security_controls={audits.get('api_security_controls', {}).get('status', 'FAIL')}",
    ]
    return "\n".join(lines)


def main():
    pattern_res = audit_git_tracked_secrets()
    env_res = audit_env_and_gitignore()
    cfg_pii_res = audit_pii_and_prod_config_guards()
    api_res = audit_api_security_controls()

    report = _build_safe_audit_report(pattern_res, env_res, cfg_pii_res, api_res)
    out_file = PROJECT_ROOT / "experiments/artifacts/security_audit_report.json"
    print(write_and_summarize_audit_report(report, out_file))
    if report["overall_security_status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
