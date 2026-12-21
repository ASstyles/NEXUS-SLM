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

from src.utils.config import AppConfig  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402
from src.utils.security import sanitize_pii  # noqa: E402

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


_PATTERN_LABELS: Dict[str, str] = {
    "High-entropy API Key / Secret": "high_entropy_credential_assignment",
    "OpenAI API Key format": "openai_key_format",
    "GitHub Personal Access Token": "github_pat_format",
    "Private Cryptographic Key": "private_key_header",
}


def _match_is_allowlisted_fixture(candidate: str) -> bool:
    return any(frag in candidate for frag in _ALLOWLISTED_TEST_LITERAL_FRAGMENTS)


def _scan_file_for_pattern_hits(path: Path, rel_path: str) -> tuple[list[Dict[str, str]], list[Dict[str, str]]]:
    """Scan a single text file and emit strictly metadata-only hits (no matched text ever leaves scope)."""
    hits: list[Dict[str, str]] = []
    allowlisted: list[Dict[str, str]] = []
    content = path.read_text(encoding="utf-8", errors="ignore")
    for pattern, p_name in SECRET_PATTERNS:
        for m in re.finditer(pattern, content):
            if _match_is_allowlisted_fixture(m.group(0)):
                allowlisted.append({
                    "file": rel_path,
                    "pattern_type": p_name,
                    "reason": "explicit_non_prod_test_fixture",
                })
            else:
                hits.append({
                    "file": rel_path,
                    "pattern_type": p_name,
                })
    return hits, allowlisted


def audit_git_tracked_secrets() -> Dict[str, Any]:
    """Scans source, config, and artifact text files for accidental credential commits."""
    findings: list[Dict[str, str]] = []
    allowlisted_fixture_hits: list[Dict[str, str]] = []
    scan_exts = {".py", ".json", ".yml", ".yaml", ".toml", ".env", ".txt", ".md"}
    skip_dirs = {".git", ".venv", ".venv-gpu", "node_modules", "__pycache__", ".pytest_cache", ".next", "scratch"}
    for root, dirs, files in os.walk(PROJECT_ROOT):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for f in files:
            p = Path(root) / f
            if p.suffix in scan_exts and p.name != ".env.example":
                try:
                    rel = _safe_rel_path(str(p.relative_to(PROJECT_ROOT)))
                    file_hits, file_allowlisted = _scan_file_for_pattern_hits(p, rel)
                    findings.extend(file_hits)
                    allowlisted_fixture_hits.extend(file_allowlisted)
                except OSError:
                    continue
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


def _canonical_rule_label(raw_label: Any) -> str:
    """Map rule labels through a closed allowlist so untrusted strings never enter reports."""
    s = str(raw_label or "")
    if s in _PATTERN_LABELS:
        return s
    if s in _PATTERN_LABELS.values():
        return s
    return "UNKNOWN"


def _serialize_finding_metadata(entry: Dict[str, Any], *, allow_reason: bool = False) -> Dict[str, str]:
    """Allowlist serializer for static pattern scan findings (never stores matched text)."""
    row: Dict[str, str] = {
        "file": _safe_rel_path(str(entry.get("file", ""))),
        "pattern_type": _canonical_rule_label(entry.get("pattern_type", "UNKNOWN")),
    }
    if allow_reason:
        raw_reason = str(entry.get("reason", ""))
        row["reason"] = "explicit_non_prod_test_fixture" if raw_reason == "explicit_non_prod_test_fixture" else "allowlisted"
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


def _format_status_flag(is_pass: bool) -> str:
    return "PASS" if bool(is_pass) else "FAIL"


def _clone_audit_metrics_for_output(report: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild an output dictionary exclusively from validated non-sensitive primitives."""
    _assert_no_denied_keys(report)
    _assert_no_pattern_values(report)
    audits = report.get("audits") or {}
    scan_sec = audits.get("secrets_scan") or {}
    env_sec = audits.get("environment_and_gitignore") or {}
    pii_sec = audits.get("pii_and_config_guards") or {}
    api_sec = audits.get("api_security_controls") or {}

    out_findings = [_serialize_finding_metadata(item) for item in (scan_sec.get("findings") or []) if isinstance(item, dict)]
    out_allow = [
        _serialize_finding_metadata(item, allow_reason=True)
        for item in (scan_sec.get("allowlisted_test_fixture_hits") or [])
        if isinstance(item, dict)
    ]
    out_obj: Dict[str, Any] = {
        "schema_version": "nexus_security_audit_report_v2",
        "timestamp_utc": str(report.get("timestamp_utc", datetime.now(timezone.utc).isoformat()))[:40],
        "overall_security_status": _format_status_flag(report.get("overall_security_status") == "PASS"),
        "audits": {
            "secrets_scan": {
                "status": _format_status_flag(scan_sec.get("status") == "PASS"),
                "findings_count": int(len(out_findings)),
                "findings": out_findings,
                "allowlisted_test_fixture_hits_count": int(len(out_allow)),
                "allowlisted_test_fixture_hits": out_allow,
            },
            "environment_and_gitignore": {
                "is_env_in_gitignore": bool(env_sec.get("is_env_in_gitignore", False)),
                "does_real_env_exist": bool(env_sec.get("does_real_env_exist", False)),
                "env_example_has_zero_secrets": bool(env_sec.get("env_example_has_zero_secrets", False)),
                "status": _format_status_flag(env_sec.get("status") == "PASS"),
            },
            "pii_and_config_guards": {
                "pii_scrubbing_verified": bool(pii_sec.get("pii_scrubbing_verified", False)),
                "prod_rejects_weak_admin_key": bool(pii_sec.get("prod_rejects_weak_admin_key", False)),
                "prod_rejects_disabled_auth": bool(pii_sec.get("prod_rejects_disabled_auth", False)),
                "prod_denies_wildcard_cors": bool(pii_sec.get("prod_denies_wildcard_cors", False)),
                "status": _format_status_flag(pii_sec.get("status") == "PASS"),
            },
            "api_security_controls": {
                "oversized_rejected_422": bool(api_sec.get("oversized_rejected_422", False)),
                "empty_rejected_422": bool(api_sec.get("empty_rejected_422", False)),
                "malformed_rejected_422": bool(api_sec.get("malformed_rejected_422", False)),
                "admin_auth_401_403_enforced": bool(api_sec.get("admin_auth_401_403_enforced", False)),
                "error_messages_sanitized": bool(api_sec.get("error_messages_sanitized", False)),
                "health_endpoint_safe": bool(api_sec.get("health_endpoint_safe", False)),
                "artifacts_mount_removed_404": bool(api_sec.get("artifacts_mount_removed_404", False)),
                "human_eval_admin_auth_enforced": bool(api_sec.get("human_eval_admin_auth_enforced", False)),
                "untrusted_xff_spoof_blocked": bool(api_sec.get("untrusted_xff_spoof_blocked", False)),
                "trusted_proxy_xff_honored": bool(api_sec.get("trusted_proxy_xff_honored", False)),
                "status": _format_status_flag(api_sec.get("status") == "PASS"),
            },
        },
        "residual_risks": [
            "Production fail-closes ALLOWED_ORIGINS=[] when unset; local dev/test defaults to '*' for dashboard development convenience.",
            "HTTP 429 rate limiting falls back per-worker if Redis is unavailable unless NEXUS_RATE_LIMIT_FAILURE_MODE='strict_reject' and Redis 7+ is reachable.",
            "Medium-severity Bandit advisories (such as dev host 0.0.0.0 B104) are archived in CI artifacts (bandit-medium-report.json); High severity findings remain 0 and hard-fail CI.",
        ],
    }
    return out_obj


def write_and_summarize_audit_report(
    report: Dict[str, Any],
    out_file: Path,
) -> str:
    """Persist validated allowlisted report JSON and return a safe non-sensitive stdout summary."""
    sanitized_out = _clone_audit_metrics_for_output(report)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(sanitized_out, indent=2)
    out_file.write_text(serialized, encoding="utf-8")

    sec = sanitized_out["audits"]
    overall_label = _format_status_flag(sanitized_out["overall_security_status"] == "PASS")
    scan_label = _format_status_flag(sec["secrets_scan"]["status"] == "PASS")
    env_label = _format_status_flag(sec["environment_and_gitignore"]["status"] == "PASS")
    pii_label = _format_status_flag(sec["pii_and_config_guards"]["status"] == "PASS")
    api_label = _format_status_flag(sec["api_security_controls"]["status"] == "PASS")
    n_find = int(sec["secrets_scan"]["findings_count"])
    n_allow = int(sec["secrets_scan"]["allowlisted_test_fixture_hits_count"])
    return "\n".join([
        f"Overall Security Status: {overall_label}",
        f"  pattern_scan_status={scan_label} findings={n_find} allowlisted_fixtures={n_allow}",
        f"  environment_and_gitignore={env_label}",
        f"  pii_and_config_guards={pii_label}",
        f"  api_security_controls={api_label}",
    ])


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
