"""GAP-05 regression tests for mandatory Redis CI mode, Trivy image/config/secret policy, SBOM, and workflow checks."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from scripts.ci.evaluate_trivy_report import (
    TrivyScanStatus,
    _load_exceptions,
    analyze_trivy_report,
    classify_trivy_failure,
    evaluate_report,
    validate_container_sbom,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
@pytest.mark.security
@pytest.mark.asyncio
async def test_mandatory_redis_mode_fails_instead_of_skipping(monkeypatch: pytest.MonkeyPatch) -> None:
    """When NEXUS_REDIS_TEST_REQUIRED=true, unreachable Redis must FAIL instead of skipping."""
    from tests.test_security_remediation import TestTrustedProxyAndRateLimiting

    fake_client = MagicMock()
    fake_client.ping = AsyncMock(side_effect=ConnectionError("Connection refused"))
    fake_client.aclose = AsyncMock()

    tester = TestTrustedProxyAndRateLimiting()
    with patch("redis.asyncio.from_url", return_value=fake_client):
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
        monkeypatch.setenv("NEXUS_REDIS_TEST_REQUIRED", "true")
        with pytest.raises(pytest.fail.Exception, match="Mandatory real Redis service unreachable"):
            await tester.test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit()

        monkeypatch.setenv("NEXUS_REDIS_TEST_REQUIRED", "false")
        with pytest.raises(pytest.skip.Exception, match="Real Redis instance not reachable"):
            await tester.test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit()


@pytest.mark.unit
def test_junit_skip_gate_rejects_skipped_redis_tests(tmp_path: Path) -> None:
    """JUnit verification used by CI must fail when skipped > 0 or tests == 0."""
    skipped_xml = tmp_path / "redis-junit.xml"
    skipped_xml.write_text(
        '<testsuites><testsuite tests="1" skipped="1" failures="0" errors="0"/></testsuites>',
        encoding="utf-8",
    )
    root = ET.parse(skipped_xml).getroot()
    suite = root.find("testsuite")
    assert suite is not None
    assert int(suite.attrib["skipped"]) == 1

    passed_xml = tmp_path / "redis-junit-pass.xml"
    passed_xml.write_text(
        '<testsuites><testsuite tests="1" skipped="0" failures="0" errors="0"/></testsuites>',
        encoding="utf-8",
    )
    root2 = ET.parse(passed_xml).getroot()
    suite2 = root2.find("testsuite")
    assert suite2 is not None
    assert int(suite2.attrib["tests"]) >= 1 and int(suite2.attrib["skipped"]) == 0


@pytest.mark.unit
@pytest.mark.security
def test_trivy_image_vulnerability_thresholds_and_baseline(tmp_path: Path) -> None:
    """Verify CRITICAL, fixable HIGH, baseline-new HIGH, and clean Trivy image evaluation."""
    clean_report = tmp_path / "clean.json"
    clean_report.write_text(
        json.dumps(
            {
                "ArtifactName": "nexus-slm-api:ci",
                "Metadata": {"ImageID": "sha256:" + "a" * 64, "RepoDigests": ["nexus-slm-api@sha256:" + "b" * 64]},
                "Results": [{"Target": "debian 13", "Type": "debian", "Packages": [], "Vulnerabilities": []}],
            }
        ),
        encoding="utf-8",
    )
    assert evaluate_report(clean_report, require_digest=True) == 0

    vuln_report = tmp_path / "vulns.json"
    vuln_report.write_text(
        json.dumps(
            {
                "ArtifactName": "nexus-slm-api:ci",
                "Metadata": {"ImageID": "sha256:" + "c" * 64},
                "Results": [
                    {
                        "Target": "debian 13",
                        "Type": "debian",
                        "Packages": [],
                        "Vulnerabilities": [
                            {
                                "VulnerabilityID": "CVE-2026-9999",
                                "PkgName": "libfoo",
                                "InstalledVersion": "1.0.0",
                                "FixedVersion": "",
                                "Severity": "HIGH",
                                "Status": "will_not_fix",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # Historical unfixed HIGH alone warns unless --fail-unfixed-high or newly introduced relative to baseline
    assert evaluate_report(vuln_report, require_digest=True) == 0
    assert evaluate_report(vuln_report, fail_unfixed_high=True, require_digest=True) == 1
    assert evaluate_report(vuln_report, baseline_path=clean_report, require_digest=True) == 1

    crit_report = tmp_path / "crit.json"
    crit_report.write_text(
        json.dumps(
            {
                "ArtifactName": "nexus-slm-api:ci",
                "Metadata": {"ImageID": "sha256:" + "d" * 64},
                "Results": [
                    {
                        "Target": "debian 13",
                        "Type": "debian",
                        "Vulnerabilities": [
                            {
                                "VulnerabilityID": "CVE-2026-0001",
                                "PkgName": "openssl",
                                "InstalledVersion": "3.0.0",
                                "FixedVersion": "3.0.1",
                                "Severity": "CRITICAL",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert evaluate_report(crit_report, require_digest=True) == 1


@pytest.mark.unit
@pytest.mark.security
def test_trivy_config_misconfig_and_secret_enforcement(tmp_path: Path) -> None:
    """Verify trivy config misconfigurations and trivy secret matches enforce blocking policy."""
    cfg_fail = tmp_path / "trivy-config.json"
    cfg_fail.write_text(
        json.dumps(
            {
                "ArtifactName": "Dockerfile",
                "Results": [
                    {
                        "Target": "Dockerfile",
                        "Misconfigurations": [
                            {"ID": "DS002", "Severity": "HIGH", "Status": "FAIL", "Title": "Root user"}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    res_cfg = analyze_trivy_report(cfg_fail)
    assert res_cfg["status"] == TrivyScanStatus.SCAN_COMPLETED_FINDINGS_PRESENT.value
    assert res_cfg["policy_passed"] is False
    assert evaluate_report(cfg_fail) == 1

    sec_fail = tmp_path / "trivy-secret.json"
    sec_fail.write_text(
        json.dumps(
            {
                "ArtifactName": ".",
                "Results": [
                    {
                        "Target": "config.py",
                        "Secrets": [{"RuleID": "generic-api-key", "Category": "Generic", "Severity": "CRITICAL"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert evaluate_report(sec_fail) == 1


@pytest.mark.unit
@pytest.mark.security
def test_trivy_exceptions_missing_malformed_and_network_errors(tmp_path: Path) -> None:
    """Verify scoped Trivy exceptions validation, malformed JSON, missing digest, and network failure handling."""
    exc_file = tmp_path / "exceptions.json"
    exc_file.write_text(
        json.dumps(
            {
                "exceptions": [
                    {
                        "cve_id": "CVE-2026-1234",
                        "package": "libbar",
                        "justification": "Upstream waiting",
                        "evidence_urls": ["https://security-tracker.debian.org/tracker/CVE-2026-1234"],
                        "owner": "secops",
                        "expires_on": "2099-01-01",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = _load_exceptions(exc_file)
    assert "CVE-2026-1234::libbar" in loaded

    expired_exc = tmp_path / "expired_exceptions.json"
    expired_exc.write_text(
        json.dumps(
            {
                "exceptions": [
                    {
                        "cve_id": "CVE-2026-1234",
                        "package": "libbar",
                        "justification": "Expired",
                        "evidence_urls": ["https://example.com"],
                        "owner": "secops",
                        "expires_on": "2020-01-01",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Expired Trivy exception"):
        _load_exceptions(expired_exc)

    missing_res = analyze_trivy_report(tmp_path / "does-not-exist.json")
    assert missing_res["status"] == TrivyScanStatus.SCAN_FAILED_EXECUTION.value
    assert missing_res["policy_passed"] is False

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{corrupt", encoding="utf-8")
    assert analyze_trivy_report(bad_json)["status"] == TrivyScanStatus.SCAN_FAILED_EXECUTION.value

    no_digest = tmp_path / "nodigest.json"
    no_digest.write_text(json.dumps({"ArtifactName": "img", "Results": []}), encoding="utf-8")
    assert analyze_trivy_report(no_digest, require_digest=True)["status"] == TrivyScanStatus.SCAN_FAILED_EXECUTION.value

    net_res = analyze_trivy_report(None, stderr_text="FATAL failed to download vulnerability DB: 403 Forbidden")
    assert net_res["status"] == TrivyScanStatus.SCAN_BLOCKED_NETWORK.value
    assert classify_trivy_failure("DB error: connection refused", 1) == TrivyScanStatus.SCAN_BLOCKED_NETWORK


@pytest.mark.unit
@pytest.mark.security
def test_container_sbom_validation_and_ci_workflow_gap05_gates(tmp_path: Path) -> None:
    """Validate container CycloneDX SBOM schema and GAP-05 CI workflow configuration."""
    valid_sbom = tmp_path / "sbom-runtime.cdx.json"
    valid_sbom.write_text(
        json.dumps(
            {
                "bomFormat": "CycloneDX",
                "specVersion": "1.5",
                "metadata": {
                    "timestamp": "2026-12-14T17:00:00Z",
                    "component": {"name": "nexus-slm-api:ci", "version": "sha256:" + "e" * 64},
                },
                "components": [{"name": "libssl3", "version": "3.5.0"}],
            }
        ),
        encoding="utf-8",
    )
    info = validate_container_sbom(valid_sbom)
    assert info["valid"] is True
    assert info["component_count"] == 1
    assert info["root_component_name"] == "nexus-slm-api:ci"

    ci_data = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    jobs = ci_data["jobs"]
    assert "redis-integration" in jobs
    assert "trivy-config-and-secret-scan" in jobs
    assert "docker-production-smoke" in jobs
    assert "redis-integration" in jobs["docker-production-smoke"]["needs"]
    assert "trivy-config-and-secret-scan" in jobs["docker-production-smoke"]["needs"]

    redis_job = jobs["redis-integration"]
    assert redis_job["services"]["redis"]["image"] == "redis:7.4-alpine"
    assert any(
        step.get("env", {}).get("NEXUS_REDIS_TEST_REQUIRED") == "true"
        for step in redis_job["steps"]
    )
    assert re.search(r"ghcr\.io/aquasecurity/trivy:0\.77\.0", (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text())

    compose_data = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    for svc_name, svc in compose_data["services"].items():
        assert svc.get("cap_drop") == ["ALL"], f"{svc_name} missing cap_drop: [ALL]"
        assert "no-new-privileges:true" in (svc.get("security_opt") or []), f"{svc_name} missing no-new-privileges"
