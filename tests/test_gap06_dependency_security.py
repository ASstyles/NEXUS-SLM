"""GAP-06 regression tests for dependency inventory, policy enforcement, SBOM, and CI hardening."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from packaging.requirements import Requirement

from scripts.ci.check_dependency_sync import (
    _extract_pyproject_core_deps,
    compare_dependency_lists,
    main as check_sync_main,
)
from scripts.ci.evaluate_dependency_audit import (
    ScanStatus,
    _cvss3_base_score,
    _normalize_severity,
    classify_scan_failure,
    evaluate_pip_audit_report,
    parse_pip_audit_json,
    validate_lockfile_against_runtime,
    validate_sbom_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
@pytest.mark.security
def test_dependency_manifests_synchronized() -> None:
    """pyproject.toml and all requirements*.txt delegations must stay synchronized (PEP 508 + markers)."""
    assert check_sync_main() == 0
    deps = _extract_pyproject_core_deps(REPO_ROOT / "pyproject.toml")
    parsed = [Requirement(d) for d in deps]
    # Validate filelock Py 3.10 vs >=3.11 split
    assert any(r.name == "filelock" and r.marker and r.marker.evaluate({"python_version": "3.10"}) and "4.1.0" in str(r.specifier) for r in parsed)
    assert any(r.name == "filelock" and r.marker and r.marker.evaluate({"python_version": "3.11"}) and "4.3.0" in str(r.specifier) for r in parsed)
    # Validate torch Py <3.13 (<2.16.0; torch 2.16.0 requires >=3.11) vs >=3.13 (<2.17.0) split across matrix
    torch_reqs = [r for r in parsed if r.name == "torch"]
    for pv in ("3.10", "3.11", "3.12"):
        matched = [r for r in torch_reqs if r.marker and r.marker.evaluate({"python_version": pv})]
        assert len(matched) == 1
        assert "2.15.0" in matched[0].specifier and "2.16.0" not in matched[0].specifier
    matched_313 = [r for r in torch_reqs if r.marker and r.marker.evaluate({"python_version": "3.13"})]
    assert len(matched_313) == 1
    assert "2.16.0" in matched_313[0].specifier and "2.17.0" not in matched_313[0].specifier
    # PR #57 deferred: starlette 1.7.0 / 1.11.2 both declare httpx<0.29.0,>=0.27.0
    httpx_reqs = [r for r in parsed if r.name == "httpx"]
    assert len(httpx_reqs) == 1
    assert "0.28.1" in httpx_reqs[0].specifier and "0.29.0" not in httpx_reqs[0].specifier

    # Negative check: swapped Python markers (as in PR #63) MUST fail semantic comparison
    ok_swapped, diffs = compare_dependency_lists(
        ["torch>=2.2.0,<2.16.0; python_version < '3.13'", "torch>=2.5.0,<2.17.0; python_version >= '3.13'"],
        ["torch>=2.2.0,<2.17.0; python_version < '3.13'", "torch>=2.5.0,<2.16.0; python_version >= '3.13'"],
    )
    assert not ok_swapped and len(diffs) == 4


@pytest.mark.unit
@pytest.mark.security
def test_lockfile_validation_detects_missing_and_incompatible_pins(tmp_path: Path) -> None:
    """validate_lockfile_against_runtime catches missing deps and httpx/filelock mismatches."""
    # Starlette 1.7.0 / 1.11.2 require httpx<0.29.0,>=0.27.0, so httpx==0.29.0 must remain rejected.
    deps = _extract_pyproject_core_deps(REPO_ROOT / "pyproject.toml")
    bad_lock = tmp_path / "bad-lock.txt"
    bad_lock.write_text(
        "torch==2.15.0\nhttpx==0.29.0\nfilelock==4.2.1\n",
        encoding="utf-8",
    )
    res = validate_lockfile_against_runtime(deps, bad_lock)
    assert res["valid"] is False
    assert "requests" in res["missing_runtime_packages"]
    assert any("httpx==0.29.0" in c for c in res["version_conflicts"])
    assert any("filelock==4.2.1" in c for c in res["version_conflicts"])

    real_lock = REPO_ROOT / "requirements-lock.txt"
    real_res = validate_lockfile_against_runtime(deps, real_lock)
    assert real_res["valid"] is True
    assert real_res["missing_runtime_packages"] == []
    assert real_res["version_conflicts"] == []
    real_text = real_lock.read_text(encoding="utf-8")
    assert "--hash=sha256:" in real_text
    assert "# WARNING:" not in real_text


@pytest.mark.unit
@pytest.mark.security
def test_cvss_normalization_and_policy_thresholds(tmp_path: Path) -> None:
    """Policy engine handles CLEAN, HIGH blocking, MEDIUM non-blocking, and waivers accurately."""
    high_score = _cvss3_base_score("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")
    assert high_score is not None and high_score >= 9.0
    assert _normalize_severity([{"type": "CVSS_V3", "score": "CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:L"}]) == "LOW"

    clean_report = tmp_path / "clean.json"
    clean_report.write_text(json.dumps({"dependencies": [{"name": "requests", "version": "2.32.5", "vulns": []}]}))
    clean_res = evaluate_pip_audit_report(clean_report)
    assert clean_res["status"] == ScanStatus.SCAN_PASSED_NO_FINDINGS.value
    assert clean_res["policy_passed"] is True

    finding_report = tmp_path / "findings.json"
    finding_report.write_text(
        json.dumps(
            {
                "dependencies": [
                    {
                        "name": "example-pkg",
                        "version": "1.0.0",
                        "vulns": [{"id": "CVE-2026-0001", "aliases": [], "fix_versions": ["1.0.1"], "severity": "HIGH"}],
                    },
                    {
                        "name": "other-pkg",
                        "version": "2.0.0",
                        "vulns": [{"id": "CVE-2026-0002", "aliases": [], "fix_versions": ["2.0.1"], "severity": "MEDIUM"}],
                    },
                ]
            }
        )
    )
    blocked = evaluate_pip_audit_report(finding_report)
    assert blocked["status"] == ScanStatus.SCAN_COMPLETED_FINDINGS_PRESENT.value
    assert blocked["policy_passed"] is False
    assert blocked["unwaived_severity_counts"] == {"HIGH": 1, "MEDIUM": 1}

    waiver_file = tmp_path / "waivers.json"
    waiver_file.write_text(
        json.dumps(
            {
                "exceptions": [
                    {
                        "package": "example-pkg",
                        "vuln_id": "CVE-2026-0001",
                        "owner": "sec-team",
                        "reason": "Isolated dev-only extra",
                        "compensating_control": "Never shipped in runtime image",
                        "expires_utc": "2027-01-01T00:00:00Z",
                    }
                ]
            }
        )
    )
    waived_res = evaluate_pip_audit_report(
        finding_report,
        exceptions_path=waiver_file,
        now_utc=datetime(2026, 12, 14, tzinfo=timezone.utc),
    )
    assert waived_res["policy_passed"] is True
    assert waived_res["waived_findings"] == 1

    expired_res = evaluate_pip_audit_report(
        finding_report,
        exceptions_path=waiver_file,
        now_utc=datetime(2028, 1, 1, tzinfo=timezone.utc),
    )
    assert expired_res["policy_passed"] is False


@pytest.mark.unit
@pytest.mark.security
def test_missing_malformed_and_network_blocked_scans_fail_closed(tmp_path: Path) -> None:
    """Missing JSON, invalid JSON, and 403 PyPI errors never report as clean."""
    missing = evaluate_pip_audit_report(tmp_path / "nonexistent.json", scan_returncode=1)
    assert missing["status"] == ScanStatus.SCAN_FAILED_EXECUTION.value
    assert missing["policy_passed"] is False

    blocked = evaluate_pip_audit_report(
        tmp_path / "nonexistent.json",
        stderr_text="requests.exceptions.HTTPError: 403 Client Error: Forbidden for url: https://pypi.org/pypi/foo/json",
        scan_returncode=1,
    )
    assert blocked["status"] == ScanStatus.SCAN_BLOCKED_NETWORK.value
    assert blocked["policy_passed"] is False
    assert classify_scan_failure("ServiceError: ConnectionError", 1) == ScanStatus.SCAN_BLOCKED_NETWORK

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        parse_pip_audit_json(bad_json)
    bad_res = evaluate_pip_audit_report(bad_json, scan_returncode=2)
    assert bad_res["status"] == ScanStatus.SCAN_FAILED_EXECUTION.value
    assert bad_res["policy_passed"] is False


@pytest.mark.unit
@pytest.mark.security
def test_sbom_validation_real_and_negative(tmp_path: Path) -> None:
    """Verify generated CycloneDX SBOM is valid and malformed SBOMs raise errors."""
    sbom_path = REPO_ROOT / "evidence" / "security" / "sbom.cdx.json"
    sbom_info = validate_sbom_json(sbom_path)
    assert sbom_info["valid"] is True
    assert sbom_info["bom_format"] == "CycloneDX"
    assert sbom_info["component_count"] >= 40

    bad_sbom = tmp_path / "bad_sbom.json"
    bad_sbom.write_text(json.dumps({"bomFormat": "SPDX", "components": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_sbom_json(bad_sbom)


@pytest.mark.unit
@pytest.mark.security
def test_ci_workflows_pin_actions_and_enforce_dependency_policy() -> None:
    """CI & CodeQL workflows must pin external actions by 40-char SHA, schedule scans, and avoid silent audit bypasses."""
    sha_ref_re = re.compile(r"@[0-9a-f]{40}$")
    for wf_rel in (".github/workflows/ci.yml", ".github/workflows/codeql.yml"):
        wf_text = (REPO_ROOT / wf_rel).read_text(encoding="utf-8")
        wf_data = yaml.safe_load(wf_text)
        on_cfg = wf_data.get("on") or wf_data.get(True)
        assert "schedule" in on_cfg, f"{wf_rel} missing scheduled security scan trigger"
        perms = wf_data.get("permissions") or next(iter(wf_data.get("jobs", {}).values())).get("permissions", {})
        assert perms.get("contents") == "read"

        for line in wf_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("uses:") or stripped.startswith("- uses:"):
                ref = stripped.split("uses:", 1)[1].strip().split("#")[0].strip().strip('"').strip("'")
                assert sha_ref_re.search(ref), f"Unpinned GitHub Action in {wf_rel}: {ref}"

    ci_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "evaluate_dependency_audit.py" in ci_text
    assert "non-runtime dev tooling" not in ci_text
