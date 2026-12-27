"""GAP-06 regression tests for dependency inventory, policy enforcement, SBOM, and CI hardening."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from scripts.ci.check_dependency_sync import (
    _extract_pyproject_core_deps,
    _extract_req_lines,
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
    runtime_deps = _extract_req_lines(REPO_ROOT / "requirements-runtime.txt")
    parsed = [Requirement(d) for d in deps]
    runtime_parsed = [Requirement(d) for d in runtime_deps]

    # Validate filelock Py 3.10 vs >=3.11 split
    assert any(
        canonicalize_name(r.name) == "filelock"
        and r.marker
        and r.marker.evaluate({"python_version": "3.10"})
        and r.specifier.contains(Version("4.1.0"))
        for r in parsed
    )
    assert any(
        canonicalize_name(r.name) == "filelock"
        and r.marker
        and r.marker.evaluate({"python_version": "3.11"})
        and r.specifier.contains(Version("4.3.0"))
        and not r.specifier.contains(Version("4.2.1"))
        for r in parsed
    )

    # Validate torch Py <3.13 (<2.16.0; torch 2.16.0 requires >=3.11) vs >=3.13 (<2.17.0) split across matrix
    torch_reqs = [r for r in parsed if canonicalize_name(r.name) == "torch"]
    for pv in ("3.10", "3.11", "3.12"):
        matched = [r for r in torch_reqs if r.marker and r.marker.evaluate({"python_version": pv})]
        assert len(matched) == 1
        assert matched[0].specifier.contains(Version("2.15.0"))
        assert not matched[0].specifier.contains(Version("2.16.0"))
    matched_313 = [r for r in torch_reqs if r.marker and r.marker.evaluate({"python_version": "3.13"})]
    assert len(matched_313) == 1
    assert matched_313[0].specifier.contains(Version("2.16.0"))
    assert not matched_313[0].specifier.contains(Version("2.17.0"))

    # Anchor HTTPX policy dynamically to pyproject.toml and confirm runtime manifest agrees exactly
    httpx_reqs = [r for r in parsed if canonicalize_name(r.name) == "httpx"]
    runtime_httpx_reqs = [r for r in runtime_parsed if canonicalize_name(r.name) == "httpx"]
    assert len(httpx_reqs) == 1 and len(runtime_httpx_reqs) == 1
    assert httpx_reqs[0].specifier == runtime_httpx_reqs[0].specifier
    assert httpx_reqs[0].marker == runtime_httpx_reqs[0].marker
    assert httpx_reqs[0].specifier.contains(Version("0.28.1"))
    assert not httpx_reqs[0].specifier.contains(Version("0.26.9"))

    # PEP 508 semantic equivalence (quotes, whitespace, specifier order, canonicalized package name/extras)
    ok_equiv, equiv_diffs = compare_dependency_lists(
        ["torch>=2.2.0,<2.16.0; python_version < '3.13'", "Uvicorn[standard]>=0.30.0"],
        ["torch<2.16.0,>=2.2.0; python_version<\"3.13\"", "uvicorn[STANDARD]>=0.30.0"],
    )
    assert ok_equiv and equiv_diffs == []

    # Negative checks: swapped markers (PR #63), wrong bounds, missing/extra, and duplicates MUST fail
    ok_swapped, diffs = compare_dependency_lists(
        ["torch>=2.2.0,<2.16.0; python_version < '3.13'", "torch>=2.5.0,<2.17.0; python_version >= '3.13'"],
        ["torch>=2.2.0,<2.17.0; python_version < '3.13'", "torch>=2.5.0,<2.16.0; python_version >= '3.13'"],
    )
    assert not ok_swapped and len(diffs) == 4

    ok_bounds, bound_diffs = compare_dependency_lists(
        ["httpx>=0.27.0,<0.30.0"],
        ["httpx>=0.26.0,<0.30.0"],
    )
    assert not ok_bounds and len(bound_diffs) == 2

    ok_missing, missing_diffs = compare_dependency_lists(
        ["httpx>=0.27.0,<0.30.0", "requests>=2.32.0"],
        ["httpx>=0.27.0,<0.30.0"],
    )
    assert not ok_missing and any("Only in pyproject.toml" in d for d in missing_diffs)

    ok_extra, extra_diffs = compare_dependency_lists(
        ["httpx>=0.27.0,<0.30.0"],
        ["httpx>=0.27.0,<0.30.0", "unexpected-pkg>=1.0.0"],
    )
    assert not ok_extra and any("Only in requirements-runtime.txt" in d for d in extra_diffs)

    ok_dup, dup_diffs = compare_dependency_lists(
        ["httpx>=0.27.0,<0.30.0"],
        ["httpx>=0.27.0,<0.30.0", "httpx>=0.27.0,<0.30.0"],
    )
    assert not ok_dup and any("requirements-runtime.txt" in d for d in dup_diffs)


@pytest.mark.unit
@pytest.mark.security
def test_lockfile_validation_detects_missing_and_incompatible_pins(tmp_path: Path) -> None:
    """validate_lockfile_against_runtime enforces PEP 508/440 bounds, markers, hashes, and manifest freshness."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    deps = _extract_pyproject_core_deps(pyproject_path)
    httpx_spec = next(Requirement(d).specifier for d in deps if canonicalize_name(Requirement(d).name) == "httpx")
    upper_bounds = sorted(Version(s.version) for s in httpx_spec if s.operator in {"<", "<="})
    lower_bounds = sorted(Version(s.version) for s in httpx_spec if s.operator in {">", ">="})
    assert upper_bounds and lower_bounds
    first_incompatible_high = str(upper_bounds[0])
    first_incompatible_low = f"{lower_bounds[0].major}.{max(lower_bounds[0].minor - 1, 0)}.0"

    # Incompatible pins (at upper bound of active httpx policy, below filelock >=3.11 lower bound, missing requests)
    bad_lock = tmp_path / "bad-lock.txt"
    bad_lock.write_text(
        f"torch==2.15.0\nhttpx=={first_incompatible_high}\nfilelock==4.2.1\n",
        encoding="utf-8",
    )
    res = validate_lockfile_against_runtime(deps, bad_lock, require_hashes=True)
    assert res["valid"] is False
    assert "requests" in res["missing_runtime_packages"]
    assert any(f"httpx=={first_incompatible_high}" in c for c in res["version_conflicts"])
    assert any("filelock==4.2.1" in c for c in res["version_conflicts"])
    assert len(res["missing_hashes"]) == 3

    # Missing httpx and below-lower-bound httpx MUST fail
    missing_httpx_lock = tmp_path / "missing-httpx-lock.txt"
    missing_httpx_lock.write_text("requests==2.32.5\n", encoding="utf-8")
    missing_res = validate_lockfile_against_runtime(deps, missing_httpx_lock)
    assert missing_res["valid"] is False
    assert "httpx" in missing_res["missing_runtime_packages"]

    low_httpx_lock = tmp_path / "low-httpx-lock.txt"
    low_httpx_lock.write_text(f"httpx=={first_incompatible_low}\n", encoding="utf-8")
    low_res = validate_lockfile_against_runtime(deps, low_httpx_lock)
    assert any(f"httpx=={first_incompatible_low}" in c for c in low_res["version_conflicts"])

    # Python-specific marker evaluation for torch (<3.13 excludes 2.16.0; >=3.13 allows 2.16.0 and excludes 2.17.0)
    marker_lock = tmp_path / "marker-lock.txt"
    marker_lock.write_text(
        "torch==2.16.0+cpu ; python_version >= \"3.13\"\n"
        "torch==2.15.0+cpu ; python_version < \"3.13\"\n"
        "filelock==4.2.1 ; python_version < \"3.11\"\n"
        "filelock==4.3.0 ; python_version >= \"3.11\"\n"
        "httpx==0.28.1\n",
        encoding="utf-8",
    )
    for pv in ("3.10", "3.11", "3.12", "3.13"):
        mv_res = validate_lockfile_against_runtime(deps, marker_lock, python_version=pv)
        assert mv_res["version_conflicts"] == [], f"Unexpected conflicts for Python {pv}: {mv_res['version_conflicts']}"

    bad_torch_marker_lock = tmp_path / "bad-torch-marker.txt"
    bad_torch_marker_lock.write_text("torch==2.16.0+cpu ; python_version < \"3.13\"\n", encoding="utf-8")
    bad_tm_311 = validate_lockfile_against_runtime(deps, bad_torch_marker_lock, python_version="3.11")
    assert any("torch==2.16.0+cpu" in c for c in bad_tm_311["version_conflicts"])

    bad_torch_high_lock = tmp_path / "bad-torch-high.txt"
    bad_torch_high_lock.write_text("torch==2.17.0+cpu ; python_version >= \"3.13\"\n", encoding="utf-8")
    bad_tm_313 = validate_lockfile_against_runtime(deps, bad_torch_high_lock, python_version="3.13")
    assert any("torch==2.17.0+cpu" in c for c in bad_tm_313["version_conflicts"])

    # Stale lockfile manifest SHA-256 detection
    stale_lock = tmp_path / "stale-lock.txt"
    stale_sha = "0" * 64
    stale_lock.write_text(
        f"# Source-Manifest: pyproject.toml (sha256:{stale_sha})\nhttpx==0.28.1\n",
        encoding="utf-8",
    )
    stale_res = validate_lockfile_against_runtime(deps, stale_lock, pyproject_path=pyproject_path)
    assert stale_res["valid"] is False
    assert stale_res["stale_manifest"] is True
    assert stale_res["manifest_sha256"] == stale_sha
    assert stale_res["expected_manifest_sha256"] == hashlib.sha256(pyproject_path.read_bytes()).hexdigest()

    # Missing SHA-256 hashes and malformed/invalid SHA-256 hashes MUST fail when require_hashes=True
    bad_hash_lock = tmp_path / "bad-hash-lock.txt"
    bad_hash_lock.write_text(
        "httpx==0.28.1 \\\n    --hash=sha256:not-a-valid-hex-digest\n",
        encoding="utf-8",
    )
    bad_hash_res = validate_lockfile_against_runtime(
        [d for d in deps if canonicalize_name(Requirement(d).name) == "httpx"],
        bad_hash_lock,
        require_hashes=True,
    )
    assert bad_hash_res["valid"] is False
    assert "httpx==0.28.1" in bad_hash_res["missing_hashes"]

    # Committed lockfile must be valid, conflict-free, hash-verified, and synchronized with pyproject.toml
    real_lock = REPO_ROOT / "requirements-lock.txt"
    real_res = validate_lockfile_against_runtime(
        deps,
        real_lock,
        pyproject_path=pyproject_path,
        require_hashes=True,
    )
    assert real_res["valid"] is True, real_res
    assert real_res["missing_runtime_packages"] == []
    assert real_res["version_conflicts"] == []
    assert real_res["stale_manifest"] is False
    assert real_res["missing_hashes"] == []
    real_text = real_lock.read_text(encoding="utf-8")
    assert "--hash=sha256:" in real_text
    assert "# WARNING:" not in real_text
    for marker_line in ("<<<<<<<", "=======", ">>>>>>>"):
        assert not any(line.startswith(marker_line) for line in real_text.splitlines()), f"Conflict marker {marker_line} in requirements-lock.txt"


@pytest.mark.unit
@pytest.mark.security
def test_httpx_boundary_policy_matrix(tmp_path: Path) -> None:
    """Validate HTTPX 0.28.1, 0.29.0, and 0.30.0 against both active policy and range contracts."""
    deps = _extract_pyproject_core_deps(REPO_ROOT / "pyproject.toml")
    httpx_req = next(Requirement(d) for d in deps if canonicalize_name(Requirement(d).name) == "httpx")
    other_deps = [d for d in deps if canonicalize_name(Requirement(d).name) != "httpx"]

    # Proposed widened range (>=0.27.0,<0.30.0) accepts 0.28.1 and 0.29.0, rejects 0.30.0
    widened_deps = [*other_deps, "httpx>=0.27.0,<0.30.0"]
    for ver, should_allow in (("0.28.1", True), ("0.29.0", True), ("0.30.0", False)):
        lf = tmp_path / f"httpx-{ver}.txt"
        lf.write_text(f"httpx=={ver}\n", encoding="utf-8")
        res_w = validate_lockfile_against_runtime(widened_deps, lf)
        has_conflict = any(f"httpx=={ver}" in c for c in res_w["version_conflicts"])
        assert has_conflict is (not should_allow)

        # Active policy check matches pyproject.toml's authoritative specifier
        res_active = validate_lockfile_against_runtime([httpx_req.name + str(httpx_req.specifier)], lf)
        expected_ok = httpx_req.specifier.contains(Version(ver), prereleases=True)
        assert res_active["valid"] is expected_ok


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

    # Dependabot must stay enabled across all 5 ecosystems and exclude only the autogenerated
    # requirements-lock.txt (never ignore torch in pyproject.toml / requirements-runtime.txt).
    dep_cfg = yaml.safe_load((REPO_ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))
    updates = dep_cfg.get("updates", [])
    ecosystems = sorted((u.get("package-ecosystem"), u.get("directory")) for u in updates)
    assert ecosystems == [
        ("docker", "/"),
        ("docker", "/dashboard"),
        ("github-actions", "/"),
        ("npm", "/dashboard"),
        ("pip", "/"),
    ]
    pip_entry = next(u for u in updates if u.get("package-ecosystem") == "pip")
    assert pip_entry.get("exclude-paths") == ["requirements-lock.txt"]
    assert not any(i.get("dependency-name") == "torch" for i in (pip_entry.get("ignore") or []))
