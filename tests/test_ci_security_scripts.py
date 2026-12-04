"""Unit tests for Docker security inspection & Trivy policy gate scripts."""

import json
from pathlib import Path

import pytest

from scripts.ci.evaluate_trivy_report import evaluate_report
from scripts.ci.verify_docker_image import _parse_dist_version, _scan_packaging_artifacts


def test_trivy_gate_fails_on_fixable_critical_and_high(tmp_path: Path):
    rep = tmp_path / "trivy.json"
    rep.write_text(
        json.dumps(
            {
                "ArtifactName": "nexus-slm-api:ci",
                "Results": [
                    {
                        "Target": "nexus-slm-api:ci (debian 12.11)",
                        "Type": "debian",
                        "Vulnerabilities": [
                            {
                                "VulnerabilityID": "CVE-2026-13221",
                                "Severity": "CRITICAL",
                                "PkgName": "perl-base",
                                "InstalledVersion": "5.36.0-7+deb12u1",
                                "FixedVersion": "5.36.0-7+deb12u4",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert evaluate_report(rep) == 1

    # Zero CRITICAL/HIGH must pass cleanly
    clean_rep = tmp_path / "clean.json"
    clean_rep.write_text(
        json.dumps(
            {
                "ArtifactName": "nexus-slm-api:ci",
                "Results": [
                    {
                        "Target": "nexus-slm-api:ci (debian 12.11)",
                        "Type": "debian",
                        "Vulnerabilities": [
                            {
                                "VulnerabilityID": "CVE-2025-0001",
                                "Severity": "LOW",
                                "PkgName": "base-files",
                                "InstalledVersion": "12.4+deb12u9",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert evaluate_report(clean_rep) == 0


def test_trivy_exceptions_reject_expired(tmp_path: Path):
    rep = tmp_path / "trivy.json"
    rep.write_text(
        json.dumps(
            {
                "ArtifactName": "nexus-slm-api:ci",
                "Results": [
                    {
                        "Target": "debian",
                        "Vulnerabilities": [
                            {
                                "VulnerabilityID": "CVE-2026-9999",
                                "Severity": "HIGH",
                                "PkgName": "libfoo",
                                "InstalledVersion": "1.0",
                                "FixedVersion": "1.1",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    exc = tmp_path / "exceptions.json"
    exc.write_text(
        json.dumps(
            [
                {
                    "cve_id": "CVE-2026-9999",
                    "package": "libfoo",
                    "justification": "Upstream regression pending patch",
                    "owner": "secops",
                    "expires_on": "2020-01-01",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Expired Trivy exception"):
        evaluate_report(rep, exceptions_path=exc)


def test_packaging_artifact_scanner_and_version_parser(tmp_path: Path):
    sp = tmp_path / "site-packages"
    sp.mkdir(parents=True)
    (sp / "setuptools-84.2.1.dist-info").mkdir()
    (sp / "wheel-0.45.1.dist-info").mkdir()

    found = _scan_packaging_artifacts([tmp_path])
    assert len(found["setuptools"]) == 1
    assert found["setuptools"][0]["version"] == "84.2.1"
    assert len(found["wheel"]) == 1
    assert _parse_dist_version("setuptools-65.5.1-py3-none-any.whl", "setuptools") == "65.5.1"
