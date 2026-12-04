"""Unit tests for Docker security inspection & Trivy policy gate scripts."""

import json
import zipfile
from pathlib import Path

import pytest

from scripts.ci.evaluate_trivy_report import _resolve_pkg_details, evaluate_report
from scripts.ci.verify_docker_image import _parse_dist_version, _scan_packaging_artifacts


def test_trivy_gate_fails_on_fixable_critical_and_high(tmp_path: Path):
    rep = tmp_path / "trivy.json"
    rep.write_text(
        json.dumps(
            {
                "ArtifactName": "nexus-slm-api:ci",
                "Results": [
                    {
                        "Target": "nexus-slm-api:ci (debian 13)",
                        "Type": "debian",
                        "Vulnerabilities": [
                            {
                                "VulnerabilityID": "CVE-2025-7458",
                                "Severity": "CRITICAL",
                                "PkgName": "libsqlite3-0",
                                "InstalledVersion": "3.40.1-2+deb12u2",
                                "FixedVersion": "3.46.1-7+deb13u2",
                                "Status": "affected",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert evaluate_report(rep) == 1

    # Unresolved CRITICAL even without FixedVersion must also block unless validly excepted
    unfixed_crit = tmp_path / "unfixed_crit.json"
    unfixed_crit.write_text(
        json.dumps(
            {
                "ArtifactName": "nexus-slm-api:ci",
                "Results": [
                    {
                        "Target": "debian",
                        "Vulnerabilities": [
                            {
                                "VulnerabilityID": "CVE-2025-9999",
                                "Severity": "CRITICAL",
                                "PkgName": "libexample",
                                "InstalledVersion": "1.0",
                                "Status": "affected",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert evaluate_report(unfixed_crit) == 1

    # Zero CRITICAL/HIGH must pass cleanly
    clean_rep = tmp_path / "clean.json"
    clean_rep.write_text(
        json.dumps(
            {
                "ArtifactName": "nexus-slm-api:ci",
                "Results": [
                    {
                        "Target": "nexus-slm-api:ci (debian 13)",
                        "Type": "debian",
                        "Vulnerabilities": [
                            {
                                "VulnerabilityID": "CVE-2025-0001",
                                "Severity": "LOW",
                                "PkgName": "base-files",
                                "InstalledVersion": "13.8",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert evaluate_report(clean_rep) == 0


def test_trivy_package_location_join():
    pkgs = {
        "setuptools@70.3.0": {
            "ID": "setuptools@70.3.0",
            "Name": "setuptools",
            "Version": "70.3.0",
            "FilePath": "usr/local/lib/python3.11/site-packages/setuptools-70.3.0.dist-info/METADATA",
            "Identifier": {"PURL": "pkg:pypi/setuptools@70.3.0"},
            "Layer": {"DiffID": "sha256:1f275aff93a3abcdef"},
        }
    }
    meta = _resolve_pkg_details({"PkgID": "setuptools@70.3.0"}, pkgs)
    assert meta["pkg_path"].endswith("setuptools-70.3.0.dist-info/METADATA")
    assert meta["purl"] == "pkg:pypi/setuptools@70.3.0"
    assert meta["layer_diff"].startswith("sha256:1f275aff93a3")


def test_trivy_exceptions_reject_expired_and_malformed(tmp_path: Path):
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
                    "evidence_urls": ["https://security-tracker.debian.org/tracker/CVE-2026-9999"],
                    "owner": "secops",
                    "expires_on": "2020-01-01",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Expired Trivy exception"):
        evaluate_report(rep, exceptions_path=exc)

    malformed = tmp_path / "malformed.json"
    malformed.write_text(
        json.dumps([{"cve_id": "CVE-2026-9999", "package": "libfoo", "justification": "test", "owner": "sec", "expires_on": "2099-01-01"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="evidence_urls"):
        evaluate_report(rep, exceptions_path=malformed)


def test_packaging_artifact_scanner_catches_metadata_egg_files_and_archives(tmp_path: Path):
    sp = tmp_path / "opt/venv/lib/python3.11/site-packages"
    sp.mkdir(parents=True)
    dist_sp = sp / "setuptools-84.2.1.dist-info"
    dist_sp.mkdir()
    (dist_sp / "METADATA").write_text("Metadata-Version: 2.1\nName: setuptools\nVersion: 84.2.1\n", encoding="utf-8")
    vend_whl = sp / "setuptools/_vendor/wheel-0.46.3.dist-info"
    vend_whl.mkdir(parents=True)
    (vend_whl / "METADATA").write_text("Metadata-Version: 2.1\nName: wheel\nVersion: 0.46.3\n", encoding="utf-8")

    # Simulate an arbitrary legacy METADATA location, a single .egg-info file, and a .egg ZIP archive
    rogue = tmp_path / "usr/lib/python3/dist-packages/legacy_pkg"
    rogue.mkdir(parents=True)
    (rogue / "PKG-INFO").write_text("Metadata-Version: 2.1\nName: setuptools\nVersion: 70.3.0\n", encoding="utf-8")
    (tmp_path / "usr/lib/python3/dist-packages/setuptools-70.3.0.egg-info").write_text(
        "Metadata-Version: 2.1\nName: setuptools\nVersion: 70.3.0\n",
        encoding="utf-8",
    )
    with zipfile.ZipFile(sp / "legacy_bundle.egg", "w") as zf:
        zf.writestr("EGG-INFO/PKG-INFO", "Metadata-Version: 2.1\nName: setuptools\nVersion: 70.3.0\n")

    found = _scan_packaging_artifacts([tmp_path])
    versions = sorted(item["version"] for item in found["setuptools"])
    assert versions == ["70.3.0", "70.3.0", "70.3.0", "84.2.1"]
    assert len(found["wheel"]) == 1 and found["wheel"][0]["version"] == "0.46.3"
    assert _parse_dist_version("setuptools-65.5.1-py3-none-any.whl", "setuptools") == "65.5.1"
