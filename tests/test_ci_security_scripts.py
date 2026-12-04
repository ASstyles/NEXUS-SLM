"""Unit tests for Docker security inspection & Trivy policy gate scripts."""

import json
import zipfile
from pathlib import Path

import pytest

from scripts.ci.diagnose_trivy_python_inventory import diagnose_report
from scripts.ci.evaluate_trivy_report import _resolve_pkg_details, evaluate_report
from scripts.ci.verify_docker_image import (
    _inspect_importlib_metadata,
    _parse_dist_version,
    _scan_packaging_artifacts,
    _validate_packaging_state,
    verify_builder_venv,
)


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


def _make_clean_venv(root: Path) -> Path:
    venv = root / "opt/venv"
    sp = venv / "lib/python3.11/site-packages"
    sp.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/local/bin\ninclude-system-site-packages = false\n", encoding="utf-8")

    st_dist = sp / "setuptools-84.2.1.dist-info"
    st_dist.mkdir()
    (st_dist / "METADATA").write_text("Metadata-Version: 2.1\nName: setuptools\nVersion: 84.2.1\n", encoding="utf-8")

    vend_whl = sp / "setuptools/_vendor/wheel-0.46.3.dist-info"
    vend_whl.mkdir(parents=True)
    (vend_whl / "METADATA").write_text("Metadata-Version: 2.1\nName: wheel\nVersion: 0.46.3\n", encoding="utf-8")

    # Benign Rust crate SBOM inside pydantic_core should be parsed cleanly without false alarms
    pc_sbom_dir = sp / "pydantic_core-2.50.5.dist-info/sboms"
    pc_sbom_dir.mkdir(parents=True)
    (sp / "pydantic_core-2.50.5.dist-info/METADATA").write_text(
        "Metadata-Version: 2.1\nName: pydantic-core\nVersion: 2.50.5\n", encoding="utf-8"
    )
    (pc_sbom_dir / "pydantic_core.cyclonedx.json").write_text(
        json.dumps(
            {
                "bomFormat": "CycloneDX",
                "specVersion": "1.4",
                "components": [{"name": "pyo3", "version": "0.24.0", "purl": "pkg:cargo/pyo3@0.24.0"}],
            }
        ),
        encoding="utf-8",
    )
    return venv


def test_builder_venv_verification_passes_clean_and_rejects_bom_pip_and_duplicates(tmp_path: Path):
    venv = _make_clean_venv(tmp_path)
    clean_rep = verify_builder_venv(venv)
    assert clean_rep["status"] == "PASS", clean_rep["errors"]
    assert len(clean_rep["importlib_setuptools"]) == 1
    assert clean_rep["importlib_setuptools"][0]["version"] == "84.2.1"

    # Inject pip/_vendor/bom.cdx.json referencing setuptools@70.3.0 (exact Run #81 root cause)
    sp = venv / "lib/python3.11/site-packages"
    pip_vendor = sp / "pip/_vendor"
    pip_vendor.mkdir(parents=True)
    (pip_vendor / "bom.cdx.json").write_text(
        json.dumps(
            {
                "bomFormat": "CycloneDX",
                "specVersion": "1.4",
                "components": [
                    {"name": "setuptools", "version": "70.3.0", "purl": "pkg:pypi/setuptools@70.3.0"}
                ],
            }
        ),
        encoding="utf-8",
    )
    bom_rep = verify_builder_venv(venv)
    assert bom_rep["status"] == "FAIL"
    assert any("70.3.0" in e for e in bom_rep["errors"])
    assert any("pip" in e.lower() for e in bom_rep["errors"])


def test_builder_venv_verification_rejects_ensurepip_archives_and_bad_metadata(tmp_path: Path):
    venv = _make_clean_venv(tmp_path)
    sp = venv / "lib/python3.11/site-packages"

    # Unaccounted-for setuptools wheel archive + ensurepip + corrupted metadata
    (sp / "ensurepip").mkdir()
    with zipfile.ZipFile(sp / "setuptools-70.3.0-py3-none-any.whl", "w") as zf:
        zf.writestr("setuptools-70.3.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: setuptools\nVersion: 70.3.0\n")
    (sp / "setuptools-78.1.0.dist-info").mkdir()
    (sp / "setuptools-78.1.0.dist-info/METADATA").write_text("CORRUPT", encoding="utf-8")

    bad_rep = verify_builder_venv(venv)
    assert bad_rep["status"] == "FAIL"
    joined = "\n".join(bad_rep["errors"])
    assert "ensurepip" in joined
    assert "70.3.0" in joined
    assert "Metadata" in joined


def test_trivy_setuptools_diagnostic_classifies_ghost_sbom_and_passes_clean_report(tmp_path: Path, capsys):
    bad_rep = tmp_path / "trivy-bad.json"
    bad_rep.write_text(
        json.dumps(
            {
                "Metadata": {
                    "DiffIDs": ["sha256:base111", "sha256:venv222"],
                    "ImageConfig": {
                        "history": [
                            {"created_by": "# debian.sh trixie"},
                            {"created_by": "COPY /opt/venv /opt/venv # buildkit"},
                        ]
                    },
                },
                "Results": [
                    {
                        "Target": "Python",
                        "Type": "python-pkg",
                        "Packages": [
                            {
                                "ID": "setuptools@70.3.0",
                                "Name": "setuptools",
                                "Version": "70.3.0",
                                "Identifier": {"PURL": "pkg:pypi/setuptools@70.3.0"},
                                "Layer": {"Digest": "sha256:comp222", "DiffID": "sha256:venv222"},
                                "AnalyzedBy": "sbom",
                            },
                            {
                                "Name": "setuptools",
                                "Version": "84.2.1",
                                "FilePath": "opt/venv/lib/python3.11/site-packages/setuptools-84.2.1.dist-info/METADATA",
                                "Identifier": {"PURL": "pkg:pypi/setuptools@84.2.1"},
                                "Layer": {"Digest": "sha256:comp222", "DiffID": "sha256:venv222"},
                                "AnalyzedBy": "python-pkg",
                            },
                        ],
                        "Vulnerabilities": [
                            {
                                "VulnerabilityID": "CVE-2025-47273",
                                "PkgID": "setuptools@70.3.0",
                                "PkgName": "setuptools",
                                "InstalledVersion": "70.3.0",
                                "FixedVersion": "78.1.1",
                                "Severity": "HIGH",
                                "Status": "fixed",
                                "Layer": {"Digest": "sha256:comp222", "DiffID": "sha256:venv222"},
                                "DataSource": {"ID": "ghsa", "Name": "GitHub Security Advisory pip"},
                                "PkgIdentifier": {"PURL": "pkg:pypi/setuptools@70.3.0"},
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert diagnose_report(bad_rep, scope="runtime") == 1
    out = capsys.readouterr().out
    assert "embedded_sbom_record" in out
    assert "copied_builder_venv" in out
    assert "CVE-2025-47273" in out

    good_rep = tmp_path / "trivy-good.json"
    good_rep.write_text(
        json.dumps(
            {
                "Metadata": {
                    "DiffIDs": ["sha256:base111", "sha256:venv222"],
                    "ImageConfig": {
                        "history": [
                            {"created_by": "# debian.sh trixie"},
                            {"created_by": "COPY /opt/venv /opt/venv # buildkit"},
                        ]
                    },
                },
                "Results": [
                    {
                        "Target": "Python",
                        "Type": "python-pkg",
                        "Packages": [
                            {
                                "Name": "setuptools",
                                "Version": "84.2.1",
                                "FilePath": "opt/venv/lib/python3.11/site-packages/setuptools-84.2.1.dist-info/METADATA",
                                "Identifier": {"PURL": "pkg:pypi/setuptools@84.2.1"},
                                "Layer": {"Digest": "sha256:comp222", "DiffID": "sha256:venv222"},
                                "AnalyzedBy": "python-pkg",
                            }
                        ],
                        "Vulnerabilities": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert diagnose_report(good_rep, scope="runtime") == 0
    out_good = capsys.readouterr().out
    assert "real_installed_distribution" in out_good
    assert "TRIVY DIAGNOSTIC PASSED" in out_good


def test_runtime_validation_ignores_setuptools_vendored_wheel_even_when_vendor_on_sys_path(tmp_path: Path):
    venv = _make_clean_venv(tmp_path)
    sp = venv / "lib/python3.11/site-packages"
    vendor_sp = sp / "setuptools/_vendor"
    artifacts = _scan_packaging_artifacts([tmp_path])
    meta_info = _inspect_importlib_metadata(site_packages=[sp, vendor_sp])
    errors = _validate_packaging_state(artifacts, meta_info, expected_root=venv, require_setuptools=True)
    assert errors == []

    # Standalone wheel directly in site-packages MUST still fail
    standalone_whl = sp / "wheel-0.48.0.dist-info"
    standalone_whl.mkdir()
    (standalone_whl / "METADATA").write_text("Metadata-Version: 2.1\nName: wheel\nVersion: 0.48.0\n", encoding="utf-8")
    artifacts_bad = _scan_packaging_artifacts([tmp_path])
    meta_bad = _inspect_importlib_metadata(site_packages=[sp, vendor_sp])
    errors_bad = _validate_packaging_state(artifacts_bad, meta_bad, expected_root=venv, require_setuptools=True)
    assert any("wheel" in e.lower() for e in errors_bad)
