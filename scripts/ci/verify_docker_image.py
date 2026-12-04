"""Verify runtime container OS patches, packaging hygiene, pip check, and imports."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

try:
    from packaging.version import Version
except ImportError:  # pragma: no cover - pip always vendors packaging inside the venv
    from pip._vendor.packaging.version import Version  # type: ignore[no-redef]


MIN_DEBIAN_VERSIONS: Dict[str, str] = {
    "perl-base": "5.36.0-7+deb12u4",
    "zlib1g": "1:1.2.13.dfsg-1+deb12u1",
}


def _parse_dist_version(name: str, dist_name: str) -> str:
    m = re.match(rf"^{re.escape(dist_name)}-(.+?)(?:\.dist-info|\.egg-info|-py\d.*|\.whl)$", name, re.I)
    return m.group(1) if m else "unknown"


def _scan_packaging_artifacts(roots: List[Path]) -> Dict[str, List[Dict[str, str]]]:
    found: Dict[str, List[Dict[str, str]]] = {
        "ensurepip": [],
        "setuptools": [],
        "wheel": [],
    }
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            lname = p.name.lower()
            if lname == "ensurepip":
                found["ensurepip"].append({"path": str(p)})
            elif (
                (lname.startswith("setuptools-") and (lname.endswith(".dist-info") or lname.endswith(".egg-info") or lname.endswith(".whl")))
                or (lname.startswith("wheel-") and (lname.endswith(".dist-info") or lname.endswith(".egg-info") or lname.endswith(".whl")))
            ):
                pkg = "setuptools" if lname.startswith("setuptools-") else "wheel"
                found[pkg].append(
                    {
                        "path": str(p),
                        "version": _parse_dist_version(p.name, pkg),
                    }
                )
    return found


def main() -> int:
    errors: List[str] = []

    uid = os.getuid() if hasattr(os, "getuid") else -1
    if uid == 0:
        errors.append("Container executed as root UID 0 instead of unprivileged nexususer.")

    # 1. Debian package version checks
    dpkg_out = subprocess.check_output(
        ["dpkg-query", "-W", "-f=${Package}\t${Version}\n", "perl-base", "openssl", "libssl3", "zlib1g"],
        text=True,
    )
    dpkg_versions: Dict[str, str] = {}
    for line in dpkg_out.splitlines():
        if "\t" in line:
            pkg, ver = line.split("\t", 1)
            dpkg_versions[pkg.strip()] = ver.strip()

    for pkg, min_ver in MIN_DEBIAN_VERSIONS.items():
        actual = dpkg_versions.get(pkg)
        if not actual:
            errors.append(f"Missing expected Debian package record for {pkg}")
            continue
        rc = subprocess.call(["dpkg", "--compare-versions", actual, "ge", min_ver])
        if rc != 0:
            errors.append(f"Vulnerable Debian package {pkg}={actual} (< {min_ver})")

    # 2. Scan both base /usr/local and /opt/venv for packaging distributions / bundled wheels
    artifacts = _scan_packaging_artifacts([Path("/usr/local"), Path("/opt/venv")])
    if artifacts["ensurepip"]:
        errors.append(f"Unpurged ensurepip artifacts detected: {artifacts['ensurepip']}")
    if artifacts["wheel"]:
        errors.append(f"Residual wheel distributions found in runtime image: {artifacts['wheel']}")

    setuptools_hits = artifacts["setuptools"]
    if len(setuptools_hits) != 1:
        errors.append(f"Expected exactly 1 patched setuptools installation in /opt/venv, found {setuptools_hits}")
    else:
        hit = setuptools_hits[0]
        if not hit["path"].startswith("/opt/venv"):
            errors.append(f"setuptools found outside /opt/venv: {hit}")
        try:
            if Version(hit["version"]) < Version("78.1.1"):
                errors.append(f"Vulnerable setuptools version {hit['version']} (< 78.1.1) at {hit['path']}")
        except Exception as exc:
            errors.append(f"Could not parse setuptools version from {hit}: {exc}")

    # 3. Verify pip check inside /opt/venv
    pip_check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    if pip_check.returncode != 0:
        errors.append(f"pip check failed: {pip_check.stdout} {pip_check.stderr}")

    # 4. Verify runtime imports
    os.environ.setdefault("NEXUS_ENV", "test")
    os.environ.setdefault("ADMIN_API_KEY", "ci-container-import-verify-key-32-chars")
    try:
        import api.main  # noqa: F401
        import nexus.cli  # noqa: F401
        import nexus.validate  # noqa: F401
    except Exception as exc:
        errors.append(f"Runtime application import failed: {exc}")

    report = {
        "uid": uid,
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "dpkg_versions": dpkg_versions,
        "packaging_artifacts": artifacts,
        "pip_check_output": pip_check.stdout.strip(),
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
