"""Verify final runtime container OS release, Debian security patches, full-FS packaging hygiene, MiniZip symbols, pip check, and imports."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import zipfile
import zlib
from email.parser import HeaderParser
from pathlib import Path
from typing import Any, Dict, List

try:
    from packaging.version import Version
except ImportError:  # pragma: no cover - pip always vendors packaging inside the venv
    from pip._vendor.packaging.version import Version  # type: ignore[no-redef]


MIN_DEBIAN_TRIXIE_VERSIONS: Dict[str, str] = {
    "libsqlite3-0": "3.46.1-7+deb13u2",
    "zlib1g": "1:1.3.dfsg+really1.3.1-1+deb13u1",
}

SKIP_FS_PREFIXES = ("/proc", "/sys", "/dev", "/run")
TARGET_PKGS = ("setuptools", "wheel", "pyminizip")


def _parse_dist_version(name: str, dist_name: str) -> str:
    m = re.match(rf"^{re.escape(dist_name)}-(.+?)(?:\.dist-info|\.egg-info|-py\d.*|\.whl|\.egg)$", name, re.I)
    return m.group(1) if m else "unknown"


def _parse_metadata_text(raw: str) -> tuple[str, str] | None:
    msg = HeaderParser().parsestr(raw)
    name = (msg.get("Name") or "").strip().lower()
    version = (msg.get("Version") or "").strip()
    return (name, version) if name else None


def _parse_metadata_name_version(meta_path: Path) -> tuple[str, str] | None:
    try:
        raw = meta_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    return _parse_metadata_text(raw)


def _scan_zip_archive(archive_path: Path, found: Dict[str, List[Dict[str, str]]]) -> None:
    try:
        with zipfile.ZipFile(archive_path) as zf:
            for member in zf.namelist():
                lm = member.lower()
                if lm.endswith(("/metadata", "/pkg-info")) or lm in ("metadata", "pkg-info"):
                    raw = zf.read(member).decode("utf-8", errors="ignore")
                    parsed = _parse_metadata_text(raw)
                    if parsed and parsed[0] in TARGET_PKGS:
                        found[parsed[0]].append(
                            {
                                "path": f"{archive_path}!/{member}",
                                "version": parsed[1] or "unknown",
                                "source": "archive",
                            }
                        )
    except (OSError, zipfile.BadZipFile, RuntimeError):
        pass


def _scan_packaging_artifacts(roots: List[Path]) -> Dict[str, Any]:
    found: Dict[str, Any] = {
        "ensurepip": [],
        "setuptools": [],
        "wheel": [],
        "pyminizip": [],
        "unreadable_dirs": [],
    }
    seen_dist_dirs: set[str] = set()

    def _on_walk_error(err: OSError) -> None:
        if err.filename:
            found["unreadable_dirs"].append(str(err.filename))

    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root, onerror=_on_walk_error):
            if any(dirpath == pref or dirpath.startswith(pref + "/") for pref in SKIP_FS_PREFIXES):
                dirnames[:] = []
                continue

            for dname in list(dirnames):
                full_d = os.path.join(dirpath, dname)
                ld = dname.lower()
                if ld == "ensurepip":
                    found["ensurepip"].append({"path": full_d})
                elif ld.startswith("setuptools-") and (
                    ld.endswith(".dist-info") or ld.endswith(".egg-info") or ld.endswith(".egg")
                ):
                    seen_dist_dirs.add(full_d)
                    found["setuptools"].append(
                        {"path": full_d, "version": _parse_dist_version(dname, "setuptools"), "source": "dir"}
                    )
                elif ld.startswith("wheel-") and (
                    ld.endswith(".dist-info") or ld.endswith(".egg-info") or ld.endswith(".egg")
                ):
                    seen_dist_dirs.add(full_d)
                    found["wheel"].append(
                        {"path": full_d, "version": _parse_dist_version(dname, "wheel"), "source": "dir"}
                    )
                elif ld.startswith("pyminizip"):
                    found["pyminizip"].append({"path": full_d})

            for fname in filenames:
                lf = fname.lower()
                full_f = os.path.join(dirpath, fname)
                if lf.startswith("setuptools-") and lf.endswith(".whl"):
                    found["setuptools"].append(
                        {"path": full_f, "version": _parse_dist_version(fname, "setuptools"), "source": "whl"}
                    )
                elif lf.startswith("wheel-") and lf.endswith(".whl"):
                    found["wheel"].append(
                        {"path": full_f, "version": _parse_dist_version(fname, "wheel"), "source": "whl"}
                    )
                elif lf.endswith(".whl") or lf.endswith(".egg"):
                    _scan_zip_archive(Path(full_f), found)
                elif "pyminizip" in lf:
                    found["pyminizip"].append({"path": full_f})
                elif lf.endswith(".egg-info") or lf.endswith(".dist-info"):
                    parsed = _parse_metadata_name_version(Path(full_f))
                    if parsed and parsed[0] in TARGET_PKGS:
                        found[parsed[0]].append({"path": full_f, "version": parsed[1] or "unknown", "source": "egg-file"})
                    elif lf.startswith("setuptools-"):
                        found["setuptools"].append(
                            {"path": full_f, "version": _parse_dist_version(fname, "setuptools"), "source": "egg-file"}
                        )
                elif lf in ("metadata", "pkg-info"):
                    parent_dir = os.path.dirname(full_f)
                    if parent_dir in seen_dist_dirs:
                        continue
                    parsed = _parse_metadata_name_version(Path(full_f))
                    if parsed and parsed[0] in TARGET_PKGS:
                        found[parsed[0]].append({"path": full_f, "version": parsed[1] or "unknown", "source": "meta"})
    return found


def _check_zlib_minizip_symbols() -> Dict[str, Any]:
    """Verify system libz.so.1 does not expose MiniZip archive symbols (CVE-2023-45853)."""
    lib_hits: List[str] = []
    minizip_symbols_found: List[str] = []
    for base in (Path("/lib"), Path("/usr/lib")):
        if not base.exists():
            continue
        for p in base.rglob("libz.so.1*"):
            if p.is_file():
                lib_hits.append(str(p))
                try:
                    data = p.read_bytes()
                    for marker in (b"zipOpenNewFileInZip", b"zipOpen64", b"unzOpen"):
                        if marker in data:
                            minizip_symbols_found.append(f"{p}:{marker.decode()}")
                except OSError:
                    pass
    return {
        "libz_files": lib_hits,
        "minizip_symbols_found": minizip_symbols_found,
        "minizip_absent": len(lib_hits) > 0 and len(minizip_symbols_found) == 0,
    }


def _read_os_release() -> Dict[str, str]:
    p = Path("/etc/os-release")
    info: Dict[str, str] = {}
    if not p.exists():
        return info
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            info[k.strip()] = v.strip().strip('"')
    return info


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify runtime Docker container security and integrity.")
    ap.add_argument("--allow-root-audit", action="store_true", help="Allow UID 0 purely for forensic /root scan.")
    args = ap.parse_args(argv)

    errors: List[str] = []

    uid = os.getuid() if hasattr(os, "getuid") else -1
    if uid == 0 and not args.allow_root_audit:
        errors.append("Container executed as root UID 0 instead of unprivileged nexususer.")

    os_release = _read_os_release()
    if os_release.get("VERSION_CODENAME") != "trixie":
        errors.append(f"Expected Debian Trixie runtime base, found VERSION_CODENAME={os_release.get('VERSION_CODENAME')!r}")

    # 1. Debian package version checks
    dpkg_out = subprocess.check_output(
        ["dpkg-query", "-W", "-f=${Package}\t${Version}\n", "libsqlite3-0", "zlib1g", "perl-base", "openssl", "libssl3"],
        text=True,
    )
    dpkg_versions: Dict[str, str] = {}
    for line in dpkg_out.splitlines():
        if "\t" in line:
            pkg, ver = line.split("\t", 1)
            dpkg_versions[pkg.strip()] = ver.strip()

    for pkg, min_ver in MIN_DEBIAN_TRIXIE_VERSIONS.items():
        actual = dpkg_versions.get(pkg)
        if not actual:
            errors.append(f"Missing expected Debian package record for {pkg}")
            continue
        rc = subprocess.call(["dpkg", "--compare-versions", actual, "ge", min_ver])
        if rc != 0:
            errors.append(f"Vulnerable Debian package {pkg}={actual} (< {min_ver})")

    deb_py_pkgs = subprocess.run(
        ["dpkg-query", "-W", "-f=${Package}\t${Version}\n", "*setuptools*", "*wheel*"],
        capture_output=True,
        text=True,
    )

    # 2. Scan the entire root filesystem for packaging distributions / bundled wheels / pyminizip
    artifacts = _scan_packaging_artifacts([Path("/")])
    if artifacts["ensurepip"]:
        errors.append(f"Unpurged ensurepip artifacts detected: {artifacts['ensurepip']}")
    for whl_hit in artifacts["wheel"]:
        norm_p = whl_hit["path"].replace("\\", "/")
        if "/_vendor/" not in norm_p:
            errors.append(f"Standalone obsolete wheel distribution found in runtime image: {whl_hit}")
        else:
            try:
                if Version(whl_hit["version"]) < Version("0.46.2"):
                    errors.append(f"Vulnerable vendored wheel version {whl_hit['version']} (< 0.46.2) at {whl_hit['path']}")
            except Exception as exc:
                errors.append(f"Could not parse vendored wheel version from {whl_hit}: {exc}")
    if artifacts["pyminizip"]:
        errors.append(f"Bundled pyminizip artifact found in runtime image: {artifacts['pyminizip']}")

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

    minizip_check = _check_zlib_minizip_symbols()
    if not minizip_check["minizip_absent"]:
        errors.append(f"MiniZip check anomaly: {minizip_check}")

    # 3. Verify pip check inside /opt/venv
    pip_check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    if pip_check.returncode != 0:
        errors.append(f"pip check failed: {pip_check.stdout} {pip_check.stderr}")

    # 4. Verify runtime imports, SQLite stdlib execution, zlib compression, and shared libraries
    os.environ.setdefault("NEXUS_ENV", "test")
    os.environ.setdefault("ADMIN_API_KEY", "ci-container-import-verify-key-32-chars")
    sqlite_runtime_version = ""
    try:
        conn = sqlite3.connect(":memory:")
        sqlite_runtime_version = conn.execute("SELECT sqlite_version()").fetchone()[0]
        conn.close()
        assert zlib.decompress(zlib.compress(b"nexus-slm-zlib-ok")) == b"nexus-slm-zlib-ok"
        import api.main  # noqa: F401
        import fastapi  # noqa: F401
        import nexus.cli  # noqa: F401
        import nexus.validate  # noqa: F401
        import pydantic  # noqa: F401
        import redis  # noqa: F401
        import sklearn  # noqa: F401
        import ssl  # noqa: F401
        import torch  # noqa: F401
    except Exception as exc:
        errors.append(f"Runtime application/stdlib verification failed: {exc}")

    report = {
        "uid": uid,
        "os_pretty_name": os_release.get("PRETTY_NAME", ""),
        "os_codename": os_release.get("VERSION_CODENAME", ""),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "sqlite_runtime_version": sqlite_runtime_version,
        "dpkg_versions": dpkg_versions,
        "debian_python_packaging": deb_py_pkgs.stdout.strip(),
        "packaging_artifacts": artifacts,
        "minizip_symbol_check": minizip_check,
        "pip_check_output": pip_check.stdout.strip(),
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }
    print(json.dumps(report, indent=2))
    if os.getenv("GITHUB_ACTIONS") == "true" and errors:
        for err in errors[:10]:
            print(f"::error title=Docker Verification Failure::{err}", file=sys.stderr)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
