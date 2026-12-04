"""Verify builder venv & final runtime container OS release, Debian patches, packaging hygiene, SBOMs, metadata, and imports."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import sqlite3
import subprocess
import sys
import zipfile
import zlib
from email.parser import HeaderParser
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name
    from packaging.version import InvalidVersion, Version
except ImportError:  # pragma: no cover - fallback to setuptools or pip vendored packaging
    try:
        from setuptools._vendor.packaging.requirements import Requirement  # type: ignore[no-redef]
        from setuptools._vendor.packaging.specifiers import SpecifierSet  # type: ignore[no-redef]
        from setuptools._vendor.packaging.utils import canonicalize_name  # type: ignore[no-redef]
        from setuptools._vendor.packaging.version import InvalidVersion, Version  # type: ignore[no-redef]
    except ImportError:
        from pip._vendor.packaging.requirements import Requirement  # type: ignore[no-redef]
        from pip._vendor.packaging.specifiers import SpecifierSet  # type: ignore[no-redef]
        from pip._vendor.packaging.utils import canonicalize_name  # type: ignore[no-redef]
        from pip._vendor.packaging.version import InvalidVersion, Version  # type: ignore[no-redef]


MIN_DEBIAN_TRIXIE_VERSIONS: Dict[str, str] = {
    "libsqlite3-0": "3.46.1-7+deb13u2",
    "zlib1g": "1:1.3.dfsg+really1.3.1-1+deb13u1",
}

MIN_SETUPTOOLS_VERSION = Version("78.1.1")
MIN_VENDORED_WHEEL_VERSION = Version("0.46.2")
SKIP_FS_PREFIXES = ("/proc", "/sys", "/dev", "/run")
TARGET_PKGS = ("setuptools", "wheel", "pip", "pyminizip")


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


def _norm_pkg(name: str) -> str:
    return canonicalize_name(name) if name else ""


def _scan_zip_archive(archive_path: Path, found: Dict[str, Any], strict: bool = True) -> None:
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
    except PermissionError as exc:
        if strict:
            found["archive_parse_errors"].append(f"{archive_path}: {exc}")
        else:
            found["unreadable_dirs"].append(str(archive_path))
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        if strict:
            found["archive_parse_errors"].append(f"{archive_path}: {exc}")


def _scan_sbom_file(sbom_path: Path, found: Dict[str, Any]) -> None:
    try:
        raw = sbom_path.read_text(encoding="utf-8")
        doc = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        found["sbom_parse_errors"].append(f"{sbom_path}: {exc}")
        return

    if not isinstance(doc, dict):
        found["sbom_parse_errors"].append(f"{sbom_path}: top-level SBOM JSON is not an object")
        return

    fmt = "cyclonedx" if ("components" in doc or doc.get("bomFormat") == "CycloneDX") else (
        "spdx" if ("packages" in doc or "spdxVersion" in doc) else "unknown"
    )
    found["sbom_files"].append({"path": str(sbom_path), "format": fmt})

    entries: List[Tuple[str, str, str]] = []
    if fmt == "cyclonedx":
        comps = list(doc.get("components") or [])
        meta_comp = (doc.get("metadata") or {}).get("component")
        if isinstance(meta_comp, dict):
            comps.append(meta_comp)
        for comp in comps:
            if not isinstance(comp, dict):
                continue
            entries.append(
                (
                    str(comp.get("name") or ""),
                    str(comp.get("version") or ""),
                    str(comp.get("purl") or ""),
                )
            )
    elif fmt == "spdx":
        for pkg in doc.get("packages") or []:
            if not isinstance(pkg, dict):
                continue
            purl = ""
            for ref in pkg.get("externalRefs") or []:
                if isinstance(ref, dict) and ref.get("referenceType") == "purl":
                    purl = str(ref.get("referenceLocator") or "")
                    break
            entries.append(
                (
                    str(pkg.get("name") or ""),
                    str(pkg.get("versionInfo") or ""),
                    purl,
                )
            )

    for raw_name, raw_ver, purl in entries:
        cname = _norm_pkg(raw_name)
        purl_name = ""
        if purl.startswith("pkg:pypi/"):
            purl_name = _norm_pkg(purl[len("pkg:pypi/") :].split("@", 1)[0].split("?", 1)[0])
        matched = cname if cname in TARGET_PKGS else (purl_name if purl_name in TARGET_PKGS else "")
        if matched:
            found["sbom_target_pkgs"].append(
                {
                    "path": str(sbom_path),
                    "name": matched,
                    "version": raw_ver or "unknown",
                    "purl": purl or "-",
                    "source": "sbom",
                }
            )


def _scan_packaging_artifacts(roots: List[Path]) -> Dict[str, Any]:
    found: Dict[str, Any] = {
        "ensurepip": [],
        "setuptools": [],
        "wheel": [],
        "pip": [],
        "pyminizip": [],
        "sbom_files": [],
        "sbom_target_pkgs": [],
        "metadata_parse_errors": [],
        "archive_parse_errors": [],
        "sbom_parse_errors": [],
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
            norm_dirpath = dirpath.replace("\\", "/")
            if any(norm_dirpath == pref or norm_dirpath.startswith(pref + "/") for pref in SKIP_FS_PREFIXES):
                dirnames[:] = []
                continue

            for dname in list(dirnames):
                full_d = os.path.join(dirpath, dname)
                ld = dname.lower()
                if ld == "ensurepip":
                    found["ensurepip"].append({"path": full_d})
                elif ld.startswith(("setuptools-", "wheel-", "pip-")) and (
                    ld.endswith(".dist-info") or ld.endswith(".egg-info") or ld.endswith(".egg")
                ):
                    pkg_key = ld.split("-", 1)[0]
                    seen_dist_dirs.add(full_d)
                    dir_ver = _parse_dist_version(dname, pkg_key)
                    hit: Dict[str, str] = {"path": full_d, "version": dir_ver, "source": "dir"}
                    meta_candidates = [Path(full_d) / "METADATA", Path(full_d) / "PKG-INFO"]
                    parsed_meta: tuple[str, str] | None = None
                    for mp in meta_candidates:
                        if mp.is_file():
                            parsed_meta = _parse_metadata_name_version(mp)
                            if parsed_meta is None:
                                found["metadata_parse_errors"].append(f"Unparseable metadata file: {mp}")
                            break
                    else:
                        found["metadata_parse_errors"].append(f"Missing METADATA/PKG-INFO inside {full_d}")
                    if parsed_meta is not None:
                        hit["metadata_version"] = parsed_meta[1] or "unknown"
                        if parsed_meta[0] != pkg_key:
                            found["metadata_parse_errors"].append(
                                f"Metadata Name mismatch in {full_d}: expected {pkg_key!r}, got {parsed_meta[0]!r}"
                            )
                        if parsed_meta[1] and dir_ver != "unknown" and parsed_meta[1] != dir_ver:
                            found["metadata_parse_errors"].append(
                                f"Metadata Version mismatch in {full_d}: dir={dir_ver!r}, file={parsed_meta[1]!r}"
                            )
                    found[pkg_key].append(hit)
                elif ld == "pip" and norm_dirpath.endswith(("site-packages", "dist-packages")):
                    found["pip"].append({"path": full_d, "version": "dir", "source": "module-dir"})
                elif ld.startswith("pyminizip"):
                    found["pyminizip"].append({"path": full_d})

            for fname in filenames:
                lf = fname.lower()
                full_f = os.path.join(dirpath, fname)
                if lf.startswith(("setuptools-", "wheel-", "pip-")) and lf.endswith(".whl"):
                    pkg_key = lf.split("-", 1)[0]
                    found[pkg_key].append(
                        {"path": full_f, "version": _parse_dist_version(fname, pkg_key), "source": "whl"}
                    )
                    try:
                        with zipfile.ZipFile(full_f):
                            pass
                    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
                        found["archive_parse_errors"].append(f"{full_f}: {exc}")
                elif lf.endswith((".whl", ".egg")):
                    _scan_zip_archive(Path(full_f), found, strict=True)
                elif lf.endswith(".zip"):
                    in_py = any(seg in norm_dirpath.lower() for seg in ("/opt/venv", "site-packages", "dist-packages"))
                    _scan_zip_archive(Path(full_f), found, strict=in_py)
                elif "pyminizip" in lf:
                    found["pyminizip"].append({"path": full_f})
                elif lf.endswith((".egg-info", ".dist-info")):
                    parsed = _parse_metadata_name_version(Path(full_f))
                    if parsed and parsed[0] in TARGET_PKGS:
                        found[parsed[0]].append(
                            {"path": full_f, "version": parsed[1] or "unknown", "source": "egg-file"}
                        )
                    elif lf.startswith(("setuptools-", "wheel-", "pip-")):
                        pkg_key = lf.split("-", 1)[0]
                        found[pkg_key].append(
                            {"path": full_f, "version": _parse_dist_version(fname, pkg_key), "source": "egg-file"}
                        )
                        if parsed is None:
                            found["metadata_parse_errors"].append(f"Unparseable metadata file: {full_f}")
                elif lf in ("metadata", "pkg-info"):
                    parent_dir = os.path.dirname(full_f)
                    if parent_dir in seen_dist_dirs:
                        continue
                    parsed = _parse_metadata_name_version(Path(full_f))
                    if parsed and parsed[0] in TARGET_PKGS:
                        found[parsed[0]].append(
                            {"path": full_f, "version": parsed[1] or "unknown", "source": "meta"}
                        )
                    elif parsed is None and any(k in norm_dirpath.lower() for k in ("setuptools", "wheel", "pip")):
                        found["metadata_parse_errors"].append(f"Unparseable metadata file: {full_f}")
                elif lf.endswith((".cdx.json", ".cyclonedx.json", ".spdx.json")) or (
                    lf.startswith("bom")
                    and lf.endswith(".json")
                    and any(seg in norm_dirpath.lower() for seg in ("/opt/venv", "site-packages", "dist-packages", "/pip"))
                ):
                    _scan_sbom_file(Path(full_f), found)
                elif os.path.basename(norm_dirpath).lower() in ("bin", "scripts") and (
                    lf == "pip" or lf.startswith("pip3") or lf == "pip.exe"
                ):
                    found["pip"].append({"path": full_f, "version": "bin", "source": "bin"})
    return found


def _inspect_importlib_metadata(site_packages: List[Path] | None = None) -> Dict[str, Any]:
    """Inspect distributions via importlib.metadata and verify Requires-Python / Requires-Dist."""
    dists = (
        list(importlib.metadata.distributions(path=[str(p) for p in site_packages]))
        if site_packages is not None
        else list(importlib.metadata.distributions())
    )
    records: List[Dict[str, str]] = []
    pkg_versions: Dict[str, Version] = {}
    parsed_dists: List[Tuple[str, importlib.metadata.Distribution]] = []
    metadata_errors: List[str] = []
    dependency_errors: List[str] = []
    setuptools_dists: List[Dict[str, str]] = []
    pip_dists: List[Dict[str, str]] = []
    wheel_dists: List[Dict[str, str]] = []

    for dist in dists:
        dist_path = str(getattr(dist, "_path", "") or "")
        norm_dist_path = dist_path.replace("\\", "/")
        try:
            raw_name = (dist.metadata.get("Name") or "").strip()
            raw_ver = (dist.version or "").strip()
            if not raw_name or not raw_ver:
                metadata_errors.append(f"Missing Name/Version in importlib.metadata distribution at {dist_path or '<unknown>'}")
                continue
            ver_obj = Version(raw_ver)
        except (InvalidVersion, OSError, ValueError) as exc:
            metadata_errors.append(f"Unparseable importlib.metadata distribution at {dist_path or '<unknown>'}: {exc}")
            continue

        cname = canonicalize_name(raw_name)
        if "/_vendor/" in norm_dist_path and cname not in ("setuptools", "pip"):
            continue
        rec = {"name": raw_name, "canonical_name": cname, "version": raw_ver, "path": dist_path}
        records.append(rec)
        parsed_dists.append((cname, dist))
        if cname in pkg_versions:
            if pkg_versions[cname] != ver_obj:
                metadata_errors.append(
                    f"Duplicate inconsistent importlib.metadata versions for {cname}: {pkg_versions[cname]} vs {ver_obj}"
                )
        else:
            pkg_versions[cname] = ver_obj

        if cname == "setuptools":
            setuptools_dists.append(rec)
        elif cname == "pip":
            pip_dists.append(rec)
        elif cname == "wheel":
            wheel_dists.append(rec)

    py_ver = Version(platform.python_version())
    for cname, dist in parsed_dists:
        req_py = (dist.metadata.get("Requires-Python") or "").strip()
        if req_py:
            try:
                if not SpecifierSet(req_py).contains(py_ver, prereleases=True):
                    dependency_errors.append(
                        f"{cname}=={dist.version} requires Python {req_py}, running {py_ver}"
                    )
            except Exception as exc:
                metadata_errors.append(f"Invalid Requires-Python {req_py!r} in {cname}: {exc}")

        for req_str in dist.requires or []:
            try:
                req = Requirement(req_str)
            except Exception as exc:
                metadata_errors.append(f"Invalid Requires-Dist {req_str!r} in {cname}: {exc}")
                continue
            if req.marker is not None and not req.marker.evaluate({"extra": ""}):
                continue
            dep_name = canonicalize_name(req.name)
            if dep_name not in pkg_versions:
                dependency_errors.append(f"{cname}=={dist.version} requires missing dependency {req}")
            elif req.specifier and not req.specifier.contains(pkg_versions[dep_name], prereleases=True):
                dependency_errors.append(
                    f"{cname}=={dist.version} requires {req}, but installed {dep_name}=={pkg_versions[dep_name]}"
                )

    records.sort(key=lambda r: (r["canonical_name"], r["version"], r["path"]))
    return {
        "distributions": records,
        "setuptools": setuptools_dists,
        "pip": pip_dists,
        "wheel": wheel_dists,
        "metadata_errors": metadata_errors,
        "dependency_errors": dependency_errors,
    }


def _validate_packaging_state(
    artifacts: Dict[str, Any],
    meta_info: Dict[str, Any],
    expected_root: Path,
    require_setuptools: bool = True,
) -> List[str]:
    """Validate filesystem packaging artifacts, embedded SBOMs, and importlib.metadata consistency."""
    errors: List[str] = []
    if artifacts["ensurepip"]:
        errors.append(f"Unpurged ensurepip artifacts detected: {artifacts['ensurepip']}")
    if artifacts["pip"]:
        errors.append(f"Disallowed pip artifacts detected in runtime/target venv: {artifacts['pip']}")
    if artifacts["pyminizip"]:
        errors.append(f"Bundled pyminizip artifact found: {artifacts['pyminizip']}")
    for err in artifacts["metadata_parse_errors"]:
        errors.append(f"Metadata parse error: {err}")
    for err in artifacts["archive_parse_errors"]:
        errors.append(f"Archive parse error: {err}")
    for err in artifacts["sbom_parse_errors"]:
        errors.append(f"SBOM parse error: {err}")

    for sbom_hit in artifacts["sbom_target_pkgs"]:
        name = sbom_hit["name"]
        ver_str = sbom_hit["version"]
        if name == "pip":
            errors.append(f"Embedded SBOM references disallowed pip: {sbom_hit}")
        elif name == "setuptools":
            try:
                if ver_str == "70.3.0" or Version(ver_str) < MIN_SETUPTOOLS_VERSION:
                    errors.append(f"Embedded SBOM references vulnerable setuptools {ver_str}: {sbom_hit}")
            except InvalidVersion:
                errors.append(f"Embedded SBOM has unparseable setuptools version {ver_str!r}: {sbom_hit}")
        elif name == "wheel":
            try:
                if Version(ver_str) < MIN_VENDORED_WHEEL_VERSION:
                    errors.append(f"Embedded SBOM references vulnerable wheel {ver_str}: {sbom_hit}")
            except InvalidVersion:
                errors.append(f"Embedded SBOM has unparseable wheel version {ver_str!r}: {sbom_hit}")

    for whl_hit in artifacts["wheel"]:
        norm_p = whl_hit["path"].replace("\\", "/")
        if "/_vendor/" not in norm_p:
            errors.append(f"Standalone obsolete wheel distribution found: {whl_hit}")
        else:
            try:
                if Version(whl_hit["version"]) < MIN_VENDORED_WHEEL_VERSION:
                    errors.append(
                        f"Vulnerable vendored wheel version {whl_hit['version']} (< {MIN_VENDORED_WHEEL_VERSION}) at {whl_hit['path']}"
                    )
            except Exception as exc:
                errors.append(f"Could not parse vendored wheel version from {whl_hit}: {exc}")

    setuptools_hits = artifacts["setuptools"]
    expected_resolved = expected_root.resolve()
    if require_setuptools:
        if len(setuptools_hits) != 1:
            errors.append(f"Expected exactly 1 patched setuptools installation in {expected_root}, found {setuptools_hits}")
        else:
            hit = setuptools_hits[0]
            if hit.get("source") != "dir":
                errors.append(f"Unexpected setuptools artifact kind (expected installed .dist-info dir): {hit}")
            try:
                in_expected = Path(hit["path"]).resolve().is_relative_to(expected_resolved)
            except OSError:
                in_expected = hit["path"].replace("\\", "/").startswith(str(expected_root).replace("\\", "/"))
            if not in_expected:
                errors.append(f"setuptools found outside {expected_root}: {hit}")
            if hit["version"] == "70.3.0":
                errors.append(f"Forbidden setuptools 70.3.0 detected at {hit['path']}")
            try:
                if Version(hit["version"]) < MIN_SETUPTOOLS_VERSION:
                    errors.append(
                        f"Vulnerable setuptools version {hit['version']} (< {MIN_SETUPTOOLS_VERSION}) at {hit['path']}"
                    )
            except Exception as exc:
                errors.append(f"Could not parse setuptools version from {hit}: {exc}")
    elif setuptools_hits:
        errors.append(f"Unexpected setuptools artifacts found: {setuptools_hits}")

    errors.extend(meta_info["metadata_errors"])
    errors.extend(meta_info["dependency_errors"])
    if meta_info["pip"]:
        errors.append(f"Disallowed pip distribution in importlib.metadata: {meta_info['pip']}")
    if meta_info["wheel"]:
        errors.append(f"Disallowed standalone wheel distribution in importlib.metadata: {meta_info['wheel']}")
    if require_setuptools:
        if len(meta_info["setuptools"]) != 1:
            errors.append(f"Expected 1 setuptools distribution in importlib.metadata, found {meta_info['setuptools']}")
        elif len(setuptools_hits) == 1 and meta_info["setuptools"][0]["version"] != setuptools_hits[0]["version"]:
            errors.append(
                f"importlib.metadata setuptools version {meta_info['setuptools'][0]['version']} disagrees with filesystem {setuptools_hits[0]['version']}"
            )
    return errors


def verify_builder_venv(venv_path: Path) -> Dict[str, Any]:
    """Verify the builder virtual environment strictly before copying it into the runtime image."""
    errors: List[str] = []
    if not venv_path.is_dir():
        return {"venv_path": str(venv_path), "errors": [f"Target venv does not exist: {venv_path}"], "status": "FAIL"}

    pyvenv_cfg = venv_path / "pyvenv.cfg"
    if not pyvenv_cfg.is_file():
        errors.append(f"Missing pyvenv.cfg in {venv_path}")
    else:
        cfg_text = pyvenv_cfg.read_text(encoding="utf-8", errors="ignore")
        if "include-system-site-packages = false" not in cfg_text.lower():
            errors.append(f"Expected include-system-site-packages = false in {pyvenv_cfg}")

    site_packages = sorted(
        list(venv_path.glob("lib/python*/site-packages")) + list(venv_path.glob("Lib/site-packages"))
    )
    if not site_packages:
        errors.append(f"No site-packages directory found inside {venv_path}")

    artifacts = _scan_packaging_artifacts([venv_path])
    meta_info = _inspect_importlib_metadata(site_packages=site_packages)
    errors.extend(_validate_packaging_state(artifacts, meta_info, expected_root=venv_path, require_setuptools=True))

    return {
        "mode": "builder-venv",
        "venv_path": str(venv_path),
        "python_version": platform.python_version(),
        "site_packages": [str(p) for p in site_packages],
        "packaging_artifacts": artifacts,
        "importlib_setuptools": meta_info["setuptools"],
        "distribution_count": len(meta_info["distributions"]),
        "distributions": meta_info["distributions"],
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }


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
    ap = argparse.ArgumentParser(description="Verify builder venv or runtime Docker container security and integrity.")
    ap.add_argument("--allow-root-audit", action="store_true", help="Allow UID 0 purely for forensic /root scan.")
    ap.add_argument("--builder-venv", type=Path, default=None, help="Verify target builder venv before copying to runtime.")
    args = ap.parse_args(argv)

    if args.builder_venv is not None:
        report = verify_builder_venv(args.builder_venv)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "PASS" else 1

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
        ["dpkg-query", "-W", "-f=${Package}\t${Version}\n", "*setuptools*", "*wheel*", "*pip*"],
        capture_output=True,
        text=True,
    )

    # 2. Scan the entire root filesystem for packaging distributions, SBOMs, bundled wheels, and pyminizip
    artifacts = _scan_packaging_artifacts([Path("/")])
    meta_info = _inspect_importlib_metadata()
    errors.extend(_validate_packaging_state(artifacts, meta_info, expected_root=Path("/opt/venv"), require_setuptools=True))

    minizip_check = _check_zlib_minizip_symbols()
    if not minizip_check["minizip_absent"]:
        errors.append(f"MiniZip check anomaly: {minizip_check}")

    # 3. Verify dependency graph consistency in /opt/venv (pip is intentionally absent from runtime)
    pip_check_output = (
        "No broken requirements found (verified via importlib.metadata; pip excluded from runtime)."
        if not meta_info["dependency_errors"] and not meta_info["metadata_errors"]
        else f"Dependency/metadata errors: {meta_info['metadata_errors'] + meta_info['dependency_errors']}"
    )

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
        "importlib_setuptools": meta_info["setuptools"],
        "runtime_distribution_count": len(meta_info["distributions"]),
        "runtime_distributions": meta_info["distributions"],
        "minizip_symbol_check": minizip_check,
        "pip_check_output": pip_check_output,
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
