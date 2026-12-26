#!/usr/bin/env python3
"""Evaluate pip-audit outputs, lockfile sync, CycloneDX SBOMs, and dependency security policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXCEPTIONS_PATH = REPO_ROOT / "security" / "dependency_exceptions.json"


class ScanStatus(str, Enum):
    """Explicit machine-readable status codes required by NEXUS-SLM dependency policy."""

    SCAN_PASSED_NO_FINDINGS = "SCAN_PASSED_NO_FINDINGS"
    SCAN_COMPLETED_FINDINGS_PRESENT = "SCAN_COMPLETED_FINDINGS_PRESENT"
    SCAN_BLOCKED_NETWORK = "SCAN_BLOCKED_NETWORK"
    SCAN_FAILED_EXECUTION = "SCAN_FAILED_EXECUTION"


NETWORK_ERROR_INDICATORS = (
    "403 client error",
    "forbidden for url",
    "serviceerror",
    "connectionerror",
    "nameresolutionerror",
    "maxretryerror",
    "timed out",
    "sslerror",
    "proxyerror",
    "network is unreachable",
    "temporary failure in name resolution",
)


def classify_scan_failure(stderr_text: str, returncode: int) -> ScanStatus:
    """Distinguish network-blocked vulnerability DB access from generic execution errors."""
    lowered = (stderr_text or "").lower()
    if any(token in lowered for token in NETWORK_ERROR_INDICATORS):
        return ScanStatus.SCAN_BLOCKED_NETWORK
    if returncode == 0:
        return ScanStatus.SCAN_PASSED_NO_FINDINGS
    return ScanStatus.SCAN_FAILED_EXECUTION


def parse_pip_audit_json(report_path: Path) -> Dict[str, Any]:
    """Load and validate a pip-audit JSON report file."""
    if not report_path.exists():
        raise FileNotFoundError(f"Scan report not found: {report_path}")
    raw = report_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Scan report is empty: {report_path}")
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("dependencies"), list):
        raise ValueError(f"Invalid pip-audit JSON schema in {report_path}: missing 'dependencies' list")
    return data


def _cvss3_base_score(vector: str) -> Optional[float]:
    """Compute exact FIRST.org CVSS v3.0/v3.1 Base Score from vector string."""
    parts: Dict[str, str] = {}
    for token in vector.upper().split("/"):
        if ":" in token:
            k, v = token.split(":", 1)
            parts[k] = v
    av_w = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20}.get(parts.get("AV", ""))
    ac_w = {"L": 0.77, "H": 0.44}.get(parts.get("AC", ""))
    ui_w = {"N": 0.85, "R": 0.62}.get(parts.get("UI", ""))
    scope = parts.get("S", "")
    pr_map = {"N": 0.85, "L": 0.68 if scope == "C" else 0.62, "H": 0.50 if scope == "C" else 0.27}
    pr_w = pr_map.get(parts.get("PR", ""))
    imp = {"N": 0.0, "L": 0.22, "H": 0.56}
    c_w, i_w, a_w = imp.get(parts.get("C", "")), imp.get(parts.get("I", "")), imp.get(parts.get("A", ""))
    if None in (av_w, ac_w, ui_w, pr_w, c_w, i_w, a_w) or scope not in {"U", "C"}:
        return None
    assert av_w is not None and ac_w is not None and ui_w is not None and pr_w is not None
    assert c_w is not None and i_w is not None and a_w is not None
    isc_base = 1.0 - (1.0 - c_w) * (1.0 - i_w) * (1.0 - a_w)
    if scope == "U":
        impact = 6.42 * isc_base
    else:
        impact = 7.52 * (isc_base - 0.029) - 3.25 * ((isc_base - 0.02) ** 15)
    if impact <= 0:
        return 0.0
    exploitability = 8.22 * av_w * ac_w * pr_w * ui_w
    raw = impact + exploitability if scope == "U" else 1.08 * (impact + exploitability)
    return min(math.ceil(raw * 10.0) / 10.0, 10.0)


def _normalize_severity(raw_severity: Any) -> str:
    """Normalize string or OSV CVSS payload to CRITICAL/HIGH/MEDIUM/LOW/UNKNOWN."""
    if isinstance(raw_severity, str):
        upper = raw_severity.strip().upper()
        if upper in {"CRITICAL", "HIGH", "MEDIUM", "MODERATE", "LOW"}:
            return "MEDIUM" if upper == "MODERATE" else upper
    if isinstance(raw_severity, list):
        for entry in raw_severity:
            if not isinstance(entry, dict):
                continue
            score = str(entry.get("score", "")).upper()
            if score.startswith("CVSS:3."):
                base = _cvss3_base_score(score)
                if base is not None:
                    if base >= 9.0:
                        return "CRITICAL"
                    if base >= 7.0:
                        return "HIGH"
                    if base >= 4.0:
                        return "MEDIUM"
                    if base > 0.0:
                        return "LOW"
            elif score.startswith("CVSS:4.0"):
                has_vc_h = re.search(r"/(?:VC|VI|VA):H(?:/|$)", score) is not None
                has_vc_l = re.search(r"/(?:VC|VI|VA):L(?:/|$)", score) is not None
                if "/VC:H/VI:H/VA:H" in score and "/AV:N/" in score and "/PR:N/" in score and "/UI:N/" in score:
                    return "CRITICAL"
                if has_vc_h:
                    return "HIGH" if ("/AV:N/" in score or "/AT:N/" in score) else "MEDIUM"
                if has_vc_l:
                    return "MEDIUM" if "/AV:N/" in score else "LOW"
    return "UNKNOWN"


def load_severity_lookup(osv_matrix_path: Optional[Path]) -> Dict[str, str]:
    """Build CVE/GHSA/PYSEC ID -> severity lookup table from optional OSV enrichment JSON."""
    if osv_matrix_path is None or not osv_matrix_path.exists():
        return {}
    raw = json.loads(osv_matrix_path.read_text(encoding="utf-8"))
    lookup: Dict[str, str] = {}
    if not isinstance(raw, dict):
        return lookup
    for items in raw.values():
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            sev = _normalize_severity(item.get("severity"))
            vid = str(item.get("id", "")).strip()
            if vid:
                lookup[vid] = sev
            for alias in item.get("aliases", []) or []:
                lookup[str(alias).strip()] = sev
    return lookup


def load_active_exceptions(exceptions_path: Optional[Path], *, now_utc: Optional[datetime] = None) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Load non-expired, justified vulnerability waivers keyed by (package_lower, vuln_id)."""
    if exceptions_path is None or not exceptions_path.exists():
        return {}
    data = json.loads(exceptions_path.read_text(encoding="utf-8"))
    entries = data.get("exceptions", []) if isinstance(data, dict) else []
    now = now_utc or datetime.now(timezone.utc)
    active: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        pkg = str(entry.get("package", "")).strip().lower()
        vid = str(entry.get("vuln_id", "")).strip()
        owner = str(entry.get("owner", "")).strip()
        mitigation = str(entry.get("compensating_control", "")).strip()
        expires_raw = str(entry.get("expires_utc", "")).strip()
        if not (pkg and vid and owner and mitigation and expires_raw):
            continue
        expires_dt = datetime.fromisoformat(expires_raw.replace("Z", "+00:00"))
        if expires_dt >= now:
            active[(pkg, vid)] = entry
    return active


def evaluate_pip_audit_report(
    report_path: Optional[Path],
    *,
    severity_lookup: Optional[Dict[str, str]] = None,
    exceptions_path: Optional[Path] = None,
    stderr_text: str = "",
    scan_returncode: int = 0,
    fail_on_severities: Tuple[str, ...] = ("CRITICAL", "HIGH"),
    fail_on_unknown: bool = False,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Evaluate a pip-audit JSON output against policy thresholds and active waivers."""
    if report_path is None or not report_path.exists():
        status = classify_scan_failure(stderr_text, scan_returncode or 1)
        if status == ScanStatus.SCAN_PASSED_NO_FINDINGS:
            status = ScanStatus.SCAN_FAILED_EXECUTION
        return {
            "status": status.value,
            "policy_passed": False,
            "packages_scanned": 0,
            "vulnerable_packages": 0,
            "total_findings": 0,
            "unwaived_findings": 0,
            "waived_findings": 0,
            "severity_counts": {},
            "unwaived_severity_counts": {},
            "findings": [],
            "error": f"Scan report missing ({report_path}); classified as {status.value}.",
        }

    try:
        data = parse_pip_audit_json(report_path)
    except Exception as exc:
        status = classify_scan_failure(stderr_text, scan_returncode or 2)
        if status == ScanStatus.SCAN_PASSED_NO_FINDINGS:
            status = ScanStatus.SCAN_FAILED_EXECUTION
        return {
            "status": status.value,
            "policy_passed": False,
            "packages_scanned": 0,
            "vulnerable_packages": 0,
            "total_findings": 0,
            "unwaived_findings": 0,
            "waived_findings": 0,
            "severity_counts": {},
            "unwaived_severity_counts": {},
            "findings": [],
            "error": str(exc),
        }

    if stderr_text and any(tok in stderr_text.lower() for tok in NETWORK_ERROR_INDICATORS):
        return {
            "status": ScanStatus.SCAN_BLOCKED_NETWORK.value,
            "policy_passed": False,
            "packages_scanned": 0,
            "vulnerable_packages": 0,
            "total_findings": 0,
            "unwaived_findings": 0,
            "waived_findings": 0,
            "severity_counts": {},
            "unwaived_severity_counts": {},
            "findings": [],
            "error": "Network error detected during vulnerability database lookup.",
        }

    sev_map = severity_lookup or {}
    waivers = load_active_exceptions(exceptions_path, now_utc=now_utc)
    dependencies = data["dependencies"]

    findings: List[Dict[str, Any]] = []
    vuln_packages: set[str] = set()
    sev_counts: Counter[str] = Counter()
    unwaived_sev_counts: Counter[str] = Counter()
    waived_count = 0

    for dep in dependencies:
        if not isinstance(dep, dict):
            continue
        name = str(dep.get("name", ""))
        version = str(dep.get("version", ""))
        vulns = dep.get("vulns", []) or []
        if not vulns:
            continue
        vuln_packages.add(name.lower())
        for vuln in vulns:
            vid = str(vuln.get("id", ""))
            aliases = [str(a) for a in (vuln.get("aliases", []) or [])]
            fix_versions = [str(f) for f in (vuln.get("fix_versions", []) or [])]
            sev = _normalize_severity(vuln.get("severity"))
            if sev == "UNKNOWN":
                for candidate_id in [vid, *aliases]:
                    if candidate_id in sev_map:
                        sev = sev_map[candidate_id]
                        break
            waiver = None
            for candidate_id in [vid, *aliases]:
                waiver = waivers.get((name.lower(), candidate_id))
                if waiver is not None:
                    break

            is_waived = waiver is not None
            sev_counts[sev] += 1
            if is_waived:
                waived_count += 1
            else:
                unwaived_sev_counts[sev] += 1

            findings.append(
                {
                    "package": name,
                    "version": version,
                    "id": vid,
                    "aliases": aliases,
                    "fix_versions": fix_versions,
                    "severity": sev,
                    "waived": is_waived,
                    "waiver_reason": waiver.get("reason") if waiver else None,
                }
            )

    total_findings = len(findings)
    unwaived_findings = total_findings - waived_count
    blocked_sevs = set(fail_on_severities)
    if fail_on_unknown:
        blocked_sevs.add("UNKNOWN")
    blocking_count = sum(unwaived_sev_counts[s] for s in blocked_sevs)

    status = ScanStatus.SCAN_PASSED_NO_FINDINGS if total_findings == 0 else ScanStatus.SCAN_COMPLETED_FINDINGS_PRESENT
    return {
        "status": status.value,
        "policy_passed": blocking_count == 0,
        "packages_scanned": len(dependencies),
        "vulnerable_packages": len(vuln_packages),
        "total_findings": total_findings,
        "unwaived_findings": unwaived_findings,
        "waived_findings": waived_count,
        "blocking_findings": blocking_count,
        "severity_counts": dict(sev_counts),
        "unwaived_severity_counts": dict(unwaived_sev_counts),
        "findings": findings,
        "error": None,
    }


def validate_sbom_json(sbom_path: Path) -> Dict[str, Any]:
    """Validate CycloneDX JSON SBOM structure and component metadata."""
    if not sbom_path.exists():
        raise FileNotFoundError(f"SBOM file missing: {sbom_path}")
    data = json.loads(sbom_path.read_text(encoding="utf-8"))
    if data.get("bomFormat") != "CycloneDX":
        raise ValueError(f"Unsupported SBOM bomFormat: {data.get('bomFormat')!r}")
    components = data.get("components", [])
    if not isinstance(components, list) or len(components) == 0:
        raise ValueError("CycloneDX SBOM contains zero components")
    return {
        "valid": True,
        "bom_format": data.get("bomFormat"),
        "spec_version": data.get("specVersion"),
        "component_count": len(components),
    }


SUPPORTED_PYTHON_VERSIONS: Tuple[str, ...] = ("3.10", "3.11", "3.12", "3.13", "3.14", "3.15")
LOCKFILE_TARGET_PY_RE = re.compile(r"^#\s*Target-Environment:\s*Python\s+(\d+\.\d+)", re.MULTILINE)
LOCKFILE_MANIFEST_SHA_RE = re.compile(r"^#\s*Source-Manifest:\s*pyproject\.toml\s*\(sha256:([0-9a-f]{64})\)", re.MULTILINE)
LOCKFILE_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def _extract_lockfile_header(lockfile_path: Path) -> Dict[str, Optional[str]]:
    """Extract target Python version and source manifest SHA-256 metadata from lockfile header."""
    text = lockfile_path.read_text(encoding="utf-8")
    header_lines = "\n".join(line for line in text.splitlines()[:20] if line.startswith("#"))
    py_match = LOCKFILE_TARGET_PY_RE.search(header_lines)
    sha_match = LOCKFILE_MANIFEST_SHA_RE.search(header_lines)
    return {
        "target_python": py_match.group(1) if py_match else None,
        "source_manifest_sha256": sha_match.group(1) if sha_match else None,
    }


def parse_lockfile_entries(lockfile_path: Path) -> List[Dict[str, Any]]:
    """Parse exact package==version entries, optional markers, and SHA-256 hashes from a lockfile."""
    entries: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for raw_line in lockfile_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("--hash="):
            if current is not None:
                hash_val = stripped.split("--hash=", 1)[1].rstrip("\\").strip()
                current["hashes"].append(hash_val)
            continue
        if stripped.startswith("-"):
            continue
        cleaned = stripped.split("\\")[0].strip().split("#")[0].strip()
        if "==" in cleaned:
            pkg_part, rest = cleaned.split("==", 1)
            ver_part, _, marker_part = rest.partition(";")
            pkg = canonicalize_name(pkg_part.split("[")[0].strip())
            ver = ver_part.strip()
            marker = marker_part.strip()
            current = {
                "package": pkg,
                "version": ver,
                "marker": marker,
                "hashes": [],
            }
            entries.append(current)
    return entries


def parse_lockfile_pins(lockfile_path: Path) -> Dict[str, str]:
    """Parse exact package==version pins from a pip/pip-compile lockfile (supports multi-line --hash entries)."""
    pins: Dict[str, str] = {}
    for entry in parse_lockfile_entries(lockfile_path):
        pins[entry["package"]] = entry["version"]
    return pins


def _marker_matches(marker_str: str, python_version: str) -> bool:
    if not marker_str:
        return True
    return Marker(marker_str).evaluate({"python_version": python_version})


def validate_lockfile_against_runtime(
    pyproject_deps: Iterable[str],
    lockfile_path: Path,
    *,
    python_version: Optional[str] = None,
    pyproject_path: Optional[Path] = None,
    require_hashes: bool = False,
) -> Dict[str, Any]:
    """Verify runtime packages in pyproject.toml match lockfile pins using PEP 508/440 semantics."""
    entries = parse_lockfile_entries(lockfile_path)
    entries_by_pkg: Dict[str, List[Dict[str, Any]]] = {}
    missing_hashes: List[str] = []
    for entry in entries:
        entries_by_pkg.setdefault(entry["package"], []).append(entry)
        if require_hashes and not any(LOCKFILE_SHA256_RE.match(h) for h in entry["hashes"]):
            missing_hashes.append(f"{entry['package']}=={entry['version']}")

    header = _extract_lockfile_header(lockfile_path)
    expected_sha: Optional[str] = None
    header_sha = header["source_manifest_sha256"]
    stale_manifest = False
    if pyproject_path is not None:
        expected_sha = hashlib.sha256(pyproject_path.read_bytes()).hexdigest()
        stale_manifest = header_sha != expected_sha

    if python_version is not None:
        eval_versions: Tuple[str, ...] = (python_version,)
        presence_versions: Tuple[str, ...] = (python_version,)
    else:
        eval_versions = SUPPORTED_PYTHON_VERSIONS
        if header["target_python"]:
            presence_versions = (header["target_python"],)
        else:
            presence_versions = ("3.11", "3.13")

    missing: List[str] = []
    seen_missing: set[str] = set()
    conflicts: List[str] = []
    seen_conflicts: set[str] = set()

    for spec in pyproject_deps:
        req = Requirement(spec)
        pkg = canonicalize_name(req.name)
        req_marker = str(req.marker) if req.marker is not None else ""
        pkg_entries = entries_by_pkg.get(pkg, [])

        for pv in presence_versions:
            if not _marker_matches(req_marker, pv):
                continue
            has_matching_entry = any(_marker_matches(e["marker"], pv) for e in pkg_entries)
            if not has_matching_entry and pkg not in seen_missing:
                seen_missing.add(pkg)
                missing.append(pkg)

        for entry in pkg_entries:
            ver_obj = Version(entry["version"])
            for pv in eval_versions:
                if not _marker_matches(req_marker, pv) or not _marker_matches(entry["marker"], pv):
                    continue
                if not req.specifier.contains(ver_obj, prereleases=True):
                    msg = f"{pkg}=={entry['version']} violates {req} (python {pv})"
                    if msg not in seen_conflicts:
                        seen_conflicts.add(msg)
                        conflicts.append(msg)

    locked_count = len({e["package"] for e in entries})
    return {
        "valid": (
            len(missing) == 0
            and len(conflicts) == 0
            and not stale_manifest
            and len(missing_hashes) == 0
        ),
        "locked_package_count": locked_count,
        "missing_runtime_packages": missing,
        "version_conflicts": conflicts,
        "stale_manifest": stale_manifest,
        "missing_hashes": missing_hashes,
        "manifest_sha256": header_sha,
        "expected_manifest_sha256": expected_sha,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate NEXUS-SLM dependency vulnerability audit.")
    parser.add_argument("--report", type=Path, required=True, help="Path to pip-audit JSON output.")
    parser.add_argument("--osv-matrix", type=Path, default=None, help="Optional OSV severity enrichment JSON.")
    parser.add_argument("--exceptions", type=Path, default=DEFAULT_EXCEPTIONS_PATH, help="Optional waiver JSON file.")
    parser.add_argument("--sbom", type=Path, default=None, help="Optional CycloneDX SBOM JSON to validate.")
    parser.add_argument("--stderr-file", type=Path, default=None, help="Optional captured stderr log from pip-audit.")
    parser.add_argument("--scan-exit-code", type=int, default=0, help="Original exit code from pip-audit.")
    parser.add_argument("--fail-on-unknown", action="store_true", help="Treat unmapped severity findings as blocking.")
    parser.add_argument("--output", type=Path, default=None, help="Optional structured summary output path.")
    args = parser.parse_args(argv)

    stderr_text = args.stderr_file.read_text(encoding="utf-8", errors="ignore") if args.stderr_file and args.stderr_file.exists() else ""
    sev_lookup = load_severity_lookup(args.osv_matrix)
    result = evaluate_pip_audit_report(
        args.report,
        severity_lookup=sev_lookup,
        exceptions_path=args.exceptions,
        stderr_text=stderr_text,
        scan_returncode=args.scan_exit_code,
        fail_on_unknown=args.fail_on_unknown,
    )

    if args.sbom is not None:
        result["sbom"] = validate_sbom_json(args.sbom)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in result.items() if k != "findings"}, indent=2))
    if result["status"] == ScanStatus.SCAN_BLOCKED_NETWORK.value:
        return 3
    if result["status"] == ScanStatus.SCAN_FAILED_EXECUTION.value:
        return 2
    return 0 if result["policy_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
