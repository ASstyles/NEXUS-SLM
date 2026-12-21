"""Parse Trivy JSON reports (image, config, secret), validate SBOMs/digests, and enforce security policy gates."""

from __future__ import annotations

import argparse
import datetime
import json
import os
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrivyScanStatus(str, Enum):
    """Explicit machine-readable container security scan statuses."""

    SCAN_PASSED_NO_FINDINGS = "SCAN_PASSED_NO_FINDINGS"
    SCAN_COMPLETED_FINDINGS_PRESENT = "SCAN_COMPLETED_FINDINGS_PRESENT"
    SCAN_BLOCKED_NETWORK = "SCAN_BLOCKED_NETWORK"
    SCAN_FAILED_EXECUTION = "SCAN_FAILED_EXECUTION"


TRIVY_NETWORK_ERROR_INDICATORS = (
    "failed to download vulnerability db",
    "db error",
    "403 forbidden",
    "connection refused",
    "context deadline exceeded",
    "no such host",
    "tls:",
    "unable to find image",
)


def classify_trivy_failure(stderr_text: str, returncode: int) -> TrivyScanStatus:
    """Distinguish Trivy DB/network outages from malformed execution failures."""
    lowered = (stderr_text or "").lower()
    if any(tok in lowered for tok in TRIVY_NETWORK_ERROR_INDICATORS):
        return TrivyScanStatus.SCAN_BLOCKED_NETWORK
    if returncode == 0:
        return TrivyScanStatus.SCAN_PASSED_NO_FINDINGS
    return TrivyScanStatus.SCAN_FAILED_EXECUTION


def _safe_diag_text(value: Any, max_len: int = 200) -> str:
    """Return a single-line, control-character-free, length-bounded metadata string."""
    if value is None:
        return ""
    cleaned = "".join(ch if ch.isprintable() and ch not in "\r\n\t" else " " for ch in str(value))
    return cleaned.strip()[:max_len]


def _safe_nonneg_int(value: Any) -> int:
    """Coerce an untrusted count field to a non-negative plain integer."""
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _sanitize_blocking_item(row: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize only allowlisted metadata fields from a Trivy finding."""
    kind = _safe_diag_text(row.get("kind"), 32)
    if kind == "secret":
        return {
            "kind": "secret",
            "target": _safe_diag_text(row.get("target"), 200),
            "rule_id": _safe_diag_text(row.get("rule_id"), 80),
            "category": _safe_diag_text(row.get("category"), 80),
            "severity": _safe_diag_text(row.get("severity"), 16),
            "start_line": _safe_nonneg_int(row.get("start_line")) if row.get("start_line") is not None else None,
            "end_line": _safe_nonneg_int(row.get("end_line")) if row.get("end_line") is not None else None,
        }
    if kind == "misconfiguration":
        return {
            "kind": "misconfiguration",
            "target": _safe_diag_text(row.get("target"), 200),
            "id": _safe_diag_text(row.get("id"), 80),
            "severity": _safe_diag_text(row.get("severity"), 16),
            "title": _safe_diag_text(row.get("title"), 200),
            "resolution": _safe_diag_text(row.get("resolution"), 300),
        }
    return {
        "target": _safe_diag_text(row.get("target"), 200),
        "type": _safe_diag_text(row.get("type"), 64),
        "cve_id": _safe_diag_text(row.get("cve_id"), 64),
        "severity": _safe_diag_text(row.get("severity"), 16),
        "package": _safe_diag_text(row.get("package"), 120),
        "pkg_id": _safe_diag_text(row.get("pkg_id"), 160),
        "installed_version": _safe_diag_text(row.get("installed_version"), 80),
        "fixed_version": _safe_diag_text(row.get("fixed_version"), 80),
        "status": _safe_diag_text(row.get("status"), 64),
        "pkg_path": _safe_diag_text(row.get("pkg_path"), 240),
        "purl": _safe_diag_text(row.get("purl"), 200),
        "data_source": _safe_diag_text(row.get("data_source"), 80),
        "layer_diff": _safe_diag_text(row.get("layer_diff"), 40),
        "new_since_baseline": bool(row.get("new_since_baseline", False)),
        "exception": _safe_diag_text(row.get("exception"), 240) if row.get("exception") else None,
    }


def _load_exceptions(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw if isinstance(raw, list) else raw.get("exceptions", [])
    today = datetime.date.today().isoformat()
    active: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(entries):
        for req_field in ("cve_id", "package", "justification", "evidence_urls", "owner", "expires_on"):
            if not item.get(req_field):
                raise ValueError(f"Malformed Trivy exception entry #{idx}: missing required field '{req_field}'")
        safe_cve = _safe_diag_text(item["cve_id"], 64)
        if not isinstance(item["evidence_urls"], list) or not all(
            isinstance(u, str) and u.startswith("https://") for u in item["evidence_urls"]
        ):
            raise ValueError(f"Malformed Trivy exception evidence_urls for {safe_cve}: expected list of https:// URLs")
        if str(item["expires_on"]) < today:
            raise ValueError(f"Expired Trivy exception for {safe_cve} (expired {_safe_diag_text(item['expires_on'], 32)})")
        active[f"{item['cve_id']}::{item['package']}"] = item
    return active


def _resolve_pkg_details(vuln: Dict[str, Any], pkg_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    pkg_id = str(vuln.get("PkgID", "") or "")
    pkg_obj = pkg_by_id.get(pkg_id, {})

    pkg_path = str(vuln.get("PkgPath", "") or pkg_obj.get("FilePath", "") or "").strip()
    locs = pkg_obj.get("Locations") or []
    if not pkg_path and locs:
        loc_parts = []
        for loc in locs:
            if isinstance(loc, dict):
                fp = loc.get("FilePath") or ""
                sl = loc.get("StartLine")
                el = loc.get("EndLine")
                if fp and sl:
                    loc_parts.append(f"{fp}:{sl}-{el or sl}")
                elif fp:
                    loc_parts.append(fp)
                elif sl:
                    loc_parts.append(f"line:{sl}-{el or sl}")
        pkg_path = ", ".join(loc_parts)

    purl = str((vuln.get("PkgIdentifier") or pkg_obj.get("Identifier") or {}).get("PURL", "") or "")
    layer = vuln.get("Layer") or pkg_obj.get("Layer") or {}
    layer_diff = str(layer.get("DiffID", "") or "")
    data_src = str((vuln.get("DataSource") or {}).get("ID", "") or "")
    return {
        "pkg_id": pkg_id,
        "pkg_path": pkg_path,
        "purl": purl,
        "layer_diff": layer_diff[:19] if layer_diff else "-",
        "layer_full": layer_diff,
        "data_source": data_src,
    }


def validate_container_sbom(sbom_path: Path) -> Dict[str, Any]:
    """Validate Trivy CycloneDX container SBOM structure, components, and metadata."""
    if not sbom_path.exists():
        raise FileNotFoundError(f"Container SBOM file missing: {sbom_path}")
    raw = sbom_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Container SBOM file is empty: {sbom_path}")
    data = json.loads(raw)
    if data.get("bomFormat") != "CycloneDX":
        raise ValueError(f"Invalid container SBOM bomFormat: {data.get('bomFormat')!r}")
    components = data.get("components") or []
    if not isinstance(components, list) or len(components) == 0:
        raise ValueError("Container CycloneDX SBOM contains zero components")
    metadata = data.get("metadata") or {}
    return {
        "valid": True,
        "bom_format": data.get("bomFormat"),
        "spec_version": data.get("specVersion"),
        "component_count": len(components),
        "timestamp": metadata.get("timestamp"),
        "root_component_name": (metadata.get("component") or {}).get("name"),
        "root_component_version": (metadata.get("component") or {}).get("version"),
    }


def analyze_trivy_report(
    report_path: Optional[Path],
    *,
    exceptions_path: Optional[Path] = None,
    fail_unfixed_critical: bool = True,
    fail_unfixed_high: bool = False,
    require_digest: bool = False,
    stderr_text: str = "",
    scan_returncode: int = 0,
    baseline_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Parse Trivy image/config/secret JSON and return structured security policy summary."""
    if stderr_text and any(tok in stderr_text.lower() for tok in TRIVY_NETWORK_ERROR_INDICATORS):
        return {
            "status": TrivyScanStatus.SCAN_BLOCKED_NETWORK.value,
            "policy_passed": False,
            "blocking_failures": [],
            "counts": {},
            "misconfig_counts": {},
            "secret_count": 0,
            "error": "Trivy vulnerability database/network access blocked.",
        }

    if report_path is None or not report_path.exists():
        status = classify_trivy_failure(stderr_text, scan_returncode or 1)
        if status == TrivyScanStatus.SCAN_PASSED_NO_FINDINGS:
            status = TrivyScanStatus.SCAN_FAILED_EXECUTION
        return {
            "status": status.value,
            "policy_passed": False,
            "blocking_failures": [],
            "counts": {},
            "misconfig_counts": {},
            "secret_count": 0,
            "error": f"Trivy report missing: {report_path}",
        }

    raw_text = report_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return {
            "status": TrivyScanStatus.SCAN_FAILED_EXECUTION.value,
            "policy_passed": False,
            "blocking_failures": [],
            "counts": {},
            "misconfig_counts": {},
            "secret_count": 0,
            "error": f"Trivy report is empty: {report_path}",
        }

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return {
            "status": TrivyScanStatus.SCAN_FAILED_EXECUTION.value,
            "policy_passed": False,
            "blocking_failures": [],
            "counts": {},
            "misconfig_counts": {},
            "secret_count": 0,
            "error": f"Invalid Trivy JSON (JSONDecodeError at line {exc.lineno}, col {exc.colno})",
        }

    if not isinstance(data, dict) or "Results" not in data or not isinstance(data["Results"], list):
        return {
            "status": TrivyScanStatus.SCAN_FAILED_EXECUTION.value,
            "policy_passed": False,
            "blocking_failures": [],
            "counts": {},
            "misconfig_counts": {},
            "secret_count": 0,
            "error": "Invalid Trivy report schema: missing 'Results' list",
        }

    meta_obj = data.get("Metadata") or {}
    repo_digests = meta_obj.get("RepoDigests") or []
    image_id = str(meta_obj.get("ImageID") or "")
    digest_present = bool(repo_digests or image_id.startswith("sha256:"))
    if require_digest and not digest_present:
        return {
            "status": TrivyScanStatus.SCAN_FAILED_EXECUTION.value,
            "policy_passed": False,
            "blocking_failures": [],
            "counts": {},
            "misconfig_counts": {},
            "secret_count": 0,
            "error": "Missing container image digest metadata (RepoDigests or sha256 ImageID)",
        }

    exceptions = _load_exceptions(exceptions_path)
    baseline_cves: set[str] = set()
    if baseline_path and baseline_path.exists():
        bdata = json.loads(baseline_path.read_text(encoding="utf-8"))
        for r in bdata.get("Results", []) or []:
            for v in r.get("Vulnerabilities", []) or []:
                if v.get("VulnerabilityID"):
                    baseline_cves.add(f"{v.get('VulnerabilityID')}::{v.get('PkgName', '')}")

    counts: Dict[str, Dict[str, int]] = {
        sev: {"fixable": 0, "unfixed": 0}
        for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN")
    }
    misconfig_counts: Dict[str, int] = {sev: 0 for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN")}
    status_counts: Dict[str, int] = {}
    crit_high_findings: List[Dict[str, Any]] = []
    blocking_failures: List[Dict[str, Any]] = []
    misconfig_failures: List[Dict[str, Any]] = []
    secret_findings: List[Dict[str, Any]] = []
    python_pkg_inventory: List[Dict[str, str]] = []
    total_vulns = 0
    total_misconfigs = 0
    credential_policy_hits = 0

    for result in data.get("Results", []) or []:
        target = str(result.get("Target", ""))
        rtype = str(result.get("Type", ""))
        pkgs = result.get("Packages", []) or []
        pkg_by_id = {str(p.get("ID", "")): p for p in pkgs if p.get("ID")}

        for p in pkgs:
            pname = str(p.get("Name", "")).lower()
            if pname in ("setuptools", "wheel", "pip"):
                python_pkg_inventory.append(
                    {
                        "target": target,
                        "id": str(p.get("ID", "")),
                        "name": str(p.get("Name", "")),
                        "version": str(p.get("Version", "")),
                        "file_path": str(p.get("FilePath", "") or "-"),
                        "locations": json.dumps(p.get("Locations") or []),
                        "layer": str((p.get("Layer") or {}).get("DiffID", "") or "-")[:19],
                        "purl": str((p.get("Identifier") or {}).get("PURL", "") or "-"),
                    }
                )

        for vuln in result.get("Vulnerabilities", []) or []:
            total_vulns += 1
            sev = str(vuln.get("Severity", "UNKNOWN")).upper()
            vstatus = str(vuln.get("Status", "") or "unknown").lower()
            fixed_ver = str(vuln.get("FixedVersion", "") or "").strip()
            bucket = "fixable" if fixed_ver else "unfixed"
            counts.setdefault(sev, {"fixable": 0, "unfixed": 0})
            counts[sev][bucket] += 1
            status_counts[vstatus] = status_counts.get(vstatus, 0) + 1

            if sev in ("CRITICAL", "HIGH"):
                cve_id = str(vuln.get("VulnerabilityID", ""))
                pkg = str(vuln.get("PkgName", ""))
                exc_key = f"{cve_id}::{pkg}"
                waiver = exceptions.get(exc_key)
                is_new_vs_baseline = exc_key not in baseline_cves
                meta = _resolve_pkg_details(vuln, pkg_by_id)
                row = {
                    "target": target,
                    "type": rtype,
                    "cve_id": cve_id,
                    "severity": sev,
                    "package": pkg,
                    "pkg_id": meta["pkg_id"],
                    "installed_version": vuln.get("InstalledVersion", ""),
                    "fixed_version": fixed_ver or "(unfixed)",
                    "status": vstatus,
                    "pkg_path": meta["pkg_path"],
                    "purl": meta["purl"],
                    "data_source": meta["data_source"],
                    "layer_diff": meta["layer_diff"],
                    "new_since_baseline": is_new_vs_baseline,
                    "exception": waiver["justification"] if waiver else None,
                }
                crit_high_findings.append(row)
                if waiver is None:
                    if fixed_ver:
                        blocking_failures.append(row)
                    elif sev == "CRITICAL" and fail_unfixed_critical:
                        blocking_failures.append(row)
                    elif sev == "HIGH" and (fail_unfixed_high or (baseline_path is not None and is_new_vs_baseline)):
                        blocking_failures.append(row)

        for mis in result.get("Misconfigurations", []) or []:
            if str(mis.get("Status", "FAIL")).upper() == "PASS":
                continue
            total_misconfigs += 1
            sev = str(mis.get("Severity", "UNKNOWN")).upper()
            misconfig_counts[sev] = misconfig_counts.get(sev, 0) + 1
            mid = str(mis.get("ID", ""))
            mis_waiver = exceptions.get(f"{mid}::{target}")
            if sev in ("CRITICAL", "HIGH") and mis_waiver is None:
                row = {
                    "kind": "misconfiguration",
                    "target": target,
                    "id": mid,
                    "severity": sev,
                    "title": str(mis.get("Title", "")),
                    "resolution": str(mis.get("Resolution", "")),
                }
                misconfig_failures.append(row)
                blocking_failures.append(row)

        for sec in result.get("Secrets", []) or []:
            # Explicit allowlist: never copy Match, Code, or raw token fields from Trivy output.
            credential_policy_hits += 1
            row = _sanitize_blocking_item(
                {
                    "kind": "secret",
                    "target": target,
                    "rule_id": sec.get("RuleID", ""),
                    "category": sec.get("Category", ""),
                    "severity": str(sec.get("Severity", "CRITICAL")).upper(),
                    "start_line": sec.get("StartLine"),
                    "end_line": sec.get("EndLine"),
                }
            )
            secret_findings.append(row)
            blocking_failures.append(row)

    total_any = total_vulns + total_misconfigs + credential_policy_hits
    scan_status = TrivyScanStatus.SCAN_PASSED_NO_FINDINGS if total_any == 0 else TrivyScanStatus.SCAN_COMPLETED_FINDINGS_PRESENT
    return {
        "status": scan_status.value,
        "policy_passed": len(blocking_failures) == 0,
        "artifact_name": _safe_diag_text(data.get("ArtifactName", "unknown"), 200),
        "digest": _safe_diag_text(repo_digests[0] if repo_digests else (image_id or "local"), 200),
        "counts": counts,
        "status_counts": status_counts,
        "misconfig_counts": misconfig_counts,
        "secret_count": credential_policy_hits,
        "total_vulnerabilities": total_vulns,
        "total_misconfigurations": total_misconfigs,
        "crit_high_findings": crit_high_findings,
        "misconfig_failures": misconfig_failures,
        "secret_findings": secret_findings,
        "blocking_failures": blocking_failures,
        "python_pkg_inventory": python_pkg_inventory,
        "error": None,
    }


def evaluate_report(
    report_path: Path,
    exceptions_path: Optional[Path] = None,
    fail_unfixed_critical: bool = True,
    *,
    fail_unfixed_high: bool = False,
    require_digest: bool = False,
    sbom_path: Optional[Path] = None,
    baseline_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> int:
    """Evaluate a Trivy report, print human diagnostics, and return exit code (0=pass, 1=blocked, 2/3=error)."""
    summary = analyze_trivy_report(
        report_path,
        exceptions_path=exceptions_path,
        fail_unfixed_critical=fail_unfixed_critical,
        fail_unfixed_high=fail_unfixed_high,
        require_digest=require_digest,
        baseline_path=baseline_path,
    )
    if sbom_path is not None:
        summary["sbom"] = validate_container_sbom(sbom_path)

    if output_path is not None:
        safe_out_summary = {
            "status": _safe_diag_text(summary.get("status"), 64),
            "policy_passed": bool(summary.get("policy_passed", False)),
            "artifact_name": _safe_diag_text(summary.get("artifact_name"), 200),
            "digest": _safe_diag_text(summary.get("digest"), 200),
            "counts": summary.get("counts", {}),
            "status_counts": summary.get("status_counts", {}),
            "misconfig_counts": summary.get("misconfig_counts", {}),
            "secret_count": _safe_nonneg_int(summary.get("secret_count")),
            "total_vulnerabilities": _safe_nonneg_int(summary.get("total_vulnerabilities")),
            "total_misconfigurations": _safe_nonneg_int(summary.get("total_misconfigurations")),
            "crit_high_findings": [
                _sanitize_blocking_item(r) for r in (summary.get("crit_high_findings") or []) if isinstance(r, dict)
            ],
            "misconfig_failures": [
                _sanitize_blocking_item(r) for r in (summary.get("misconfig_failures") or []) if isinstance(r, dict)
            ],
            "secret_findings": [
                _sanitize_blocking_item(r) for r in (summary.get("secret_findings") or []) if isinstance(r, dict)
            ],
            "blocking_failures": [
                _sanitize_blocking_item(r) for r in (summary.get("blocking_failures") or []) if isinstance(r, dict)
            ],
            "python_pkg_inventory": summary.get("python_pkg_inventory", []),
            "error": _safe_diag_text(summary.get("error"), 300) if summary.get("error") else None,
        }
        if "sbom" in summary:
            safe_out_summary["sbom"] = summary["sbom"]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(safe_out_summary, indent=2), encoding="utf-8")

    if summary["status"] in (TrivyScanStatus.SCAN_BLOCKED_NETWORK.value, TrivyScanStatus.SCAN_FAILED_EXECUTION.value):
        print(f"TRIVY EXECUTION ERROR ({_safe_diag_text(summary['status'], 64)}): {_safe_diag_text(summary.get('error'), 300)}")
        return 3 if summary["status"] == TrivyScanStatus.SCAN_BLOCKED_NETWORK.value else 2

    print(f"Trivy Report Summary ({report_path.name}):")
    print(f"  Artifact: {_safe_diag_text(summary['artifact_name'], 200)} | Digest: {_safe_diag_text(summary['digest'], 200)} | Status: {_safe_diag_text(summary['status'], 64)}")
    for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN"):
        c = summary["counts"][sev]
        print(f"  {sev:8s}: total={c['fixable'] + c['unfixed']:3d} (fixable={c['fixable']:3d}, unfixed={c['unfixed']:3d})")
    if summary["misconfig_counts"]:
        print("  Misconfigurations:", summary["misconfig_counts"])
    credential_match_count = _safe_nonneg_int(summary.get("secret_count"))
    if credential_match_count > 0:
        print("  Credential Policy Matches:", credential_match_count)
    if summary["status_counts"]:
        print("  Statuses:", ", ".join(f"{k}={v}" for k, v in sorted(summary["status_counts"].items())))

    if summary["python_pkg_inventory"]:
        print("\nPython Packaging Inventory (Trivy Packages[]):")
        for item in summary["python_pkg_inventory"]:
            print(
                f"  - {item['id']} file={item['file_path']} locs={item['locations']} "
                f"layer={item['layer']} purl={item['purl']}"
            )

    if summary["crit_high_findings"]:
        print("\nCRITICAL / HIGH Findings Detail:")
        for row in summary["crit_high_findings"]:
            print(
                f"  - [{row['severity']}] {row['cve_id']} pkg={row['package']} "
                f"installed={row['installed_version']} fixed={row['fixed_version']} "
                f"status={row['status']} target={row['target']} "
                f"pkg_id={row['pkg_id'] or '-'} path={row['pkg_path'] or '-'} "
                f"layer={row['layer_diff']} source={row['data_source'] or '-'}"
            )
    else:
        print("\nCRITICAL / HIGH Findings Detail: NONE (0 CRITICAL, 0 HIGH)")

    if os.getenv("GITHUB_ACTIONS") == "true" and summary["blocking_failures"]:
        for row in summary["blocking_failures"][:10]:
            print(
                f"::error title=Trivy Blocker {row.get('cve_id') or row.get('id') or row.get('rule_id', 'POLICY')}::"
                f"target={row.get('target', '-')} severity={row.get('severity', '-')}"
            )

    if not summary["policy_passed"]:
        print(f"\nSECURITY GATE FAILED: {len(summary['blocking_failures'])} blocking finding(s).")
        return 1

    print("\nSECURITY GATE PASSED: 0 unapproved blocking vulnerabilities, misconfigurations, or secrets.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect Trivy JSON report and enforce security acceptance policy.")
    ap.add_argument("report", type=Path)
    ap.add_argument("--exceptions", type=Path, default=None)
    ap.add_argument("--allow-unfixed-critical", action="store_true")
    ap.add_argument("--fail-unfixed-high", action="store_true")
    ap.add_argument("--require-digest", action="store_true")
    ap.add_argument("--sbom", type=Path, default=None)
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    return evaluate_report(
        args.report,
        exceptions_path=args.exceptions,
        fail_unfixed_critical=not args.allow_unfixed_critical,
        fail_unfixed_high=args.fail_unfixed_high,
        require_digest=args.require_digest,
        sbom_path=args.sbom,
        baseline_path=args.baseline,
        output_path=args.output,
    )


if __name__ == "__main__":
    raise SystemExit(main())
