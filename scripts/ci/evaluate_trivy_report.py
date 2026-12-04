"""Parse Trivy JSON report, separate fixable vs unfixed findings, and enforce blocking security gates."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List


def _load_exceptions(path: Path | None) -> Dict[str, Dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw if isinstance(raw, list) else raw.get("exceptions", [])
    today = datetime.date.today().isoformat()
    active: Dict[str, Dict[str, Any]] = {}
    for item in entries:
        for req_field in ("cve_id", "package", "justification", "owner", "expires_on"):
            if not item.get(req_field):
                raise ValueError(f"Malformed Trivy exception missing required '{req_field}': {item}")
        if str(item["expires_on"]) < today:
            raise ValueError(f"Expired Trivy exception for {item['cve_id']} (expired {item['expires_on']})")
        active[f"{item['cve_id']}::{item['package']}"] = item
    return active


def evaluate_report(report_path: Path, exceptions_path: Path | None = None, fail_unfixed_critical: bool = True) -> int:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    exceptions = _load_exceptions(exceptions_path)

    counts: Dict[str, Dict[str, int]] = {
        sev: {"fixable": 0, "unfixed": 0}
        for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN")
    }
    crit_high_findings: List[Dict[str, Any]] = []
    blocking_failures: List[Dict[str, Any]] = []

    for result in data.get("Results", []) or []:
        target = result.get("Target", "")
        rtype = result.get("Type", "")
        for vuln in result.get("Vulnerabilities", []) or []:
            sev = str(vuln.get("Severity", "UNKNOWN")).upper()
            fixed_ver = str(vuln.get("FixedVersion", "") or "").strip()
            bucket = "fixable" if fixed_ver else "unfixed"
            counts.setdefault(sev, {"fixable": 0, "unfixed": 0})
            counts[sev][bucket] += 1

            if sev in ("CRITICAL", "HIGH"):
                cve_id = str(vuln.get("VulnerabilityID", ""))
                pkg = str(vuln.get("PkgName", ""))
                exc_key = f"{cve_id}::{pkg}"
                exc = exceptions.get(exc_key)
                row = {
                    "target": target,
                    "type": rtype,
                    "cve_id": cve_id,
                    "severity": sev,
                    "package": pkg,
                    "installed_version": vuln.get("InstalledVersion", ""),
                    "fixed_version": fixed_ver or "(unfixed)",
                    "status": vuln.get("Status", ""),
                    "pkg_path": vuln.get("PkgPath", ""),
                    "exception": exc["justification"] if exc else None,
                }
                crit_high_findings.append(row)
                if exc is None:
                    if fixed_ver:
                        blocking_failures.append(row)
                    elif sev == "CRITICAL" and fail_unfixed_critical:
                        blocking_failures.append(row)

    print(f"Trivy Report Summary ({report_path.name}):")
    print("  Artifact:", data.get("ArtifactName", "unknown"), "| Digest:", (data.get("Metadata", {}).get("RepoDigests") or ["local"])[0])
    for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN"):
        c = counts[sev]
        print(f"  {sev:8s}: total={c['fixable'] + c['unfixed']:3d} (fixable={c['fixable']:3d}, unfixed={c['unfixed']:3d})")

    if crit_high_findings:
        print("\nCRITICAL / HIGH Findings Detail:")
        for row in crit_high_findings:
            print(
                f"  - [{row['severity']}] {row['cve_id']} pkg={row['package']} "
                f"installed={row['installed_version']} fixed={row['fixed_version']} "
                f"target={row['target']} path={row['pkg_path'] or '-'} "
                f"status={row['status'] or '-'}"
            )
    else:
        print("\nCRITICAL / HIGH Findings Detail: NONE (0 CRITICAL, 0 HIGH)")

    if blocking_failures:
        print(f"\nSECURITY GATE FAILED: {len(blocking_failures)} blocking CRITICAL/HIGH vulnerability finding(s).")
        return 1

    print("\nSECURITY GATE PASSED: 0 unapproved CRITICAL or fixable HIGH vulnerabilities.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect Trivy JSON report and enforce security acceptance policy.")
    ap.add_argument("report", type=Path)
    ap.add_argument("--exceptions", type=Path, default=None)
    ap.add_argument("--allow-unfixed-critical", action="store_true")
    args = ap.parse_args()
    return evaluate_report(
        args.report,
        exceptions_path=args.exceptions,
        fail_unfixed_critical=not args.allow_unfixed_critical,
    )


if __name__ == "__main__":
    raise SystemExit(main())
