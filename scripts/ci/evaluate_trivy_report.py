"""Parse Trivy JSON report, join Package inventory locations, separate fixable vs unfixed findings, and enforce blocking gates."""

from __future__ import annotations

import argparse
import datetime
import json
import os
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
        for req_field in ("cve_id", "package", "justification", "evidence_urls", "owner", "expires_on"):
            if not item.get(req_field):
                raise ValueError(f"Malformed Trivy exception missing required '{req_field}': {item}")
        if not isinstance(item["evidence_urls"], list) or not all(
            isinstance(u, str) and u.startswith("https://") for u in item["evidence_urls"]
        ):
            raise ValueError(f"Malformed Trivy exception evidence_urls for {item['cve_id']}: {item['evidence_urls']}")
        if str(item["expires_on"]) < today:
            raise ValueError(f"Expired Trivy exception for {item['cve_id']} (expired {item['expires_on']})")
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


def evaluate_report(report_path: Path, exceptions_path: Path | None = None, fail_unfixed_critical: bool = True) -> int:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    exceptions = _load_exceptions(exceptions_path)

    counts: Dict[str, Dict[str, int]] = {
        sev: {"fixable": 0, "unfixed": 0}
        for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN")
    }
    status_counts: Dict[str, int] = {}
    crit_high_findings: List[Dict[str, Any]] = []
    blocking_failures: List[Dict[str, Any]] = []
    python_pkg_inventory: List[Dict[str, str]] = []

    for result in data.get("Results", []) or []:
        target = result.get("Target", "")
        rtype = result.get("Type", "")
        pkgs = result.get("Packages", []) or []
        pkg_by_id = {str(p.get("ID", "")): p for p in pkgs if p.get("ID")}

        for p in pkgs:
            pname = str(p.get("Name", "")).lower()
            if pname in ("setuptools", "wheel", "pip") or rtype == "python-pkg":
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
                exc = exceptions.get(exc_key)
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
                    "exception": exc["justification"] if exc else None,
                }
                crit_high_findings.append(row)
                if exc is None:
                    if fixed_ver:
                        blocking_failures.append(row)
                    elif sev == "CRITICAL" and fail_unfixed_critical:
                        blocking_failures.append(row)

    print(f"Trivy Report Summary ({report_path.name}):")
    print(
        "  Artifact:",
        data.get("ArtifactName", "unknown"),
        "| Digest:",
        (data.get("Metadata", {}).get("RepoDigests") or ["local"])[0],
    )
    for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN"):
        c = counts[sev]
        print(f"  {sev:8s}: total={c['fixable'] + c['unfixed']:3d} (fixable={c['fixable']:3d}, unfixed={c['unfixed']:3d})")
    if status_counts:
        print("  Statuses:", ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items())))

    if python_pkg_inventory:
        print("\nPython Packaging Inventory (Trivy Packages[]):")
        for item in python_pkg_inventory:
            print(
                f"  - {item['id']} file={item['file_path']} locs={item['locations']} "
                f"layer={item['layer']} purl={item['purl']}"
            )

    if crit_high_findings:
        print("\nCRITICAL / HIGH Findings Detail:")
        for row in crit_high_findings:
            print(
                f"  - [{row['severity']}] {row['cve_id']} pkg={row['package']} "
                f"installed={row['installed_version']} fixed={row['fixed_version']} "
                f"status={row['status']} target={row['target']} "
                f"pkg_id={row['pkg_id'] or '-'} path={row['pkg_path'] or '-'} "
                f"layer={row['layer_diff']} source={row['data_source'] or '-'}"
            )
    else:
        print("\nCRITICAL / HIGH Findings Detail: NONE (0 CRITICAL, 0 HIGH)")

    if os.getenv("GITHUB_ACTIONS") == "true" and blocking_failures:
        for row in blocking_failures[:10]:
            print(
                f"::error title=Trivy Blocker {row['cve_id']}::"
                f"pkg={row['package']} installed={row['installed_version']} fixed={row['fixed_version']} "
                f"status={row['status']} path={row['pkg_path'] or '-'} layer={row['layer_diff']} purl={row['purl'] or '-'}"
            )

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
