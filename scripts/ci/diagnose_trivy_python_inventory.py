"""Direct Trivy Python packaging & setuptools inventory diagnostic for container scans."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List


def _build_layer_history_map(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    meta = data.get("Metadata") or {}
    diff_ids = meta.get("DiffIDs") or []
    history = [h for h in (meta.get("ImageConfig") or {}).get("history", []) if not h.get("empty_layer")]
    layer_map: Dict[str, Dict[str, Any]] = {}
    for idx, diff_id in enumerate(diff_ids):
        created_by = str(history[idx].get("created_by") or "") if idx < len(history) else ""
        layer_map[str(diff_id)] = {"index": idx, "created_by": created_by}
    return layer_map


def _classify_layer_origin(diff_id: str, file_path: str, layer_map: Dict[str, Dict[str, Any]], scope: str) -> str:
    norm_fp = file_path.replace("\\", "/").lstrip("/")
    if norm_fp.startswith("opt/venv"):
        return "copied_builder_venv"
    if norm_fp.startswith(("usr/local", "usr/lib", "lib")):
        return "builder_system_python" if scope == "builder" else "base_image"

    info = layer_map.get(diff_id)
    if info:
        cmd = info["created_by"]
        if "COPY" in cmd and "/opt/venv" in cmd:
            return "copied_builder_venv"
        if scope == "builder" and ("pip install" in cmd or "venv" in cmd):
            return "builder_python_and_venv_layer"
        if "WORKDIR /app" in cmd or "apt-get upgrade" in cmd or "debian.sh" in cmd or "/usr/local" in cmd or "python3" in cmd:
            return "builder_system_python" if scope == "builder" else "base_image"
        if "COPY" in cmd:
            return "application_layer"
    return "unknown"


def _classify_artifact_kind(
    pkg: Dict[str, Any],
    all_setuptools_pkgs: List[Dict[str, Any]],
) -> str:
    analyzed_by = str(pkg.get("AnalyzedBy") or "").lower()
    file_path = str(pkg.get("FilePath") or "").strip()
    locs = pkg.get("Locations") or []
    loc_paths = [str(loc.get("FilePath") or "") for loc in locs if isinstance(loc, dict)]
    combined_paths = [p for p in [file_path, *loc_paths] if p]

    if analyzed_by == "sbom":
        return "embedded_sbom_record"

    for p in combined_paths:
        lp = p.lower()
        if lp.endswith((".whl", ".egg", ".zip", ".tar.gz", ".tgz")):
            return "package_archive"
        if ".whl!/" in lp or ".egg!/" in lp:
            return "package_archive"

    if not combined_paths:
        return "stale_or_duplicate_metadata"

    if any(lp.endswith((".dist-info/metadata", ".egg-info/pkg-info", ".egg-info")) for lp in (p.lower() for p in combined_paths)):
        if len(all_setuptools_pkgs) > 1:
            real_count = sum(
                1
                for other in all_setuptools_pkgs
                if str(other.get("AnalyzedBy") or "").lower() != "sbom" and str(other.get("FilePath") or "").strip()
            )
            if real_count > 1:
                return "duplicate_installed_distribution"
        return "real_installed_distribution"

    return "stale_or_duplicate_metadata"


def _version_below_78_1_1(ver: str) -> bool:
    if ver == "70.3.0":
        return True
    m = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?", ver.strip())
    if not m:
        return True
    parts = tuple(int(g or 0) for g in m.groups())
    return parts < (78, 1, 1)


def diagnose_report(report_path: Path, scope: str = "runtime", report_only: bool = False) -> int:
    """Inspect Trivy JSON report for all setuptools records and CVE-2025-47273."""
    data = json.loads(report_path.read_text(encoding="utf-8"))
    layer_map = _build_layer_history_map(data)

    setuptools_records: List[Dict[str, Any]] = []
    sbom_python_pkgs: List[Dict[str, Any]] = []
    cve_2025_47273_hits: List[Dict[str, Any]] = []
    failures: List[str] = []

    for result in data.get("Results", []) or []:
        target = str(result.get("Target") or "")
        rtype = str(result.get("Type") or "")
        pkgs = result.get("Packages") or []
        vulns = result.get("Vulnerabilities") or []

        vulns_by_pkg_key: Dict[str, List[Dict[str, Any]]] = {}
        for v in vulns:
            pkg_id = str(v.get("PkgID") or "")
            pkg_name = str(v.get("PkgName") or "").lower()
            inst_ver = str(v.get("InstalledVersion") or "")
            key = pkg_id or f"{pkg_name}@{inst_ver}"
            vulns_by_pkg_key.setdefault(key, []).append(v)

            if str(v.get("VulnerabilityID") or "") == "CVE-2025-47273":
                layer = v.get("Layer") or {}
                diff_id = str(layer.get("DiffID") or "")
                digest = str(layer.get("Digest") or "")
                data_src = v.get("DataSource") or {}
                hit = {
                    "target": target,
                    "type": rtype,
                    "cve_id": "CVE-2025-47273",
                    "pkg_id": pkg_id,
                    "pkg_name": str(v.get("PkgName") or ""),
                    "installed_version": inst_ver,
                    "fixed_version": str(v.get("FixedVersion") or ""),
                    "status": str(v.get("Status") or ""),
                    "pkg_path": str(v.get("PkgPath") or "-"),
                    "purl": str((v.get("PkgIdentifier") or {}).get("PURL") or "-"),
                    "layer_digest": digest or "-",
                    "layer_diff_id": diff_id or "-",
                    "data_source": f"{data_src.get('ID', '')} ({data_src.get('Name', '')})".strip(),
                }
                cve_2025_47273_hits.append(hit)

        setuptools_pkgs = [p for p in pkgs if str(p.get("Name") or "").lower() == "setuptools"]
        for p in pkgs:
            if str(p.get("AnalyzedBy") or "").lower() == "sbom" and rtype == "python-pkg":
                sbom_python_pkgs.append(p)

        for p in setuptools_pkgs:
            pkg_id = str(p.get("ID") or f"{p.get('Name', '')}@{p.get('Version', '')}")
            ver = str(p.get("Version") or "")
            file_path = str(p.get("FilePath") or "").strip()
            locs = p.get("Locations") or []
            layer = p.get("Layer") or {}
            layer_digest = str(layer.get("Digest") or "")
            layer_diff = str(layer.get("DiffID") or "")
            purl = str((p.get("Identifier") or {}).get("PURL") or "-")
            analyzed_by = str(p.get("AnalyzedBy") or rtype or "-")

            linked_vulns = vulns_by_pkg_key.get(pkg_id) or vulns_by_pkg_key.get(f"setuptools@{ver}") or []
            vuln_sources = sorted(
                {str((lv.get("DataSource") or {}).get("ID") or "") for lv in linked_vulns if lv.get("DataSource")}
            )
            data_source = f"analyzer={analyzed_by}" + (
                f", vuln_db={','.join(vuln_sources)}" if vuln_sources else ""
            )

            kind = _classify_artifact_kind(p, setuptools_pkgs)
            origin = _classify_layer_origin(layer_diff, file_path, layer_map, scope=scope)
            layer_cmd = layer_map.get(layer_diff, {}).get("created_by", "")

            rec = {
                "package_id": pkg_id,
                "version": ver,
                "file_path": file_path or "-",
                "locations": locs,
                "layer_digest": layer_digest or "-",
                "layer_diff_id": layer_diff or "-",
                "layer_created_by": layer_cmd or "-",
                "purl": purl,
                "target": target,
                "data_source": data_source,
                "artifact_kind": kind,
                "layer_origin": origin,
                "uid": str((p.get("Identifier") or {}).get("UID") or "-"),
            }
            setuptools_records.append(rec)

            if _version_below_78_1_1(ver):
                if scope == "builder" and origin == "builder_system_python":
                    continue
                failures.append(
                    f"vulnerable setuptools@{ver} (<78.1.1) detected: kind={kind}, origin={origin}, "
                    f"layer_diff={layer_diff or '-'}, purl={purl}, file_path={file_path or '-'}"
                )

    for hit in cve_2025_47273_hits:
        if scope == "builder":
            matching = [
                r for r in setuptools_records if r["version"] == hit["installed_version"] and r["layer_diff_id"] == hit["layer_diff_id"]
            ]
            if matching and all(r["layer_origin"] == "builder_system_python" for r in matching):
                continue
        failures.append(
            f"CVE-2025-47273 detected for setuptools@{hit['installed_version']} "
            f"(layer_digest={hit['layer_digest']}, purl={hit['purl']}, source={hit['data_source']})"
        )

    print(f"=== Trivy Python Setuptools Inventory Diagnostic ({report_path.name}, scope={scope}) ===")
    print(f"  Total setuptools package record(s) discovered: {len(setuptools_records)}")
    print(f"  Total SBOM-analyzed Python package record(s): {len(sbom_python_pkgs)}")
    for idx, rec in enumerate(setuptools_records, 1):
        print(f"  [{idx}] Package ID       : {rec['package_id']}")
        print(f"      Version          : {rec['version']}")
        print(f"      File path        : {rec['file_path']}")
        print(f"      Package locations: {json.dumps(rec['locations'])}")
        print(f"      Layer digest     : {rec['layer_digest']} (diff_id={rec['layer_diff_id']})")
        print(f"      Layer origin     : {rec['layer_origin']} ({rec['layer_created_by'][:100]})")
        print(f"      Artifact kind    : {rec['artifact_kind']}")
        print(f"      PURL             : {rec['purl']}")
        print(f"      Target           : {rec['target']}")
        print(f"      Data source      : {rec['data_source']}")

    if cve_2025_47273_hits:
        print("\n  CVE-2025-47273 Findings:")
        for hit in cve_2025_47273_hits:
            print(
                f"    - pkg={hit['pkg_id']} version={hit['installed_version']} fixed={hit['fixed_version']} "
                f"layer={hit['layer_digest']} path={hit['pkg_path']} purl={hit['purl']} source={hit['data_source']}"
            )
    else:
        print("\n  CVE-2025-47273 Findings: NONE")

    if scope == "runtime":
        if len(setuptools_records) > 1:
            failures.append(
                f"Multiple setuptools records found in runtime Trivy inventory: "
                f"{[(r['version'], r['file_path'], r['artifact_kind']) for r in setuptools_records]}"
            )
        if not setuptools_records:
            failures.append("No setuptools record found in runtime Trivy inventory (expected patched >=78.1.1).")

    if failures:
        print("\nTRIVY DIAGNOSTIC FAILURE:")
        for msg in failures:
            print(f"  ERROR: {msg}")
            if os.getenv("GITHUB_ACTIONS") == "true" and not report_only:
                print(f"::error title=Trivy Setuptools Diagnostic Failure::{msg}")
        return 0 if report_only else 1

    print("\nTRIVY DIAGNOSTIC PASSED: Zero setuptools@70.3.0, zero CVE-2025-47273, clean single setuptools record.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect Trivy JSON report for setuptools packages and CVE-2025-47273.")
    ap.add_argument("report", type=Path)
    ap.add_argument("--scope", choices=("runtime", "builder"), default="runtime")
    ap.add_argument("--report-only", action="store_true", help="Print diagnostic details without failing exit code.")
    args = ap.parse_args()
    return diagnose_report(args.report, scope=args.scope, report_only=args.report_only)


if __name__ == "__main__":
    raise SystemExit(main())
