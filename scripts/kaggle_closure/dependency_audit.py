"""Python runtime compatibility, dependency sync, and pip-audit vulnerability parsing."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths


def run_dependency_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Audit Python 3.10 vs 3.11+ support policy and recompute exact vulnerability counts."""
    repo = paths.repo_root
    pa_path = repo / "evidence/security/pip_audit_venv.json"
    pa_lock_path = repo / "evidence/security/gap06/pip_audit_lockfile_post.json"
    sbom_path = repo / "evidence/security/sbom.cdx.json"

    pkgs: dict[str, dict[str, Any]] = {}
    unique_ids: set[str] = set()
    entries = 0
    if pa_path.exists():
        pa = json.loads(pa_path.read_text(encoding="utf-8"))
        for dep in pa.get("dependencies", []):
            vs = dep.get("vulns") or []
            if vs:
                entries += len(vs)
                pkgs[dep["name"]] = {
                    "installed_version": dep.get("version"),
                    "vulnerability_count": len(vs),
                    "fixed_versions": sorted(
                        {fv for v in vs for fv in (v.get("fix_versions") or []) if fv}
                    ),
                }
                for v in vs:
                    unique_ids.add(str(v.get("id")))

    lock_summary = json.loads(pa_lock_path.read_text(encoding="utf-8")) if pa_lock_path.exists() else {}
    sbom_components = 0
    if sbom_path.exists():
        sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
        sbom_components = len(sbom.get("components") or [])

    return {
        "schema_version": "dependency_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_supported_python": ">=3.11 (container pinned python:3.15-slim-trixie)",
        "python_310_policy": "DEPRECATED_NON_PRODUCTION_RESEARCH_ONLY",
        "legacy_py310_scan_source": str(pa_path),
        "legacy_py310_vulnerable_packages": pkgs,
        "legacy_py310_total_entries": entries,
        "legacy_py310_unique_ids": len(unique_ids),
        "lockfile_post_audit_present": bool(lock_summary),
        "sbom_path": str(sbom_path),
        "sbom_components_count": sbom_components,
        "note": "Offline runs parse archived scan JSON; refresh pip-audit against live PyPI/OSV when network is enabled.",
    }
