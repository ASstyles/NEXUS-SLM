"""Dataset lineage, isolation verification, and split integrity checks."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths


def run_data_lineage_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Verify frozen V5 lineage and commercial subset zero-mutation isolation."""
    lin_path = paths.repo_root / "evidence/data_governance/v5_complete_lineage_audit.json"
    if not lin_path.exists():
        return {"status": "MISSING_LINEAGE_ARTIFACT", "path": str(lin_path)}
    lin = json.loads(lin_path.read_text(encoding="utf-8"))
    iso = lin.get("commercial_isolation_verification", {})
    return {
        "schema_version": "data_lineage_summary_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_artifact": str(lin_path),
        "commercial_readiness_verdict": lin.get("commercial_readiness_verdict"),
        "verdict_reasons": lin.get("verdict_reasons", []),
        "isolation_check_passed": bool(iso.get("isolation_check_passed")),
        "commercial_rows_verified": iso.get("total_commercial_rows_verified"),
        "nc_sa_leak_count": iso.get("cc_by_nc_sa_4_0_count"),
        "license_unverified_leak_count": iso.get("license_unverified_count"),
        "mutated_vs_frozen_v5_count": iso.get("mutated_vs_frozen_v5_count"),
        "real_public_hi_hg_in_commercial": iso.get("real_public_hindi_or_hinglish_count"),
        "data_v5_total_rows": lin.get("dataset_v5", {}).get("total_rows"),
        "provenance_count": len(lin.get("provenance_register", {})),
    }
