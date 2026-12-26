"""Source-level licensing ledger and commercial-rights verification."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from scripts.kaggle_closure.checkpoint_manager import atomic_write_json
from scripts.kaggle_closure.paths import ClosurePaths


def run_license_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Generate canonical evidence/data_quality/commercial_rights_ledger.json from verified audit data."""
    paths.ensure_dirs()
    lic_path = paths.repo_root / "evidence/data_governance/dataset_v5_license_audit.json"
    lin_path = paths.repo_root / "evidence/data_governance/v5_complete_lineage_audit.json"
    lic = json.loads(lic_path.read_text(encoding="utf-8")) if lic_path.exists() else {}
    lin = json.loads(lin_path.read_text(encoding="utf-8")) if lin_path.exists() else {}

    prov_counts = lic.get("provenance_counts", {})
    sources: list[dict[str, Any]] = []
    for key, meta in sorted((lic.get("provenance_register") or {}).items()):
        usage = meta.get("usage_class", "LICENSE_UNVERIFIED")
        sources.append(
            {
                "provenance_key": key,
                "source_name": meta.get("source_name"),
                "source_url": meta.get("source_url"),
                "license_id": meta.get("license_id"),
                "usage_class": usage,
                "commercial_use_permitted": bool(meta.get("commercial_use_permitted")),
                "attribution_required": bool(meta.get("attribution_required")),
                "share_alike_required": bool(meta.get("share_alike_required")),
                "non_commercial_restricted": bool(meta.get("non_commercial_restricted")),
                "record_count_v5": int(prov_counts.get(key, 0)),
                "is_real_public": key.startswith("real_public_"),
                "is_synthetic_or_curated": key.startswith("curated_"),
                "legal_counsel_signoff": "PENDING_EXTERNAL_LEGAL_REVIEW",
                "notes": meta.get("notes"),
            }
        )

    ledger = {
        "schema_version": "commercial_rights_ledger_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_commercial_status": lin.get("commercial_readiness_verdict", "RESEARCH_ONLY"),
        "legal_review_completed": False,
        "totals": lic.get("totals", {}),
        "real_public_hi_hg_in_commercial_subset": (
            lin.get("commercial_isolation_verification", {}).get("real_public_hindi_or_hinglish_count", 0)
        ),
        "classification_buckets": {
            "research_only_nc_sa": [s["provenance_key"] for s in sources if s["usage_class"] == "NON_COMMERCIAL_SHAREALIKE"],
            "commercially_eligible_real_public": [
                s["provenance_key"] for s in sources if s["usage_class"] == "PERMISSIVE_COMMERCIAL"
            ],
            "license_unverified": [s["provenance_key"] for s in sources if s["usage_class"] == "LICENSE_UNVERIFIED"],
            "first_party_consented": [],
            "curated_or_synthetic_repo_apache_2_0": [
                s["provenance_key"] for s in sources if s["usage_class"] == "REPO_APACHE_2_0_CURATED"
            ],
        },
        "sources": sources,
        "rejected_candidate_sources": [
            {
                "source_name": "HumynLabs audio support dataset",
                "reason": "Rejected: ~20 repeated ASR-transcribed rows; unsuitable for text ticket triage.",
            },
            {
                "source_name": "MASSIVE hi-IN",
                "reason": "Weak domain crosswalk to banking/support tickets; unsuitable as primary commercial training source.",
            },
        ],
        "first_party_collection_protocol": "docs/data/FIRST_PARTY_COLLECTION_PROTOCOL.md",
    }
    out_path = paths.data_quality_dir / "commercial_rights_ledger.json"
    atomic_write_json(out_path, ledger)
    return ledger
