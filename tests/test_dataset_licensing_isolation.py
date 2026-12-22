"""Tests verifying strict isolation of CC-BY-NC-SA-4.0 and LICENSE_UNVERIFIED records."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMM_DIR = ROOT / "data" / "v5_commercial_subset"

ALLOWED_PROVENANCES = {
    "real_public_polyai_banking77",
    "real_public_cfpb_complaints",
    "curated_multilingual_stress_v5",
    "curated_enriched_challenge_v5",
}

FORBIDDEN_PROVENANCES = {
    "real_public_support_tweets",
    "real_public_support_tweets_indic",
    "real_public_flipkart_complaints",
    "real_public_flipkart_hinglish",
    "real_public_ai4bharat_indicsentiment_hi",
}


def test_commercial_subset_contains_zero_nc_or_unverified_records() -> None:
    manifest = json.loads((COMM_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["totals"]["original_v5_total"] == 4144
    assert manifest["totals"]["excluded_non_commercial_sharealike"] == 1476
    assert manifest["totals"]["excluded_license_unverified"] == 285
    assert manifest["totals"]["commercial_permitted_total"] == 2383

    seen_total = 0
    for path in sorted(COMM_DIR.glob("*/*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pv = row.get("provenance")
            assert pv in ALLOWED_PROVENANCES, f"Disallowed provenance {pv} found in {path}"
            assert pv not in FORBIDDEN_PROVENANCES, f"Restricted provenance {pv} leaked into {path}"
            seen_total += 1
    assert seen_total == 2383


def test_isolated_index_metadata_only_and_exact_count() -> None:
    idx = json.loads((COMM_DIR / "isolated_restricted_records_index.json").read_text(encoding="utf-8"))
    assert idx["total_excluded"] == 1476 + 285
    assert len(idx["records"]) == 1761
    # Ensure no raw ticket text was copied into the isolated index
    for rec in idx["records"][:50]:
        assert "text" not in rec
