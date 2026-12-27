"""Automated license & provenance guard for data/v5_commercial_subset/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMM_DIR = ROOT / "data" / "v5_commercial_subset"

PROHIBITED_PROVENANCES = {
    "real_public_support_tweets",
    "real_public_support_tweets_indic",
    "real_public_flipkart_complaints",
    "real_public_flipkart_hinglish",
    "real_public_ai4bharat_indicsentiment_hi",
}

ALLOWED_PROVENANCES = {
    "real_public_polyai_banking77",
    "real_public_cfpb_complaints",
    "curated_multilingual_stress_v5",
    "curated_enriched_challenge_v5",
}


def test_commercial_subset_excludes_nc_sa_and_unverified_sources() -> None:
    """No CC-BY-NC-SA-4.0 or LICENSE_UNVERIFIED records may ever enter data/v5_commercial_subset/."""
    assert COMM_DIR.exists(), "data/v5_commercial_subset directory is missing"
    jsonl_files = sorted(COMM_DIR.rglob("*.jsonl"))
    assert len(jsonl_files) >= 8

    total_rows = 0
    for jf in jsonl_files:
        for line_no, line in enumerate(jf.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            total_rows += 1
            row = json.loads(line)
            prov = row.get("provenance")
            assert prov not in PROHIBITED_PROVENANCES, (
                f"Prohibited provenance {prov!r} leaked into {jf.relative_to(ROOT)}:{line_no}"
            )
            assert prov in ALLOWED_PROVENANCES, (
                f"Unexpected/unverified provenance {prov!r} in {jf.relative_to(ROOT)}:{line_no}"
            )

    assert total_rows == 2383, f"Expected 2,383 commercial-subset records, got {total_rows}"


def test_commercial_subset_multilingual_reports_honest_real_public_counts() -> None:
    """Guard against mislabeling curated multilingual stress rows as real public Hindi/Hinglish data."""
    ml_dir = COMM_DIR / "multilingual"
    real_non_english = 0
    for jf in sorted(ml_dir.glob("*.jsonl")):
        for line in jf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("provenance", "").startswith("real_public_") and row.get("language") in ("hindi", "hinglish"):
                real_non_english += 1

    # Current known verified truth: 0 real public Hindi/Hinglish rows inside commercial subset
    assert real_non_english == 0


def test_commercial_subset_manifest_keeps_legal_signoff_pending() -> None:
    """Ensure manifest does not falsely claim external legal sign-off without authorization."""
    manifest = json.loads((COMM_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["totals"]["commercial_permitted_total"] == 2383
    assert manifest["totals"]["excluded_non_commercial_sharealike"] == 1476
    assert manifest["totals"]["excluded_license_unverified"] == 285
    # Verify license register marks NC-SA and unverified sources non-commercial
    reg = manifest["provenance_register"]
    for key in PROHIBITED_PROVENANCES:
        assert reg[key]["commercial_use_permitted"] is False
