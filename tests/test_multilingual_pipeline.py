"""Unit tests for reusable multilingual data validation, normalization, leakage, and versioning pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.multilingual_pipeline import (
    audit_and_version_splits,
    check_label_consistency,
    classify_provenance_bucket,
    detect_exact_and_near_duplicates,
    normalize_multilingual_text,
    transliterate_devanagari_approx,
    validate_language_tag,
)


@pytest.mark.unit
def test_normalize_and_transliterate_multilingual_text() -> None:
    s = "Bhai   mera\u200b   paiseee   NHI   wapas hua"
    norm = normalize_multilingual_text(s)
    assert "\u200b" not in norm
    assert "nahi" in norm
    assert "vapas" in norm
    assert "paisee" in norm

    dev = transliterate_devanagari_approx("पैसे वापस")
    assert "p" in dev and "s" in dev and "v" in dev


@pytest.mark.unit
def test_language_tag_validator_flags_mismatches() -> None:
    assert validate_language_tag("bhai mera refund nahi aaya", "hinglish")["consistent"] is True
    assert validate_language_tag("मेरा रिफंड नहीं आया", "hindi")["consistent"] is True
    assert validate_language_tag("perfect product awesome fast delivery", "hinglish")["consistent"] is False
    assert validate_language_tag("mera refund nahi aaya", "hindi")["consistent"] is False
    assert validate_language_tag("मेरा रिफंड", "english")["consistent"] is False


@pytest.mark.unit
def test_provenance_buckets_never_conflate_synthetic_with_real() -> None:
    reg = {
        "real_public_polyai_banking77": {"commercial_use_permitted": True},
        "real_public_support_tweets": {"commercial_use_permitted": False},
    }
    assert classify_provenance_bucket("real_public_polyai_banking77", commercial_register=reg) == "authentic_public"
    assert classify_provenance_bucket("real_public_support_tweets", commercial_register=reg) == "research_only"
    assert classify_provenance_bucket("synthetic_dev_aug") == "synthetic_dev"
    assert classify_provenance_bucket("curated_multilingual_stress_v5") == "curated_stress"
    assert classify_provenance_bucket("partner_consented_pilot_org1") == "partner_consented"


@pytest.mark.unit
def test_leakage_and_consistency_and_versioning(tmp_path: Path) -> None:
    train = [
        {"id": "t1", "text": "My payment failed twice during checkout", "category": "payment_failure", "priority": "high", "language": "english", "provenance": "real_public_polyai_banking77"},
        {"id": "t2", "text": "bhai mera password reset link nhi aa raha", "category": "password_reset", "priority": "medium", "language": "hinglish", "provenance": "curated_multilingual_stress_v5"},
    ]
    eval_ = [
        {"id": "e1", "text": "My payment failed twice during checkout!", "category": "billing", "priority": "high", "language": "english", "provenance": "real_public_polyai_banking77"},
        {"id": "e2", "text": "Where can I download my annual tax invoice PDF?", "category": "billing", "priority": "low", "language": "english", "provenance": "real_public_polyai_banking77"},
    ]
    dup = detect_exact_and_near_duplicates(train, eval_, cosine_threshold=0.85)
    assert dup["near_duplicate_pairs"] == 1
    assert dup["exact_normalized_overlaps"] == 0

    cons = check_label_consistency([
        {"id": "a", "text": "hello world", "category": "billing", "priority": "low"},
        {"id": "b", "text": "hello   world", "category": "refund_request", "priority": "low"},
    ])
    assert cons["conflicting_text_label_count"] == 1

    tp = tmp_path / "train.jsonl"
    ep = tmp_path / "eval.jsonl"
    tp.write_text("\n".join(json.dumps(r) for r in train) + "\n", encoding="utf-8")
    ep.write_text("\n".join(json.dumps(r) for r in eval_) + "\n", encoding="utf-8")
    audit = audit_and_version_splits({"nat_train": tp, "nat_eval": ep}, version_tag="test_v1")
    assert len(audit["version_stamp"]["combined_sha256_lf"]) == 64
    assert audit["train_to_eval_leakage"]["nat_eval"]["near_duplicate_pairs"] == 1
