"""Tests for automated commercial corpus guard and rights-blocked artifact publisher."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.deployment.artifact_publisher import (
    attempt_publish,
    record_rollback_pointer,
    sign_manifest,
    verify_downloaded_artifact,
    verify_manifest_signature,
)
from src.data.commercial_guard import (
    LicenseComplianceError,
    filter_commercial_records,
    load_approved_license_register,
    validate_commercial_corpus,
    validate_commercial_record,
)


def test_real_commercial_subset_passes_guard_without_legal_signoff_flag() -> None:
    res = validate_commercial_corpus(require_legal_signoff=False)
    assert res["valid"] is True
    assert res["total_rows_verified"] == 2383
    assert res["legal_review_completed"] is False
    for bad in (
        "real_public_support_tweets",
        "real_public_support_tweets_indic",
        "real_public_flipkart_complaints",
        "real_public_flipkart_hinglish",
        "real_public_ai4bharat_indicsentiment_hi",
    ):
        assert bad not in res["provenance_counts"]


def test_guard_blocks_nc_sa_unverified_and_missing_provenance() -> None:
    reg, legal_done = load_approved_license_register()
    assert legal_done is False

    # NC-SA blocked
    with pytest.raises(LicenseComplianceError, match="blocked|non-commercial"):
        validate_commercial_record({"id": "x1", "provenance": "real_public_support_tweets"}, reg)

    # LICENSE_UNVERIFIED blocked
    with pytest.raises(LicenseComplianceError, match="blocked"):
        validate_commercial_record({"id": "x2", "provenance": "real_public_flipkart_hinglish"}, reg)

    # Missing provenance blocked
    with pytest.raises(LicenseComplianceError, match="lacks provenance"):
        validate_commercial_record({"id": "x3", "provenance": ""}, reg)

    # Unknown provenance blocked
    with pytest.raises(LicenseComplianceError, match="not in the approved"):
        validate_commercial_record({"id": "x4", "provenance": "random_scraped_forum"}, reg)

    # Strict legal sign-off blocks even permissive rows while counsel review pending
    with pytest.raises(LicenseComplianceError, match="external legal sign-off"):
        validate_commercial_record(
            {"id": "x5", "provenance": "real_public_polyai_banking77"},
            reg,
            require_legal_signoff=True,
        )

    accepted, blocked = filter_commercial_records(
        [
            {"id": "ok1", "provenance": "real_public_polyai_banking77"},
            {"id": "bad1", "provenance": "real_public_support_tweets_indic"},
            {"id": "bad2", "provenance": "real_public_ai4bharat_indicsentiment_hi"},
        ],
        reg,
    )
    assert len(accepted) == 1
    assert len(blocked) == 2


def test_publisher_blocks_uncertain_rights_and_verifies_signatures_and_checksums(tmp_path: Path) -> None:
    res_blocked = attempt_publish(
        Path("models/commercial_artifact_manifest.json"),
        "v5_hing_roberta_cls",
    )
    assert res_blocked["published"] is False
    assert "BLOCKED" in res_blocked["reason"]

    # Signed synthetic manifest with legal_review_completed=True permits cleared artifact only
    ledger_p = tmp_path / "ledger.json"
    ledger_p.write_text(json.dumps({"legal_review_completed": True}), encoding="utf-8")
    key = "a" * 40
    art_file = tmp_path / "model.bin"
    art_file.write_bytes(b"clean-verified-bytes")
    digest = hashlib.sha256(b"clean-verified-bytes").hexdigest()
    assert verify_downloaded_artifact(art_file, digest) is True
    with pytest.raises(ValueError, match="Integrity failure"):
        verify_downloaded_artifact(art_file, "0" * 64)

    manifest_obj = {
        "publication_enabled": True,
        "artifacts": [
            {
                "artifact_id": "clean_en_lr",
                "immutable_revision": "rev-clean-001",
                "artifact_sha256": digest,
                "base_model_license": "Apache-2.0",
                "commercial_redistribution_permitted": True,
                "training_data_cleared": True,
                "compatible_schema_versions": ["v5.0.0"],
            },
            {
                "artifact_id": "tainted_nc",
                "immutable_revision": "rev-nc-001",
                "artifact_sha256": digest,
                "base_model_license": "CC-BY-NC-SA-4.0",
                "commercial_redistribution_permitted": True,
                "training_data_cleared": True,
                "compatible_schema_versions": ["v5.0.0"],
            },
        ],
    }
    manifest_obj["signature_hmac_sha256"] = sign_manifest(manifest_obj, key)
    assert verify_manifest_signature(manifest_obj, key) is True
    assert verify_manifest_signature(manifest_obj, "b" * 40) is False

    mp = tmp_path / "comm_manifest.json"
    mp.write_text(json.dumps(manifest_obj), encoding="utf-8")
    assert attempt_publish(mp, "clean_en_lr", ledger_path=ledger_p, signing_key=key)["published"] is True
    assert attempt_publish(mp, "tainted_nc", ledger_path=ledger_p, signing_key=key)["published"] is False
    assert attempt_publish(mp, "clean_en_lr", ledger_path=ledger_p, signing_key="b" * 40)["published"] is False

    rb = record_rollback_pointer(mp, previous_revision="rev-clean-001", target_revision="rev-clean-001", actor="ops", reason="test")
    assert rb["event"] == "MODEL_ARTIFACT_ROLLBACK"


def test_train_classical_baseline_imports_and_enforces_commercial_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.training.train_classical_baseline as tcb
    from src.data.commercial_guard import LicenseComplianceError

    # Create a fake tainted commercial subset and verify commercial_guard rejects it before training.
    bad_dir = tmp_path / "tainted_subset" / "natural"
    bad_dir.mkdir(parents=True)
    (bad_dir / "train.jsonl").write_text(
        json.dumps({"id": "bad_nc", "text": "order delayed", "category": "delivery_issue", "priority": "medium", "provenance": "real_public_support_tweets"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(LicenseComplianceError):
        tcb.validate_commercial_corpus(subset_dir=tmp_path / "tainted_subset")
