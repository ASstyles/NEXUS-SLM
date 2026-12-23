"""Targeted QA gap tests: concurrency races, DB failure isolation, recovery, policy boundaries, and manifest integrity."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import secrets
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.main import app as main_app
from api.shadow import reset_shadow_pipeline, set_shadow_pipeline
from evaluation.canonical_store import CanonicalAnnotationStore
from evaluation.inter_annotator_agreement import CSV_COLUMNS
from src.inference.policy import HumanEscalationPolicy
from src.models.loader import (
    KNOWN_PINNED_HF_DATASET_REVISIONS,
    KNOWN_PINNED_HF_REVISIONS,
    resolve_hf_revision,
)
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.config import reload_config

ROOT = Path(__file__).resolve().parents[1]


def _write_fixture_csv(csv_path: Path, n_samples: int = 3) -> None:
    rows = []
    for idx in range(1, n_samples + 1):
        cohort = ("english", "hindi", "hinglish")[(idx - 1) % 3]
        rows.append(
            {
                "sample_id": f"qa_gap_{idx:03d}",
                "split": "multilingual_test",
                "cohort": cohort,
                "anonymized_ticket": f"[TEST_FIXTURE] {cohort} QA gap ticket #{idx}: order billing question",
                "ground_truth_category": "billing",
                "ground_truth_priority": "medium",
                "ground_truth_language": cohort,
                "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                "ground_truth_requires_human": "false",
                "nexus_slm_pred_category": "billing",
                "nexus_slm_pred_priority": "medium",
                "nexus_slm_pred_language": cohort,
                "nexus_slm_pred_requires_human": "false",
                "nexus_slm_confidence": "0.88",
                "human_annotation_category": "",
                "human_annotation_priority": "",
                "human_annotation_language": "",
                "human_annotation_sentiment": "",
                "human_annotation_requires_human": "",
                "annotator_a_id": "",
                "annotator_a_category": "",
                "annotator_a_priority": "",
                "annotator_a_language": "",
                "annotator_a_sentiment": "",
                "annotator_a_requires_human": "",
                "annotator_a_timestamp": "",
                "annotator_b_id": "",
                "annotator_b_category": "",
                "annotator_b_priority": "",
                "annotator_b_language": "",
                "annotator_b_sentiment": "",
                "annotator_b_requires_human": "",
                "annotator_b_timestamp": "",
                "annotator_id": "",
                "annotation_timestamp": "",
                "adjudication_status": "PENDING",
                "adjudication_notes": "",
            }
        )
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. CanonicalAnnotationStore Concurrency, DB Failure, Rollback & Recovery
# ---------------------------------------------------------------------------


def test_canonical_store_concurrent_slot_race_allows_exact_single_winner(tmp_path: Path) -> None:
    """Two threads racing on the same (sample_id, slot) yield exactly one write and intact audit chain."""
    csv_p = tmp_path / "race.csv"
    db_p = tmp_path / "race.sqlite3"
    _write_fixture_csv(csv_p, n_samples=1)
    store = CanonicalAnnotationStore(csv_p, db_path=db_p)

    store.onboard_reviewer(
        annotator_id="rev_race_a1",
        role="annotator_a",
        languages=["english", "hindi", "hinglish"],
        consent_acknowledged=True,
    )
    store.onboard_reviewer(
        annotator_id="rev_race_a2",
        role="annotator_a",
        languages=["english", "hindi", "hinglish"],
        consent_acknowledged=True,
    )

    barrier = threading.Barrier(2)

    def _submit(annotator_id: str) -> str:
        barrier.wait(timeout=5.0)
        try:
            store.submit_blind_annotation(
                sample_id="qa_gap_001",
                annotator_id=annotator_id,
                slot="annotator_a",
                category="billing",
                priority="medium",
                language="english",
                sentiment="neutral",
                requires_human=False,
            )
            return "SUCCESS"
        except ValueError:
            return "REJECTED_CONFLICT"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = sorted(pool.map(_submit, ["rev_race_a1", "rev_race_a2"]))

    assert outcomes == ["REJECTED_CONFLICT", "SUCCESS"]
    with sqlite3.connect(str(db_p)) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM independent_annotations WHERE sample_id = 'qa_gap_001' AND slot = 'annotator_a'"
        ).fetchone()[0]
    assert count == 1
    assert store.verify_audit_chain()["valid"] is True


def test_canonical_store_connect_rolls_back_on_error_and_rejects_corrupt_db(tmp_path: Path) -> None:
    """Mid-transaction failure rolls back cleanly; corrupt SQLite file raises DatabaseError."""
    csv_p = tmp_path / "rollback.csv"
    db_p = tmp_path / "rollback.sqlite3"
    _write_fixture_csv(csv_p, n_samples=1)
    store = CanonicalAnnotationStore(csv_p, db_path=db_p)

    with pytest.raises(RuntimeError, match="simulated_abort"):
        with store._connect() as conn:
            conn.execute(
                """
                INSERT INTO reviewers (
                    annotator_pseudonymous_id, role, languages_json, token_salt, token_hash,
                    consent_acknowledged, created_at, status
                ) VALUES ('rev_should_rollback', 'annotator_a', '["english"]', 'aa', 'bb', 1, '2026-01-01T00:00:00+00:00', 'ACTIVE')
                """
            )
            raise RuntimeError("simulated_abort")

    with sqlite3.connect(str(db_p)) as conn:
        row = conn.execute(
            "SELECT 1 FROM reviewers WHERE annotator_pseudonymous_id = 'rev_should_rollback'"
        ).fetchone()
    assert row is None

    corrupt_db = tmp_path / "corrupt.sqlite3"
    corrupt_db.write_bytes(b"NOT_A_SQLITE_DATABASE_HEADER_BYTE_SEQUENCE")
    store.db_path = corrupt_db
    with pytest.raises(sqlite3.DatabaseError):
        store.verify_audit_chain()


def test_canonical_store_draft_recovery_and_withdrawal_preserves_submitted(tmp_path: Path) -> None:
    """Drafts persist across reopen, are cleared on submit, and withdrawal keeps submitted rows immutable."""
    csv_p = tmp_path / "recover.csv"
    db_p = tmp_path / "recover.sqlite3"
    _write_fixture_csv(csv_p, n_samples=2)
    store = CanonicalAnnotationStore(csv_p, db_path=db_p)

    store.onboard_reviewer(
        annotator_id="rev_rec_01",
        role="annotator_a",
        languages=["english", "hindi", "hinglish"],
        consent_acknowledged=True,
    )
    store.assign_sample(sample_id="qa_gap_001", annotator_id="rev_rec_01", slot="annotator_a")
    store.assign_sample(sample_id="qa_gap_002", annotator_id="rev_rec_01", slot="annotator_a")

    store.save_draft(
        sample_id="qa_gap_001",
        annotator_id="rev_rec_01",
        slot="annotator_a",
        draft_payload={"category": "billing", "priority": "low"},
    )
    store.save_draft(
        sample_id="qa_gap_002",
        annotator_id="rev_rec_01",
        slot="annotator_a",
        draft_payload={"category": "order_tracking", "priority": "medium"},
    )

    # Simulate process restart / fresh handle
    reopened = CanonicalAnnotationStore(csv_p, db_path=db_p)
    saved = reopened.get_draft(sample_id="qa_gap_001", annotator_id="rev_rec_01")
    assert saved is not None
    assert saved["draft"]["category"] == "billing"

    reopened.submit_blind_annotation(
        sample_id="qa_gap_001",
        annotator_id="rev_rec_01",
        slot="annotator_a",
        category="billing",
        priority="low",
        language="english",
        sentiment="neutral",
        requires_human=False,
    )
    assert reopened.get_draft(sample_id="qa_gap_001", annotator_id="rev_rec_01") is None

    withdrawal = reopened.withdraw_reviewer(annotator_id="rev_rec_01", reason="qa_recovery_test")
    assert withdrawal["status"] == "WITHDRAWN"
    assert withdrawal["released_assignments"] == 1
    assert withdrawal["preserved_submissions"] == 1
    assert reopened.get_draft(sample_id="qa_gap_002", annotator_id="rev_rec_01") is None

    with sqlite3.connect(str(db_p)) as conn:
        preserved = conn.execute(
            "SELECT COUNT(*) FROM independent_annotations WHERE sample_id = 'qa_gap_001' AND annotator_pseudonymous_id = 'rev_rec_01'"
        ).fetchone()[0]
    assert preserved == 1
    assert reopened.verify_audit_chain()["valid"] is True


# ---------------------------------------------------------------------------
# 2. ShadowPipeline DB Failure Isolation, Concurrency, Signature & Retention
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shadow_pipeline_db_write_failure_isolated_and_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQLite OperationalError during persistence/lookup is isolated and counted without crashing."""
    pipeline = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
    )

    def _broken_connect() -> Any:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(pipeline, "_connect", _broken_connect)

    status, accepted = pipeline.ingest_ticket(
        ticket_id="DBFAIL-001",
        text="My invoice receipt is missing for March.",
        idempotency_key="dbfail-key-001",
    )
    assert status == "ENQUEUED"
    assert accepted is True
    assert pipeline.metrics["db_write_failures"] == 1

    item = await pipeline.queue.get()
    result = await pipeline.process_item(item)
    pipeline.queue.task_done()
    assert result["db_persisted"] is False
    assert pipeline.metrics["db_write_failures"] == 2


@pytest.mark.asyncio
async def test_shadow_pipeline_concurrent_ingestion_same_key_db_stores_single_row(
    tmp_path: Path,
) -> None:
    """Concurrent ingest_ticket calls with one idempotency_key persist at most one SQLite row and keep audit valid."""
    pipeline = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
    )
    barrier = threading.Barrier(6)

    def _ingest(idx: int) -> tuple[str, bool]:
        barrier.wait(timeout=5.0)
        return pipeline.ingest_ticket(
            ticket_id=f"RACE-SHW-{idx}",
            text="Order delayed by two days.",
            idempotency_key="shared-race-idem-key",
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(_ingest, range(6)))

    accepted_count = sum(1 for _, ok in outcomes if ok)
    assert accepted_count >= 1

    while not pipeline.queue.empty():
        item = await pipeline.queue.get()
        await pipeline.process_item(item)
        pipeline.queue.task_done()

    with sqlite3.connect(str(pipeline.db_path)) as conn:
        stored = conn.execute(
            "SELECT COUNT(*) FROM shadow_predictions WHERE environment_mode = 'LOCAL_SIMULATION'"
        ).fetchone()[0]
    assert stored == 1
    assert pipeline.verify_audit_chain()["valid"] is True


def test_shadow_router_enforces_required_signature_without_db_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When NEXUS_PILOT_REQUIRE_SIGNATURE=true, missing/bad signatures return 401/403 and persist zero rows."""
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv("ENFORCE_ADMIN_AUTH", "true")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", key)
    monkeypatch.setenv("NEXUS_PILOT_REQUIRE_SIGNATURE", "true")
    reload_config()

    pipeline = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
    )
    set_shadow_pipeline(pipeline)
    try:
        with TestClient(main_app) as client:
            headers = {"Authorization": f"Bearer {key}"}
            missing_sig = client.post(
                "/shadow/ingest",
                headers=headers,
                json={"ticket_id": "SIG-MISS-1", "text": "Need copy of invoice."},
            )
            assert missing_sig.status_code == 401

            bad_sig = client.post(
                "/shadow/ingest",
                headers={
                    **headers,
                    "X-Nexus-Signature": "sha256=deadbeef",
                    "X-Nexus-Timestamp": str(int(datetime.now(timezone.utc).timestamp())),
                },
                json={"ticket_id": "SIG-BAD-1", "text": "Need copy of invoice."},
            )
            assert bad_sig.status_code == 403
    finally:
        reset_shadow_pipeline()

    with sqlite3.connect(str(pipeline.db_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM shadow_predictions").fetchone()[0]
    assert count == 0


@pytest.mark.asyncio
async def test_shadow_pipeline_retention_purge_preserves_recent_and_audit_chain(
    tmp_path: Path,
) -> None:
    """Retention purge removes expired prediction rows while preserving recent rows and chain integrity."""
    pipeline = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
    )
    for idx in range(2):
        st, ok = pipeline.ingest_ticket(
            ticket_id=f"RET-{idx}",
            text=f"General inquiry about feature availability #{idx}.",
            idempotency_key=f"ret-key-{idx}",
        )
        assert st == "ENQUEUED" and ok is True
        item = await pipeline.queue.get()
        await pipeline.process_item(item)
        pipeline.queue.task_done()

    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    with sqlite3.connect(str(pipeline.db_path)) as conn:
        conn.execute(
            "UPDATE shadow_predictions SET created_at = ? WHERE idempotency_key = ?",
            (old_ts, hashlib.sha256(b"ret-key-0").hexdigest()),
        )
        conn.commit()

    removed = pipeline.purge_expired_records(retention_days=30)
    assert removed["db_rows_removed"] == 1

    reopened = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
        db_path=str(pipeline.db_path),
    )
    with sqlite3.connect(str(reopened.db_path)) as conn:
        remaining = conn.execute("SELECT COUNT(*) FROM shadow_predictions").fetchone()[0]
    assert remaining == 1
    assert reopened.verify_audit_chain()["valid"] is True


# ---------------------------------------------------------------------------
# 3. Escalation Policy Boundary Safety & Reproducibility Manifest Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_confidence",
    [None, float("nan"), float("inf"), -float("inf"), -0.05, 1.05, True, False, "0.99"],
)
def test_escalation_policy_invalid_neural_confidence_fails_closed(bad_confidence: Any) -> None:
    """Malformed, non-finite, boolean, or out-of-range neural confidences must escalate conservatively."""
    req_human, reason, _, _, _ = HumanEscalationPolicy.evaluate_escalation(
        text="Can I please download my monthly GST invoice copy for accounting?",
        category="billing",
        priority="low",
        language="english",
        raw_confidence=bad_confidence,
        inference_mode="neural",
        model_requires_human=False,
    )
    assert req_human is True
    assert "unavailable" in reason or "invalid" in reason


def test_data_v5_and_commercial_subset_manifest_sha256_integrity() -> None:
    """Verify every SHA-256 recorded in v5 and v5_commercial_subset manifests matches files on disk."""
    v5_manifest = json.loads((ROOT / "data" / "v5" / "dataset_v5_manifest.json").read_text(encoding="utf-8"))
    for split_name, info in v5_manifest["splits"].items():
        fp = ROOT / info["path"]
        assert fp.exists(), f"Missing v5 split {split_name}: {fp}"
        assert _sha256_file(fp) == info["sha256"], f"SHA-256 drift in v5 split {split_name}"

    comm_manifest = json.loads(
        (ROOT / "data" / "v5_commercial_subset" / "manifest.json").read_text(encoding="utf-8")
    )
    for split_name, info in comm_manifest["splits"].items():
        src_fp = ROOT / info["source_path"]
        comm_fp = ROOT / info["commercial_subset_path"]
        assert src_fp.exists(), f"Missing source split {split_name}: {src_fp}"
        assert comm_fp.exists(), f"Missing commercial split {split_name}: {comm_fp}"
        assert _sha256_file(src_fp) == info["source_sha256"], f"Source SHA-256 drift in {split_name}"
        assert _sha256_file(comm_fp) == info["commercial_subset_sha256"], (
            f"Commercial subset SHA-256 drift in {split_name}"
        )


def test_model_loader_hf_revision_pin_contract() -> None:
    """Every pinned HuggingFace model/dataset revision must be a 40-char immutable commit SHA."""
    sha40 = re.compile(r"^[0-9a-f]{40}$")
    assert len(KNOWN_PINNED_HF_REVISIONS) >= 7
    assert len(KNOWN_PINNED_HF_DATASET_REVISIONS) >= 5
    for repo, rev in KNOWN_PINNED_HF_REVISIONS.items():
        assert sha40.match(rev), f"Model {repo} has non-SHA revision: {rev}"
        assert resolve_hf_revision(repo) == rev
    for repo, rev in KNOWN_PINNED_HF_DATASET_REVISIONS.items():
        assert sha40.match(rev), f"Dataset {repo} has non-SHA revision: {rev}"
        assert resolve_hf_revision(repo, repo_type="dataset") == rev
    assert resolve_hf_revision("Qwen/Qwen2.5-0.5B-Instruct", explicit_revision="a" * 40) == "a" * 40
