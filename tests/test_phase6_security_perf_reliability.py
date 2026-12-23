"""Phase 6 security, dependency pinning, performance & disaster recovery regression tests.

All tests use isolated temporary directories and synthetic fixtures only.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import tracemalloc
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from api.main import app
from monitoring.telemetry import TelemetryLogger
from src.inference.engine import ClassifierInferenceEngine
from src.models.loader import KNOWN_PINNED_HF_REVISIONS, resolve_hf_revision
from src.models.multilingual_dual_stream import ScriptAwareDualStreamClassifier
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.config import reload_config


ADMIN_KEY = "test-phase6-admin-key-min-32-chars-ok"
HMAC_SALT = "test-phase6-hmac-salt-min-32-chars-ok"


@pytest.fixture(autouse=True)
def restore_nexus_config():
    """Guarantee env vars and cached AppConfig are restored cleanly after each test."""
    saved_env = {
        k: os.environ.get(k)
        for k in ("NEXUS_ENV", "NEXUS_ADMIN_KEY", "NEXUS_PILOT_HMAC_SALT", "DISABLE_RATE_LIMIT")
    }
    yield
    for k, prev in saved_env.items():
        if prev is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = prev
    reload_config()


def _make_shadow(tmp_path: Path, **overrides) -> ShadowPipeline:
    params = dict(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        db_path=str(tmp_path / "shadow.sqlite3"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
        hmac_salt=HMAC_SALT,
    )
    params.update(overrides)
    return ShadowPipeline(**params)


def test_security_headers_middleware_enforced_and_hsts_prod_only():
    os.environ["NEXUS_ENV"] = "test"
    os.environ["DISABLE_RATE_LIMIT"] = "1"
    reload_config()

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("Referrer-Policy") == "no-referrer"
        assert "geolocation=()" in (resp.headers.get("Permissions-Policy") or "")
        assert resp.headers.get("Cache-Control") == "no-store"
        assert resp.headers.get("Pragma") == "no-cache"
        assert "Strict-Transport-Security" not in resp.headers

    os.environ["NEXUS_ENV"] = "production"
    os.environ["NEXUS_ADMIN_KEY"] = ADMIN_KEY
    os.environ["NEXUS_PILOT_HMAC_SALT"] = HMAC_SALT
    reload_config()
    with TestClient(app) as client:
        resp_prod = client.get("/health")
        assert resp_prod.status_code == 200
        assert "max-age=31536000" in (resp_prod.headers.get("Strict-Transport-Security") or "")


def test_validation_error_and_telemetry_sanitize_pii(tmp_path: Path):
    os.environ["NEXUS_ENV"] = "test"
    os.environ["DISABLE_RATE_LIMIT"] = "1"
    reload_config()

    synthetic_email = "alice.synthetic@example.com"
    synthetic_card = "4532-1234-5678-9012"
    synthetic_phone = "+91-9876543210"

    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            json={"text": [f"Refund for {synthetic_email} card {synthetic_card}"]},
        )
        assert resp.status_code == 422
        body_text = resp.text
        assert synthetic_email not in body_text
        assert synthetic_card not in body_text

    log_path = tmp_path / "telemetry.jsonl"
    tl = TelemetryLogger(log_file=str(log_path), log_ticket_text=False)
    tl.log_request(
        latency_ms=4.2,
        category="general_query",
        priority="low",
        language="english",
        requires_human=False,
        confidence=None,
        model_version="fallback",
        output_validity=True,
        ticket_length=64,
        text=f"Customer {synthetic_email}",
        is_error=True,
        error_type="ValidationError",
        error_msg=f"Failure on {synthetic_email} card {synthetic_card} phone {synthetic_phone}",
    )
    logged = log_path.read_text(encoding="utf-8")
    assert synthetic_email not in logged
    assert synthetic_card not in logged
    assert synthetic_phone not in logged
    assert "[EMAIL_REDACTED]" in logged
    assert "[CARD_REDACTED]" in logged
    assert "[PHONE_REDACTED]" in logged


def test_hf_revision_resolution_pinned_and_local_bypass(tmp_path: Path):
    for repo_id, expected_sha in KNOWN_PINNED_HF_REVISIONS.items():
        resolved = resolve_hf_revision(repo_id)
        assert resolved == expected_sha
        assert len(resolved or "") == 40

    assert resolve_hf_revision("google/muril-base-cased", explicit_revision="custom-rev-123") == "custom-rev-123"
    local_dir = tmp_path / "local_model"
    local_dir.mkdir()
    assert resolve_hf_revision(str(local_dir)) is None


def test_shadow_backup_verify_restore_and_tamper_detection(tmp_path: Path):
    db_file = tmp_path / "shadow.sqlite3"
    backup_file = tmp_path / "backups" / "shadow_backup.sqlite3"

    pipe = _make_shadow(tmp_path, db_path=str(db_file))

    async def _ingest_and_drain(p: ShadowPipeline, tid: str, txt: str) -> dict:
        st, ok = p.ingest_ticket(tid, txt)
        assert ok is True and st == "ENQUEUED"
        item = await p.queue.get()
        out = await p.process_item(item)
        p.queue.task_done()
        return out

    res1 = asyncio.run(_ingest_and_drain(pipe, "TICK-P6-1", "Payment failed twice for my card order"))
    res2 = asyncio.run(_ingest_and_drain(pipe, "TICK-P6-2", "Unauthorized account login alert urgent"))
    assert res1["db_persisted"] is True
    assert res2["db_persisted"] is True
    pipe.record_human_review(
        ticket_id=res1["ticket_id"],
        reviewer_id="rev-p6",
        agreed_with_prediction=False,
        corrected_category="payment_failure",
        corrected_priority="high",
        notes="Confirmed",
    )

    backup_info = pipe.backup_database(backup_file)
    assert backup_info["valid"] is True
    assert backup_info["predictions"] == 2
    assert backup_info["reviews"] == 1
    assert backup_info["audit_entries"] == 3

    # Corrupt a backed-up audit entry row: append-only trigger blocks UPDATE, and hash-chain catches offline edits
    tampered_file = tmp_path / "backups" / "tampered.sqlite3"
    shutil.copy2(backup_file, tampered_file)
    with sqlite3.connect(str(tampered_file)) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE shadow_events SET event_type = 'FORGED' WHERE seq = 1")
        conn.execute("DROP TRIGGER trg_shadow_events_no_update")
        conn.execute("UPDATE shadow_events SET event_type = 'FORGED' WHERE seq = 1")
    tamper_check = ShadowPipeline.verify_backup(tampered_file)
    assert tamper_check["valid"] is False
    assert tamper_check["broken_at_index"] == 0

    # Corrupt active DB file and restore cleanly from backup_file
    db_file.write_bytes(b"corrupted-sqlite-header-bytes")
    with pytest.raises(sqlite3.DatabaseError):
        ShadowPipeline.verify_backup(db_file)

    shutil.copy2(backup_file, db_file)
    restored = _make_shadow(tmp_path, db_path=str(db_file))
    assert restored.verify_audit_chain()["valid"] is True
    op_metrics = restored.get_operational_metrics()
    assert op_metrics["per_environment_prediction_counts"]["LOCAL_SIMULATION"] == 2

    # Idempotency survives DB restore
    dup_st, dup_ok = restored.ingest_ticket("TICK-P6-1", "Payment failed twice for my card order")
    assert dup_st == "DUPLICATE_DROPPED"
    assert dup_ok is False


def test_shadow_disk_write_failure_isolation(tmp_path: Path):
    pipe = _make_shadow(tmp_path)
    # Point JSONL sinks to an existing directory so open(..., "a") raises OSError/PermissionError
    dir_sink = tmp_path / "dir_not_a_file"
    dir_sink.mkdir()
    pipe.predictions_log_path = dir_sink
    pipe.audit_log_path = dir_sink

    async def _run_one() -> dict:
        st, ok = pipe.ingest_ticket("TICK-FAIL-DISK", "Refund needed urgently")
        assert ok is True and st == "ENQUEUED"
        item = await pipe.queue.get()
        out = await pipe.process_item(item)
        pipe.queue.task_done()
        return out

    rec = asyncio.run(_run_one())
    assert rec["db_persisted"] is True
    assert pipe.metrics["prediction_write_failures"] >= 1


def test_classifier_engine_loads_research_trainable_state_dict_format(tmp_path: Path):
    ckpt_dir = tmp_path / "dual_stream_ckpt"
    ckpt_dir.mkdir()
    model = ScriptAwareDualStreamClassifier(
        encoder=None,
        hidden_size=64,
        num_categories=14,
        num_priorities=4,
        fusion_type="concat",
        ablation_mode="char_script_only",
        proj_dim=64,
        dropout=0.0,
    )
    trainable = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    torch.save(
        {
            "experiment_id": "unit_test_trainable_ckpt",
            "ablation_mode": "char_script_only",
            "fusion_type": "concat",
            "temperature_cat": 1.25,
            "temperature_prio": 1.45,
            "trainable_state_dict": trainable,
        },
        ckpt_dir / "classifier_checkpoint.pt",
    )
    (ckpt_dir / "classifier_config.json").write_text(
        json.dumps(
            {
                "ablation_mode": "char_script_only",
                "fusion_type": "concat",
                "hidden_size": 64,
                "proj_dim": 64,
                "max_len": 128,
                "num_categories": 14,
                "num_priorities": 4,
                "dropout": 0.0,
            }
        ),
        encoding="utf-8",
    )

    eng = ClassifierInferenceEngine.from_checkpoint(ckpt_dir, version_name="unit-char-script-v1")
    assert pytest.approx(float(eng.model.get_buffer("temperature_cat").item()), rel=1e-4) == 1.25
    assert pytest.approx(float(eng.model.get_buffer("temperature_prio").item()), rel=1e-4) == 1.45
    pred = eng.predict("Payment failed twice, refund urgently please")
    assert pred.is_valid is True
    assert pred.confidence is not None and 0.0 <= pred.confidence <= 1.0


def test_predict_fallback_memory_stability_bounded():
    os.environ["NEXUS_ENV"] = "test"
    os.environ["DISABLE_RATE_LIMIT"] = "1"
    reload_config()

    tracemalloc.start()
    try:
        with TestClient(app) as client:
            for i in range(60):
                r = client.post(
                    "/predict",
                    json={"text": f"Ticket {i}: order tracking delayed and payment refund inquiry"},
                )
                assert r.status_code == 200
                payload = r.json()
                assert payload["category"] in {
                    "payment_failure", "refund_request", "account_access", "password_reset",
                    "order_cancel", "order_tracking", "subscription", "billing",
                    "technical_issue", "fraud_report", "delivery_issue", "account_closure",
                    "product_complaint", "general_query",
                }
        _current, peak_bytes = tracemalloc.get_traced_memory()
        # Fallback loop memory growth should stay strictly bounded (< 32 MB traced peak)
        assert peak_bytes < 32 * 1024 * 1024
    finally:
        tracemalloc.stop()
