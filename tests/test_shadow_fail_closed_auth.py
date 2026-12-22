"""Regression tests verifying fail-closed authorization for shadow ingestion."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from api.shadow import set_shadow_pipeline
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.config import generate_secure_admin_key, reload_config

STRONG_SALT = "prod-persistent-hmac-salt-v1-min-32-chars-ok"


def _make_pipe(tmp_path: Path, *, mode: str, authorized: bool) -> ShadowPipeline:
    return ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        db_path=str(tmp_path / f"shadow_{mode.lower()}.sqlite3"),
        pseudonymize=True,
        environment_mode=mode,
        authorization_granted=authorized,
        hmac_salt=STRONG_SALT,
    )


def test_shadow_pipeline_rejects_unauthorized_staging_and_production(tmp_path: Path) -> None:
    """Non-local shadow environments must fail closed when authorization_granted=False."""
    for mode in ("AUTHORIZED_STAGING", "AUTHORIZED_PRODUCTION_SHADOW"):
        pipe = _make_pipe(tmp_path, mode=mode, authorized=False)
        code, accepted = pipe.ingest_ticket("T-UNAUTH-1", "SYNTHETIC_TEST_DATA payment failed")
        assert code == "AUTHORIZATION_REQUIRED"
        assert accepted is False
        assert pipe.queue.qsize() == 0
        assert pipe.metrics["rejected_requests"] == 1
        assert pipe.metrics["authorized_requests"] == 0


def test_shadow_ingest_endpoint_returns_403_when_unauthorized(tmp_path: Path, monkeypatch) -> None:
    """POST /shadow/ingest must return HTTP 403 and set non-mutation headers when unauthorized."""
    admin_key = generate_secure_admin_key()
    monkeypatch.setenv("NEXUS_ENV", "test")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", admin_key)
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    monkeypatch.setenv("DISABLE_RATE_LIMIT", "1")
    reload_config()

    pipe = _make_pipe(tmp_path, mode="AUTHORIZED_PRODUCTION_SHADOW", authorized=False)
    set_shadow_pipeline(pipe)
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/shadow/ingest",
                headers={"Authorization": f"Bearer {admin_key}"},
                json={"ticket_id": "T-UNAUTH-API", "text": "SYNTHETIC_TEST_DATA billing inquiry"},
            )
            assert resp.status_code == 403
            assert "AUTHORIZATION" in resp.json().get("detail", "").upper()
            assert pipe.queue.qsize() == 0
    finally:
        set_shadow_pipeline(None)


def test_local_simulation_allows_synthetic_ingestion_without_prod_auth(tmp_path: Path) -> None:
    """LOCAL_SIMULATION remains usable for explicitly labeled local software tests."""
    pipe = _make_pipe(tmp_path, mode="LOCAL_SIMULATION", authorized=False)
    code, accepted = pipe.ingest_ticket("T-LOCAL-1", "SYNTHETIC_TEST_DATA routine question")
    assert code == "ENQUEUED"
    assert accepted is True
    assert pipe.queue.qsize() == 1
