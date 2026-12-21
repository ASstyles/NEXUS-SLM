"""Tests for Phase 3 Shadow Pilot endpoints, observability metrics, and Phase 6 API fixes."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from api.shadow import reset_shadow_pipeline, set_shadow_pipeline
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.config import reload_config


def test_shadow_endpoints_end_to_end_local_simulation(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ENFORCE_ADMIN_AUTH", "true")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", "test-shadow-secret-key-min-32-chars-ok")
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
    auth_headers = {"Authorization": "Bearer test-shadow-secret-key-min-32-chars-ok"}
    try:
        with TestClient(app) as client:
            # Minimal public health check exposes no sensitive metrics or secrets
            hlth = client.get("/shadow/health")
            assert hlth.status_code == 200
            assert hlth.json() == {
                "status": "ok",
                "shadow_mode": True,
                "customer_action_blocked": True,
                "pii_redaction_enabled": True,
            }

            # Unauthenticated status and metrics must fail closed with 401 (TD-06 fix)
            assert client.get("/shadow/status").status_code == 401
            assert client.get("/shadow/metrics").status_code == 401

            st = client.get("/shadow/status", headers=auth_headers)
            assert st.status_code == 200
            st_json = st.json()
            assert st_json["deployment_status"] == "READY FOR AUTHORIZED DEPLOYMENT — NOT YET RUNNING IN PRODUCTION"
            assert st_json["environment_mode"] == "LOCAL_SIMULATION"
            assert st_json["customer_action_blocked"] is True
            assert st_json["pii_redaction_enabled"] is True

            # Unauthenticated ingestion must fail closed with 401
            unauth = client.post(
                "/api/v1/shadow/ingest",
                json={"ticket_id": "TICKET-UNAUTH", "text": "Help please"},
            )
            assert unauth.status_code == 401

            # Authenticated ingestion: PII redaction + non-mutating headers + versioned mount
            ing = client.post(
                "/api/v1/shadow/ingest",
                json={
                    "ticket_id": "TICKET-RAW-9001",
                    "text": "My payment failed for alice@example.com card 4111-2222-3333-4444 phone +91-9876543210",
                    "metadata": {"channel": "email"},
                    "process_immediately": True,
                },
                headers=auth_headers,
            )
            assert ing.status_code == 200
            assert ing.headers.get("X-Nexus-Shadow-Mode") == "true"
            assert ing.headers.get("X-Nexus-Ticket-Mutated") == "false"
            body = ing.json()
            assert body["accepted"] is True
            assert body["customer_ticket_mutated"] is False
            pred = body["shadow_prediction"]
            assert pred is not None
            assert pred["ticket_id"].startswith("anon_")

            # Log 1 agreed + 1 override human review
            r1 = client.post(
                "/shadow/review",
                json={
                    "ticket_id": pred["ticket_id"],
                    "reviewer_id": "shadow_reviewer_01",
                    "agreed_with_prediction": True,
                    "notes": "Accurate triage",
                },
                headers=auth_headers,
            )
            assert r1.status_code == 200
            r2 = client.post(
                "/shadow/review",
                json={
                    "ticket_id": pred["ticket_id"],
                    "reviewer_id": "shadow_reviewer_02",
                    "agreed_with_prediction": False,
                    "corrected_priority": "critical",
                    "notes": "Escalated priority on manual inspection",
                },
                headers=auth_headers,
            )
            assert r2.status_code == 200

            m_resp = client.get("/shadow/metrics", headers=auth_headers)
            assert m_resp.status_code == 200
            m = m_resp.json()
            assert m["successful_inference_rate"] == 1.0
            assert m["failed_inference_rate"] == 0.0
            assert m["latency_ms"]["p50"] is not None
            assert m["latency_ms"]["p95"] is not None
            assert m["latency_ms"]["p99"] is not None
            assert m["human_review"]["reviews_logged"] == 2
            assert m["human_review"]["human_overrides"] == 1
            assert m["human_review"]["human_override_rate"] == 0.5
            assert m["resource_utilization"]["process_rss_mb"] > 0

            purge = client.post("/shadow/purge", json={"retention_days": 30}, headers=auth_headers)
            assert purge.status_code == 200
            assert purge.json()["status"] == "PURGED"
    finally:
        reset_shadow_pipeline()


def test_api_model_fallback_and_validation_fixes():
    with TestClient(app) as client:
        m = client.get("/model")
        assert m.status_code == 200
        mj = m.json()
        # Verify hardcoded SmolLM-135M / dataset_v1 false claims are removed in fallback
        if mj["deployment_status"] == "production_heuristic_fallback":
            assert "SmolLM" not in mj["base_model"]
            assert mj["dataset_version"] == "dataset_v5"

        bad = client.post("/predict", json={})
        assert bad.status_code == 422
        assert bad.json()["error_code"] == "INVALID_INPUT_SCHEMA"
