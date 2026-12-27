"""Tests for model versioning, registry, rollback, and data drift monitoring."""

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_model_info_endpoint():
    resp = client.get("/model")
    assert resp.status_code == 200
    data = resp.json()
    assert "active_version" in data
    assert "base_model" in data
    assert "model_hash" in data


def test_model_registry_list():
    resp = client.get("/registry")
    assert resp.status_code == 200
    models = resp.json()
    assert isinstance(models, list)
    versions = [m["version"] for m in models]
    assert "nexus-qlora-v1" in versions


def test_rollback_to_registered_version():
    from src.utils.config import get_config
    auth_headers = {"Authorization": f"Bearer {get_config().admin_api_key}"}

    # 1. Switch to baseline-smollm-135m
    resp = client.post("/model/rollback?target_version=baseline-smollm-135m", headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "SUCCESS"
    assert data["active_version"] == "baseline-smollm-135m"

    # 2. Verify health reports policy version honestly when no model weights are loaded
    from src.inference.policy import POLICY_VERSION
    h_resp = client.get("/health")
    assert h_resp.status_code == 200
    assert h_resp.json()["model_loaded"] is False
    assert h_resp.json()["model_version"] == POLICY_VERSION

    # 3. Verify inference works under rolled back state with honest fallback metadata
    pred_resp = client.post("/predict", json={"ticket": "Mera order deliver nahi hua abhi tak."})
    assert pred_resp.status_code == 200
    assert pred_resp.json()["model_version"] == POLICY_VERSION
    assert pred_resp.json()["is_trained_model"] is False

    # 4. Switch back to production candidate nexus-qlora-v1
    resp_back = client.post("/model/rollback?target_version=nexus-qlora-v1", headers=auth_headers)
    assert resp_back.status_code == 200
    assert resp_back.json()["active_version"] == "nexus-qlora-v1"

    # 5. Verify restored state reports honest policy version while unloaded
    h_restored = client.get("/health")
    assert h_restored.json()["model_loaded"] is False
    assert h_restored.json()["model_version"] == POLICY_VERSION


def test_rollback_nonexistent_version_rejected():
    from src.utils.config import get_config
    auth_headers = {"Authorization": f"Bearer {get_config().admin_api_key}"}
    resp = client.post("/model/rollback?target_version=nonexistent-v999", headers=auth_headers)
    assert resp.status_code == 404
    assert "not registered" in resp.json()["detail"].lower()


def test_data_drift_endpoint():
    resp = client.get("/monitoring/drift")
    assert resp.status_code == 200
    data = resp.json()
    assert "language_psi" in data
    assert "category_psi" in data
    assert "drift_detected" in data


def test_monitoring_alerts_endpoint():
    resp = client.get("/monitoring/alerts")
    assert resp.status_code == 200
    data = resp.json()
    assert "active_alerts" in data
    assert "status" in data
