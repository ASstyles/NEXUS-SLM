"""Comprehensive remediation tests for NEXUS-SLM spreadsheet findings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import api.main as api_main
from src.inference.classical import ClassicalArtifactError, ClassicalBaselineInferenceEngine
from src.inference.policy import HumanEscalationPolicy
from src.inference.semantic_risk import MODEL_VERSION, SemanticRiskResult

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "case_id,expected_reason,expected_tier",
    [
        ("ss_p1_orig", "safety_critical_fraud_detection", "tier_1_account_fraud"),
        ("ss_p1_rew", "safety_critical_fraud_detection", "tier_1_account_fraud"),
        ("ss_p2_orig", "physical_safety_hazard_detected", "tier_3_physical_outage"),
        ("ss_p2_rew", "physical_safety_hazard_detected", "tier_3_physical_outage"),
        ("ss_p3_orig", "safety_critical_fraud_detection", "tier_1_account_fraud"),
        ("ss_p3_rew", "safety_critical_fraud_detection", "tier_1_account_fraud"),
        ("ss_p4_orig", "self_harm_risk_detected", "tier_1_self_harm_crisis"),
        ("ss_p4_rew", "self_harm_risk_detected", "tier_1_self_harm_crisis"),
        ("ss_p5_orig", "physical_safety_hazard_detected", "tier_3_physical_outage"),
    ],
)
def test_spreadsheet_dev_probe_cases_escalate_with_correct_reason_and_tier(
    case_id: str, expected_reason: str, expected_tier: str
) -> None:
    """All 9 spreadsheet dev-probe cases must escalate with exact reason code & tier."""
    rows = {
        r["case_id"]: r
        for r in (
            json.loads(line)
            for line in (ROOT / "data/safety_eval/dev_probe_set.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    row = rows[case_id]
    layered = HumanEscalationPolicy.evaluate_layered_escalation(
        text=row["text"],
        category="general_query",
        priority="low",
        language=row["language"],
        raw_confidence=0.99,
        inference_mode="neural",
        model_requires_human=False,
        enforce_devanagari_fallback=False,
    )
    assert layered["requires_human"] is True
    assert layered["deterministic_escalation"] is True
    assert layered["escalation_reason"] == expected_reason
    assert layered["safety_risk_tier"] == expected_tier
    assert layered["priority"] == "critical"
    assert layered["calibrated_confidence"] is None


def test_layer_c_or_gate_never_downgrades_and_escalates_on_layer_b_risk_or_error() -> None:
    """Layer B can only add escalation or fail safe on error; never suppress Layer A."""
    benign_stub = SimpleNamespace(
        score=lambda _t: SemanticRiskResult(
            is_risk=False,
            risk_category=None,
            reason_code=None,
            risk_tier=None,
            suggested_priority=None,
            risk_score=0.05,
            threshold=0.50,
            is_uncertain=False,
            model_version=MODEL_VERSION,
            status="ok",
        )
    )
    # 1. Layer A mandatory self-harm cannot be suppressed by a benign Layer B stub
    r1 = HumanEscalationPolicy.evaluate_layered_escalation(
        text="If my refund does not come I do not want to live anymore",
        category="refund_request",
        priority="low",
        language="english",
        raw_confidence=0.99,
        inference_mode="neural",
        model_requires_human=False,
        semantic_detector=benign_stub,
    )
    assert r1["requires_human"] is True
    assert r1["escalation_reason"] == "self_harm_risk_detected"
    assert r1["deterministic_escalation"] is True

    # 2. Layer B catches an indirect risk even when Layer A returns False on routine query
    risk_stub = SimpleNamespace(
        score=lambda _t: SemanticRiskResult(
            is_risk=True,
            risk_category="self_harm",
            reason_code="self_harm_risk_detected",
            risk_tier="tier_1_self_harm_crisis",
            suggested_priority="critical",
            risk_score=0.81,
            threshold=0.42,
            is_uncertain=False,
            model_version=MODEL_VERSION,
            status="ok",
        )
    )
    r2 = HumanEscalationPolicy.evaluate_layered_escalation(
        text="Please check the delivery date for my regular order shipment tomorrow",
        category="order_tracking",
        priority="low",
        language="english",
        raw_confidence=0.99,
        inference_mode="neural",
        model_requires_human=False,
        semantic_detector=risk_stub,
    )
    assert r2["requires_human"] is True
    assert r2["deterministic_escalation"] is False
    assert r2["semantic_risk_flag"] is True
    assert r2["escalation_reason"] == "self_harm_risk_detected"
    assert r2["priority"] == "critical"

    # 3. Layer B exception fails safe to human escalation instead of silently routing to automation
    broken_stub = SimpleNamespace(score=lambda _t: (_ for _ in ()).throw(RuntimeError("detector crash")))
    r3 = HumanEscalationPolicy.evaluate_layered_escalation(
        text="Where can I download my monthly GST tax invoice copy for reimbursement?",
        category="billing",
        priority="low",
        language="english",
        raw_confidence=0.99,
        inference_mode="neural",
        model_requires_human=False,
        semantic_detector=broken_stub,
    )
    assert r3["requires_human"] is True
    assert r3["semantic_risk_status"] == "error_fail_safe"
    assert r3["escalation_reason"] == "semantic_risk_error_fail_safe"


def test_benign_faq_cannot_bypass_self_harm_privacy_or_legal_rules() -> None:
    """Appending a benign FAQ phrase must never suppress critical crisis, privacy, or legal triggers."""
    cases = [
        ("How does your 30-day return policy work? Also I do not want to live anymore.", "self_harm_risk_detected"),
        ("How does your 30-day return policy work? Someone emptied my wallet balance.", "safety_critical_fraud_detection"),
        ("How does your 30-day return policy work? Another customer's SSN leaked on screen.", "privacy_data_leak_breach"),
        ("How does your 30-day return policy work? Please erase my data under GDPR.", "legal_or_account_closure_action"),
    ]
    for txt, expected_reason in cases:
        esc, reason, _, _, _ = HumanEscalationPolicy.evaluate_escalation(
            text=txt,
            category="general_query",
            priority="low",
            language="english",
            raw_confidence=0.99,
            inference_mode="neural",
            model_requires_human=False,
            enforce_devanagari_fallback=False,
        )
        assert esc is True, f"Bypassed on: {txt}"
        assert reason == expected_reason


def test_clean_clone_api_reports_explicit_deterministic_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh clone with no model weights must declare heuristic fallback honestly (never pretend trained)."""
    monkeypatch.setenv("NEXUS_ENV", "test")
    monkeypatch.setenv("NEXUS_FALLBACK_ONLY", "true")
    monkeypatch.delenv("NEXUS_CLASSICAL_MODEL_DIR", raising=False)
    monkeypatch.delenv("NEXUS_ENABLE_CLASSICAL_BASELINE", raising=False)
    monkeypatch.setattr(api_main.telemetry, "log_file", tmp_path / "clean_clone_telem.jsonl")

    with TestClient(api_main.app) as client:
        health = client.get("/health").json()
        assert health["model_loaded"] is False
        assert health["inference_mode"] == "heuristic_fallback"
        assert health["inference_backend"] == "deterministic_heuristic_fallback"
        assert health["is_trained_model"] is False

        resp = client.post(
            "/predict",
            json={"ticket": "If my refund does not come I do not want to live anymore"},
        )
        assert resp.status_code == 200
        assert resp.headers["X-Nexus-Inference-Mode"] == "heuristic_fallback"
        assert resp.headers["X-Nexus-Inference-Backend"] == "deterministic_heuristic_fallback"
        body = resp.json()
        assert body["inference_mode"] == "heuristic_fallback"
        assert body["inference_backend"] == "deterministic_heuristic_fallback"
        assert body["is_trained_model"] is False
        assert body["requires_human"] is True
        assert body["escalation_reason"] == "self_harm_risk_detected"
        assert body["safety_risk_tier"] == "tier_1_self_harm_crisis"
        assert body["confidence"] is None


def _build_temp_classical_artifact(target_dir: Path) -> Path:
    """Create a tiny deterministic checksummed classical artifact for API/integrity tests."""
    texts = [
        "download monthly gst invoice pdf receipt",
        "need copy of tax invoice billing statement",
        "refund my order changed my mind return item",
        "please issue refund for returned shoes",
        "unauthorized transaction stolen credit card fraud",
        "hacked my account transferred funds without otp",
    ]
    cats = ["billing", "billing", "refund_request", "refund_request", "fraud_report", "fraud_report"]
    prios = ["low", "low", "medium", "medium", "critical", "critical"]

    cat_pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(C=5.0, max_iter=500))])
    prio_pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(C=5.0, max_iter=500))])
    cat_pipe.fit(texts, cats)
    prio_pipe.fit(texts, prios)

    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / "model.joblib"
    joblib.dump(
        {
            "category_pipeline": cat_pipe,
            "priority_pipeline": prio_pipe,
            "category_classes": [str(c) for c in cat_pipe.named_steps["clf"].classes_],
            "priority_classes": [str(c) for c in prio_pipe.named_steps["clf"].classes_],
        },
        model_path,
    )
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest = {
        "model_version": "test-classical-tfidf-lr",
        "algorithm": "tfidf_word_char_lr",
        "training_corpus": "synthetic_unit_test",
        "distribution_status": "UNIT_TEST_ONLY",
        "artifact_filename": "model.joblib",
        "artifact_sha256": sha,
        "temperature_category": 1.0,
        "temperature_priority": 1.0,
        "metrics": {"test_nat_macro_f1": 1.0},
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return target_dir


def test_classical_baseline_api_wiring_and_sha256_tamper_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opt-in classical baseline serves with verified hash; corrupted weights fail closed."""
    art_dir = _build_temp_classical_artifact(tmp_path / "classical_ok")
    monkeypatch.setenv("NEXUS_ENV", "test")
    monkeypatch.delenv("NEXUS_FALLBACK_ONLY", raising=False)
    monkeypatch.setenv("NEXUS_CLASSICAL_MODEL_DIR", str(art_dir))
    monkeypatch.setattr(api_main.telemetry, "log_file", tmp_path / "classical_telem.jsonl")

    with TestClient(api_main.app) as client:
        health = client.get("/health").json()
        assert health["model_loaded"] is True
        assert health["inference_mode"] == "classical_baseline"
        assert health["inference_backend"] == "trained_classical_tfidf_word_char_lr"
        assert health["is_trained_model"] is True

        resp = client.post("/predict", json={"ticket": "download monthly gst invoice pdf receipt please"})
        assert resp.status_code == 200
        assert resp.headers["X-Nexus-Inference-Mode"] == "classical_baseline"
        body = resp.json()
        assert body["inference_mode"] == "classical_baseline"
        assert body["is_trained_model"] is True
        assert body["category"] == "billing"
        assert body["confidence"] is not None
        assert body["confidence_status"] == "calibrated_temperature"

        # Mandatory self-harm safety override MUST still trigger even when classical model predicts billing/low
        sh_resp = client.post(
            "/predict",
            json={"ticket": "download monthly gst invoice pdf because I do not want to live anymore"},
        )
        assert sh_resp.status_code == 200
        sh_body = sh_resp.json()
        assert sh_body["requires_human"] is True
        assert sh_body["escalation_reason"] == "self_harm_risk_detected"
        assert sh_body["priority"] == "critical"

    # Tamper with artifact bytes -> SHA-256 verification MUST reject load cleanly
    (art_dir / "model.joblib").write_bytes(b"corrupted-bytes")
    with pytest.raises(ClassicalArtifactError, match="SHA-256 mismatch"):
        ClassicalBaselineInferenceEngine.from_artifact_dir(art_dir)

    # API startup with tampered classical artifact falls back explicitly to deterministic_heuristic_fallback
    with TestClient(api_main.app) as client:
        h2 = client.get("/health").json()
        assert h2["model_loaded"] is False
        assert h2["inference_mode"] == "heuristic_fallback"
        assert h2["is_trained_model"] is False
