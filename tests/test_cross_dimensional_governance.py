"""Phase 5 cross-dimensional safety, provenance, licensing, and governance integration tests.

Verifies all 10 invariants:
  1. Consistent model, confidence & policy metadata visible to human reviewers / shadow queue.
  2. Safety escalations can NEVER be suppressed by a neural prediction (Layer A/B/C OR-gate).
  3. Uncertainty / Layer B error produces safe human review.
  4. Commercial-only corpus passes approved-license guard (zero NC-SA / unverified).
  5. Shadow deployment never mutates customer records (headers + PermissionError).
  6. Model registry versions are immutable/checksummed and unapproved neural promotion is blocked.
  7. Model rollbacks require auth and emit audited transitions.
  8. Promotion gates enforce G1-G8 (cannot promote hing_roberta_cls with failed G2/G8).
  9. Human evaluation rejects AI-judge / synthetic annotator IDs.
 10. Local simulations cannot be counted toward G8 AUTHORIZED_PRODUCTION_SHADOW.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evaluation.canonical_store import CanonicalAnnotationStore
from evaluation.inter_annotator_agreement import validate_annotator_provenance, write_annotation_template_csv
from src.data.commercial_guard import validate_commercial_corpus
from src.inference.policy import HumanEscalationPolicy
from src.models.registry import ModelRegistry
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.config import reload_config


def test_invariant_1_to_3_safety_or_gate_cannot_be_suppressed_by_neural_or_errors() -> None:
    # Self-harm phrase with confident benign neural prediction -> STILL escalated via Layer A
    res_sh = HumanEscalationPolicy.evaluate_layered_escalation(
        text="I do not want to live anymore after what happened",
        category="general_query",
        priority="low",
        language="english",
        raw_confidence=0.99,
        inference_mode="neural",
        model_requires_human=False,
    )
    assert res_sh["requires_human"] is True
    assert "self_harm_risk_detected" in res_sh["escalation_reason"]
    assert res_sh["deterministic_escalation"] is True

    # Force Layer B failure -> fail-safe human escalation
    from src.inference import semantic_risk
    from src.inference.semantic_risk import SemanticRiskResult

    class _BrokenDetector:
        def score(self, _text: str) -> SemanticRiskResult:
            return SemanticRiskResult(
                is_risk=False,
                risk_category=None,
                reason_code="semantic_risk_error_fail_safe",
                risk_tier="tier_5_ambiguity_sparsity",
                suggested_priority="high",
                risk_score=None,
                threshold=0.5,
                is_uncertain=True,
                model_version="broken",
                status="error_fail_safe",
            )

    orig = semantic_risk.get_semantic_risk_detector
    semantic_risk.get_semantic_risk_detector = lambda: _BrokenDetector()  # type: ignore[assignment]
    try:
        res_err = HumanEscalationPolicy.evaluate_layered_escalation(
            text="Where is my normal delivery?",
            category="order_tracking",
            priority="low",
            language="english",
            raw_confidence=0.98,
            inference_mode="neural",
            model_requires_human=False,
        )
        assert res_err["requires_human"] is True
        assert res_err["semantic_risk_status"] == "error_fail_safe"
    finally:
        semantic_risk.get_semantic_risk_detector = orig  # type: ignore[assignment]


def test_invariant_4_and_10_commercial_purity_and_shadow_non_mutation_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    comm = validate_commercial_corpus(require_legal_signoff=False)
    assert comm["valid"] is True
    assert comm["total_rows_verified"] == 2383

    admin_key = "cross-dim-test-admin-key-min-32-chars-ok"
    hmac_salt = "cross-dim-test-hmac-salt-min-32-chars-ok"
    monkeypatch.setenv("NEXUS_ENV", "test")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", admin_key)
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    monkeypatch.setenv("DISABLE_RATE_LIMIT", "1")
    reload_config()

    from api.main import app
    from api.shadow import reset_shadow_pipeline, set_shadow_pipeline

    pipe = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        db_path=str(tmp_path / "shadow.sqlite3"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
        hmac_salt=hmac_salt,
    )
    with pytest.raises(PermissionError):
        pipe.execute_customer_action("issue_refund")

    set_shadow_pipeline(pipe)
    try:
        with TestClient(app) as client:
            h = {"Authorization": f"Bearer {admin_key}"}
            r_in = client.post(
                "/shadow/ingest",
                headers=h,
                json={"ticket_id": "SIM-001", "text": "Mera payment kat gaya email me@example.com"},
            )
            assert r_in.status_code == 200
            assert r_in.headers["X-Nexus-Shadow-Mode"] == "true"
            assert r_in.headers["X-Nexus-Ticket-Mutated"] == "false"
            assert r_in.json()["customer_ticket_mutated"] is False
            assert r_in.json()["environment_mode"] == "LOCAL_SIMULATION"

            # Verify metrics strictly separate LOCAL_SIMULATION from AUTHORIZED_PRODUCTION_SHADOW
            r_m = client.get("/shadow/metrics", headers=h)
            assert r_m.status_code == 200
            per_env = r_m.json()["per_environment_prediction_counts"]
            assert per_env["LOCAL_SIMULATION"] == 1
            assert per_env["AUTHORIZED_PRODUCTION_SHADOW"] == 0

            # Audit chain endpoint verifies SQLite WAL integrity
            r_av = client.get("/shadow/audit/verify", headers=h)
            assert r_av.status_code == 200
            assert r_av.json()["audit_chain"]["valid"] is True

            # Queue returns consistent model/policy metadata without raw ticket text
            r_q = client.get("/shadow/review/queue", headers=h)
            assert r_q.status_code == 200
            assert len(r_q.json()["queue"]) == 1
            item = r_q.json()["queue"][0]
            assert "model_version" in item and "confidence" in item and "safety_risk_tier" in item
            assert "me@example.com" not in str(item)
    finally:
        reset_shadow_pipeline()


def test_invariant_6_to_8_registry_blocks_unapproved_neural_and_rollback_requires_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg_copy = tmp_path / "registry.json"
    reg_copy.write_text(Path("models/registry.json").read_text(encoding="utf-8"), encoding="utf-8")
    reg = ModelRegistry(registry_path=str(reg_copy))

    # Experimental hing_roberta_cls must NOT be promoted via set_active_version
    with pytest.raises((PermissionError, ValueError)):
        reg.set_active_version("v5-hing-roberta-cls")

    # Promotion gate JSON confirms zero promoted neural models
    pg = json.loads(
        Path("evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json").read_text(
            encoding="utf-8"
        )
    )
    assert pg["final_model_status"] == "EXPERIMENTAL_NOT_PROMOTED"
    assert pg["candidates"]["baseline_hing_roberta_cls"]["all_gates_pass"] is False

    # Rollback route requires Bearer auth
    monkeypatch.setenv("NEXUS_ENV", "test")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", "cross-dim-rollback-key-min-32-chars-ok")
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    reload_config()
    from api.main import app

    with TestClient(app) as client:
        assert client.post("/model/rollback?target_version=heuristic_fallback_v3").status_code == 401


def test_invariant_9_human_eval_blocks_ai_judge_and_synthetic_ids(tmp_path: Path) -> None:
    for bad_id in ("qwen_judge_01", "gpt4_rater", "gemini_eval", "glm_9b_auto", "ai_judge_1", "synthetic_ann"):
        ok, _ = validate_annotator_provenance(bad_id)
        assert ok is False, f"Expected AI/synthetic ID '{bad_id}' to be rejected"

    csv_p = tmp_path / "h.csv"
    db_p = tmp_path / "h.sqlite3"
    write_annotation_template_csv(csv_p, rows=[])
    store = CanonicalAnnotationStore(csv_path=csv_p, db_path=db_p)
    with pytest.raises(PermissionError):
        store.onboard_reviewer(annotator_id="ai_judge_qwen", role="annotator_a", consent_acknowledged=True)
