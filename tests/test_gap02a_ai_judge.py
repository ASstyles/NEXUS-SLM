"""Deterministic unit & integration tests for GAP-02A Multi-Judge AI Evaluation Framework.

All tests execute strictly with isolated `tmp_path` directories and clearly marked
TEST_FIXTURE synthetic transports. Zero external API calls or fabricated research results.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from evaluation.ai_judge.adapters import (
    JudgeConfig,
    ProviderHttpJudgeAdapter,
    build_blind_outbound_payload,
    check_judge_independence,
    load_judge_configs,
)
from evaluation.ai_judge.metrics import (
    compare_four_finalists,
    compute_judge_agreement,
    evaluate_against_reference,
)
from evaluation.ai_judge.rubric import load_rubric, validate_judge_json_response
from evaluation.ai_judge.runner import MultiJudgeEvaluator, write_checksums_file
from evaluation.inter_annotator_agreement import CSV_COLUMNS


def _write_synthetic_dataset(csv_path: Path, n_rows: int = 6) -> None:
    cohorts = ["english", "hindi", "hinglish"]
    rows = []
    for i in range(n_rows):
        c = cohorts[i % 3]
        rows.append(
            {
                "sample_id": f"aij_test_{i + 1:03d}",
                "split": "natural_test",
                "cohort": c,
                "anonymized_ticket": (
                    f"TEST_FIXTURE {c} ticket #{i + 1}: double charge card 4111-2222-3333-4444 email foo@example.com"
                ),
                "ground_truth_category": "payment_failure",
                "ground_truth_priority": "high",
                "ground_truth_language": c,
                "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                "ground_truth_requires_human": "true",
                "nexus_slm_pred_category": "billing",
                "nexus_slm_pred_priority": "medium",
                "nexus_slm_pred_language": "NOT_LOGGED_IN_RUN",
                "nexus_slm_pred_requires_human": "false",
                "nexus_slm_confidence": "0.81",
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
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def _write_synthetic_frozen_models(path: Path, n_rows: int = 6) -> None:
    models = {}
    for mkey, cat in (
        ("hing_roberta_cls", "payment_failure"),
        ("muril_cls", "payment_failure"),
        ("dual_stream_gated_muril", "billing"),
    ):
        models[mkey] = {
            "predictions_by_sample_id": {
                f"aij_test_{i + 1:03d}": {"pred_cat": cat, "pred_prio": "high", "esc": True, "conf": 0.9}
                for i in range(n_rows)
            }
        }
    # Intentionally omit dual_stream_concat_muril prediction on row 6 to test missing coverage reporting
    models["dual_stream_concat_muril"] = {
        "predictions_by_sample_id": {
            f"aij_test_{i + 1:03d}": {"pred_cat": "payment_failure", "pred_prio": "high", "esc": True, "conf": 0.85}
            for i in range(n_rows - 1)
        }
    }
    path.write_text(json.dumps({"models": models}), encoding="utf-8")


def test_rubric_config_independence_blinding_and_schema_validation():
    rubric = load_rubric("evaluation/ai_judge/rubric.yaml")
    assert rubric["rubric_version"] == "v1.0.0"

    judges, controls = load_judge_configs("evaluation/ai_judge/judge_config.example.yaml")
    assert len(judges) == 3
    assert controls["pilot_max_samples"] == 20
    ind = check_judge_independence(judges)
    assert ind["distinct_model_families"] == 3
    assert ind["has_shared_model_family"] is False

    # Same family check warns against false independence claims
    dup_ind = check_judge_independence([judges[0], judges[0], judges[1]])
    assert dup_ind["has_shared_model_family"] is True

    # Blindness & PII redaction guard
    payload = build_blind_outbound_payload(
        sample_id="aij_001",
        raw_ticket_text="Card 4111-2222-3333-4444 email leak@example.com payment failed",
        cohort="english",
        rubric=rubric,
    )
    assert "4111" not in payload["prompt"]
    assert "leak@example.com" not in payload["prompt"]
    assert "nexus_slm_pred" not in payload["prompt"]
    assert "ground_truth" not in payload["prompt"]

    # Strict schema validator rejects malformed JSON, unknown labels, missing fields, and extra keys
    bad_cases = [
        "{bad json",
        json.dumps({"sample_id": "aij_001", "predicted_category": "made_up_cat", "predicted_priority": "high", "requires_human": True, "evidence_justification": "valid"}),
        json.dumps({"sample_id": "aij_001", "predicted_category": "billing", "predicted_priority": "urgent_bad", "requires_human": True, "evidence_justification": "valid"}),
        json.dumps({"sample_id": "aij_001", "predicted_category": "billing", "predicted_priority": "high", "requires_human": True}),
        json.dumps({"sample_id": "wrong_id", "predicted_category": "billing", "predicted_priority": "high", "requires_human": True, "evidence_justification": "valid"}),
        json.dumps({"sample_id": "aij_001", "predicted_category": "billing", "predicted_priority": "high", "requires_human": True, "evidence_justification": "valid", "unexpected_cot": "leak"}),
    ]
    for raw in bad_cases:
        ok, _, _ = validate_judge_json_response(raw, expected_sample_id="aij_001")
        assert ok is False

    ok_good, parsed, err = validate_judge_json_response(
        json.dumps(
            {
                "sample_id": "aij_001",
                "predicted_category": "payment_failure",
                "predicted_priority": "high",
                "requires_human": True,
                "confidence": 0.92,
                "evidence_justification": "Customer reports failed card transaction.",
                "abstained": False,
            }
        ),
        expected_sample_id="aij_001",
    )
    assert ok_good is True and err is None and parsed is not None and parsed.validation_status == "VALID"


def test_authorization_guard_retry_limits_cost_caps_and_resume(tmp_path: Path, monkeypatch):
    csv_path = tmp_path / "syn.csv"
    frozen_path = tmp_path / "frozen.json"
    out_dir = tmp_path / "aij_out"
    _write_synthetic_dataset(csv_path, n_rows=6)
    _write_synthetic_frozen_models(frozen_path, n_rows=6)

    # Without NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=true, adapter must fail closed and runner blocks live API calls
    monkeypatch.delenv("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED", raising=False)
    cfg_a = JudgeConfig(judge_id="judge_a", provider="openai", model_family="openai_gpt", model_id="gpt-4o-mini", api_key_env="OPENAI_API_KEY", input_cost_per_1m_usd=0.15, output_cost_per_1m_usd=0.60)
    cfg_b = JudgeConfig(judge_id="judge_b", provider="anthropic", model_family="anthropic_claude", model_id="claude-3-5-haiku", api_key_env="ANTHROPIC_API_KEY", input_cost_per_1m_usd=0.80, output_cost_per_1m_usd=4.00)
    cfg_c = JudgeConfig(judge_id="judge_c", provider="gemini", model_family="google_gemini", model_id="gemini-2.0-flash", api_key_env="GEMINI_API_KEY", input_cost_per_1m_usd=0.10, output_cost_per_1m_usd=0.40)

    calls = {"count": 0}

    def _transport(cfg: JudgeConfig, prompt: str):
        calls["count"] += 1
        sid_line = [ln for ln in prompt.splitlines() if ln.startswith("Sample ID:")][0]
        sid = sid_line.split("Sample ID:", 1)[1].strip()
        # Make judge_c fail permanently with invalid JSON on aij_test_002 to verify retry limit & honest INVALID_SCHEMA
        if cfg.judge_id == "judge_c" and sid == "aij_test_002":
            return {"raw_text": "{not valid json", "input_tokens": 100, "output_tokens": 20}
        # Make sample aij_test_003 have a 3-way category disagreement
        cat = "payment_failure"
        if sid == "aij_test_003":
            cat = {"judge_a": "payment_failure", "judge_b": "billing", "judge_c": "fraud_report"}[cfg.judge_id]
        return {
            "raw_text": json.dumps(
                {
                    "sample_id": sid,
                    "predicted_category": cat,
                    "predicted_priority": "high",
                    "requires_human": True,
                    "confidence": 0.9,
                    "evidence_justification": "TEST_FIXTURE synthetic evaluation rationale.",
                    "abstained": False,
                }
            ),
            "model_version_reported": f"{cfg.model_id}-fixture",
            "input_tokens": 200,
            "output_tokens": 50,
            "provider_request_id": f"req_{calls['count']}",
        }

    adapters = [
        ProviderHttpJudgeAdapter(c, max_retries=1, transport_fn=_transport, allow_test_transport=True)
        for c in (cfg_a, cfg_b, cfg_c)
    ]

    # Adapter refuses even test transport if EXTERNAL_PROCESSING_APPROVED is unset
    ev_blocked = MultiJudgeEvaluator(csv_path=csv_path, frozen_predictions_path=frozen_path, output_dir=out_dir, adapters=adapters, is_test_fixture=True)
    blocked_out = ev_blocked.run(dry_run=False)
    assert blocked_out["manifest"]["run_status"] == "BLOCKED_EXTERNAL_AUTHORIZATION"
    assert calls["count"] == 0

    # Approve test-fixture transport & hit max_requests=4 mid-run, then resume cleanly without duplicate requests
    monkeypatch.setenv("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED", "true")
    ev = MultiJudgeEvaluator(csv_path=csv_path, frozen_predictions_path=frozen_path, output_dir=out_dir, adapters=adapters, is_test_fixture=True)
    part_out = ev.run(dry_run=False, max_samples=2, max_requests=4)
    assert part_out["manifest"]["run_status"] == "PARTIAL_CHECKPOINTED_STOPPED"
    assert part_out["manifest"]["execution_metrics"]["api_requests_this_run"] == 4

    # Resume remaining 2 requests across the first 2 samples; already-finished 4 pairs must NOT rerun
    res_out = ev.run(dry_run=False, max_samples=2, max_requests=10)
    assert res_out["manifest"]["execution_metrics"]["api_requests_this_run"] == 3  # 2 remaining slots (aij_test_002 judge_c exhausted 2 attempts cleanly -> 1 logical req = 2 transport calls)
    assert res_out["manifest"]["execution_metrics"]["total_persisted_records"] == 6
    assert res_out["manifest"]["execution_metrics"]["invalid_or_error_responses"] == 1

    # Run all 6 samples -> resumes only samples 3..6 (12 new logical requests)
    full_out = ev.run(dry_run=False, max_samples=6, max_requests=100, max_cost_usd=5.0)
    assert full_out["manifest"]["execution_metrics"]["api_requests_this_run"] == 12
    assert full_out["manifest"]["execution_metrics"]["total_persisted_records"] == 18

    # Check 3-way disagreement preserved as unresolved & per-cohort agreement calculated
    agr = full_out["agreement_report"]
    assert agr["evaluated_samples"] == 6
    assert agr["tasks"]["category"]["three_way_disagreement_unresolved_count"] == 1
    assert set(agr["by_cohort"].keys()) == {"english", "hindi", "hinglish"}
    assert "pairwise_cohen_kappa" in agr["tasks"]["category"]
    assert "fleiss_kappa_complete_triples" in agr["tasks"]["category"]

    # Check 4-model comparison distinguishes BLOCKED verified reference from surrogate LLM majority + missing coverage
    mc = full_out["model_comparison"]
    assert mc["vs_verified_original_reference"]["status"] == "BLOCKED_REFERENCE_LABEL_PROVENANCE"
    assert mc["vs_llm_judge_majority"]["label"] == "MODEL_VS_LLM_JUDGE_AGREEMENT"
    assert mc["prediction_coverage"]["dual_stream_concat_muril"]["missing_predictions"] == 1
    assert (out_dir / "disagreements.csv").exists()

    # Checksum file verifies SHA-256 hashes deterministically
    chk = write_checksums_file(out_dir, ["run_manifest.json", "agreement_report.json", "model_comparison.json", "disagreements.csv"])
    chk_lines = [ln for ln in chk.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(chk_lines) == 4
    for ln in chk_lines:
        digest, fname = ln.split("  ", 1)
        assert hashlib.sha256((out_dir / fname).read_bytes()).hexdigest() == digest


def test_metrics_reference_gate_and_cohort_ci(tmp_path: Path):
    records = [
        {"sample_id": "s1", "cohort": "english", "judge_id": "judge_a", "validation_status": "VALID", "predicted_category": "billing", "predicted_priority": "medium", "requires_human": False, "abstained": False},
        {"sample_id": "s1", "cohort": "english", "judge_id": "judge_b", "validation_status": "VALID", "predicted_category": "billing", "predicted_priority": "medium", "requires_human": False, "abstained": False},
        {"sample_id": "s1", "cohort": "english", "judge_id": "judge_c", "validation_status": "VALID", "predicted_category": "billing", "predicted_priority": "medium", "requires_human": False, "abstained": False},
        {"sample_id": "s2", "cohort": "hindi", "judge_id": "judge_a", "validation_status": "VALID", "predicted_category": "fraud_report", "predicted_priority": "critical", "requires_human": True, "abstained": False},
        {"sample_id": "s2", "cohort": "hindi", "judge_id": "judge_b", "validation_status": "VALID", "predicted_category": "fraud_report", "predicted_priority": "critical", "requires_human": True, "abstained": False},
        {"sample_id": "s2", "cohort": "hindi", "judge_id": "judge_c", "validation_status": "VALID", "predicted_category": "billing", "predicted_priority": "critical", "requires_human": True, "abstained": False},
    ]
    agr, _, maj = compute_judge_agreement(records, sample_cohorts={"s1": "english", "s2": "hindi"}, seed=42, bootstrap_resamples=100)
    assert agr["tasks"]["category"]["unanimous_3of3_count"] == 1
    assert agr["tasks"]["category"]["exact_2of3_majority_count"] == 1
    assert maj["s2"]["category"] == "fraud_report"

    # Unverified reference stays strictly blocked
    blocked_ref = evaluate_against_reference(
        reference_by_id={"s1": {"category": "billing", "priority": "medium", "requires_human": "false"}},
        predictions_by_id={"s1": {"category": "billing", "priority": "medium", "requires_human": "false"}},
        sample_cohorts={"s1": "english"},
        provenance_verified=False,
    )
    assert blocked_ref["status"] == "BLOCKED_REFERENCE_LABEL_PROVENANCE"

    # When genuinely verified reference is supplied, full metrics + cohort slice + CI run cleanly
    ok_ref = evaluate_against_reference(
        reference_by_id={
            "s1": {"category": "billing", "priority": "medium", "requires_human": "false"},
            "s2": {"category": "fraud_report", "priority": "critical", "requires_human": "true"},
        },
        predictions_by_id={
            "s1": {"category": "billing", "priority": "medium", "requires_human": "false"},
            "s2": {"category": "fraud_report", "priority": "critical", "requires_human": "true"},
        },
        sample_cohorts={"s1": "english", "s2": "hindi"},
        provenance_verified=True,
        bootstrap_resamples=100,
    )
    assert ok_ref["status"] == "EVALUATED"
    assert ok_ref["tasks"]["category"]["macro_f1"] == 1.0
    assert ok_ref["tasks"]["category"]["accuracy_bootstrap_ci95"]["ci95_low"] == 1.0

    # Clean compare_four_finalists sanity check
    frozen = {
        "hing_roberta_cls": {"s1": {"pred_cat": "billing", "pred_prio": "medium", "esc": False}, "s2": {"pred_cat": "fraud_report", "pred_prio": "critical", "esc": True}},
        "muril_cls": {"s1": {"pred_cat": "billing", "pred_prio": "medium", "esc": False}},
        "dual_stream_gated_muril": {},
        "dual_stream_concat_muril": {},
    }
    mc = compare_four_finalists(
        frozen_models_predictions=frozen,
        llm_majority_by_id=maj,
        verified_reference_by_id={},
        provenance_verified=False,
        sample_cohorts={"s1": "english", "s2": "hindi"},
        bootstrap_resamples=100,
    )
    assert mc["vs_verified_original_reference"]["status"] == "BLOCKED_REFERENCE_LABEL_PROVENANCE"
    assert mc["vs_llm_judge_majority"]["models"]["hing_roberta_cls"]["tasks"]["category"]["accuracy"] == 1.0


def test_partial_2judge_votes_do_not_contaminate_complete_3judge_counts():
    """Verify 2-judge agree/split (1 missing/abstained) never inflate exact_2of3_majority or three_way_disagreement."""
    records = [
        # s_abst_agree: judge_a abstained; b and c agree -> PARTIAL_2OF2_AGREE
        {"sample_id": "s1", "cohort": "english", "judge_id": "judge_a", "validation_status": "ABSTAINED", "abstained": True},
        {"sample_id": "s1", "cohort": "english", "judge_id": "judge_b", "validation_status": "VALID", "predicted_category": "billing", "predicted_priority": "low", "requires_human": False, "abstained": False},
        {"sample_id": "s1", "cohort": "english", "judge_id": "judge_c", "validation_status": "VALID", "predicted_category": "billing", "predicted_priority": "low", "requires_human": False, "abstained": False},
        # s_fail_split: judge_b failed; a and c disagree -> PARTIAL_2JUDGE_SPLIT_UNRESOLVED
        {"sample_id": "s2", "cohort": "hindi", "judge_id": "judge_a", "validation_status": "VALID", "predicted_category": "billing", "predicted_priority": "high", "requires_human": True, "abstained": False},
        {"sample_id": "s2", "cohort": "hindi", "judge_id": "judge_b", "validation_status": "INVALID_SCHEMA", "abstained": False},
        {"sample_id": "s2", "cohort": "hindi", "judge_id": "judge_c", "validation_status": "VALID", "predicted_category": "fraud_report", "predicted_priority": "low", "requires_human": False, "abstained": False},
        # s_multi_missing: judge_a abstained & judge_b failed -> INSUFFICIENT_VALID_JUDGES
        {"sample_id": "s3", "cohort": "hinglish", "judge_id": "judge_a", "validation_status": "ABSTAINED", "abstained": True},
        {"sample_id": "s3", "cohort": "hinglish", "judge_id": "judge_b", "validation_status": "INVALID_SCHEMA", "abstained": False},
        {"sample_id": "s3", "cohort": "hinglish", "judge_id": "judge_c", "validation_status": "VALID", "predicted_category": "billing", "predicted_priority": "medium", "requires_human": False, "abstained": False},
    ]
    agr, dis, _ = compute_judge_agreement(records, sample_cohorts={"s1": "english", "s2": "hindi", "s3": "hinglish"}, bootstrap_resamples=50)
    cat = agr["tasks"]["category"]
    assert cat["valid_3judge_samples"] == 0
    assert cat["exact_2of3_majority_count"] == 0
    assert cat["three_way_disagreement_unresolved_count"] == 0
    assert cat["partial_2of2_agree_count"] == 1
    assert cat["partial_2judge_split_unresolved_count"] == 1
    assert cat["insufficient_valid_judge_samples"] == 1
    assert cat["vote_completeness_breakdown"] == {
        "complete_three_judge_cases": 0,
        "cases_with_one_abstention": 1,
        "cases_with_one_failed_response": 1,
        "cases_with_multiple_missing_responses": 1,
    }
    by_id = {r["sample_id"]: r for r in dis}
    assert by_id["s1"]["category_disagreement_type"] == "PARTIAL_2OF2_AGREE"
    assert by_id["s2"]["category_disagreement_type"] == "PARTIAL_2JUDGE_SPLIT_UNRESOLVED"
    assert by_id["s2"]["unresolved"] is True
    assert by_id["s3"]["category_disagreement_type"] == "INSUFFICIENT_VALID_JUDGES"

