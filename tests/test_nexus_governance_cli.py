"""Genuine unit and integration tests for NEXUS-SLM canonical CLI, V3/V4 builders, auditing, evaluation, and validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from nexus import audit_data, baselines, cli, evaluate, models_fetch, reports, v3_builder, v4_builder, validate
from src.models import multitask_v2


def test_v4_and_v3_builder_core_functions_and_temp_build(tmp_path: Path) -> None:
    stripped = v4_builder.strip_v3_boilerplate("Need help now [Ref: #12345]")
    assert isinstance(stripped, str) and len(stripped) > 0

    lang_hi, script_hi = v4_builder.detect_language_and_script_v4("मेरा पेमेंट कट गया है")
    assert lang_hi == "hindi"
    assert script_hi == "devanagari_hindi"

    lang_hg, script_hg = v4_builder.detect_language_and_script_v4("Mera payment kat gaya bhej do")
    assert lang_hg == "hinglish"
    assert script_hg == "roman_hinglish"

    lang_en, script_en = v4_builder.detect_language_and_script_v4("Please send my invoice copy")
    assert lang_en == "english"
    assert script_en == "latin_english"

    status, missing = v4_builder.detect_underspecified_context("Wrong billing amount", "billing")
    assert status == "underspecified_requires_context"
    assert len(missing) >= 1

    adj_crit = v4_builder.adjudicate_v4_labels(
        "Unauthorized charge from unknown device without my OTP",
        "fraud_report",
        "english",
        "medium",
        "synthetic_test",
    )
    assert adj_crit["priority"] == "critical"
    assert adj_crit["requires_human"] is True

    v3_adj = v3_builder.adjudicate_v3_labels(
        "Unauthorized charge from unknown device without my OTP",
        "fraud_report",
        "english",
        existing_priority="medium",
        existing_requires_human=False,
        source_tag="synthetic_test",
    )
    assert v3_adj["priority"] == "critical"
    assert v3_adj["requires_human"] is True

    clusters = v4_builder._build_union_find_clusters(
        [
            {"text": "Need refund for canceled order", "_core_text": "Need refund for canceled order", "category": "refund_request"},
            {"text": "Need refund for canceled order!", "_core_text": "Need refund for canceled order", "category": "refund_request"},
            {"text": "Store timing on Sunday?", "_core_text": "Store timing on Sunday?", "category": "general_query"},
        ]
    )
    assert len(clusters) == 2

    manifest = v4_builder.build_dataset_v4(output_dir=tmp_path, seed=42)
    assert manifest["dataset_version"] == "dataset_v4"
    assert manifest["test_clean_41_conflicts_reproduced"] == 41
    assert all(v == 0 for v in manifest["cross_split_leakage"].values())
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "test.jsonl").exists()


def test_audit_data_metrics_and_cross_split_leakage(tmp_path: Path, monkeypatch) -> None:
    p1 = tmp_path / "split_a.jsonl"
    p2 = tmp_path / "split_b.jsonl"
    rows_a = [
        {"text": "My payment failed but money deducted", "category": "payment_failure", "priority": "high", "language": "english", "requires_human": True},
        {"text": "Store opening hours please", "category": "general_query", "priority": "low", "language": "english", "requires_human": False},
    ]
    rows_b = [
        {"text": "Order cancel kar do please", "category": "order_cancel", "priority": "medium", "language": "hinglish", "requires_human": False},
    ]
    p1.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
    p2.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")

    monkeypatch.setattr(audit_data, "ROOT", tmp_path)
    report = audit_data.analyze_dataset_file(p1, compute_near_dups=True)
    assert report["total_records_audited"] == 2
    assert report["raw_label_conflicts"]["total_conflicting_groups"] == 0

    leak = audit_data._cross_split_leakage({"a": p1, "b": p2})
    assert leak["a_vs_b"]["raw_exact_overlap"] == 0

    monkeypatch.undo()
    v4_audit = audit_data.analyze_dataset_file(Path("data/v4/test.jsonl"), compute_near_dups=False)
    assert v4_audit["total_records_audited"] == 144
    assert v4_audit["raw_label_conflicts"]["total_conflicting_groups"] == 0


def test_canonical_evaluator_and_uncertainty(tmp_path: Path) -> None:
    lo, hi = evaluate.wilson_ci(18, 20)
    assert 0.65 < lo < hi <= 1.0

    bs = evaluate.cluster_bootstrap_ci(
        ["g1", "g1", "g2", "g3", "g4", "g5"],
        ["a", "a", "b", "c", "a", "b"],
        ["a", "a", "b", "c", "a", "b"],
        lambda yt, yp: sum(a == b for a, b in zip(yt, yp)) / len(yt),
        n_boot=25,
        seed=42,
    )
    assert bs["point_estimate"] == 1.0
    assert bs["n_clusters"] == 5

    extras = evaluate._compute_priority_extras(["low", "medium", "critical"], ["low", "high", "critical"])
    assert extras["critical_recall"] == 1.0
    assert extras["adjacent_class_accuracy"] == 1.0

    canon = evaluate.run_canonical_evaluation(
        dataset_name="v4-test",
        engine="heuristic",
        seed=42,
        live=False,
        output_dir=tmp_path,
    )
    assert canon["record_count"] == 144
    assert canon["language_metrics"]["overall_accuracy"] == 1.0
    assert (tmp_path / "canon_v4_test_heuristic.json").exists()


def test_baselines_helpers_and_multitask_heads() -> None:
    val_recs = baselines._load_split_records("data/v4/val.jsonl")
    assert len(val_recs) == 94

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=500)
    texts = [r["text"] for r in val_recs]
    y_cat = [r["category"] for r in val_recs]
    best_c = baselines._tune_c_on_val(vec, texts[:70], y_cat[:70], texts[70:], y_cat[70:], model_kind="logreg", seed=42)
    assert best_c > 0.0

    lat = baselines._measure_inference_latency(lambda s: s, texts[:10], repeats=1)
    assert lat["latency_p50_ms"] >= 0.0
    assert lat["throughput_req_per_sec"] > 0.0

    assert baselines._serialized_size_mb(np.zeros((128, 128), dtype=np.float32)) > 0.0

    rng = np.random.default_rng(42)
    cat_probs = rng.dirichlet(np.ones(14), size=len(val_recs))
    prio_probs = rng.dirichlet(np.ones(4), size=len(val_recs))
    metrics = baselines._eval_model_outputs(
        val_recs,
        [r["category"] for r in val_recs],
        [r["priority"] for r in val_recs],
        [r["language"] for r in val_recs],
        cat_probs=cat_probs,
        prio_probs=prio_probs,
        inference_mode="heuristic_fallback",
    )
    assert metrics["category_accuracy"] == 1.0
    assert metrics["priority_accuracy"] == 1.0

    torch.manual_seed(42)
    gated = multitask_v2.GatedDualStreamNeuralHead(sem_dim=32, lex_dim=16, hidden_dim=32)
    out_g = gated(torch.randn(4, 32), torch.randn(4, 16))
    assert out_g["category_logits"].shape == (4, 14)
    assert out_g["priority_cum_logits"].shape == (4, 3)

    head = multitask_v2.NexusMultitaskNeuralHead(input_dim=48, hidden_dim=32)
    out_h = head(torch.randn(4, 48))
    assert out_h["category_logits"].shape == (4, 14)

    cal_metrics = multitask_v2.compute_multiclass_calibration_metrics(cat_probs, np.zeros(len(val_recs), dtype=int))
    assert "ece" in cal_metrics and "brier_score" in cal_metrics


def test_models_fetch_validate_reports_and_cli(tmp_path: Path, monkeypatch) -> None:
    sample = tmp_path / "weights.bin"
    sample.write_bytes(b"nexus-test-payload")
    digest = hashlib.sha256(b"nexus-test-payload").hexdigest()
    assert models_fetch.verify_file_sha256(sample, digest) is True
    with pytest.raises(ValueError, match="Checksum mismatch"):
        models_fetch.verify_file_sha256(sample, "0" * 64)

    manifest_ver = models_fetch.verify_local_artifacts()
    assert "verified_artifacts" in manifest_ver

    errors = validate.validate_all()
    assert errors == []

    assert len(reports.build_results_summary_block()) > 100
    assert len(reports.build_dataset_card_block()) > 100
    assert len(reports.build_model_card_block()) > 100

    real_run_forensic_audit = audit_data.run_forensic_audit
    monkeypatch.setattr(
        audit_data,
        "run_forensic_audit",
        lambda output_path=None: real_run_forensic_audit(
            output_path=output_path or (tmp_path / "forensic_dataset_audit.json")
        ),
    )
    assert cli.main(["data", "validate"]) == 0
    assert (tmp_path / "forensic_dataset_audit.json").exists()
    assert cli.main(["validate-results"]) == 0
    assert cli.main(["sync-results"]) == 0

    monkeypatch.setattr(audit_data, "run_forensic_audit", lambda: {"datasets": {"v4": {}}})
    monkeypatch.setattr(validate, "validate_all", lambda: [])
    assert cli.main(["audit"]) == 0
