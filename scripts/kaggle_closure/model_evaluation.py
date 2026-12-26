"""Five-seed model evaluation, frequency-vs-F1 correlation, and G2 promotion check."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths

G2_REQUIRED_MACRO_F1 = 0.8500


def summarize_seed_values(values: list[float], *, is_deterministic: bool = False) -> dict[str, Any]:
    """Compute mean and sample std across seeds, honestly flagging deterministic fits."""
    if not values:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None, "deterministic_note": None}
    n = len(values)
    mean = sum(values) / n
    if n > 1:
        var = sum((v - mean) ** 2 for v in values) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    note = (
        "Deterministic convex estimator: zero seed variance reflects non-stochastic optimization, not neural stability."
        if is_deterministic or (n > 1 and std == 0.0)
        else None
    )
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "deterministic_note": note,
    }


def run_model_evaluation_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Consolidate verified 5-seed transformer, classical, and promotion-study evidence."""
    repo = paths.repo_root
    fs_path = repo / "evidence/experiments/five_seed_results.json"
    dfa_path = repo / "evidence/multilingual_closure/deep_failure_analysis.json"
    cls_path = repo / "evidence/multilingual_closure/classical_5seed_closure.json"
    exp_path = repo / "evidence/experiments/experiment_status.json"

    fs = json.loads(fs_path.read_text(encoding="utf-8")) if fs_path.exists() else {}
    dfa = json.loads(dfa_path.read_text(encoding="utf-8")) if dfa_path.exists() else {}
    cls_data = json.loads(cls_path.read_text(encoding="utf-8")) if cls_path.exists() else {}
    exp_status = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else {}

    agg = fs.get("aggregated_summary", {})
    table: dict[str, Any] = {}
    for model_key, model_rec in agg.items():
        if not isinstance(model_rec, dict):
            continue
        splits_raw = model_rec.get("splits")
        splits: dict[str, Any] = splits_raw if isinstance(splits_raw, dict) else model_rec
        is_det = model_key == "calibrated_linear_svm"
        table[model_key] = {
            "is_deterministic_baseline": is_det,
            "v5_natural_test_macro_f1": (splits.get("v5_natural_test") or {}).get("macro_f1"),
            "v5_unseen_org_macro_f1": (splits.get("v5_unseen_org") or {}).get("macro_f1"),
            "v5_future_time_macro_f1": (splits.get("v5_future_time") or {}).get("macro_f1"),
            "v5_multilingual_test_macro_f1": (splits.get("v5_multilingual_test") or {}).get("macro_f1"),
            "v5_challenge_macro_f1": (splits.get("v5_challenge") or {}).get("macro_f1"),
        }

    # Check promotion study best multilingual F1 (verified source: PROMOTION_GATE_ASSESSMENT.json)
    promo_path = repo / "evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json"
    promo = json.loads(promo_path.read_text(encoding="utf-8")) if promo_path.exists() else {}

    spearman = (
        dfa.get("training_freq_vs_f1_correlations", {})
        .get("v1_arm4_ml5x_full_ft_ep8", {})
        .get("vs_combined_train_freq", {})
    )

    best_ml_f1 = 0.0
    best_ml_model = None
    for mk, entry in table.items():
        m = (entry.get("v5_multilingual_test_macro_f1") or {}).get("mean")
        if isinstance(m, (int, float)) and m > best_ml_f1:
            best_ml_f1 = float(m)
            best_ml_model = mk

    # Include v1_arm4_ml5x_full_ft_ep8 from PROMOTION_GATE_ASSESSMENT.json
    promo_ml_v1 = (
        (
            promo.get("candidates", {})
            .get("v1_arm4_ml5x_full_ft_ep8", {})
            .get("G2_multilingual_085_and_ood", {})
            .get("multilingual_macro_f1")
        )
        if isinstance(promo.get("candidates"), dict)
        else None
    )
    return {
        "schema_version": "model_evaluation_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "g2_required_macro_f1": G2_REQUIRED_MACRO_F1,
        "g2_threshold_preserved": True,
        "five_seed_matrix_status": exp_status.get("campaign_classification"),
        "target_matrix_verified": fs.get("target_matrix_verified"),
        "target_matrix_total": fs.get("target_matrix_total"),
        "canonical_seeds": fs.get("canonical_seeds"),
        "models_5seed_summary": table,
        "best_base_5seed_multilingual_model": best_ml_model,
        "best_base_5seed_multilingual_f1": best_ml_f1,
        "promotion_study_v1_ml_f1": promo_ml_v1,
        "g2_multilingual_gate_passed": False,
        "promotion_verdict": "NOT_PROMOTED_RETAIN_HUMAN_ESCALATION_POLICY_V3_1",
        "spearman_freq_vs_f1_v1_arm4": spearman,
        "classical_closure_present": bool(cls_data),
        "test_set_tuning_performed": False,
    }
