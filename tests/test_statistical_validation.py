"""Unit tests for group-aware bootstrap CIs, McNemar, Holm-Bonferroni, and calibration metrics."""

from nexus.statistical_validation import (
    cohens_h,
    compute_calibration_and_abstention,
    evaluate_full_prediction_bundle,
    exact_mcnemar,
    group_aware_paired_bootstrap,
    holm_bonferroni,
    wilson_ci,
)


def test_statistical_primitives_accuracy_and_bounds():
    lo, hi = wilson_ci(85, 100)
    assert 0.76 <= lo <= 0.78 and 0.90 <= hi <= 0.92
    assert abs(cohens_h(0.90, 0.80)) > 0.25

    mc = exact_mcnemar([1] * 20 + [0] * 2, [1] * 10 + [0] * 10 + [1] * 2)
    assert mc["n10_a_only"] == 10
    assert mc["n01_b_only"] == 2
    assert mc["p_value"] < 0.05

    hb = holm_bonferroni([0.005, 0.02, 0.40], alpha=0.05)
    assert hb[0]["significant_alpha_005"] is True
    assert hb[1]["significant_alpha_005"] is True
    assert hb[2]["significant_alpha_005"] is False


def test_bootstrap_and_calibration_bundle():
    rows = [
        {"id": f"i{k}", "group_id": f"g{k // 2}", "category": "billing" if k % 2 == 0 else "fraud_report",
         "priority": "medium" if k % 2 == 0 else "critical", "language": "english" if k % 2 == 0 else "hinglish",
         "script_type": "latin" if k % 2 == 0 else "romanized_hinglish", "requires_human": k % 2 == 1}
        for k in range(20)
    ]
    pred_a = [r["category"] for r in rows]
    pred_b = ["billing"] * 20
    boot = group_aware_paired_bootstrap([r["category"] for r in rows], pred_a, pred_b, groups=[r["group_id"] for r in rows], n_boot=200)
    assert boot["delta_acc_a_minus_b"] == 0.5
    assert boot["delta_acc_ci95"][0] > 0.0

    cal = compute_calibration_and_abstention([1] * 16 + [0] * 4, [0.9] * 16 + [0.4] * 4)
    assert 0.0 <= cal["ece"] <= 1.0
    assert len(cal["risk_coverage"]) == 7

    rep = evaluate_full_prediction_bundle(
        rows, pred_a, [r["priority"] for r in rows], [0.95] * 20, [r["requires_human"] for r in rows], n_boot=100
    )
    assert rep["category_accuracy"] == 1.0
    assert rep["category_weighted_f1"] == 1.0
    assert rep["per_category_f1"]["billing"]["precision"] == 1.0
    assert rep["per_category_f1"]["billing"]["recall"] == 1.0
    assert "hinglish" in rep["per_language"]
    assert "romanized_hinglish" in rep["per_script"]

    rep_fast = evaluate_full_prediction_bundle(
        rows, pred_b, [r["priority"] for r in rows], [0.55] * 20, [False] * 20, n_boot=0
    )
    assert rep_fast["category_accuracy_ci95"] is None
    assert 0.0 <= rep_fast["category_weighted_f1"] <= 1.0
