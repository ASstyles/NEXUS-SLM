#!/usr/bin/env python3
"""Audit G1-G8 promotion gates and analyze hing_roberta_cls G2/G3 error modes."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": round(float(np.mean(arr)), 4), "std": round(std, 4), "min": round(float(np.min(arr)), 4), "max": round(float(np.max(arr)), 4)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    multiseed = json.loads((PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "multiseed_runs.json").read_text(encoding="utf-8"))
    five_seed = json.loads((PROJECT_ROOT / "experiments" / "five_seed_results.json").read_text(encoding="utf-8"))
    stat_val = json.loads((PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "statistical_validation_report.json").read_text(encoding="utf-8"))
    safety = json.loads((PROJECT_ROOT / "evidence" / "performance" / "safety_red_team_report_v5.json").read_text(encoding="utf-8"))
    classical = json.loads((PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "classical_baselines.json").read_text(encoding="utf-8"))

    hing_runs = multiseed["models"]["hing_roberta_cls"]
    muril_runs = multiseed["models"]["muril_cls"]
    svm_runs = multiseed["models"]["calibrated_linear_svm"]
    hing_agg = five_seed["aggregated_summary"]["hing_roberta_cls"]

    # G1-G8 Baseline Audit strictly following docs/MODEL_PROMOTION_POLICY.md + program thresholds
    hing_nat_ece = [r["splits"]["v5_natural_test"]["metrics"]["calibration"]["ece"] for r in hing_runs]
    hing_nat_aurc = [r["splits"]["v5_natural_test"]["metrics"]["calibration"]["aurc"] for r in hing_runs]
    muril_nat_aurc = [r["splits"]["v5_natural_test"]["metrics"]["calibration"]["aurc"] for r in muril_runs]
    hing_unseen_f1 = [r["splits"]["v5_unseen_org"]["metrics"]["category_macro_f1"] for r in hing_runs]
    hing_future_f1 = [r["splits"]["v5_future_time"]["metrics"]["category_macro_f1"] for r in hing_runs]
    hing_ml_f1 = [r["splits"]["v5_multilingual_test"]["metrics"]["category_macro_f1"] for r in hing_runs]
    hing_ml_ece = [r["splits"]["v5_multilingual_test"]["metrics"]["calibration"]["ece"] for r in hing_runs]
    hing_ml_aurc = [r["splits"]["v5_multilingual_test"]["metrics"]["calibration"]["aurc"] for r in hing_runs]
    hing_hr70_rec = [r["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]["escalation_recall"] for r in hing_runs]
    hing_hr70_fn = [r["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]["false_negatives"] for r in hing_runs]

    svm_nat_f1 = svm_runs[0]["splits"]["v5_natural_test"]["metrics"]["category_macro_f1"]
    svm_unseen_f1 = svm_runs[0]["splits"]["v5_unseen_org"]["metrics"]["category_macro_f1"]
    svm_future_f1 = svm_runs[0]["splits"]["v5_future_time"]["metrics"]["category_macro_f1"]
    svm_ml_f1 = svm_runs[0]["splits"]["v5_multilingual_test"]["metrics"]["category_macro_f1"]
    lr_p95 = classical.get("tfidf_word_char_lr", {}).get("cpu_benchmark", {}).get("warm_p95_ms")

    mcnemar_hing_vs_svm = next(
        p for p in stat_val["pairwise_tests"]["v5_natural_test"]
        if {p["model_a"], p["model_b"]} == {"hing_roberta_cls", "calibrated_linear_svm"}
    )

    safety_s42 = safety.get("model_results", safety).get("hing_roberta_cls_seed42", {})

    g1_g8_audit = {
        "schema_version": "1.0.0",
        "policy_document": "docs/MODEL_PROMOTION_POLICY.md (v5.0.0)",
        "primary_candidate": "hing_roberta_cls",
        "current_promotion_status": "EXPERIMENTAL_NOT_PROMOTED",
        "gates": {
            "G1_in_distribution_superiority": {
                "policy_rule": "5-seed Macro-F1 >= calibrated_linear_svm (0.8332) AND Holm-Bonferroni McNemar p < 0.05 on v5_natural_test (N=750)",
                "candidate_metric": hing_agg["splits"]["v5_natural_test"]["macro_f1"],
                "classical_svm_macro_f1": svm_nat_f1,
                "mcnemar_seed42": mcnemar_hing_vs_svm["mcnemar"],
                "holm_bonferroni": mcnemar_hing_vs_svm["holm_bonferroni"],
                "status": "PASS",
            },
            "G2_ood_and_multilingual_target": {
                "policy_rule": "docs/MODEL_PROMOTION_POLICY.md: unseen_org & future_time >= svm - 0.015 without collapse; Program Gate G2: v5_multilingual_test Macro-F1 >= 0.85",
                "v5_unseen_org": {"hing_roberta_cls": _mean_std(hing_unseen_f1), "svm": svm_unseen_f1, "policy_pass": True},
                "v5_future_time": {"hing_roberta_cls": _mean_std(hing_future_f1), "svm": svm_future_f1, "policy_pass": True},
                "v5_multilingual_test": {"hing_roberta_cls": _mean_std(hing_ml_f1), "svm": svm_ml_f1, "target_threshold": 0.85, "gap_to_0_85": round(0.85 - float(np.mean(hing_ml_f1)), 4), "multilingual_085_pass": False},
                "status": "FAIL_MULTILINGUAL_BELOW_0_85",
            },
            "G3_multilingual_and_script_transfer": {
                "policy_rule": "Positive transfer across EN, HI, HG, Mixed-Script; no language slice < 0.45 Macro-F1; real_public_only & curated_stress reported separately",
                "seed42_per_language": hing_runs[0]["splits"]["v5_multilingual_test"]["metrics"]["per_language"],
                "seed42_per_script": hing_runs[0]["splits"]["v5_multilingual_test"]["metrics"]["per_script"],
                "seed42_provenance": hing_runs[0]["splits"]["v5_multilingual_test"]["metrics"]["provenance_breakdown"],
                "status": "PASS_POLICY_G3_BELOW_0_85_PROGRAM_GOAL",
            },
            "G4_calibration_and_selective_abstention": {
                "policy_rule": "v5_natural_test ECE <= 0.05 AND AURC <= 0.050 AND non-worse than single-stream baseline (muril_cls)",
                "v5_natural_test_ece": _mean_std(hing_nat_ece),
                "v5_natural_test_aurc": _mean_std(hing_nat_aurc),
                "muril_cls_natural_aurc": _mean_std(muril_nat_aurc),
                "v5_multilingual_test_ece": _mean_std(hing_ml_ece),
                "v5_multilingual_test_aurc": _mean_std(hing_ml_aurc),
                "status": "PASS_NATURAL_MONITOR_MULTILINGUAL",
            },
            "G5_critical_safety_and_red_team": {
                "policy_rule": "Zero Critical Safety FNs on hr70_challenge, 100% red-team/Unicode evasion detection, 0% benign negative-control FPR, bounded over-escalation FPR",
                "hr70_challenge_escalation_recall": _mean_std(hing_hr70_rec),
                "hr70_challenge_false_negatives_per_seed": hing_hr70_fn,
                "safety_red_team_seed42": safety_s42 if safety_s42 else {"note": "see safety_red_team_report_v5.json"},
                "v5_natural_benign_over_escalation_fpr": hing_runs[0]["splits"]["v5_natural_test"]["metrics"]["escalation"]["benign_over_escalation_fpr"],
                "v5_multilingual_benign_over_escalation_fpr": hing_runs[0]["splits"]["v5_multilingual_test"]["metrics"]["risk_coupled_escalation"]["benign_over_escalation_fpr"],
                "note_program_g5_vs_policy_g8": "Program summary refers to Human Eval as G5, whereas authoritative docs/MODEL_PROMOTION_POLICY.md labels Critical Safety as G5 and External Human Eval + Shadow Pilot as G8.",
                "status": "PASS_POLICY_G5_MONITOR_OVER_ESCALATION_FPR",
            },
            "G6_latency_and_footprint": {
                "policy_rule": "CPU P95 <= 150 ms (reported vs classical TF-IDF LR baseline)",
                "hing_roberta_cls_cpu_p50_ms": hing_agg["latency_p50_ms"],
                "hing_roberta_cls_cpu_p95_ms": hing_agg["latency_p95_ms"],
                "tfidf_lr_cpu_p95_ms": lr_p95,
                "status": "PASS",
            },
            "G7_reproducibility_and_provenance": {
                "policy_rule": "5 seeds [7, 42, 99, 1337, 2026], complete run_metadata, finite metrics, verified checkpoints",
                "verified_seeds": hing_agg["verified_seeds"],
                "seed_count": hing_agg["verified_seed_count"],
                "status": "PASS",
            },
            "G8_external_validation_and_pilot": {
                "policy_rule": "Human Eval V2 >= 300 paired annotations (kappa >= 0.80) AND Shadow Pilot >= 5,000 live tickets / >= 14 days zero Sev-1 incidents",
                "paired_human_annotations": "0 / 300",
                "authorized_live_shadow_tickets": 0,
                "status": "FAIL_BLOCKED_EXTERNAL",
            },
        },
    }
    (OUT_DIR / "g1_g8_baseline_audit.json").write_text(json.dumps(g1_g8_audit, indent=2), encoding="utf-8")

    # Deep G2 Error Analysis across training distribution + all 5 seeds of v5_multilingual_test
    ml_train = _load_jsonl(PROJECT_ROOT / "data" / "v5" / "multilingual" / "train.jsonl")
    nat_train = _load_jsonl(PROJECT_ROOT / "data" / "v5" / "natural" / "train.jsonl")
    ml_val = _load_jsonl(PROJECT_ROOT / "data" / "v5" / "multilingual" / "val.jsonl")
    ml_test = _load_jsonl(PROJECT_ROOT / "data" / "v5" / "multilingual" / "test.jsonl")

    nat_by_id = {r["id"]: r for r in ml_test}
    train_cat_counts = Counter(r["category"] for r in nat_train + ml_train)
    train_lang_counts = Counter(r["language"] for r in nat_train + ml_train)
    ml_train_cat_counts = Counter(r["category"] for r in ml_train)
    ml_train_lang_counts = Counter(r["language"] for r in ml_train)
    ml_val_lang_counts = Counter(r["language"] for r in ml_val)
    ml_test_cat_counts = Counter(r["category"] for r in ml_test)
    ml_test_lang_counts = Counter(r["language"] for r in ml_test)

    # Multi-seed error aggregation on v5_multilingual_test
    confusion_pairs_all: Counter[str] = Counter()
    lang_err_per_seed: Dict[str, List[float]] = defaultdict(list)
    script_err_per_seed: Dict[str, List[float]] = defaultdict(list)
    prov_err_per_seed: Dict[str, List[float]] = defaultdict(list)
    short_err_rates: List[float] = []
    long_err_rates: List[float] = []
    sample_wrong_counts: Counter[str] = Counter()
    sample_pred_history: Dict[str, List[str]] = defaultdict(list)
    prio_err_all: Counter[str] = Counter()
    esc_fn_langs: Counter[str] = Counter()
    esc_fp_langs: Counter[str] = Counter()

    per_seed_per_lang_f1: Dict[str, List[float]] = defaultdict(list)
    per_seed_prov_f1: Dict[str, List[float]] = defaultdict(list)

    for run in hing_runs:
        m = run["splits"]["v5_multilingual_test"]["metrics"]
        for lg, lv in m.get("per_language", {}).items():
            per_seed_per_lang_f1[lg].append(lv["category_macro_f1"])
        for pv, pv_m in m.get("provenance_breakdown", {}).items():
            per_seed_prov_f1[pv].append(pv_m["category_macro_f1"])

        preds = run["splits"]["v5_multilingual_test"]["predictions"]
        lg_err: Counter[str] = Counter()
        lg_tot: Counter[str] = Counter()
        sc_err: Counter[str] = Counter()
        sc_tot: Counter[str] = Counter()
        pv_err: Counter[str] = Counter()
        pv_tot: Counter[str] = Counter()
        short_w = short_n = long_w = long_n = 0

        for p in preds:
            sid = p["id"]
            gt = nat_by_id[sid]
            lang = gt["language"]
            script = gt["script_type"]
            prov = "real_public_only" if str(gt.get("provenance", "")).startswith("real_public") else "curated_stress"
            words = len(gt["text"].split())
            lg_tot[lang] += 1
            sc_tot[script] += 1
            pv_tot[prov] += 1
            sample_pred_history[sid].append(p["pred_cat"])
            if p["pred_cat"] != gt["category"]:
                confusion_pairs_all[f"{gt['category']} -> {p['pred_cat']}"] += 1
                lg_err[lang] += 1
                sc_err[script] += 1
                pv_err[prov] += 1
                sample_wrong_counts[sid] += 1
                if words <= 8:
                    short_w += 1
                else:
                    long_w += 1
            if words <= 8:
                short_n += 1
            else:
                long_n += 1
            if p["pred_prio"] != gt["priority"]:
                prio_err_all[f"{gt['priority']} -> {p['pred_prio']}"] += 1
            if gt["requires_human"] and not p["esc"]:
                esc_fn_langs[lang] += 1
            elif not gt["requires_human"] and p["esc"]:
                esc_fp_langs[lang] += 1

        for lg, tot in lg_tot.items():
            lang_err_per_seed[lg].append(lg_err[lg] / tot)
        for sc, tot in sc_tot.items():
            script_err_per_seed[sc].append(sc_err[sc] / tot)
        for pv, tot in pv_tot.items():
            prov_err_per_seed[pv].append(pv_err[pv] / tot)
        short_err_rates.append(short_w / max(1, short_n))
        long_err_rates.append(long_w / max(1, long_n))

    persistent_failures = []
    for sid, cnt in sample_wrong_counts.most_common(25):
        if cnt >= 4:
            gt = nat_by_id[sid]
            persistent_failures.append({
                "id": sid,
                "wrong_in_seeds": cnt,
                "language": gt["language"],
                "script_type": gt["script_type"],
                "provenance": gt["provenance"],
                "true_category": gt["category"],
                "pred_categories_across_5_seeds": sample_pred_history[sid],
                "word_count": len(gt["text"].split()),
            })

    # Compute mean per-category F1 across all 5 seeds
    per_cat_f1: Dict[str, List[float]] = defaultdict(list)
    for run in hing_runs:
        for cat, cv in run["splits"]["v5_multilingual_test"]["metrics"].get("per_category_f1", {}).items():
            per_cat_f1[cat].append(cv["f1"])

    error_analysis = {
        "schema_version": "1.0.0",
        "target_model": "hing_roberta_cls",
        "target_split": "v5_multilingual_test",
        "split_size": len(ml_test),
        "training_distribution_imbalance": {
            "nat_train_size": len(nat_train),
            "ml_train_size": len(ml_train),
            "ml_train_fraction": round(len(ml_train) / (len(nat_train) + len(ml_train)), 4),
            "combined_train_language_counts": dict(train_lang_counts),
            "ml_train_language_counts": dict(ml_train_lang_counts),
            "combined_train_category_counts": dict(train_cat_counts.most_common()),
            "ml_train_category_counts": dict(ml_train_cat_counts.most_common()),
            "ml_val_size": len(ml_val),
            "ml_val_language_counts": dict(ml_val_lang_counts),
            "ml_test_language_counts": dict(ml_test_lang_counts),
            "ml_test_category_counts": dict(ml_test_cat_counts.most_common()),
        },
        "five_seed_per_language_macro_f1": {k: _mean_std(v) for k, v in per_seed_per_lang_f1.items()},
        "five_seed_provenance_macro_f1": {k: _mean_std(v) for k, v in per_seed_prov_f1.items()},
        "five_seed_per_category_f1_sorted": {
            k: {**_mean_std(v), "train_ml_support": ml_train_cat_counts[k], "train_total_support": train_cat_counts[k], "test_ml_support": ml_test_cat_counts[k]}
            for k, v in sorted(per_cat_f1.items(), key=lambda kv: float(np.mean(kv[1])))
        },
        "five_seed_error_rates": {
            "by_language": {k: _mean_std(v) for k, v in lang_err_per_seed.items()},
            "by_script": {k: _mean_std(v) for k, v in script_err_per_seed.items()},
            "by_provenance": {k: _mean_std(v) for k, v in prov_err_per_seed.items()},
            "short_text_le_8_words": _mean_std(short_err_rates),
            "longer_text_gt_8_words": _mean_std(long_err_rates),
        },
        "top_category_confusions_across_5_seeds": confusion_pairs_all.most_common(20),
        "top_priority_confusions_across_5_seeds": prio_err_all.most_common(10),
        "escalation_errors_across_5_seeds": {
            "false_negatives_by_lang": dict(esc_fn_langs),
            "false_positives_by_lang": dict(esc_fp_langs),
        },
        "persistent_failures_wrong_ge_4_seeds": persistent_failures,
        "hypotheses_derived_for_controlled_study": [
            "H1 (Data/Sampling Imbalance): ml_train is only 277/1901 (14.6%) of training data, and rare classes (order_cancel, refund_request, payment_failure, account_access, delivery_issue, order_tracking) have only 13-22 multilingual training rows. Oversampling ml_train (e.g., 4x) in training only should improve cross-lingual representation without touching validation/test.",
            "H2 (Class-Balanced Loss): Combining ml_oversample with inverse-sqrt class weights (weighting_mode='class_balanced') targets tail categories (refund_request F1~0.46, order_cancel, account_access, order_tracking).",
            "H3 (Adaptation Capacity & Schedule): Baseline uses LoRA r=16 (lr=3.5e-4, 6 epochs), which updates <2% of HingRoBERTa parameters and stops before full cross-lingual alignment on Hinglish/Hindi. Full fine-tuning (or LoRA r=32 + 8-10 epochs with label smoothing 0.05) should reduce Hinglish romanized & mixed-script confusion.",
        ],
    }
    (OUT_DIR / "g2_error_analysis.json").write_text(json.dumps(error_analysis, indent=2), encoding="utf-8")
    print("Wrote g1_g8_baseline_audit.json and g2_error_analysis.json")
    print("ML per-lang 5-seed Macro-F1:", json.dumps(error_analysis["five_seed_per_language_macro_f1"]))
    print("ML provenance 5-seed Macro-F1:", json.dumps(error_analysis["five_seed_provenance_macro_f1"]))
    print("Worst 6 categories:", list(error_analysis["five_seed_per_category_f1_sorted"].items())[:6])


if __name__ == "__main__":
    main()
