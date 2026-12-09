"""Post-execution statistical rigor analyzer for Dataset V5 & V4 experiment artifacts.

Computes:
  - 5-seed mean/std/range aggregations across natural, unseen-org, future-time,
    multilingual, V4, and challenge suites
  - Planned pairwise exact McNemar tests + Holm-Bonferroni correction (alpha=0.05)
  - Group-aware paired bootstrap 95% CIs (B=2000) & Cohen's h effect sizes
  - Shift-degradation analysis (standard test -> unseen org / future time)
  - Calibration + risk-coverage AURC comparisons
  - Empirical qualitative disagreement / residual error analysis
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score

from nexus.research_runner import collect_run_metadata, load_jsonl
from nexus.statistical_validation import (
    cohens_h,
    exact_mcnemar,
    group_aware_paired_bootstrap,
    holm_bonferroni,
    wilson_ci,
)

ROOT = Path(__file__).resolve().parents[1]


def _extract_preds_map(preds_list: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {p["id"]: p for p in preds_list}


def _safe_split_metric(entry: Dict[str, Any], split_name: str, key: str, default: Any = None) -> Any:
    return entry.get("splits", {}).get(split_name, {}).get("metrics", {}).get(key, default)


def run_statistical_synthesis(research_dir: Path = ROOT / "experiments/artifacts/research_v5") -> Dict[str, Any]:
    classical_raw = json.loads((research_dir / "classical_baselines.json").read_text(encoding="utf-8"))
    neural_raw = json.loads((research_dir / "model_ladder_neural.json").read_text(encoding="utf-8"))
    multiseed = json.loads((research_dir / "multiseed_runs.json").read_text(encoding="utf-8"))
    ablations_p = research_dir / "ablations_and_curves.json"
    ablations = json.loads(ablations_p.read_text(encoding="utf-8")) if ablations_p.exists() else {}
    qwen_p = research_dir / "qwen_hybrid_v5.json"
    qwen = json.loads(qwen_p.read_text(encoding="utf-8")) if qwen_p.exists() else None
    idx_p = research_dir / "research_index.json"
    research_index = json.loads(idx_p.read_text(encoding="utf-8")) if idx_p.exists() else {}

    classical = {k: v for k, v in classical_raw.items() if isinstance(v, dict) and "splits" in v}
    neural = {k: v for k, v in neural_raw.items() if isinstance(v, dict) and "splits" in v}

    best_bb = multiseed["best_backbone"]
    best_single_key = f"{best_bb}_cls"
    best_dual_key = f"dual_stream_gated_{best_bb}"
    best_concat_key = f"dual_stream_concat_{best_bb}"

    # 1. Multi-seed mean +/- std aggregation
    multiseed_summary: Dict[str, Any] = {}
    for mkey, runs in multiseed.get("models", {}).items():
        if not runs:
            continue
        is_stochastic = all(r.get("is_stochastic_baseline", True) for r in runs)
        sp_stats: Dict[str, Any] = {"is_stochastic": is_stochastic}
        first_splits = runs[0].get("splits", {})
        for sp_name in first_splits:
            accs = [r["splits"][sp_name]["metrics"]["category_accuracy"] for r in runs if sp_name in r.get("splits", {})]
            cf1s = [r["splits"][sp_name]["metrics"]["category_macro_f1"] for r in runs if sp_name in r.get("splits", {})]
            wf1s = [
                float(r["splits"][sp_name]["metrics"]["category_weighted_f1"])
                for r in runs
                if sp_name in r.get("splits", {}) and isinstance(r["splits"][sp_name]["metrics"].get("category_weighted_f1"), (int, float))
            ]
            pf1s = [r["splits"][sp_name]["metrics"]["priority_macro_f1"] for r in runs if sp_name in r.get("splits", {})]
            eces = [r["splits"][sp_name]["metrics"]["calibration"]["ece"] for r in runs if sp_name in r.get("splits", {})]
            aurcs = [r["splits"][sp_name]["metrics"]["calibration"]["aurc"] for r in runs if sp_name in r.get("splits", {})]
            def _collect_nested(section: str, subkey: str) -> List[float]:
                vals: List[float] = []
                for r in runs:
                    m = (r.get("splits") or {}).get(sp_name, {}).get("metrics", {})
                    v = ((m.get(section) or {}).get(subkey) or {}).get("category_macro_f1")
                    if isinstance(v, (int, float)):
                        vals.append(float(v))
                return vals

            hr_recs: List[float] = [
                float(r["splits"][sp_name]["metrics"]["high_risk_recall"])
                for r in runs
                if sp_name in r.get("splits", {}) and isinstance(r["splits"][sp_name]["metrics"].get("high_risk_recall"), (int, float))
            ]
            rp_f1s = _collect_nested("provenance_breakdown", "real_public_only")
            cs_f1s = _collect_nested("provenance_breakdown", "curated_stress")
            hi_f1s = _collect_nested("per_language", "hindi")
            hg_f1s = _collect_nested("per_language", "hinglish")
            sp_stats[sp_name] = {
                "n_seeds": len(accs),
                "acc_mean": round(float(np.mean(accs)), 4),
                "acc_std": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 4),
                "cat_f1_mean": round(float(np.mean(cf1s)), 4),
                "cat_f1_std": round(float(np.std(cf1s, ddof=1)) if len(cf1s) > 1 else 0.0, 4),
                "cat_f1_min": round(float(np.min(cf1s)), 4),
                "cat_f1_max": round(float(np.max(cf1s)), 4),
                "cat_wf1_mean": round(float(np.mean(wf1s)), 4) if wf1s else None,
                "cat_wf1_std": round(float(np.std(wf1s, ddof=1)) if len(wf1s) > 1 else 0.0, 4) if wf1s else None,
                "prio_f1_mean": round(float(np.mean(pf1s)), 4),
                "prio_f1_std": round(float(np.std(pf1s, ddof=1)) if len(pf1s) > 1 else 0.0, 4),
                "ece_mean": round(float(np.mean(eces)), 4),
                "ece_std": round(float(np.std(eces, ddof=1)) if len(eces) > 1 else 0.0, 4),
                "aurc_mean": round(float(np.mean(aurcs)), 4),
                "aurc_std": round(float(np.std(aurcs, ddof=1)) if len(aurcs) > 1 else 0.0, 4),
                "high_risk_recall_mean": round(float(np.mean(hr_recs)), 4) if hr_recs else None,
                "high_risk_recall_std": round(float(np.std(hr_recs, ddof=1)) if len(hr_recs) > 1 else 0.0, 4) if hr_recs else None,
                "real_public_cat_f1_mean": round(float(np.mean(rp_f1s)), 4) if rp_f1s else None,
                "real_public_cat_f1_std": round(float(np.std(rp_f1s, ddof=1)) if len(rp_f1s) > 1 else 0.0, 4) if rp_f1s else None,
                "curated_stress_cat_f1_mean": round(float(np.mean(cs_f1s)), 4) if cs_f1s else None,
                "curated_stress_cat_f1_std": round(float(np.std(cs_f1s, ddof=1)) if len(cs_f1s) > 1 else 0.0, 4) if cs_f1s else None,
                "hindi_cat_f1_mean": round(float(np.mean(hi_f1s)), 4) if hi_f1s else None,
                "hinglish_cat_f1_mean": round(float(np.mean(hg_f1s)), 4) if hg_f1s else None,
            }
        multiseed_summary[mkey] = sp_stats

    # 2. Pairwise Hypothesis Testing (McNemar + Holm-Bonferroni + Paired Group Bootstrap) on seed 42
    split_files = {
        "v5_natural_test": load_jsonl(ROOT / "data/v5/natural/test.jsonl"),
        "v5_unseen_org": load_jsonl(ROOT / "data/v5/natural/test_unseen_org.jsonl"),
        "v5_future_time": load_jsonl(ROOT / "data/v5/natural/test_future_time.jsonl"),
        "v5_multilingual_test": load_jsonl(ROOT / "data/v5/multilingual/test.jsonl"),
        "v4_test": load_jsonl(ROOT / "data/v4/test.jsonl"),
    }

    all_models_s42: Dict[str, Any] = {}
    all_models_s42.update(classical)
    all_models_s42.update(neural)
    if qwen and "splits" in qwen:
        all_models_s42["qwen25_05b_hybrid_v2"] = qwen

    cand_pairs: List[Tuple[str, str]] = [
        (best_dual_key, "calibrated_linear_svm"),
        (best_dual_key, "tfidf_word_char_lr"),
        (best_dual_key, "tfidf_char_lr"),
        (best_dual_key, best_single_key),
        (best_single_key, "calibrated_linear_svm"),
        (best_dual_key, "mbert_cls"),
        (best_dual_key, "xlmr_cls"),
        (best_dual_key, "muril_cls"),
        (best_dual_key, "hing_roberta_cls"),
        (best_dual_key, "indicbert_v2_cls"),
        (best_concat_key, best_dual_key),
        (best_concat_key, best_single_key),
        (best_concat_key, "hing_roberta_cls"),
        (best_concat_key, "calibrated_linear_svm"),
        (best_concat_key, "tfidf_char_lr"),
        ("hing_roberta_cls", "calibrated_linear_svm"),
        ("char_cnn_script_only", "tfidf_word_char_lr"),
    ]
    if "qwen25_05b_hybrid_v2" in all_models_s42:
        cand_pairs.append((best_dual_key, "qwen25_05b_hybrid_v2"))

    seen_pairs = set()
    planned_pairs: List[Tuple[str, str]] = []
    for a_k, b_k in cand_pairs:
        if a_k != b_k and (a_k, b_k) not in seen_pairs and a_k in all_models_s42 and b_k in all_models_s42:
            seen_pairs.add((a_k, b_k))
            planned_pairs.append((a_k, b_k))

    def _run_paired_suite(
        rows: List[Dict[str, Any]],
        split_lookup_name: str,
    ) -> List[Dict[str, Any]]:
        yt = [r["category"] for r in rows]
        grps = [r.get("group_id", r["id"]) for r in rows]
        raw_comparisons: List[Dict[str, Any]] = []
        raw_pvals: List[float] = []
        for m_a, m_b in planned_pairs:
            sp_a = all_models_s42.get(m_a, {}).get("splits", {}).get(split_lookup_name)
            sp_b = all_models_s42.get(m_b, {}).get("splits", {}).get(split_lookup_name)
            if not sp_a or not sp_b:
                continue
            map_a = _extract_preds_map(sp_a["predictions"])
            map_b = _extract_preds_map(sp_b["predictions"])
            if not all(r["id"] in map_a and r["id"] in map_b for r in rows):
                continue
            pa = [map_a[r["id"]]["pred_cat"] for r in rows]
            pb = [map_b[r["id"]]["pred_cat"] for r in rows]
            ca = [int(a == t) for a, t in zip(pa, yt)]
            cb = [int(b == t) for b, t in zip(pb, yt)]
            mc = exact_mcnemar(ca, cb)
            boot = group_aware_paired_bootstrap(yt, pa, pb, groups=grps, labels=sorted(set(yt)), n_boot=2000, seed=42)
            raw_pvals.append(float(mc["p_value"]))
            raw_comparisons.append({
                "model_a": m_a,
                "model_b": m_b,
                "n": len(rows),
                "mcnemar": mc,
                "bootstrap": boot,
                "cohens_h": cohens_h(float(np.mean(ca)), float(np.mean(cb))),
            })
        hb = holm_bonferroni(raw_pvals, alpha=0.05)
        for comp, hb_res in zip(raw_comparisons, hb):
            comp["holm_bonferroni"] = hb_res
        return raw_comparisons

    pairwise_tests: Dict[str, Any] = {}
    for sp_name, rows in split_files.items():
        if rows:
            pairwise_tests[sp_name] = _run_paired_suite(rows, sp_name)

    # Disaggregated multilingual provenance & script significance slices
    ml_rows_all = split_files["v5_multilingual_test"]
    multilingual_subgroup_tests: Dict[str, Any] = {}
    if ml_rows_all:
        subgroups = {
            "real_public_only": [r for r in ml_rows_all if str(r.get("provenance", "")).startswith("real_public_")],
            "curated_stress_only": [r for r in ml_rows_all if "curated" in str(r.get("provenance", ""))],
            "hindi": [r for r in ml_rows_all if r.get("language") == "hindi"],
            "hinglish": [r for r in ml_rows_all if r.get("language") == "hinglish"],
            "devanagari": [r for r in ml_rows_all if r.get("script_type") == "devanagari"],
            "mixed_script": [r for r in ml_rows_all if r.get("script_type") == "mixed_script"],
        }
        for sg_name, sg_rows in subgroups.items():
            if len(sg_rows) >= 10:
                multilingual_subgroup_tests[sg_name] = _run_paired_suite(sg_rows, "v5_multilingual_test")

    # 3. Unified Model Comparison Ladder Table
    ladder_summary: Dict[str, Any] = {}
    for mkey, entry in all_models_s42.items():
        cb = entry.get("cpu_benchmark") or {}
        nat_m = _safe_split_metric(entry, "v5_natural_test", "calibration", {})
        nat_esc = _safe_split_metric(entry, "v5_natural_test", "escalation", {})
        ml_split = entry.get("splits", {}).get("v5_multilingual_test", {})
        ml_m = ml_split.get("metrics", {})
        ml_prov = ml_m.get("provenance_breakdown", {})
        if not ml_prov and ml_rows_all and ml_split.get("predictions"):
            pred_map = _extract_preds_map(ml_split["predictions"])
            prov_out: Dict[str, Any] = {}
            for pname, ppred in (
                ("real_public_only", lambda r: str(r.get("provenance", "")).startswith("real_public_")),
                ("curated_stress", lambda r: "curated" in str(r.get("provenance", ""))),
            ):
                sub_rows = [r for r in ml_rows_all if ppred(r) and r["id"] in pred_map]
                if sub_rows:
                    y_sub = [r["category"] for r in sub_rows]
                    p_sub = [pred_map[r["id"]]["pred_cat"] for r in sub_rows]
                    prov_out[pname] = {"n": len(sub_rows), "category_macro_f1": round(float(f1_score(y_sub, p_sub, average="macro", zero_division=0)), 4)}
            ml_prov = prov_out
        ml_lang = ml_m.get("per_language", {})
        ladder_summary[mkey] = {
            "status": entry.get("status", "COMPLETED"),
            "encoder_repo": entry.get("encoder_repo"),
            "hf_resolved_revision": entry.get("hf_resolved_revision"),
            "total_params": entry.get("total_params"),
            "trainable_params": entry.get("trainable_params"),
            "train_seconds": entry.get("train_seconds"),
            "peak_vram_mb": entry.get("peak_vram_mb"),
            "model_disk_mb": entry.get("model_disk_mb"),
            "cpu_p50_ms": cb.get("warm_p50_ms", entry.get("cpu_latency_p50_ms")),
            "cpu_p95_ms": cb.get("warm_p95_ms", entry.get("cpu_latency_p95_ms")),
            "v5_natural_macro_f1": _safe_split_metric(entry, "v5_natural_test", "category_macro_f1"),
            "v5_natural_macro_f1_ci95": _safe_split_metric(entry, "v5_natural_test", "category_macro_f1_ci95"),
            "v5_natural_acc": _safe_split_metric(entry, "v5_natural_test", "category_accuracy"),
            "v5_natural_prio_f1": _safe_split_metric(entry, "v5_natural_test", "priority_macro_f1"),
            "v5_natural_ece": nat_m.get("ece"),
            "v5_natural_brier": nat_m.get("brier"),
            "v5_natural_aurc": nat_m.get("aurc"),
            "v5_natural_high_risk_recall": _safe_split_metric(entry, "v5_natural_test", "high_risk_recall"),
            "v5_natural_critical_recall": _safe_split_metric(entry, "v5_natural_test", "critical_tier_recall"),
            "v5_natural_esc_recall": nat_esc.get("escalation_recall"),
            "v5_natural_esc_fpr": nat_esc.get("benign_over_escalation_fpr"),
            "v5_natural_risk_roc_auc": (_safe_split_metric(entry, "v5_natural_test", "risk_head_metrics", {}) or {}).get("risk_roc_auc"),
            "v5_unseen_org_macro_f1": _safe_split_metric(entry, "v5_unseen_org", "category_macro_f1"),
            "v5_future_time_macro_f1": _safe_split_metric(entry, "v5_future_time", "category_macro_f1"),
            "v5_multilingual_macro_f1": ml_m.get("category_macro_f1"),
            "v5_multilingual_macro_f1_ci95": ml_m.get("category_macro_f1_ci95"),
            "v5_ml_real_public_macro_f1": (ml_prov.get("real_public_only") or {}).get("category_macro_f1"),
            "v5_ml_curated_macro_f1": (ml_prov.get("curated_stress") or {}).get("category_macro_f1"),
            "v5_ml_hindi_macro_f1": (ml_lang.get("hindi") or {}).get("category_macro_f1"),
            "v5_ml_hinglish_macro_f1": (ml_lang.get("hinglish") or {}).get("category_macro_f1"),
            "v5_ml_ece": (ml_m.get("calibration") or {}).get("ece"),
            "v5_ml_aurc": (ml_m.get("calibration") or {}).get("aurc"),
            "v5_challenge_macro_f1": _safe_split_metric(entry, "v5_challenge", "category_macro_f1"),
            "v5_challenge_critical_recall": _safe_split_metric(entry, "v5_challenge", "critical_tier_recall"),
            "v5_challenge_esc_fpr": (_safe_split_metric(entry, "v5_challenge", "escalation", {}) or {}).get("benign_over_escalation_fpr"),
        }

    # 4. Ablation Matrix Summary
    ablation_summary: Dict[str, Any] = {}
    for sec in ("fusion", "component", "adaptation", "risk_head", "seq_len", "learning_curve"):
        sec_data = ablations.get(sec, {})
        if not sec_data:
            continue
        ablation_summary[sec] = {}
        for variant, ventry in sec_data.items():
            if sec == "learning_curve":
                svm_sp = ventry.get("calibrated_linear_svm") or {}
                dual_sp = ventry.get("dual_stream_gated") or {}
                ablation_summary[sec][variant] = {
                    "status": ventry.get("status", "COMPLETED" if svm_sp else "UNKNOWN"),
                    "skip_reason": ventry.get("skip_reason"),
                    "cv_folds_cat": ventry.get("cv_folds_cat"),
                    "cv_folds_prio": ventry.get("cv_folds_prio"),
                    "n_train": ventry.get("n_train"),
                    "svm_nat_f1": ((svm_sp.get("v5_natural_test") or {}).get("metrics") or {}).get("category_macro_f1"),
                    "svm_ml_f1": ((svm_sp.get("v5_multilingual_test") or {}).get("metrics") or {}).get("category_macro_f1"),
                    "dual_nat_f1": ((dual_sp.get("v5_natural_test") or {}).get("metrics") or {}).get("category_macro_f1"),
                    "dual_ml_f1": ((dual_sp.get("v5_multilingual_test") or {}).get("metrics") or {}).get("category_macro_f1"),
                }
            elif isinstance(ventry, dict):
                ablation_summary[sec][variant] = {
                    "status": ventry.get("status"),
                    "v5_natural_macro_f1": _safe_split_metric(ventry, "v5_natural_test", "category_macro_f1"),
                    "v5_multilingual_macro_f1": _safe_split_metric(ventry, "v5_multilingual_test", "category_macro_f1"),
                    "v5_unseen_org_macro_f1": _safe_split_metric(ventry, "v5_unseen_org", "category_macro_f1"),
                    "v5_future_time_macro_f1": _safe_split_metric(ventry, "v5_future_time", "category_macro_f1"),
                    "v5_natural_ece": (_safe_split_metric(ventry, "v5_natural_test", "calibration", {}) or {}).get("ece"),
                    "v5_natural_aurc": (_safe_split_metric(ventry, "v5_natural_test", "calibration", {}) or {}).get("aurc"),
                    "v5_ml_ece": (_safe_split_metric(ventry, "v5_multilingual_test", "calibration", {}) or {}).get("ece"),
                    "cpu_p95_ms": (ventry.get("cpu_benchmark") or {}).get("warm_p95_ms"),
                }

    # 5. Empirical Research Contribution Q&A (Part 3.4 — strict evidence-only assessment)
    comp_ab = ablation_summary.get("component", {})
    fus_ab = ablation_summary.get("fusion", {})
    dual_row = ladder_summary.get(best_dual_key, {})
    single_row = ladder_summary.get(best_single_key, {})
    svm_row = ladder_summary.get("calibrated_linear_svm", {})
    lr_wc_row = ladder_summary.get("tfidf_word_char_lr", {})

    def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
        return round(a - b, 4) if (a is not None and b is not None) else None

    research_questions = {
        "best_backbone": best_bb,
        "q1_char_stream_value": {
            "evidence": {
                "encoder_char_ml_f1": (comp_ab.get("encoder_char") or {}).get("v5_multilingual_macro_f1"),
                "encoder_only_ml_f1": (comp_ab.get("encoder_only") or {}).get("v5_multilingual_macro_f1"),
                "char_only_ml_f1": (comp_ab.get("char_only") or {}).get("v5_multilingual_macro_f1"),
                "char_only_nat_f1": (comp_ab.get("char_only") or {}).get("v5_natural_macro_f1"),
                "delta_ml_f1_char_minus_enc_only": _delta(
                    (comp_ab.get("encoder_char") or {}).get("v5_multilingual_macro_f1"),
                    (comp_ab.get("encoder_only") or {}).get("v5_multilingual_macro_f1"),
                ),
                "delta_nat_f1_char_minus_enc_only": _delta(
                    (comp_ab.get("encoder_char") or {}).get("v5_natural_macro_f1"),
                    (comp_ab.get("encoder_only") or {}).get("v5_natural_macro_f1"),
                ),
            }
        },
        "q2_explicit_script_value": {
            "evidence": {
                "encoder_script_ml_f1": (comp_ab.get("encoder_script") or {}).get("v5_multilingual_macro_f1"),
                "script_only_ml_f1": (comp_ab.get("script_only") or {}).get("v5_multilingual_macro_f1"),
                "script_only_nat_f1": (comp_ab.get("script_only") or {}).get("v5_natural_macro_f1"),
                "char_script_only_ml_f1": (comp_ab.get("char_script_only") or {}).get("v5_multilingual_macro_f1"),
                "full_ml_f1": (comp_ab.get("full") or {}).get("v5_multilingual_macro_f1"),
                "delta_ml_f1_script_minus_enc_only": _delta(
                    (comp_ab.get("encoder_script") or {}).get("v5_multilingual_macro_f1"),
                    (comp_ab.get("encoder_only") or {}).get("v5_multilingual_macro_f1"),
                ),
                "delta_ml_f1_full_minus_char": _delta(
                    (comp_ab.get("full") or {}).get("v5_multilingual_macro_f1"),
                    (comp_ab.get("encoder_char") or {}).get("v5_multilingual_macro_f1"),
                ),
            }
        },
        "q3_gated_vs_concat_fusion": {
            "evidence": {
                "gated_nat_f1": (fus_ab.get("gated") or {}).get("v5_natural_macro_f1"),
                "concat_nat_f1": (fus_ab.get("concat") or {}).get("v5_natural_macro_f1"),
                "gated_ml_f1": (fus_ab.get("gated") or {}).get("v5_multilingual_macro_f1"),
                "concat_ml_f1": (fus_ab.get("concat") or {}).get("v5_multilingual_macro_f1"),
                "attention_ml_f1": (fus_ab.get("attention") or {}).get("v5_multilingual_macro_f1"),
                "residual_ml_f1": (fus_ab.get("residual") or {}).get("v5_multilingual_macro_f1"),
                "concat_6ep_nat_f1": (ladder_summary.get(best_concat_key) or {}).get("v5_natural_macro_f1"),
                "concat_6ep_ml_f1": (ladder_summary.get(best_concat_key) or {}).get("v5_multilingual_macro_f1"),
                "concat_6ep_real_public_f1": (ladder_summary.get(best_concat_key) or {}).get("v5_ml_real_public_macro_f1"),
            }
        },
        "q4_vs_mbert_and_xlmr": {
            "dual_nat_f1": dual_row.get("v5_natural_macro_f1"),
            "dual_ml_f1": dual_row.get("v5_multilingual_macro_f1"),
            "mbert_nat_f1": (ladder_summary.get("mbert_cls") or {}).get("v5_natural_macro_f1"),
            "mbert_ml_f1": (ladder_summary.get("mbert_cls") or {}).get("v5_multilingual_macro_f1"),
            "xlmr_nat_f1": (ladder_summary.get("xlmr_cls") or {}).get("v5_natural_macro_f1"),
            "xlmr_ml_f1": (ladder_summary.get("xlmr_cls") or {}).get("v5_multilingual_macro_f1"),
            "pairwise_natural": [
                p for p in pairwise_tests.get("v5_natural_test", [])
                if p["model_a"] == best_dual_key and p["model_b"] in ("mbert_cls", "xlmr_cls", best_single_key, "calibrated_linear_svm")
            ],
            "pairwise_multilingual": [
                p for p in pairwise_tests.get("v5_multilingual_test", [])
                if p["model_a"] == best_dual_key and p["model_b"] in ("mbert_cls", "xlmr_cls", best_single_key, "calibrated_linear_svm")
            ],
        },
        "q5_unseen_org_generalization": {
            "dual_unseen_org_f1": dual_row.get("v5_unseen_org_macro_f1"),
            "single_unseen_org_f1": single_row.get("v5_unseen_org_macro_f1"),
            "svm_unseen_org_f1": svm_row.get("v5_unseen_org_macro_f1"),
            "lr_wc_unseen_org_f1": lr_wc_row.get("v5_unseen_org_macro_f1"),
        },
        "q6_cross_language_consistency": {
            "dual_en_nat_f1": dual_row.get("v5_natural_macro_f1"),
            "dual_ml_f1": dual_row.get("v5_multilingual_macro_f1"),
            "dual_real_public_ml_f1": dual_row.get("v5_ml_real_public_macro_f1"),
            "dual_curated_ml_f1": dual_row.get("v5_ml_curated_macro_f1"),
            "dual_hindi_f1": dual_row.get("v5_ml_hindi_macro_f1"),
            "dual_hinglish_f1": dual_row.get("v5_ml_hinglish_macro_f1"),
        },
        "q7_latency_vs_accuracy_tradeoff": {
            "dual_cpu_p95_ms": dual_row.get("cpu_p95_ms"),
            "lr_wc_cpu_p95_ms": lr_wc_row.get("cpu_p95_ms"),
            "svm_cpu_p95_ms": svm_row.get("cpu_p95_ms"),
            "speedup_ratio_lr_wc": (
                round(float(dual_row["cpu_p95_ms"]) / max(0.01, float(lr_wc_row["cpu_p95_ms"])), 1)
                if (dual_row.get("cpu_p95_ms") and lr_wc_row.get("cpu_p95_ms")) else None
            ),
        },
        "q8_calibration_and_safety_value": {
            "dual_nat_ece": dual_row.get("v5_natural_ece"),
            "single_nat_ece": single_row.get("v5_natural_ece"),
            "lr_wc_nat_ece": lr_wc_row.get("v5_natural_ece"),
            "dual_nat_aurc": dual_row.get("v5_natural_aurc"),
            "single_nat_aurc": single_row.get("v5_natural_aurc"),
            "lr_wc_nat_aurc": lr_wc_row.get("v5_natural_aurc"),
            "dual_nat_esc_fpr": dual_row.get("v5_natural_esc_fpr"),
            "lr_wc_nat_esc_fpr": lr_wc_row.get("v5_natural_esc_fpr"),
            "dual_nat_risk_roc_auc": dual_row.get("v5_natural_risk_roc_auc"),
        },
    }

    # Keep concise per-class support / Wilson sanity metrics on best dual vs SVM
    # 6. Real Error Analysis & Disagreement Case Audit (Neural Dual-Stream vs Calibrated Linear SVM)
    error_analysis: Dict[str, Any] = {}
    for sp_name in ("v5_natural_test", "v5_multilingual_test"):
        rows = split_files[sp_name]
        sp_dual = all_models_s42.get(best_dual_key, {}).get("splits", {}).get(sp_name)
        sp_svm = all_models_s42.get("calibrated_linear_svm", {}).get("splits", {}).get(sp_name)
        if not sp_dual or not sp_svm or not rows:
            continue
        map_d = _extract_preds_map(sp_dual["predictions"])
        map_s = _extract_preds_map(sp_svm["predictions"])
        dual_wins: List[Dict[str, Any]] = []
        svm_wins: List[Dict[str, Any]] = []
        both_wrong: List[Dict[str, Any]] = []
        confusion_pairs: Counter[str] = Counter()
        for r in rows:
            t = r["category"]
            pd_c = map_d[r["id"]]["pred_cat"]
            ps_c = map_s[r["id"]]["pred_cat"]
            d_ok = pd_c == t
            s_ok = ps_c == t
            if not d_ok:
                confusion_pairs[f"{t} -> {pd_c}"] += 1
            if d_ok and not s_ok and len(dual_wins) < 8:
                dual_wins.append({"id": r["id"], "lang": r["language"], "script": r.get("script_type"), "true": t, "dual": pd_c, "svm": ps_c, "text": r["text"][:140]})
            elif s_ok and not d_ok and len(svm_wins) < 8:
                svm_wins.append({"id": r["id"], "lang": r["language"], "script": r.get("script_type"), "true": t, "dual": pd_c, "svm": ps_c, "text": r["text"][:140]})
            elif not d_ok and not s_ok and len(both_wrong) < 8:
                both_wrong.append({"id": r["id"], "lang": r["language"], "script": r.get("script_type"), "true": t, "dual": pd_c, "svm": ps_c, "text": r["text"][:140]})

        _ = wilson_ci
        error_analysis[sp_name] = {
            "top_dual_stream_confusions": dict(confusion_pairs.most_common(12)),
            "dual_correct_svm_wrong_samples": dual_wins,
            "svm_correct_dual_wrong_samples": svm_wins,
            "both_wrong_samples": both_wrong,
        }

    out = {
        "best_backbone": best_bb,
        "run_metadata": research_index.get("run_metadata") or collect_run_metadata(),
        "ladder_summary": ladder_summary,
        "multiseed_summary": multiseed_summary,
        "ablation_summary": ablation_summary,
        "pairwise_tests": pairwise_tests,
        "multilingual_subgroup_tests": multilingual_subgroup_tests,
        "research_questions": research_questions,
        "error_analysis": error_analysis,
    }
    (research_dir / "statistical_validation_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-dir", type=Path, default=ROOT / "experiments/artifacts/research_v5")
    args = ap.parse_args()
    res = run_statistical_synthesis(args.research_dir)
    print(json.dumps({"best_backbone": res["best_backbone"], "pairwise_splits": list(res["pairwise_tests"].keys())}, indent=2))


if __name__ == "__main__":
    main()
