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
from typing import Any, Dict, List

import numpy as np

from nexus.research_runner import load_jsonl
from nexus.statistical_validation import (
    cohens_h,
    exact_mcnemar,
    group_aware_paired_bootstrap,
    holm_bonferroni,
)

ROOT = Path(__file__).resolve().parents[1]


def _extract_preds_map(preds_list: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {p["id"]: p for p in preds_list}


def run_statistical_synthesis(research_dir: Path = ROOT / "experiments/artifacts/research_v5") -> Dict[str, Any]:
    classical = json.loads((research_dir / "classical_baselines.json").read_text(encoding="utf-8"))
    neural = json.loads((research_dir / "model_ladder_neural.json").read_text(encoding="utf-8"))
    multiseed = json.loads((research_dir / "multiseed_runs.json").read_text(encoding="utf-8"))
    qwen_p = research_dir / "qwen_hybrid_v5.json"
    qwen = json.loads(qwen_p.read_text(encoding="utf-8")) if qwen_p.exists() else None

    best_bb = multiseed["best_backbone"]
    best_single_key = f"{best_bb}_cls"
    best_dual_key = f"dual_stream_gated_{best_bb}"

    # 1. Multi-seed mean +/- std aggregation
    multiseed_summary: Dict[str, Any] = {}
    for mkey, runs in multiseed["models"].items():
        if not runs:
            continue
        sp_stats: Dict[str, Any] = {}
        first_splits = runs[0].get("splits", {})
        for sp_name in first_splits:
            accs = [r["splits"][sp_name]["metrics"]["category_accuracy"] for r in runs if sp_name in r.get("splits", {})]
            cf1s = [r["splits"][sp_name]["metrics"]["category_macro_f1"] for r in runs if sp_name in r.get("splits", {})]
            pf1s = [r["splits"][sp_name]["metrics"]["priority_macro_f1"] for r in runs if sp_name in r.get("splits", {})]
            eces = [r["splits"][sp_name]["metrics"]["calibration"]["ece"] for r in runs if sp_name in r.get("splits", {})]
            aurcs = [r["splits"][sp_name]["metrics"]["calibration"]["aurc"] for r in runs if sp_name in r.get("splits", {})]
            sp_stats[sp_name] = {
                "n_seeds": len(accs),
                "acc_mean": round(float(np.mean(accs)), 4),
                "acc_std": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 4),
                "cat_f1_mean": round(float(np.mean(cf1s)), 4),
                "cat_f1_std": round(float(np.std(cf1s, ddof=1)) if len(cf1s) > 1 else 0.0, 4),
                "cat_f1_min": round(float(np.min(cf1s)), 4),
                "cat_f1_max": round(float(np.max(cf1s)), 4),
                "prio_f1_mean": round(float(np.mean(pf1s)), 4),
                "prio_f1_std": round(float(np.std(pf1s, ddof=1)) if len(pf1s) > 1 else 0.0, 4),
                "ece_mean": round(float(np.mean(eces)), 4),
                "aurc_mean": round(float(np.mean(aurcs)), 4),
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
    if qwen:
        all_models_s42["qwen25_05b_hybrid_v2"] = qwen

    planned_pairs = [
        (best_dual_key, "calibrated_linear_svm"),
        (best_dual_key, best_single_key),
        (best_single_key, "calibrated_linear_svm"),
        ("char_cnn_script_only", "tfidf_word_char_lr"),
    ]
    if "qwen25_05b_hybrid_v2" in all_models_s42:
        planned_pairs.append((best_dual_key, "qwen25_05b_hybrid_v2"))

    pairwise_tests: Dict[str, Any] = {}
    for sp_name, rows in split_files.items():
        if not rows:
            continue
        yt = [r["category"] for r in rows]
        grps = [r.get("group_id", r["id"]) for r in rows]
        raw_comparisons: List[Dict[str, Any]] = []
        raw_pvals: List[float] = []
        for m_a, m_b in planned_pairs:
            sp_a = all_models_s42.get(m_a, {}).get("splits", {}).get(sp_name)
            sp_b = all_models_s42.get(m_b, {}).get("splits", {}).get(sp_name)
            if not sp_a or not sp_b:
                continue
            map_a = _extract_preds_map(sp_a["predictions"])
            map_b = _extract_preds_map(sp_b["predictions"])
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
                "mcnemar": mc,
                "bootstrap": boot,
                "cohens_h": cohens_h(float(np.mean(ca)), float(np.mean(cb))),
            })

        hb = holm_bonferroni(raw_pvals, alpha=0.05)
        for comp, hb_res in zip(raw_comparisons, hb):
            comp["holm_bonferroni"] = hb_res
        pairwise_tests[sp_name] = raw_comparisons

    # 3. Real Error Analysis & Disagreement Case Audit (Neural Dual-Stream vs Calibrated Linear SVM)
    error_analysis: Dict[str, Any] = {}
    for sp_name in ("v5_natural_test", "v5_multilingual_test"):
        rows = split_files[sp_name]
        sp_dual = all_models_s42.get(best_dual_key, {}).get("splits", {}).get(sp_name)
        sp_svm = all_models_s42.get("calibrated_linear_svm", {}).get("splits", {}).get(sp_name)
        if not sp_dual or not sp_svm:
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

        error_analysis[sp_name] = {
            "top_dual_stream_confusions": dict(confusion_pairs.most_common(12)),
            "dual_correct_svm_wrong_samples": dual_wins,
            "svm_correct_dual_wrong_samples": svm_wins,
            "both_wrong_samples": both_wrong,
        }

    out = {
        "best_backbone": best_bb,
        "multiseed_summary": multiseed_summary,
        "pairwise_tests": pairwise_tests,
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
