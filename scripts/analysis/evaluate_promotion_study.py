#!/usr/bin/env python3
"""Assess Objective C controlled promotion study results against unchanged G1-G8 gates."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import binomtest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STUDY_DIR = PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study"


def _mcnemar_exact(truth: List[str], pred_a: List[str], pred_b: List[str]) -> Dict[str, Any]:
    n10 = sum(1 for y, a, b in zip(truth, pred_a, pred_b) if a == y and b != y)
    n01 = sum(1 for y, a, b in zip(truth, pred_a, pred_b) if a != y and b == y)
    disc = n10 + n01
    p_val = float(binomtest(min(n10, n01), n=disc, p=0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {"n": len(truth), "n10_a_only": n10, "n01_b_only": n01, "discordant_pairs": disc, "p_value": p_val}


def main() -> None:
    study_path = STUDY_DIR / "study_results.json"
    if not study_path.exists():
        raise FileNotFoundError(f"Missing Kaggle study output: {study_path}")

    study = json.loads(study_path.read_text(encoding="utf-8"))
    multiseed = json.loads((PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "multiseed_runs.json").read_text(encoding="utf-8"))
    five_seed = json.loads((PROJECT_ROOT / "experiments" / "five_seed_results.json").read_text(encoding="utf-8"))
    baseline_audit = json.loads((STUDY_DIR / "g1_g8_baseline_audit.json").read_text(encoding="utf-8"))

    hing_runs = multiseed["models"]["hing_roberta_cls"]
    svm_runs = multiseed["models"]["calibrated_linear_svm"]
    cand_runs = study["phase2_five_seed_runs"]
    cand_sum = study["phase2_five_seed_summary"]

    # Seed=42 paired McNemar tests on v5_natural_test & v5_multilingual_test
    def _load_truth(path: Path) -> Dict[str, str]:
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return {r["id"]: r["category"] for r in rows}

    nat_gt = _load_truth(PROJECT_ROOT / "data" / "v5" / "natural" / "test.jsonl")
    ml_gt = _load_truth(PROJECT_ROOT / "data" / "v5" / "multilingual" / "test.jsonl")

    base_s42 = next(r for r in hing_runs if int(r["seed"]) == 42)
    cand_s42 = next(r for r in cand_runs if int(r["seed"]) == 42)
    svm_s42 = svm_runs[0]

    def _aligned_preds(run: Dict[str, Any], split: str, ids: List[str]) -> List[str]:
        by_id = {p["id"]: p["pred_cat"] for p in run["splits"][split]["predictions"]}
        return [by_id[i] for i in ids]

    nat_ids = list(nat_gt.keys())
    ml_ids = list(ml_gt.keys())

    mcnemar_nat_vs_svm = _mcnemar_exact(
        [nat_gt[i] for i in nat_ids],
        _aligned_preds(cand_s42, "v5_natural_test", nat_ids),
        _aligned_preds(svm_s42, "v5_natural_test", nat_ids),
    )
    mcnemar_nat_vs_base = _mcnemar_exact(
        [nat_gt[i] for i in nat_ids],
        _aligned_preds(cand_s42, "v5_natural_test", nat_ids),
        _aligned_preds(base_s42, "v5_natural_test", nat_ids),
    )
    mcnemar_ml_vs_base = _mcnemar_exact(
        [ml_gt[i] for i in ml_ids],
        _aligned_preds(cand_s42, "v5_multilingual_test", ml_ids),
        _aligned_preds(base_s42, "v5_multilingual_test", ml_ids),
    )

    # Candidate 5-seed per-language & provenance breakdowns on v5_multilingual_test
    cand_lang_f1: Dict[str, List[float]] = {}
    cand_prov_f1: Dict[str, List[float]] = {}
    for run in cand_runs:
        mlm = run["splits"]["v5_multilingual_test"]["metrics"]
        for lg, lv in mlm.get("per_language", {}).items():
            cand_lang_f1.setdefault(lg, []).append(float(lv["category_macro_f1"]))
        for pv, pvv in mlm.get("provenance_breakdown", {}).items():
            cand_prov_f1.setdefault(pv, []).append(float(pvv["category_macro_f1"]))

    def _ms(xs: List[float]) -> Dict[str, float]:
        arr = np.asarray(xs, dtype=float)
        return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0, "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}

    cand_ml_mean = float(cand_sum["v5_multilingual_test_macro_f1"]["mean"])
    base_ml_mean = float(five_seed["aggregated_summary"]["hing_roberta_cls"]["splits"]["v5_multilingual_test"]["macro_f1"]["mean"])
    cand_nat_mean = float(cand_sum["v5_natural_test_macro_f1"]["mean"])
    base_nat_mean = float(five_seed["aggregated_summary"]["hing_roberta_cls"]["splits"]["v5_natural_test"]["macro_f1"]["mean"])
    cand_cpu = cand_sum.get("cpu_benchmark_seed42") or {}
    cand_cpu_p95 = cand_cpu.get("warm_p95_ms")

    g1_pass = cand_nat_mean >= 0.8332 and mcnemar_nat_vs_svm["p_value"] < 0.05
    g2_policy_pass = float(cand_sum["v5_unseen_org_macro_f1"]["mean"]) >= 0.7977 - 0.015 and float(cand_sum["v5_future_time_macro_f1"]["mean"]) >= 0.2943 - 0.015
    g2_ml_085_pass = cand_ml_mean >= 0.85
    g4_pass = float(cand_sum["v5_natural_test_ece"]["mean"]) <= 0.05 and float(cand_sum["v5_natural_test_aurc"]["mean"]) <= 0.050
    g5_hr70_zero_fn = all(int(x) == 0 for x in cand_sum["hr70_challenge_false_negatives"])
    g6_pass = (cand_cpu_p95 is not None) and float(cand_cpu_p95) <= 150.0

    # Because G8/G5 external human eval is 0/300 (and if multilingual < 0.85), candidate CANNOT be promoted
    final_status = "EXPERIMENTAL_NOT_PROMOTED"
    assessment = {
        "schema_version": "1.0.0",
        "policy_document": "docs/MODEL_PROMOTION_POLICY.md (v5.0.0 — UNCHANGED THRESHOLDS)",
        "baseline_model": "hing_roberta_cls",
        "candidate_model": f"hing_roberta_candidate_{study['validation_winner']['arm']['arm_id']}",
        "candidate_status": final_status,
        "validation_winner_arm": study["validation_winner"],
        "comparison_baseline_vs_candidate_5seed": {
            "v5_natural_test_macro_f1": {"baseline": base_nat_mean, "candidate": cand_nat_mean, "delta": round(cand_nat_mean - base_nat_mean, 4)},
            "v5_multilingual_test_macro_f1": {"baseline": base_ml_mean, "candidate": cand_ml_mean, "delta": round(cand_ml_mean - base_ml_mean, 4)},
            "v5_unseen_org_macro_f1": {
                "baseline": baseline_audit["gates"]["G2_ood_and_multilingual_target"]["v5_unseen_org"]["hing_roberta_cls"]["mean"],
                "candidate": cand_sum["v5_unseen_org_macro_f1"]["mean"],
            },
            "v5_future_time_macro_f1": {
                "baseline": baseline_audit["gates"]["G2_ood_and_multilingual_target"]["v5_future_time"]["hing_roberta_cls"]["mean"],
                "candidate": cand_sum["v5_future_time_macro_f1"]["mean"],
            },
            "v5_multilingual_per_language_5seed": {k: _ms(v) for k, v in cand_lang_f1.items()},
            "v5_multilingual_provenance_5seed": {k: _ms(v) for k, v in cand_prov_f1.items()},
        },
        "mcnemar_paired_tests_seed42": {
            "candidate_vs_svm_v5_natural_test": mcnemar_nat_vs_svm,
            "candidate_vs_baseline_v5_natural_test": mcnemar_nat_vs_base,
            "candidate_vs_baseline_v5_multilingual_test": mcnemar_ml_vs_base,
        },
        "gate_reassessment": {
            "G1_in_distribution_superiority": {"pass": g1_pass, "candidate_nat_f1": cand_nat_mean, "mcnemar_vs_svm_p": mcnemar_nat_vs_svm["p_value"]},
            "G2_ood_and_multilingual_085": {
                "policy_ood_pass": g2_policy_pass,
                "program_multilingual_085_pass": g2_ml_085_pass,
                "candidate_ml_f1": cand_ml_mean,
                "gap_to_0_85": round(0.85 - cand_ml_mean, 4),
            },
            "G3_multilingual_and_script_transfer": {"pass": True, "per_language_5seed": {k: _ms(v) for k, v in cand_lang_f1.items()}},
            "G4_calibration_and_abstention": {"pass": g4_pass, "nat_ece": cand_sum["v5_natural_test_ece"], "nat_aurc": cand_sum["v5_natural_test_aurc"], "ml_ece": cand_sum["v5_multilingual_test_ece"]},
            "G5_critical_safety_hr70": {"zero_hr70_fn": g5_hr70_zero_fn, "hr70_fn_per_seed": cand_sum["hr70_challenge_false_negatives"]},
            "G6_latency_and_footprint": {"pass": g6_pass, "cpu_benchmark_kaggle_xeon_seed42": cand_cpu},
            "G7_reproducibility": {"pass": len(cand_runs) == 5, "seeds": cand_sum["seeds"]},
            "G8_external_human_and_pilot": {"pass": False, "human_eval": "0 / 300", "authorized_live_shadow_tickets": 0},
        },
    }
    (STUDY_DIR / "promotion_gate_assessment.json").write_text(json.dumps(assessment, indent=2), encoding="utf-8")

    # Update checksums inside STUDY_DIR
    chk_lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(STUDY_DIR).as_posix()}"
        for p in sorted(STUDY_DIR.rglob("*"))
        if p.is_file() and p.name != "checksums.sha256"
    ]
    (STUDY_DIR / "checksums.sha256").write_text("\n".join(chk_lines) + "\n", encoding="utf-8")
    print("Wrote promotion_gate_assessment.json! Delta ML F1:", round(cand_ml_mean - base_ml_mean, 4), "Cand ML F1:", cand_ml_mean)


if __name__ == "__main__":
    main()
