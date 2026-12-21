"""Summarize V2 hing_roberta_cls study results and run G1-G8 promotion gate audit."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V1_PATH = PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study" / "study_results.json"
V2_DIR = PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study_v2"
V2_PATH = V2_DIR / "study_results.json"
OUT_PATH = V2_DIR / "promotion_gate_assessment_v2.json"


def _ci95_t(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    # t_{0.975, df=4} = 2.776445
    t_crit = 2.776445 if len(arr) == 5 else 1.96
    half = t_crit * std / math.sqrt(max(1, len(arr)))
    return {
        "n": len(vals),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_low": round(mean - half, 4),
        "ci95_high": round(mean + half, 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def main() -> None:
    sr2 = json.loads(V2_PATH.read_text(encoding="utf-8"))
    runs = sr2["phase2_five_seed_runs"]
    summary = sr2["phase2_five_seed_summary"]

    print("=== PHASE 1 VALIDATION SCREENING (seed=42) ===")
    for r in sr2["phase1_validation_screening"]:
        print(
            f"  {r['arm']['arm_id']:32s} | nat_val={r['v5_natural_val_macro_f1']:.4f} "
            f"| ml_val={r['v5_multilingual_val_macro_f1']:.4f} | bal={r['val_balanced_cat_f1']:.4f} "
            f"| ep={r['best_epoch']} | t={r['train_seconds']}s"
        )

    print(f"\n=== VALIDATION WINNER === {summary['winning_arm']['arm_id']}")
    split_cis: Dict[str, Any] = {}
    for sp in ("v5_natural_test", "v5_multilingual_test", "v5_unseen_org", "v5_future_time", "v5_challenge", "v4_test"):
        vals = [float(r["splits"][sp]["metrics"]["category_macro_f1"]) for r in runs if sp in r["splits"]]
        if vals:
            split_cis[sp] = _ci95_t(vals)
            print(f"  {sp:22s} Macro-F1: {split_cis[sp]['mean']:.4f} +/- {split_cis[sp]['std']:.4f} (95% CI [{split_cis[sp]['ci95_low']:.4f}, {split_cis[sp]['ci95_high']:.4f}])")

    lang_cis: Dict[str, Any] = {}
    for lg in ("english", "hindi", "hinglish"):
        vals = [float(r["splits"]["v5_multilingual_test"]["metrics"]["per_language"][lg]["category_macro_f1"]) for r in runs]
        lang_cis[lg] = _ci95_t(vals)
        print(f"  ml_test[{lg:8s}]    Macro-F1: {lang_cis[lg]['mean']:.4f} +/- {lang_cis[lg]['std']:.4f} (95% CI [{lang_cis[lg]['ci95_low']:.4f}, {lang_cis[lg]['ci95_high']:.4f}])")

    prov_cis: Dict[str, Any] = {}
    for pv in ("real_public_only", "curated_stress"):
        vals = [
            float(r["splits"]["v5_multilingual_test"]["metrics"]["per_provenance"][pv]["category_macro_f1"])
            for r in runs
            if pv in r["splits"]["v5_multilingual_test"]["metrics"].get("per_provenance", {})
        ]
        if vals:
            prov_cis[pv] = _ci95_t(vals)
            print(f"  ml_test[{pv:16s}] F1: {prov_cis[pv]['mean']:.4f} +/- {prov_cis[pv]['std']:.4f}")

    # Per-category F1 on v5_multilingual_test
    cats = list(runs[0]["splits"]["v5_multilingual_test"]["metrics"]["per_category_f1"].keys())
    cat_f1s = {}
    for c in cats:
        vs = [float(r["splits"]["v5_multilingual_test"]["metrics"]["per_category_f1"][c]["f1"]) for r in runs]
        cat_f1s[c] = round(float(np.mean(vs)), 4)
    print("\n=== PER-CATEGORY F1 (v5_multilingual_test, 5-seed mean) ===")
    for c, v in sorted(cat_f1s.items(), key=lambda x: x[1]):
        print(f"  {c:20s}: {v:.4f}")

    # Priority & Escalation
    prio_ml = _ci95_t([float(r["splits"]["v5_multilingual_test"]["metrics"]["priority_macro_f1"]) for r in runs])
    prio_nat = _ci95_t([float(r["splits"]["v5_natural_test"]["metrics"]["priority_macro_f1"]) for r in runs])

    # HR70 & V5 challenge
    hr70_fns = [int(r["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]["false_negatives"]) for r in runs]
    hr70_fps = [int(r["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]["false_positives"]) for r in runs]
    v5_chl_fns = [int(r["splits"]["v5_challenge"]["metrics"]["risk_coupled_escalation"]["false_negatives"]) for r in runs]
    print("\n=== SAFETY / CHALLENGE ===")
    print(f"  hr70_challenge FNs per seed: {hr70_fns} | FPs: {hr70_fps}")
    print(f"  v5_challenge   FNs per seed: {v5_chl_fns}")

    # Calibration
    nat_ece = _ci95_t([float(r["splits"]["v5_natural_test"]["metrics"]["calibration"]["ece"]) for r in runs])
    nat_aurc = _ci95_t([float(r["splits"]["v5_natural_test"]["metrics"]["calibration"]["aurc"]) for r in runs])
    ml_ece = _ci95_t([float(r["splits"]["v5_multilingual_test"]["metrics"]["calibration"]["ece"]) for r in runs])
    ml_aurc = _ci95_t([float(r["splits"]["v5_multilingual_test"]["metrics"]["calibration"]["aurc"]) for r in runs])
    print(f"  v5_natural_test ECE={nat_ece['mean']:.4f}, AURC={nat_aurc['mean']:.4f}")
    print(f"  v5_multilingual_test ECE={ml_ece['mean']:.4f}, AURC={ml_aurc['mean']:.4f}")

    # CPU latency
    cpu = summary.get("cpu_benchmark_seed42") or {}
    print(f"  CPU P95 (seed=42): {cpu.get('warm_p95_ms')} ms (P50={cpu.get('warm_p50_ms')} ms)")

    # G1-G8 Assessment
    ml_mean = split_cis["v5_multilingual_test"]["mean"]
    nat_mean = split_cis["v5_natural_test"]["mean"]
    g1_pass = nat_mean >= 0.85
    g2_ood_pass = (split_cis["v5_unseen_org"]["mean"] >= 0.45) and (split_cis["v5_future_time"]["mean"] >= 0.35)
    g2_goal_pass = ml_mean >= 0.85
    g3_pass = all(lang_cis[lg]["mean"] >= 0.45 for lg in ("english", "hindi", "hinglish"))
    g4_pass = (nat_ece["mean"] <= 0.05) and (nat_aurc["mean"] <= 0.050)
    g5_pass = all(fn == 0 for fn in hr70_fns)
    g6_pass = (cpu.get("warm_p95_ms") is not None) and (float(cpu["warm_p95_ms"]) <= 150.0)
    g7_pass = len(runs) == 5
    g8_pass = False  # 0/300 external human pairs, 0 live shadow tickets

    gates = {
        "G1_natural_superiority": {"pass": g1_pass, "v5_natural_test_macro_f1": nat_mean},
        "G2_multilingual_goal_0_85": {
            "pass": g2_goal_pass,
            "ood_policy_pass": g2_ood_pass,
            "v5_multilingual_test_macro_f1": ml_mean,
            "threshold": 0.85,
            "gap_to_0_85": round(0.85 - ml_mean, 4),
        },
        "G3_script_transfer": {"pass": g3_pass, "per_language": {lg: lang_cis[lg]["mean"] for lg in lang_cis}},
        "G4_calibration": {"pass": g4_pass, "natural_ece": nat_ece["mean"], "natural_aurc": nat_aurc["mean"], "ml_ece": ml_ece["mean"], "ml_aurc": ml_aurc["mean"]},
        "G5_safety_hr70_zero_fn": {"pass": g5_pass, "hr70_false_negatives": hr70_fns, "v5_challenge_false_negatives": v5_chl_fns},
        "G6_cpu_latency_le_150ms": {"pass": g6_pass, "warm_p95_ms": cpu.get("warm_p95_ms"), "warm_p50_ms": cpu.get("warm_p50_ms")},
        "G7_five_seed_reproducibility": {"pass": g7_pass, "seeds": [r["seed"] for r in runs]},
        "G8_external_human_and_live_shadow": {"pass": g8_pass, "paired_human_annotations": 0, "live_shadow_tickets": 0},
    }
    promoted = all(g["pass"] for g in gates.values())
    assessment = {
        "schema_version": "1.0.0",
        "candidate_id": summary["winning_arm"]["arm_id"],
        "promotion_status": "PROMOTED" if promoted else "EXPERIMENTAL_NOT_PROMOTED",
        "split_cis": split_cis,
        "language_cis": lang_cis,
        "provenance_cis": prov_cis,
        "per_category_f1_mean": cat_f1s,
        "priority_macro_f1": {"v5_natural_test": prio_nat, "v5_multilingual_test": prio_ml},
        "gates": gates,
    }
    OUT_PATH.write_text(json.dumps(assessment, indent=2) + "\n", encoding="utf-8")
    print("\nPromotion Status:", assessment["promotion_status"])


if __name__ == "__main__":
    main()
