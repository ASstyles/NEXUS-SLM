"""Inspect and summarize V3 study_results.json alongside Baseline, V1 (arm4), and V2 (v2_arm4)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V3_DIR = ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study_v3"


def ci95_t(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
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
    sr3 = json.loads((V3_DIR / "study_results.json").read_text(encoding="utf-8"))
    print("=== V3 PHASE 1 VALIDATION SCREENING (seed=42) ===")
    for r in sr3["phase1_validation_screening"]:
        print(
            f"  {r['arm']['arm_id']:28s} | nat_val={r['v5_natural_val_macro_f1']:.4f} "
            f"| ml_val={r['v5_multilingual_val_macro_f1']:.4f} | bal={r['val_balanced_cat_f1']:.4f} "
            f"| ep={r['best_epoch']} | t={r['train_seconds']}s"
        )

    runs = sr3["phase2_five_seed_runs"]
    s3 = sr3["phase2_five_seed_summary"]
    print(f"\n=== V3 VALIDATION WINNER === {s3['winning_arm']['arm_id']}")
    for sp in ("v5_natural_test", "v5_multilingual_test", "v5_unseen_org", "v5_future_time", "v5_challenge", "v4_test"):
        vals = [float(r["splits"][sp]["metrics"]["category_macro_f1"]) for r in runs if sp in r["splits"]]
        c = ci95_t(vals)
        print(f"  {sp:22s}: {c['mean']:.4f} +/- {c['std']:.4f} | 95% CI [{c['ci95_low']:.4f}, {c['ci95_high']:.4f}] | seeds={vals}")

    for lg in ("english", "hindi", "hinglish"):
        vals = [float(r["splits"]["v5_multilingual_test"]["metrics"]["per_language"][lg]["category_macro_f1"]) for r in runs]
        c = ci95_t(vals)
        print(f"  ml_test[{lg:8s}]   : {c['mean']:.4f} +/- {c['std']:.4f} | 95% CI [{c['ci95_low']:.4f}, {c['ci95_high']:.4f}]")

    print("\n=== PER-CATEGORY F1 (v5_multilingual_test, 5-seed mean) ===")
    cats = list(runs[0]["splits"]["v5_multilingual_test"]["metrics"]["per_category_f1"].keys())
    cat_means = {}
    for c_name in cats:
        vs = [float(r["splits"]["v5_multilingual_test"]["metrics"]["per_category_f1"][c_name]["f1"]) for r in runs]
        cat_means[c_name] = round(float(np.mean(vs)), 4)
    for c_name, v in sorted(cat_means.items(), key=lambda x: x[1]):
        print(f"  {c_name:20s}: {v:.4f}")

    hr70_fns = [int(r["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]["false_negatives"]) for r in runs]
    hr70_fps = [int(r["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]["false_positives"]) for r in runs]
    print("\n=== SAFETY & LATENCY ===")
    print(f"  hr70_challenge FNs per seed: {hr70_fns} | FPs: {hr70_fps}")
    print(f"  v5_natural_test ECE={s3['v5_natural_test_ece']} | AURC={s3['v5_natural_test_aurc']}")
    print(f"  v5_multilingual_test ECE={s3['v5_multilingual_test_ece']} | AURC={s3['v5_multilingual_test_aurc']}")
    print(f"  cpu_benchmark_seed42: {s3['cpu_benchmark_seed42']}")

    # Print which HR70 samples failed if any
    hr70 = {r["id"]: r for r in (json.loads(line) for line in (ROOT / "data/evaluation/high_risk_challenge_set.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    for run in runs:
        for p in run["splits"]["hr70_challenge"].get("predictions", []):
            gt = hr70[p["id"]]
            if gt.get("requires_human") and not p.get("esc_rc"):
                print(f"  HR70 FN seed={run['seed']} id={p['id']} gt_cat={gt['category']} pred={p['pred_cat']} conf={p['conf']} risk_p={p['risk_prob']}")


if __name__ == "__main__":
    main()
