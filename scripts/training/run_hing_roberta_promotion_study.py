#!/usr/bin/env python3
"""Controlled Kaggle T4 promotion study for hing_roberta_cls (G2/G3 error remediation).

Phase 1 (Validation-Only Screening, seed=42):
    Evaluates controlled hypotheses solely on v5_natural_val (N=290) and
    v5_multilingual_val (N=64). Locked test splits are NOT accessed during screening.

Phase 2 (Locked 5-Seed Evaluation [7, 42, 99, 1337, 2026]):
    Evaluates ONLY the single validation-selected winning arm on all 7 locked
    benchmark splits without altering any G1-G8 threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CANONICAL_SEEDS = [7, 42, 99, 1337, 2026]

STUDY_ARMS: List[Dict[str, Any]] = [
    {
        "arm_id": "arm0_baseline_lora_r16",
        "hypothesis": "Baseline configuration parity check (1x ml_train, lora_r16, epochs=6, max_len=128, val_ml_oversample=1).",
        "ml_train_oversample": 1,
        "val_ml_oversample": 1,
        "adaptation_mode": "lora_r16",
        "epochs": 6,
        "max_len": 128,
        "batch_size": 16,
        "risk_loss_weight": 0.2,
    },
    {
        "arm_id": "arm1_ml4x_classbal_lora_r16_ep8",
        "hypothesis": "H1+H2: 4x multilingual training upsampling + inverse-sqrt class weights + LoRA r=16 (8 epochs).",
        "ml_train_oversample": 4,
        "val_ml_oversample": 4,
        "adaptation_mode": "class_balanced",
        "epochs": 8,
        "max_len": 128,
        "batch_size": 16,
        "risk_loss_weight": 0.2,
    },
    {
        "arm_id": "arm2_ml4x_hardneg_lora_r16_ep8",
        "hypothesis": "H1+H2+HardNeg: 4x multilingual upsampling + class_balanced CE + 1.8x sampling on romanized/mixed/tail classes (8 epochs).",
        "ml_train_oversample": 4,
        "val_ml_oversample": 4,
        "adaptation_mode": "hard_neg",
        "epochs": 8,
        "max_len": 128,
        "batch_size": 16,
        "risk_loss_weight": 0.2,
    },
    {
        "arm_id": "arm3_ml4x_full_ft_ep6",
        "hypothesis": "H1+H3: 4x multilingual upsampling + full backbone fine-tuning (enc_lr=4e-5, head_lr=5e-4, 6 epochs).",
        "ml_train_oversample": 4,
        "val_ml_oversample": 4,
        "adaptation_mode": "full_ft",
        "epochs": 6,
        "max_len": 128,
        "batch_size": 16,
        "risk_loss_weight": 0.2,
    },
    {
        "arm_id": "arm4_ml5x_full_ft_ep8",
        "hypothesis": "H1+H3-Stronger: 5x multilingual upsampling + full backbone fine-tuning (8 epochs, max_len=160).",
        "ml_train_oversample": 5,
        "val_ml_oversample": 4,
        "adaptation_mode": "full_ft",
        "epochs": 8,
        "max_len": 160,
        "batch_size": 16,
        "risk_loss_weight": 0.2,
    },
]


def _load_splits(root: Path) -> Dict[str, List[Dict[str, Any]]]:
    from nexus.research_runner import load_jsonl

    return {
        "nat_train": load_jsonl(root / "data" / "v5" / "natural" / "train.jsonl"),
        "nat_val": load_jsonl(root / "data" / "v5" / "natural" / "val.jsonl"),
        "nat_cal": load_jsonl(root / "data" / "v5" / "natural" / "cal.jsonl"),
        "ml_train": load_jsonl(root / "data" / "v5" / "multilingual" / "train.jsonl"),
        "ml_val": load_jsonl(root / "data" / "v5" / "multilingual" / "val.jsonl"),
        "ml_cal": load_jsonl(root / "data" / "v5" / "multilingual" / "cal.jsonl"),
        "v5_natural_test": load_jsonl(root / "data" / "v5" / "natural" / "test.jsonl"),
        "v5_unseen_org": load_jsonl(root / "data" / "v5" / "natural" / "test_unseen_org.jsonl"),
        "v5_future_time": load_jsonl(root / "data" / "v5" / "natural" / "test_future_time.jsonl"),
        "v5_multilingual_test": load_jsonl(root / "data" / "v5" / "multilingual" / "test.jsonl"),
        "v4_test": load_jsonl(root / "data" / "v4" / "test.jsonl"),
        "v5_challenge": load_jsonl(root / "data" / "v5" / "challenge" / "enriched_safety_challenge_v5.jsonl"),
        "hr70_challenge": load_jsonl(root / "data" / "evaluation" / "high_risk_challenge_set.jsonl"),
    }


def _build_train_val_cal(splits: Dict[str, List[Dict[str, Any]]], ml_x: int, val_ml_x: int):
    train_rows = list(splits["nat_train"]) + list(splits["ml_train"]) * int(ml_x)
    val_rows = list(splits["nat_val"]) + list(splits["ml_val"]) * int(val_ml_x)
    cal_rows = list(splits["nat_cal"]) + list(splits["ml_cal"])
    return train_rows, val_rows, cal_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hing_roberta_cls controlled promotion study")
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/artifacts/research_v5/final_promotion_study"))
    parser.add_argument("--allow-hf-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    splits = _load_splits(PROJECT_ROOT)
    if args.dry_run:
        summary = {
            "dry_run": True,
            "splits": {k: len(v) for k, v in splits.items()},
            "study_arms": STUDY_ARMS,
            "canonical_seeds": CANONICAL_SEEDS,
        }
        print(json.dumps(summary, indent=2))
        return

    from nexus.research_runner import ENCODER_REGISTRY, inspect_gpu_environment, train_and_evaluate_neural

    encoder_repo = ENCODER_REGISTRY["hing_roberta"]["repo"]
    gpu_env = inspect_gpu_environment()

    # Phase 1: Validation-only screening (seed=42, NO test set evaluation)
    val_eval_splits = {
        "v5_natural_val": splits["nat_val"],
        "v5_multilingual_val": splits["ml_val"],
    }
    screening_results: List[Dict[str, Any]] = []
    for arm in STUDY_ARMS:
        arm_id = arm["arm_id"]
        print(f"\n[Phase 1 Validation Screening] Running {arm_id} (seed=42)...", flush=True)
        train_rows, val_rows, cal_rows = _build_train_val_cal(splits, arm["ml_train_oversample"], arm["val_ml_oversample"])
        res = train_and_evaluate_neural(
            model_key=f"hing_study_{arm_id}",
            encoder_repo=encoder_repo,
            train_rows=train_rows,
            val_rows=val_rows,
            cal_rows=cal_rows,
            eval_splits=val_eval_splits,
            fusion_type="concat",
            ablation_mode="encoder_only",
            adaptation_mode=arm["adaptation_mode"],
            max_len=arm["max_len"],
            epochs=arm["epochs"],
            batch_size=arm["batch_size"],
            seed=42,
            risk_loss_weight=arm["risk_loss_weight"],
            measure_cpu_bench=False,
            allow_hf_download=args.allow_hf_download,
            checkpoint_dir=ckpt_dir / "screening",
            log_dir=log_dir,
        )
        nat_val_m = res["splits"]["v5_natural_val"]["metrics"]
        ml_val_m = res["splits"]["v5_multilingual_val"]["metrics"]
        bal_cat_f1 = 0.5 * nat_val_m["category_macro_f1"] + 0.5 * ml_val_m["category_macro_f1"]
        screening_results.append({
            "arm": arm,
            "status": res["status"],
            "best_epoch": res["best_epoch"],
            "train_seconds": res["train_seconds"],
            "peak_vram_mb": res["peak_vram_mb"],
            "trainable_params": res["trainable_params"],
            "total_params": res["total_params"],
            "v5_natural_val_macro_f1": nat_val_m["category_macro_f1"],
            "v5_natural_val_acc": nat_val_m["category_accuracy"],
            "v5_natural_val_prio_f1": nat_val_m["priority_macro_f1"],
            "v5_multilingual_val_macro_f1": ml_val_m["category_macro_f1"],
            "v5_multilingual_val_acc": ml_val_m["category_accuracy"],
            "v5_multilingual_val_prio_f1": ml_val_m["priority_macro_f1"],
            "val_balanced_cat_f1": round(bal_cat_f1, 4),
        })

    arm0_nat_val = screening_results[0]["v5_natural_val_macro_f1"]
    eligible = [
        r for r in screening_results[1:]
        if r["status"] == "COMPLETED" and r["v5_natural_val_macro_f1"] >= arm0_nat_val - 0.015
    ]
    if not eligible:
        eligible = [r for r in screening_results if r["status"] == "COMPLETED"]
    winning_rec = max(eligible, key=lambda r: (r["val_balanced_cat_f1"], r["v5_multilingual_val_macro_f1"]))
    winning_arm = winning_rec["arm"]
    print(f"\n[Validation Winner] {winning_arm['arm_id']} | val_balanced_cat_f1={winning_rec['val_balanced_cat_f1']} | ml_val_f1={winning_rec['v5_multilingual_val_macro_f1']} | nat_val_f1={winning_rec['v5_natural_val_macro_f1']}", flush=True)

    # Phase 2: Locked 5-seed evaluation on all 7 canonical splits ONLY for the winning candidate
    test_eval_splits = {
        k: splits[k]
        for k in ("v5_natural_test", "v5_unseen_org", "v5_future_time", "v5_multilingual_test", "v4_test", "v5_challenge", "hr70_challenge")
    }
    winner_runs: List[Dict[str, Any]] = []
    train_rows, val_rows, cal_rows = _build_train_val_cal(splits, winning_arm["ml_train_oversample"], winning_arm["val_ml_oversample"])
    for sd in CANONICAL_SEEDS:
        print(f"\n[Phase 2 5-Seed Confirmation] Running {winning_arm['arm_id']} seed={sd}...", flush=True)
        run_res = train_and_evaluate_neural(
            model_key=f"hing_roberta_candidate_{winning_arm['arm_id']}",
            encoder_repo=encoder_repo,
            train_rows=train_rows,
            val_rows=val_rows,
            cal_rows=cal_rows,
            eval_splits=test_eval_splits,
            fusion_type="concat",
            ablation_mode="encoder_only",
            adaptation_mode=winning_arm["adaptation_mode"],
            max_len=winning_arm["max_len"],
            epochs=winning_arm["epochs"],
            batch_size=winning_arm["batch_size"],
            seed=sd,
            risk_loss_weight=winning_arm["risk_loss_weight"],
            measure_cpu_bench=(sd == 42),
            allow_hf_download=args.allow_hf_download,
            checkpoint_dir=ckpt_dir / "winner_5seed",
            log_dir=log_dir,
        )
        winner_runs.append(run_res)

    # Compute 5-seed summary statistics for winning arm
    def _agg(split_name: str, key: str) -> Dict[str, float]:
        vals = [float(r["splits"][split_name]["metrics"][key]) for r in winner_runs]
        arr = np.asarray(vals, dtype=float)
        return {"n": len(vals), "mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}

    nat_ece_vals = [float(r["splits"]["v5_natural_test"]["metrics"]["calibration"]["ece"]) for r in winner_runs]
    nat_aurc_vals = [float(r["splits"]["v5_natural_test"]["metrics"]["calibration"]["aurc"]) for r in winner_runs]
    ml_ece_vals = [float(r["splits"]["v5_multilingual_test"]["metrics"]["calibration"]["ece"]) for r in winner_runs]
    ml_aurc_vals = [float(r["splits"]["v5_multilingual_test"]["metrics"]["calibration"]["aurc"]) for r in winner_runs]
    hr70_fn_vals = [int(r["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]["false_negatives"]) for r in winner_runs]

    winner_summary = {
        "winning_arm": winning_arm,
        "seeds": CANONICAL_SEEDS,
        "v5_natural_test_macro_f1": _agg("v5_natural_test", "category_macro_f1"),
        "v5_natural_test_acc": _agg("v5_natural_test", "category_accuracy"),
        "v5_natural_test_prio_f1": _agg("v5_natural_test", "priority_macro_f1"),
        "v5_natural_test_ece": {"mean": round(float(np.mean(nat_ece_vals)), 4), "std": round(float(np.std(nat_ece_vals, ddof=1)), 4)},
        "v5_natural_test_aurc": {"mean": round(float(np.mean(nat_aurc_vals)), 4), "std": round(float(np.std(nat_aurc_vals, ddof=1)), 4)},
        "v5_unseen_org_macro_f1": _agg("v5_unseen_org", "category_macro_f1"),
        "v5_future_time_macro_f1": _agg("v5_future_time", "category_macro_f1"),
        "v5_multilingual_test_macro_f1": _agg("v5_multilingual_test", "category_macro_f1"),
        "v5_multilingual_test_acc": _agg("v5_multilingual_test", "category_accuracy"),
        "v5_multilingual_test_prio_f1": _agg("v5_multilingual_test", "priority_macro_f1"),
        "v5_multilingual_test_ece": {"mean": round(float(np.mean(ml_ece_vals)), 4), "std": round(float(np.std(ml_ece_vals, ddof=1)), 4)},
        "v5_multilingual_test_aurc": {"mean": round(float(np.mean(ml_aurc_vals)), 4), "std": round(float(np.std(ml_aurc_vals, ddof=1)), 4)},
        "v5_challenge_macro_f1": _agg("v5_challenge", "category_macro_f1"),
        "hr70_challenge_false_negatives": hr70_fn_vals,
        "cpu_benchmark_seed42": winner_runs[1].get("cpu_benchmark"),
    }

    study_payload = {
        "schema_version": "1.0.0",
        "study_id": "hing_roberta_cls_promotion_study_v1",
        "gpu_environment": gpu_env,
        "dataset_manifest_sha256": hashlib.sha256((PROJECT_ROOT / "data" / "v5" / "dataset_v5_manifest.json").read_bytes()).hexdigest(),
        "phase1_validation_screening": screening_results,
        "validation_winner": winning_rec,
        "phase2_five_seed_summary": winner_summary,
        "phase2_five_seed_runs": winner_runs,
    }
    (out_dir / "study_results.json").write_text(json.dumps(study_payload, indent=2), encoding="utf-8")
    print("\nSAVED study_results.json! Multilingual 5-seed Macro-F1:", winner_summary["v5_multilingual_test_macro_f1"], "| Natural 5-seed Macro-F1:", winner_summary["v5_natural_test_macro_f1"], flush=True)


if __name__ == "__main__":
    main()
