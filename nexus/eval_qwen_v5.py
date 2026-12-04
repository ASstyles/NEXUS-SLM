"""Evaluate existing Qwen2.5-0.5B Hybrid V2 architecture directly on Dataset V5 & V4 holdouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from nexus.evaluate import _run_qwen_hybrid_v2
from nexus.research_runner import load_jsonl
from nexus.statistical_validation import evaluate_full_prediction_bundle

ROOT = Path(__file__).resolve().parents[1]


def evaluate_qwen_hybrid_on_v5(out_path: Path = ROOT / "experiments/artifacts/research_v5/qwen_hybrid_v5.json") -> Dict[str, Any]:
    targets = {
        "v5_natural_test": load_jsonl(ROOT / "data/v5/natural/test.jsonl"),
        "v5_unseen_org": load_jsonl(ROOT / "data/v5/natural/test_unseen_org.jsonl"),
        "v5_future_time": load_jsonl(ROOT / "data/v5/natural/test_future_time.jsonl"),
        "v5_multilingual_test": load_jsonl(ROOT / "data/v5/multilingual/test.jsonl"),
        "v4_test": load_jsonl(ROOT / "data/v4/test.jsonl"),
        "v5_challenge": load_jsonl(ROOT / "data/v5/challenge/enriched_safety_challenge_v5.jsonl"),
        "hr70_challenge": load_jsonl(ROOT / "data/evaluation/high_risk_challenge_set.jsonl"),
    }

    splits_out: Dict[str, Any] = {}
    all_latencies: List[float] = []
    for sp_name, rows in targets.items():
        if not rows:
            continue
        print(f"[Qwen-Hybrid] Evaluating {sp_name} (N={len(rows)})...", flush=True)
        preds, lats, mode_label, _, _ = _run_qwen_hybrid_v2(rows, sp_name)
        all_latencies.extend(lats)
        pc = [p["category"] for p in preds]
        pp = [p["priority"] for p in preds]
        confs = [float(p.get("confidence", 0.70)) for p in preds]
        escs = [bool(p.get("requires_human", False)) for p in preds]
        splits_out[sp_name] = {
            "inference_mode": mode_label,
            "metrics": evaluate_full_prediction_bundle(rows, pc, pp, confs, escs, seed=42),
            "predictions": [
                {"id": r["id"], "pred_cat": c, "pred_prio": p, "conf": round(cf, 4), "esc": e}
                for r, c, p, cf, e in zip(rows, pc, pp, confs, escs)
            ],
        }

    result = {
        "model_key": "qwen25_05b_hybrid_v2",
        "cpu_latency_p50_ms": round(float(np.percentile(all_latencies, 50)), 2) if all_latencies else 0.0,
        "cpu_latency_p95_ms": round(float(np.percentile(all_latencies, 95)), 2) if all_latencies else 0.0,
        "splits": splits_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/artifacts/research_v5/qwen_hybrid_v5.json")
    args = ap.parse_args()
    res = evaluate_qwen_hybrid_on_v5(args.out)
    print(json.dumps({"model": res["model_key"], "p95_ms": res["cpu_latency_p95_ms"], "splits": {k: {"acc": v["metrics"]["category_accuracy"], "cat_f1": v["metrics"]["category_macro_f1"], "prio_f1": v["metrics"]["priority_macro_f1"]} for k, v in res["splits"].items()}}, indent=2))


if __name__ == "__main__":
    main()
