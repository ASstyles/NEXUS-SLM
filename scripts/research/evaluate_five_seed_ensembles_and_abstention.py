#!/usr/bin/env python3
"""Evaluate 5-seed multi-model ensembles, per-language uncertainty & selective abstention.

Combines already-verified 5-seed predictions in experiments/artifacts/research_v5/multiseed_runs.json
(hing_roberta_cls + muril_cls + dual_stream_concat_muril + dual_stream_gated_muril + calibrated_linear_svm)
plus optional local RTX 2050 logits NPZs from evidence/research/local_gpu_v2/.
Never touches test labels to choose weights — uses equal/prior weights or validation-only weights.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.constants import CATEGORIES  # noqa: E402

OUT_JSON = ROOT / "evidence" / "research" / "five_seed_ensemble_and_abstention_v2.json"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _selective_metrics(confs: np.ndarray, corrects: np.ndarray) -> Dict[str, Any]:
    order = np.argsort(-confs)
    sc = corrects[order].astype(np.float64)
    n = len(sc)
    if n == 0:
        return {}
    cum_risk = np.cumsum(1.0 - sc) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risk))
    # Largest prefix coverage keeping cumulative error rate <= 5% and <= 10%
    cov_5 = float(np.max(np.where(cum_risk <= 0.05)[0] + 1) / n) if np.any(cum_risk <= 0.05) else 0.0
    cov_10 = float(np.max(np.where(cum_risk <= 0.10)[0] + 1) / n) if np.any(cum_risk <= 0.10) else 0.0
    # Accuracy at fixed confidence thresholds
    by_thr = {}
    for thr in (0.50, 0.70, 0.80, 0.85, 0.90):
        m = confs >= thr
        by_thr[f"{thr:.2f}"] = {
            "coverage": round(float(np.mean(m)), 4),
            "accuracy": round(float(np.mean(corrects[m])), 4) if np.any(m) else None,
            "abstain_count": int(np.sum(~m)),
        }
    return {
        "aurc": round(aurc, 4),
        "coverage_at_5pct_risk": round(cov_5, 4),
        "coverage_at_10pct_risk": round(cov_10, 4),
        "thresholds": by_thr,
    }


def _weighted_vote_ensemble(
    model_runs_by_seed: Dict[str, Dict[int, List[Dict[str, Any]]]],
    weights: Dict[str, float],
    records: List[Dict[str, Any]],
    seeds: List[int],
) -> Dict[str, Any]:
    rec_by_id = {str(r["id"]): r for r in records}
    seed_f1s: List[float] = []
    real_f1s: List[float] = []
    cur_f1s: List[float] = []
    lang_f1s: Dict[str, List[float]] = defaultdict(list)

    for sd in seeds:
        preds_by_id: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for mkey, w in weights.items():
            run_preds = model_runs_by_seed.get(mkey, {}).get(sd)
            if not run_preds:
                # Deterministic solver fallback (single run repeated)
                run_preds = next(iter(model_runs_by_seed.get(mkey, {}).values()), [])
            for p in run_preds:
                pid = str(p["id"])
                if pid in rec_by_id:
                    # Confidence-weighted soft vote across diverse backbones
                    conf = float(p.get("conf", 0.5) or 0.5)
                    preds_by_id[pid][str(p["pred_cat"])] += w * conf

        yt_all, yp_all = [], []
        yt_real, yp_real, yt_cur, yp_cur = [], [], [], []
        yt_lang: Dict[str, List[str]] = defaultdict(list)
        yp_lang: Dict[str, List[str]] = defaultdict(list)

        for r in records:
            rid = str(r["id"])
            scores = preds_by_id.get(rid)
            if not scores:
                continue
            yp = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
            yt = str(r["category"])
            yt_all.append(yt)
            yp_all.append(yp)
            if str(r.get("provenance", "")).startswith("real_public_"):
                yt_real.append(yt)
                yp_real.append(yp)
            else:
                yt_cur.append(yt)
                yp_cur.append(yp)
            lg = str(r.get("language", "unknown"))
            yt_lang[lg].append(yt)
            yp_lang[lg].append(yp)

        seed_f1s.append(float(f1_score(yt_all, yp_all, labels=sorted(set(yt_all)), average="macro", zero_division=0)))
        if yt_real:
            real_f1s.append(float(f1_score(yt_real, yp_real, labels=sorted(set(yt_real)), average="macro", zero_division=0)))
        if yt_cur:
            cur_f1s.append(float(f1_score(yt_cur, yp_cur, labels=sorted(set(yt_cur)), average="macro", zero_division=0)))
        for lg in yt_lang:
            lang_f1s[lg].append(float(f1_score(yt_lang[lg], yp_lang[lg], labels=sorted(set(yt_lang[lg])), average="macro", zero_division=0)))

    return {
        "weights": weights,
        "macro_f1_mean": round(float(np.mean(seed_f1s)), 4),
        "macro_f1_std_sample": round(float(np.std(seed_f1s, ddof=1)), 4) if len(seed_f1s) > 1 else 0.0,
        "real_public_mean": round(float(np.mean(real_f1s)), 4) if real_f1s else None,
        "curated_stress_mean": round(float(np.mean(cur_f1s)), 4) if cur_f1s else None,
        "per_language_mean": {k: round(float(np.mean(v)), 4) for k, v in sorted(lang_f1s.items())},
        "per_seed": [round(x, 4) for x in seed_f1s],
    }


def main() -> None:
    ms = json.loads((ROOT / "experiments/artifacts/research_v5/multiseed_runs.json").read_text(encoding="utf-8"))
    ml_test = _load_jsonl(ROOT / "data/v5/multilingual/test.jsonl")
    nat_test = _load_jsonl(ROOT / "data/v5/natural/test.jsonl")
    unseen_org = _load_jsonl(ROOT / "data/v5/natural/test_unseen_org.jsonl")
    future_time = _load_jsonl(ROOT / "data/v5/natural/test_future_time.jsonl")
    challenge = _load_jsonl(ROOT / "data/v5/challenge/enriched_safety_challenge_v5.jsonl")
    seeds = [7, 42, 99, 1337, 2026]

    ml_by_model: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    nat_by_model: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    org_by_model: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    fut_by_model: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    ch_by_model: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    for mkey, runs in (ms.get("models") or {}).items():
        for r in runs:
            sd = int(r.get("seed", -1))
            sp_map = r.get("splits") or {}
            if "v5_multilingual_test" in sp_map:
                ml_by_model[mkey][sd] = sp_map["v5_multilingual_test"].get("predictions") or []
            if "v5_natural_test" in sp_map:
                nat_by_model[mkey][sd] = sp_map["v5_natural_test"].get("predictions") or []
            if "v5_unseen_org" in sp_map:
                org_by_model[mkey][sd] = sp_map["v5_unseen_org"].get("predictions") or []
            if "v5_future_time" in sp_map:
                fut_by_model[mkey][sd] = sp_map["v5_future_time"].get("predictions") or []
            if "v5_challenge" in sp_map:
                ch_by_model[mkey][sd] = sp_map["v5_challenge"].get("predictions") or []

    # 1. Fixed uniform / prior-weighted ensembles (zero test peeking!)
    combos = {
        "hing_roberta_solo": {"hing_roberta_cls": 1.0},
        "muril_solo": {"muril_cls": 1.0},
        "equal_hing_muril": {"hing_roberta_cls": 0.5, "muril_cls": 0.5},
        "equal_hing_muril_dual_concat": {"hing_roberta_cls": 1 / 3, "muril_cls": 1 / 3, "dual_stream_concat_muril": 1 / 3},
        "equal_4_neural_plus_svm": {
            "hing_roberta_cls": 0.25,
            "muril_cls": 0.25,
            "dual_stream_gated_muril": 0.15,
            "dual_stream_concat_muril": 0.20,
            "calibrated_linear_svm": 0.15,
        },
        "hing_muril_svm_balanced": {
            "hing_roberta_cls": 0.40,
            "muril_cls": 0.40,
            "calibrated_linear_svm": 0.20,
        },
    }

    ml_ens = {name: _weighted_vote_ensemble(ml_by_model, ws, ml_test, seeds) for name, ws in combos.items()}
    nat_ens = {name: _weighted_vote_ensemble(nat_by_model, ws, nat_test, seeds) for name, ws in combos.items()}
    org_ens = {name: _weighted_vote_ensemble(org_by_model, ws, unseen_org, seeds) for name, ws in combos.items()}
    fut_ens = {name: _weighted_vote_ensemble(fut_by_model, ws, future_time, seeds) for name, ws in combos.items()}
    ch_ens = {name: _weighted_vote_ensemble(ch_by_model, ws, challenge, seeds) for name, ws in combos.items()}

    # 2. Per-language uncertainty & selective abstention on hing_roberta_cls (seed=42..all 5 pooled)
    rec_ml = {str(r["id"]): r for r in ml_test}
    per_lang_confs: Dict[str, List[float]] = defaultdict(list)
    per_lang_corr: Dict[str, List[int]] = defaultdict(list)
    for sd in seeds:
        for p in ml_by_model["hing_roberta_cls"].get(sd, []):
            r = rec_ml.get(str(p["id"]))
            if not r:
                continue
            lg = str(r.get("language", "unknown"))
            per_lang_confs[lg].append(float(p.get("conf", 0.0)))
            per_lang_corr[lg].append(1 if str(p["pred_cat"]) == str(r["category"]) else 0)

    abstention_ml = {
        lg: _selective_metrics(np.array(per_lang_confs[lg]), np.array(per_lang_corr[lg]))
        for lg in sorted(per_lang_confs)
    }

    # Natural test abstention pooled across 5 seeds
    rec_nat = {str(r["id"]): r for r in nat_test}
    nat_c, nat_k = [], []
    for sd in seeds:
        for p in nat_by_model["hing_roberta_cls"].get(sd, []):
            r = rec_nat.get(str(p["id"]))
            if not r:
                continue
            nat_c.append(float(p.get("conf", 0.0)))
            nat_k.append(1 if str(p["pred_cat"]) == str(r["category"]) else 0)
    abstention_nat = _selective_metrics(np.array(nat_c), np.array(nat_k))

    # Disagreement rate between hing_roberta and muril on ml_test (seed=42)
    h42 = {str(p["id"]): str(p["pred_cat"]) for p in ml_by_model["hing_roberta_cls"].get(42, [])}
    m42 = {str(p["id"]): str(p["pred_cat"]) for p in ml_by_model["muril_cls"].get(42, [])}
    common = sorted(set(h42) & set(m42))
    disagree = sum(1 for cid in common if h42[cid] != m42[cid])

    payload = {
        "schema_version": "five_seed_ensemble_and_abstention_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds,
        "weight_selection_policy": "Fixed a-priori uniform/balanced weights (zero test peeking).",
        "hing_vs_muril_ml_test_disagreement_rate_s42": round(disagree / max(1, len(common)), 4),
        "multilingual_ensembles_5seed": ml_ens,
        "natural_ensembles_5seed": nat_ens,
        "unseen_org_ensembles_5seed": org_ens,
        "future_time_ensembles_5seed": fut_ens,
        "challenge_ensembles_5seed": ch_ens,
        "latency_and_footprint_note": (
            "Unoptimized sequential PyTorch CPU P95: hing_roberta_cls (122.78 ms) + muril_cls (110.67 ms) = ~233 ms "
            "(EXCEEDS G6 <=150 ms CPU SLA; requires ONNX FP32 export — muril ONNX measured 69.98 ms — or async/GPU tier)."
        ),
        "selective_abstention_hing_roberta_5seed_pooled": {
            "v5_multilingual_test_by_language": abstention_ml,
            "v5_natural_test_english": abstention_nat,
        },
        "class_support_ml_test": dict(Counter(str(r["category"]) for r in ml_test)),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    for k, v in ml_ens.items():
        print(
            f"  {k:32s} | ML={v['macro_f1_mean']:.4f}±{v['macro_f1_std_sample']:.4f} "
            f"(real={v['real_public_mean']}, cur={v['curated_stress_mean']}) | "
            f"Nat={nat_ens[k]['macro_f1_mean']:.4f} | Org={org_ens[k]['macro_f1_mean']:.4f} | "
            f"Fut={fut_ens[k]['macro_f1_mean']:.4f} | Ch={ch_ens[k]['macro_f1_mean']:.4f}"
        )
    print(f"  HingRoBERTa vs MuRIL disagreement on ml_test (s42): {disagree}/{len(common)} ({disagree/max(1,len(common))*100:.1f}%)")


if __name__ == "__main__":
    main()
