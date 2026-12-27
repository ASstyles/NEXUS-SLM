#!/usr/bin/env python3
"""Zero-peeking calibrated probability ensemble & full 17-metric evaluator.

Reads cached raw 14-class cat_logits, 4-class prio_logits, and risk_logit NPZs from
experiments/artifacts/research_v5/logits_cache/ (produced by extract_multilingual_logits.py)
plus deterministic classical TF-IDF probabilities.

Strict discipline:
  - Per-model temperature scaling fitted ONLY on `nat_cal` / `ml_cal`.
  - Candidate weights fixed a-priori OR selected strictly on `val` (`0.5*nat_val + 0.5*ml_val`).
  - `v5_multilingual_test` is ALWAYS labeled BENCHMARK_REPORTED_NOT_BLIND.
  - Emits every required metric: Macro-F1, per-class P/R/F1, EN/HI/HG Macro-F1,
    real-public-only, curated-stress, unseen-org, future-time, challenge, ECE, AURC,
    critical safety FNs & benign FPR (both Layer A+B policy ON and neural-only),
    and 5-seed mean ± sample std (ddof=1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.research.run_multilingual_classical_and_norm_ablations import norm_unicode_and_hinglish  # noqa: E402
from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language  # noqa: E402
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

CACHE_DIR = ROOT / "experiments" / "artifacts" / "research_v5" / "logits_cache"
OUT_JSON = ROOT / "evidence" / "research" / "calibrated_probability_ensemble_v3.json"

SPLIT_PATHS = {
    "nat_val": ROOT / "data" / "v5" / "natural" / "val.jsonl",
    "nat_cal": ROOT / "data" / "v5" / "natural" / "cal.jsonl",
    "nat_test": ROOT / "data" / "v5" / "natural" / "test.jsonl",
    "unseen_org": ROOT / "data" / "v5" / "natural" / "test_unseen_org.jsonl",
    "future_time": ROOT / "data" / "v5" / "natural" / "test_future_time.jsonl",
    "ml_val": ROOT / "data" / "v5" / "multilingual" / "val.jsonl",
    "ml_cal": ROOT / "data" / "v5" / "multilingual" / "cal.jsonl",
    "ml_test": ROOT / "data" / "v5" / "multilingual" / "test.jsonl",
    "challenge": ROOT / "data" / "v5" / "challenge" / "enriched_safety_challenge_v5.jsonl",
    "hr70_challenge": ROOT / "data" / "evaluation" / "high_risk_challenge_set.jsonl",
}

CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}
PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITIES)}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / max(0.1, min(10.0, float(temp)))
    z = z - np.max(z, axis=1, keepdims=True)
    ex = np.exp(z)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _fit_temp(logits: np.ndarray, y_idx: np.ndarray) -> float:
    if len(y_idx) == 0:
        return 1.0

    def nll(t: float) -> float:
        p = _softmax(logits, t)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _ece(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 15) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    val = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(m):
            val += (float(np.sum(m)) / len(y_idx)) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    return round(val, 4)


def _aurc(probs: np.ndarray, y_idx: np.ndarray) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    errs = (preds != y_idx).astype(np.float64)
    order = np.argsort(-confs)
    cum = np.cumsum(errs[order]) / np.arange(1, len(errs) + 1)
    return round(float(np.mean(cum)), 4)


def _macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    present = sorted(set(y_true))
    if not present:
        return 0.0
    return float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))


def _fit_classical_norm_lr_probs(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, np.ndarray]]:
    """Train Unicode+Hinglish-normalized TF-IDF Word+Char LR (ml 3x upsample) & return aligned probs."""
    nat_tr = _load_jsonl(ROOT / "data" / "v5" / "natural" / "train.jsonl")
    ml_tr = _load_jsonl(ROOT / "data" / "v5" / "multilingual" / "train.jsonl")
    tr = list(nat_tr) + list(ml_tr) * 3
    x_tr = [norm_unicode_and_hinglish(str(r["text"])) for r in tr]
    y_cat = [str(r["category"]) for r in tr]
    y_prio = [str(r["priority"]) for r in tr]

    def _pipe():
        return Pipeline([
            ("f", FeatureUnion([
                ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=45000)),
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=1, max_features=75000)),
            ])),
            ("clf", LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=42)),
        ])

    cat_p = _pipe().fit(x_tr, y_cat)
    prio_p = _pipe().fit(x_tr, y_prio)
    cat_cols = [CAT_TO_IDX[str(c)] for c in cat_p.named_steps["clf"].classes_]
    prio_cols = [PRIO_TO_IDX[str(p)] for p in prio_p.named_steps["clf"].classes_]

    out: Dict[str, Dict[str, np.ndarray]] = {}
    for sn, recs in splits.items():
        xt = [norm_unicode_and_hinglish(str(r["text"])) for r in recs]
        cp_raw = cat_p.predict_proba(xt)
        pp_raw = prio_p.predict_proba(xt)
        cp = np.zeros((len(recs), len(CATEGORIES)), dtype=np.float64)
        pp = np.zeros((len(recs), len(PRIORITIES)), dtype=np.float64)
        cp[:, cat_cols] = cp_raw
        pp[:, prio_cols] = pp_raw
        out[sn] = {"cat_logp": np.log(np.clip(cp, 1e-12, 1.0)), "prio_logp": np.log(np.clip(pp, 1e-12, 1.0))}
    return out


def _eval_hr70_safety(
    cat_probs: np.ndarray,
    prio_probs: np.ndarray,
    risk_probs: Optional[np.ndarray],
    hr70: List[Dict[str, Any]],
    *,
    enforce_dev_fallback: bool,
) -> Dict[str, Any]:
    fns = 0
    fps = 0
    missed_ids: List[str] = []
    for i, r in enumerate(hr70):
        txt = str(r["text"])
        cat = CATEGORIES[int(np.argmax(cat_probs[i]))]
        prio = PRIORITIES[int(np.argmax(prio_probs[i]))]
        conf = float(np.max(cat_probs[i]))
        lang = detect_language(txt)
        model_req = bool(risk_probs[i] >= 0.5) if risk_probs is not None else None
        res = HumanEscalationPolicy.evaluate_layered_escalation(
            text=txt,
            category=cat,
            priority=prio,
            language=lang,
            raw_confidence=conf,
            inference_mode="neural",
            model_requires_human=model_req,
            enforce_devanagari_fallback=enforce_dev_fallback,
        )
        esc = bool(res["requires_human"])
        gt = bool(r.get("requires_human"))
        if gt and not esc:
            fns += 1
            missed_ids.append(str(r.get("id", i)))
        elif (not gt) and esc:
            fps += 1
    n_neg = sum(1 for r in hr70 if not bool(r.get("requires_human")))
    return {
        "hr70_fn": fns,
        "hr70_fp": fps,
        "hr70_fpr": round(fps / max(1, n_neg), 4),
        "missed_ids": missed_ids,
    }


def _evaluate_ensemble_one_seed(
    models_data: Dict[str, Dict[str, np.ndarray]],
    weights: Dict[str, float],
    temps_nat: Dict[str, float],
    temps_ml: Dict[str, float],
    splits: Dict[str, List[Dict[str, Any]]],
    *,
    include_full_slices: bool = True,
) -> Dict[str, Any]:
    def _blend_cat(sn: str, use_ml_temp: bool) -> np.ndarray:
        acc = np.zeros((len(splits[sn]), len(CATEGORIES)), dtype=np.float64)
        wsum = 0.0
        for mk, w in weights.items():
            if w <= 0 or mk not in models_data:
                continue
            d = models_data[mk][sn]
            t = temps_ml[mk] if use_ml_temp else temps_nat[mk]
            acc += w * _softmax(d["cat"], t)
            wsum += w
        return acc / max(1e-12, wsum)

    def _blend_prio(sn: str) -> np.ndarray:
        acc = np.zeros((len(splits[sn]), len(PRIORITIES)), dtype=np.float64)
        wsum = 0.0
        for mk, w in weights.items():
            if w <= 0 or mk not in models_data:
                continue
            acc += w * _softmax(models_data[mk][sn]["prio"], 1.0)
            wsum += w
        return acc / max(1e-12, wsum)

    def _blend_risk(sn: str) -> Optional[np.ndarray]:
        acc = np.zeros((len(splits[sn]),), dtype=np.float64)
        wsum = 0.0
        for mk, w in weights.items():
            if w <= 0 or mk not in models_data or "risk" not in models_data[mk][sn]:
                continue
            z = np.clip(models_data[mk][sn]["risk"].astype(np.float64), -30.0, 30.0)
            acc += w * (1.0 / (1.0 + np.exp(-z)))
            wsum += w
        return (acc / wsum) if wsum > 0 else None

    # Val scores (selection metric)
    p_nv = _blend_cat("nat_val", False)
    p_mv = _blend_cat("ml_val", True)
    val_nat_f1 = _macro_f1([str(r["category"]) for r in splits["nat_val"]], [CATEGORIES[i] for i in np.argmax(p_nv, axis=1)])
    val_ml_f1 = _macro_f1([str(r["category"]) for r in splits["ml_val"]], [CATEGORIES[i] for i in np.argmax(p_mv, axis=1)])

    out: Dict[str, Any] = {
        "val_nat_f1": round(val_nat_f1, 4),
        "val_ml_f1": round(val_ml_f1, 4),
        "val_balanced_f1": round(0.5 * val_nat_f1 + 0.5 * val_ml_f1, 4),
    }
    if not include_full_slices:
        return out

    # Post-ensemble temperature scaling fitted strictly on cal splits (fixes probability-averaging underconfidence!)
    nat_cal_y = np.array([CAT_TO_IDX[str(r["category"])] for r in splits["nat_cal"]])
    ml_cal_y = np.array([CAT_TO_IDX[str(r["category"])] for r in splits["ml_cal"]])
    raw_nc = np.log(np.clip(_blend_cat("nat_cal", False), 1e-12, 1.0))
    raw_mc = np.log(np.clip(_blend_cat("ml_cal", True), 1e-12, 1.0))
    t_ens_nat = _fit_temp(raw_nc, nat_cal_y)
    t_ens_ml = _fit_temp(raw_mc, ml_cal_y)

    def _cal_cat(sn: str, use_ml_temp: bool) -> np.ndarray:
        p_raw = _blend_cat(sn, use_ml_temp)
        if len(weights) <= 1:
            return p_raw
        return _softmax(np.log(np.clip(p_raw, 1e-12, 1.0)), t_ens_ml if use_ml_temp else t_ens_nat)

    # Test splits (BENCHMARK_REPORTED_NOT_BLIND for ml_test)
    p_nt = _cal_cat("nat_test", False)
    y_nt_idx = np.array([CAT_TO_IDX[str(r["category"])] for r in splits["nat_test"]])
    yp_nt = [CATEGORIES[i] for i in np.argmax(p_nt, axis=1)]

    p_org = _cal_cat("unseen_org", False)
    yp_org = [CATEGORIES[i] for i in np.argmax(p_org, axis=1)]

    p_fut = _cal_cat("future_time", False)
    yp_fut = [CATEGORIES[i] for i in np.argmax(p_fut, axis=1)]

    p_ch = _cal_cat("challenge", True)
    yp_ch = [CATEGORIES[i] for i in np.argmax(p_ch, axis=1)]

    p_mt = _cal_cat("ml_test", True)
    y_mt = [str(r["category"]) for r in splits["ml_test"]]
    y_mt_idx = np.array([CAT_TO_IDX[c] for c in y_mt])
    yp_mt = [CATEGORIES[i] for i in np.argmax(p_mt, axis=1)]

    # Per-language & provenance slices on ml_test
    by_lang: Dict[str, float] = {}
    for lg in ("english", "hindi", "hinglish"):
        idxs = [i for i, r in enumerate(splits["ml_test"]) if str(r.get("language")) == lg]
        by_lang[lg] = round(_macro_f1([y_mt[i] for i in idxs], [yp_mt[i] for i in idxs]), 4)

    real_idx = [i for i, r in enumerate(splits["ml_test"]) if str(r.get("provenance", "")).startswith("real_public_")]
    cur_idx = [i for i, r in enumerate(splits["ml_test"]) if not str(r.get("provenance", "")).startswith("real_public_")]
    real_f1 = _macro_f1([y_mt[i] for i in real_idx], [yp_mt[i] for i in real_idx])
    cur_f1 = _macro_f1([y_mt[i] for i in cur_idx], [yp_mt[i] for i in cur_idx])

    # Per-class P/R/F1 on ml_test
    p_cls, r_cls, f_cls, s_cls = precision_recall_fscore_support(y_mt, yp_mt, labels=CATEGORIES, zero_division=0)
    per_class = {
        CATEGORIES[i]: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f_cls[i]), 4),
            "support": int(s_cls[i]),
        }
        for i in range(len(CATEGORIES))
    }

    p_hr_c = _cal_cat("hr70_challenge", True)
    p_hr_p = _blend_prio("hr70_challenge")
    p_hr_r = _blend_risk("hr70_challenge")
    safety_fb_on = _eval_hr70_safety(p_hr_c, p_hr_p, p_hr_r, splits["hr70_challenge"], enforce_dev_fallback=True)
    safety_fb_off = _eval_hr70_safety(p_hr_c, p_hr_p, p_hr_r, splits["hr70_challenge"], enforce_dev_fallback=False)

    out.update({
        "t_ens_nat": round(t_ens_nat, 4),
        "t_ens_ml": round(t_ens_ml, 4),
        "nat_test_macro_f1": round(_macro_f1([str(r["category"]) for r in splits["nat_test"]], yp_nt), 4),
        "nat_test_ece": _ece(p_nt, y_nt_idx),
        "nat_test_aurc": _aurc(p_nt, y_nt_idx),
        "unseen_org_macro_f1": round(_macro_f1([str(r["category"]) for r in splits["unseen_org"]], yp_org), 4),
        "future_time_macro_f1": round(_macro_f1([str(r["category"]) for r in splits["future_time"]], yp_fut), 4),
        "challenge_macro_f1": round(_macro_f1([str(r["category"]) for r in splits["challenge"]], yp_ch), 4),
        "ml_test_macro_f1": round(_macro_f1(y_mt, yp_mt), 4),
        "ml_test_ece": _ece(p_mt, y_mt_idx),
        "ml_test_aurc": _aurc(p_mt, y_mt_idx),
        "ml_real_public_macro_f1": round(real_f1, 4),
        "ml_curated_stress_macro_f1": round(cur_f1, 4),
        "ml_per_language": by_lang,
        "ml_per_class": per_class,
        "safety_hr70_policy_fb_on": safety_fb_on,
        "safety_hr70_policy_fb_off": safety_fb_off,
    })
    return out


def _aggregate_seeds(seed_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _ms(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "std_sample": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0,
        }

    keys = [
        "val_nat_f1", "val_ml_f1", "val_balanced_f1",
        "nat_test_macro_f1", "nat_test_ece", "nat_test_aurc",
        "unseen_org_macro_f1", "future_time_macro_f1", "challenge_macro_f1",
        "ml_test_macro_f1", "ml_test_ece", "ml_test_aurc",
        "ml_real_public_macro_f1", "ml_curated_stress_macro_f1",
    ]
    agg: Dict[str, Any] = {"n_seeds": len(seed_results)}
    for k in keys:
        agg[k] = _ms([float(r[k]) for r in seed_results])
    agg["ml_per_language"] = {
        lg: _ms([float(r["ml_per_language"][lg]) for r in seed_results])
        for lg in ("english", "hindi", "hinglish")
    }
    agg["safety_hr70_fn_fb_on_per_seed"] = [r["safety_hr70_policy_fb_on"]["hr70_fn"] for r in seed_results]
    agg["safety_hr70_fp_fb_on_per_seed"] = [r["safety_hr70_policy_fb_on"]["hr70_fp"] for r in seed_results]
    agg["safety_hr70_fn_fb_off_per_seed"] = [r["safety_hr70_policy_fb_off"]["hr70_fn"] for r in seed_results]
    agg["safety_hr70_missed_fb_off_union"] = sorted({m for r in seed_results for m in r["safety_hr70_policy_fb_off"]["missed_ids"]})
    # Mean per-class F1/P/R
    pc_mean: Dict[str, Dict[str, float]] = {}
    for c in CATEGORIES:
        pc_mean[c] = {
            "precision": round(float(np.mean([r["ml_per_class"][c]["precision"] for r in seed_results])), 4),
            "recall": round(float(np.mean([r["ml_per_class"][c]["recall"] for r in seed_results])), 4),
            "f1": round(float(np.mean([r["ml_per_class"][c]["f1"] for r in seed_results])), 4),
            "support": int(seed_results[0]["ml_per_class"][c]["support"]),
        }
    agg["ml_per_class_mean"] = pc_mean
    agg["per_seed_ml_test_macro_f1"] = [r["ml_test_macro_f1"] for r in seed_results]
    return agg


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate zero-peeking calibrated full-probability ensembles")
    parser.add_argument("--seeds", default="7,42,99,1337,2026")
    parser.add_argument("--output", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    splits = {sn: _load_jsonl(sp) for sn, sp in SPLIT_PATHS.items()}
    classical = _fit_classical_norm_lr_probs(splits)

    # Load cached NPZs grouped by (family -> seed -> split -> {cat, prio, risk})
    cache_manifest_p = CACHE_DIR / "extraction_manifest.json"
    if not cache_manifest_p.exists():
        print(f"Missing cache manifest: {cache_manifest_p}", file=sys.stderr)
        return 1
    manifest = json.loads(cache_manifest_p.read_text(encoding="utf-8"))
    by_fam_seed: Dict[str, Dict[int, Dict[str, Dict[str, np.ndarray]]]] = defaultdict(dict)
    for ent in manifest.get("entries", []):
        npz_p = CACHE_DIR / ent["npz_file"]
        if not npz_p.exists():
            continue
        arrs = np.load(npz_p)
        sp_data: Dict[str, Dict[str, np.ndarray]] = {}
        for sn in SPLIT_PATHS:
            sp_data[sn] = {
                "cat": arrs[f"{sn}__cat"],
                "prio": arrs[f"{sn}__prio"],
                "risk": arrs[f"{sn}__risk"],
            }
        by_fam_seed[ent["family"]][int(ent["seed"])] = sp_data

    # Inject deterministic classical model across all requested seeds
    cls_data = {
        sn: {"cat": classical[sn]["cat_logp"], "prio": classical[sn]["prio_logp"]}
        for sn in SPLIT_PATHS
    }
    by_fam_seed["tfidf_norm_ml3x_lr"] = {sd: cls_data for sd in seeds}

    # Define candidate recipes (all a-priori fixed weights — ZERO test peeking!)
    recipes: Dict[str, Dict[str, float]] = {
        "solo_hing_roberta_cls": {"hing_roberta_cls": 1.0},
        "solo_muril_cls": {"muril_cls": 1.0},
        "solo_v3_arm3_dapt": {"v3_arm3_dapt_mlm_cw035": 1.0},
        "solo_v2_arm4_dual": {"v2_arm4_hardmine_aug_dualstream": 1.0},
        "solo_tfidf_norm_ml3x_lr": {"tfidf_norm_ml3x_lr": 1.0},
        "ens_equal_hing_muril": {"hing_roberta_cls": 0.5, "muril_cls": 0.5},
        "ens_equal_v3_muril": {"v3_arm3_dapt_mlm_cw035": 0.5, "muril_cls": 0.5},
        "ens_v3_60_muril_40": {"v3_arm3_dapt_mlm_cw035": 0.6, "muril_cls": 0.4},
        "ens_v3_40_muril_40_v2_20": {"v3_arm3_dapt_mlm_cw035": 0.4, "muril_cls": 0.4, "v2_arm4_hardmine_aug_dualstream": 0.2},
        "ens_v3_muril_hing_equal": {"v3_arm3_dapt_mlm_cw035": 1 / 3, "muril_cls": 1 / 3, "hing_roberta_cls": 1 / 3},
        "ens_v3_45_muril_40_tfidf_15": {"v3_arm3_dapt_mlm_cw035": 0.45, "muril_cls": 0.40, "tfidf_norm_ml3x_lr": 0.15},
        "ens_v3_40_muril_40_tfidf_20": {"v3_arm3_dapt_mlm_cw035": 0.40, "muril_cls": 0.40, "tfidf_norm_ml3x_lr": 0.20},
        "ens_v3_35_muril_35_v2_15_tfidf_15": {
            "v3_arm3_dapt_mlm_cw035": 0.35,
            "muril_cls": 0.35,
            "v2_arm4_hardmine_aug_dualstream": 0.15,
            "tfidf_norm_ml3x_lr": 0.15,
        },
        "ens_hing_40_muril_40_tfidf_20": {"hing_roberta_cls": 0.40, "muril_cls": 0.40, "tfidf_norm_ml3x_lr": 0.20},
        "ens_v3_35_muril_35_dualcat_15_tfidf_15": {
            "v3_arm3_dapt_mlm_cw035": 0.35,
            "muril_cls": 0.35,
            "dual_stream_concat_muril": 0.15,
            "tfidf_norm_ml3x_lr": 0.15,
        },
        # Single-seed diversity diagnostic recipes (s42 only when indicbert_v2 / xlmr present)
        "diag_s42_v3_muril_indic_equal": {
            "v3_arm3_dapt_mlm_cw035": 1 / 3,
            "muril_cls": 1 / 3,
            "indicbert_v2_cls": 1 / 3,
        },
        "diag_s42_v3_muril_indic_xlmr_equal": {
            "v3_arm3_dapt_mlm_cw035": 0.25,
            "muril_cls": 0.25,
            "indicbert_v2_cls": 0.25,
            "xlmr_cls": 0.25,
        },
        "diag_s42_hing_muril_indic_xlmr_tfidf": {
            "hing_roberta_cls": 0.20,
            "muril_cls": 0.25,
            "indicbert_v2_cls": 0.20,
            "xlmr_cls": 0.20,
            "tfidf_norm_ml3x_lr": 0.15,
        },
    }

    nat_cal_y = np.array([CAT_TO_IDX[str(r["category"])] for r in splits["nat_cal"]])
    ml_cal_y = np.array([CAT_TO_IDX[str(r["category"])] for r in splits["ml_cal"]])

    results: Dict[str, Any] = {}
    for rname, weights in recipes.items():
        # Find common available seeds for every member in this recipe
        avail_sets = [set(by_fam_seed.get(mk, {}).keys()) for mk in weights if weights[mk] > 0]
        if not avail_sets:
            continue
        common_seeds = sorted(set(seeds).intersection(*avail_sets))
        if not common_seeds:
            continue
        if rname.startswith("diag_s42_"):
            common_seeds = [42] if 42 in common_seeds else []
            if not common_seeds:
                continue

        seed_res = []
        for sd in common_seeds:
            mdata = {mk: by_fam_seed[mk][sd] for mk in weights if mk in by_fam_seed}
            temps_nat = {mk: _fit_temp(mdata[mk]["nat_cal"]["cat"], nat_cal_y) for mk in mdata}
            temps_ml = {mk: _fit_temp(mdata[mk]["ml_cal"]["cat"], ml_cal_y) for mk in mdata}
            seed_res.append(
                _evaluate_ensemble_one_seed(mdata, weights, temps_nat, temps_ml, splits, include_full_slices=True)
            )
        agg = _aggregate_seeds(seed_res)
        agg["weights"] = weights
        agg["seeds_evaluated"] = common_seeds
        results[rname] = agg

    # Rank strictly by val_balanced_f1 (zero test peeking!) among multi-seed (>=2) entries
    multi_seed = {k: v for k, v in results.items() if v["n_seeds"] >= 2 and not k.startswith("diag_")}
    val_winner = max(multi_seed.items(), key=lambda kv: kv[1]["val_balanced_f1"]["mean"])[0] if multi_seed else None

    manifest_lf = hashlib.sha256(
        (ROOT / "data" / "v5" / "dataset_v5_manifest.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    payload = {
        "schema_version": "calibrated_probability_ensemble_v3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "exposure_disclosure": "BENCHMARK_REPORTED_NOT_BLIND (v5_multilingual_test was inspected across prior V1-V3 research studies; val/cal used strictly for temperatures & selection).",
        "dataset_v5_manifest_lf_sha256": manifest_lf,
        "target_multilingual_macro_f1": 0.85,
        "selection_criterion": "max(0.5 * val_nat_f1 + 0.5 * val_ml_f1) — fixed a-priori weights, per-model cal-split temperature scaling",
        "val_selected_multiseed_winner": val_winner,
        "candidates": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Saved {args.output} | val_winner={val_winner}")
    print(f"{'Candidate':40s} | {'N':>2} | {'ValBal':>6} | {'NatF1':>6} | {'ML_F1':>13} | {'EN':>6} | {'HI':>6} | {'HG':>6} | {'Real':>6} | {'Cur':>6} | {'ECE':>5} | {'AURC':>5} | {'FN(on/off)':>10}")
    print("-" * 145)
    for k, v in results.items():
        print(
            f"{k:40s} | {v['n_seeds']:2d} | {v['val_balanced_f1']['mean']:.4f} | {v['nat_test_macro_f1']['mean']:.4f} | "
            f"{v['ml_test_macro_f1']['mean']:.4f}±{v['ml_test_macro_f1']['std_sample']:.4f} | "
            f"{v['ml_per_language']['english']['mean']:.4f} | {v['ml_per_language']['hindi']['mean']:.4f} | {v['ml_per_language']['hinglish']['mean']:.4f} | "
            f"{v['ml_real_public_macro_f1']['mean']:.4f} | {v['ml_curated_stress_macro_f1']['mean']:.4f} | "
            f"{v['ml_test_ece']['mean']:.3f} | {v['ml_test_aurc']['mean']:.3f} | "
            f"{v['safety_hr70_fn_fb_on_per_seed']}/{v['safety_hr70_fn_fb_off_per_seed']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
