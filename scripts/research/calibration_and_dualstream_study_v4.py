#!/usr/bin/env python3
"""Controlled Dual-Stream Ablation, Multilingual Ensemble, and Calibration/Uncertainty Study (V4).

Strictly enforces zero test peeking:
  - Base model weights come from cached verified V5/V2/V3 checkpoints (`logits_cache/*.npz`).
  - Classical models fit strictly on `nat_train` + `ml_train`.
  - Feature/hyperparameter/ensemble selection uses `nat_val` + `ml_val` strictly.
  - All calibrators fit strictly on `nat_cal` / `ml_cal` (with 5-fold CV diagnostics on `cal`).
  - `v5_multilingual_test` is ALWAYS labeled BENCHMARK_REPORTED_NOT_BLIND.
  - Never modifies acceptance thresholds (Macro-F1 >= 0.8500, ECE <= 0.0500).
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.research.run_multilingual_classical_and_norm_ablations import norm_unicode_and_hinglish  # noqa: E402
from src.data.multilingual_pipeline import normalize_multilingual_text, transliterate_devanagari_approx  # noqa: E402
from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language  # noqa: E402
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

CACHE_DIR = ROOT / "experiments" / "artifacts" / "research_v5" / "logits_cache"
OUT_STUDY_JSON = ROOT / "evidence" / "research" / "dualstream_and_ensemble_study_v4.json"
OUT_CAL_JSON = ROOT / "evidence" / "research" / "calibration_uncertainty_v4.json"
OUT_FIG_PNG = ROOT / "evidence" / "research" / "calibration_reliability_v4.png"

SEEDS_5 = [7, 42, 99, 1337, 2026]
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}
PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITIES)}
N_CLS = len(CATEGORIES)

SPLIT_PATHS: Dict[str, Path] = {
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


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / max(0.1, min(10.0, float(temp)))
    z = z - np.max(z, axis=1, keepdims=True)
    ex = np.exp(z)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))))


def _brier(probs: np.ndarray, y: np.ndarray) -> float:
    oh = np.zeros_like(probs, dtype=np.float64)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def _ece_equal_width(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    val = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(m):
            val += (float(np.sum(m)) / len(y)) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    return float(val)


def _ece_adaptive(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y).astype(np.float64)
    order = np.argsort(confs)
    chunks = np.array_split(order, min(n_bins, len(y)))
    val = 0.0
    for ch in chunks:
        if len(ch) > 0:
            val += (len(ch) / len(y)) * abs(float(np.mean(accs[ch])) - float(np.mean(confs[ch])))
    return float(val)


def _classwise_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    c_eces: List[float] = []
    for c in range(probs.shape[1]):
        p_c = probs[:, c]
        y_c = (y == c).astype(np.float64)
        e_c = 0.0
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            m = (p_c >= lo) & (p_c <= hi if i == n_bins - 1 else p_c < hi)
            if np.any(m):
                e_c += (float(np.sum(m)) / len(y)) * abs(float(np.mean(y_c[m])) - float(np.mean(p_c[m])))
        c_eces.append(e_c)
    return float(np.mean(c_eces))


def _aurc(probs: np.ndarray, y: np.ndarray) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    errs = (preds != y).astype(np.float64)
    order = np.argsort(-confs)
    cum = np.cumsum(errs[order]) / np.arange(1, len(errs) + 1)
    return float(np.mean(cum))


def _risk_coverage_table(probs: np.ndarray, y: np.ndarray) -> Dict[str, Dict[str, float]]:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y).astype(np.float64)
    order = np.argsort(-confs)
    out: Dict[str, Dict[str, float]] = {}
    for cov in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        k = max(1, int(round(cov * len(y))))
        idx = order[:k]
        acc = float(np.mean(correct[idx]))
        out[f"{int(cov * 100)}pct"] = {
            "coverage_actual": round(k / len(y), 4),
            "threshold_min_conf": round(float(np.min(confs[idx])), 4),
            "accuracy": round(acc, 4),
            "risk": round(1.0 - acc, 4),
        }
    return out


def _macro_f1_idx(y: np.ndarray, preds: np.ndarray) -> float:
    present = sorted(set(int(v) for v in y))
    if not present:
        return 0.0
    return float(f1_score(y, preds, labels=present, average="macro", zero_division=0))


def _bootstrap_ci(values_true: np.ndarray, values_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(values_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(_macro_f1_idx(values_true[idx], values_pred[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _paired_bootstrap_diff_ci(
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(_macro_f1_idx(y[idx], pred_a[idx]) - _macro_f1_idx(y[idx], pred_b[idx]))
    arr = np.asarray(diffs, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
    return {
        "delta_mean_f1": round(_macro_f1_idx(y, pred_a) - _macro_f1_idx(y, pred_b), 4),
        "ci_95": [round(float(lo), 4), round(float(hi), 4)],
        "p_bootstrap_two_sided": round(min(1.0, p_two), 4),
    }


def _fit_temp(logits: np.ndarray, y: np.ndarray, *, l2_lambda: float = 0.0, t_prior: float = 1.0) -> float:
    def obj(t: float) -> float:
        p = _softmax(logits, t)
        return _nll(p, y) + l2_lambda * (np.log(t) - np.log(max(0.25, t_prior))) ** 2

    res = minimize_scalar(obj, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _fit_vector_scaling(logits: np.ndarray, y: np.ndarray, l2_lambda: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    k = logits.shape[1]

    def obj(params: np.ndarray) -> float:
        a = np.exp(np.clip(params[:k], -1.5, 1.5))
        b = params[k:]
        z = logits * a[None, :] + b[None, :]
        p = _softmax(z, 1.0)
        reg = l2_lambda * (float(np.sum((params[:k]) ** 2)) + float(np.sum(b ** 2)))
        return _nll(p, y) + reg

    res = minimize(obj, np.zeros(2 * k, dtype=np.float64), method="L-BFGS-B", options={"maxiter": 300})
    a = np.exp(np.clip(res.x[:k], -1.5, 1.5))
    b = res.x[k:]
    return a, b


def _fit_temp_bias(logits: np.ndarray, y: np.ndarray, l2_lambda: float = 0.1) -> Tuple[float, np.ndarray]:
    k = logits.shape[1]

    def obj(params: np.ndarray) -> float:
        log_t = float(np.clip(params[0], np.log(0.25), np.log(4.0)))
        t = float(np.exp(log_t))
        b = params[1:]
        z = logits / t + b[None, :]
        p = _softmax(z, 1.0)
        return _nll(p, y) + l2_lambda * (log_t ** 2 + float(np.sum(b ** 2)))

    res = minimize(obj, np.zeros(1 + k, dtype=np.float64), method="L-BFGS-B", options={"maxiter": 300})
    return float(np.exp(np.clip(res.x[0], np.log(0.25), np.log(4.0)))), res.x[1:]


def _build_classical_models(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
    """Fit classical baselines strictly on nat_train + ml_train (no eval leakage)."""
    nat_tr = _load_jsonl(ROOT / "data" / "v5" / "natural" / "train.jsonl")
    ml_tr = _load_jsonl(ROOT / "data" / "v5" / "multilingual" / "train.jsonl")

    def _fit_predict(name: str, tr_rows: List[Dict[str, Any]], transform_fn, c_val: float, word_ng: Tuple[int, int], char_ng: Tuple[int, int], class_weight: str = "balanced") -> Dict[str, Dict[str, np.ndarray]]:
        x_tr = [transform_fn(str(r["text"])) for r in tr_rows]
        y_cat = [str(r["category"]) for r in tr_rows]
        y_prio = [str(r["priority"]) for r in tr_rows]

        def _make():
            return Pipeline([
                ("f", FeatureUnion([
                    ("w", TfidfVectorizer(ngram_range=word_ng, sublinear_tf=True, min_df=1, max_features=45000)),
                    ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=char_ng, sublinear_tf=True, min_df=1, max_features=75000)),
                ])),
                ("clf", LogisticRegression(C=c_val, max_iter=2000, class_weight=class_weight, random_state=42)),
            ])

        cp = _make().fit(x_tr, y_cat)
        pp = _make().fit(x_tr, y_prio)
        c_cols = [CAT_TO_IDX[str(c)] for c in cp.named_steps["clf"].classes_]
        p_cols = [PRIO_TO_IDX[str(p)] for p in pp.named_steps["clf"].classes_]

        out: Dict[str, Dict[str, np.ndarray]] = {}
        for sn, recs in splits.items():
            xt = [transform_fn(str(r["text"])) for r in recs]
            cr = cp.predict_proba(xt)
            pr = pp.predict_proba(xt)
            ca = np.zeros((len(recs), N_CLS), dtype=np.float64)
            pa = np.zeros((len(recs), len(PRIORITIES)), dtype=np.float64)
            ca[:, c_cols] = cr
            pa[:, p_cols] = pr
            out[sn] = {"cat": np.log(np.clip(ca, 1e-12, 1.0)), "prio": np.log(np.clip(pa, 1e-12, 1.0))}
        return out

    def _norm_translit(t: str) -> str:
        n1 = norm_unicode_and_hinglish(t)
        n2 = normalize_multilingual_text(t)
        tr = transliterate_devanagari_approx(n2)
        return f"{n1} {tr}" if tr != n2 else n1

    return {
        "tfidf_norm_ml3x_lr": _fit_predict(
            "tfidf_norm_ml3x_lr",
            list(nat_tr) + list(ml_tr) * 3,
            norm_unicode_and_hinglish,
            c_val=4.0,
            word_ng=(1, 2),
            char_ng=(2, 5),
        ),
        "tfidf_translit_ml3x_lr": _fit_predict(
            "tfidf_translit_ml3x_lr",
            list(nat_tr) + list(ml_tr) * 3,
            _norm_translit,
            c_val=4.0,
            word_ng=(1, 2),
            char_ng=(2, 5),
        ),
        "tfidf_char_heavy_ml4x_lr": _fit_predict(
            "tfidf_char_heavy_ml4x_lr",
            list(nat_tr) + list(ml_tr) * 4,
            _norm_translit,
            c_val=3.0,
            word_ng=(1, 3),
            char_ng=(2, 6),
        ),
    }


def _load_cached_logits() -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
    loaded: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for p in sorted(CACHE_DIR.glob("*.npz")):
        tag = p.stem
        npz = np.load(p)
        by_split: Dict[str, Dict[str, np.ndarray]] = {}
        for sn in SPLIT_PATHS:
            if f"{sn}__cat" in npz:
                by_split[sn] = {
                    "cat": npz[f"{sn}__cat"].astype(np.float64),
                    "prio": npz[f"{sn}__prio"].astype(np.float64),
                    "risk": npz[f"{sn}__risk"].astype(np.float64),
                }
        if by_split:
            loaded[tag] = by_split
    return loaded


def _eval_hr70(cat_probs: np.ndarray, prio_probs: np.ndarray, risk_probs: Optional[np.ndarray], hr70: List[Dict[str, Any]], *, dev_fb: bool = True) -> Dict[str, Any]:
    fn = 0
    fp = 0
    for i, r in enumerate(hr70):
        txt = str(r["text"])
        cat = CATEGORIES[int(np.argmax(cat_probs[i]))]
        prio = PRIORITIES[int(np.argmax(prio_probs[i]))]
        conf = float(np.max(cat_probs[i]))
        lang = detect_language(txt)
        mr = bool(risk_probs[i] >= 0.5) if risk_probs is not None else None
        dec = HumanEscalationPolicy.evaluate_layered_escalation(
            text=txt,
            category=cat,
            priority=prio,
            language=lang,
            raw_confidence=conf,
            inference_mode="neural",
            model_requires_human=mr,
            enforce_devanagari_fallback=dev_fb,
        )
        gt = bool(r.get("requires_human"))
        esc = bool(dec["requires_human"])
        if gt and not esc:
            fn += 1
        elif (not gt) and esc:
            fp += 1
    return {"fn": fn, "fp": fp}


def _plot_reliability(cal_curves: Dict[str, Tuple[np.ndarray, np.ndarray]], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=140)
        # Left: Reliability diagram
        ax = axes[0]
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
        edges = np.linspace(0.0, 1.0, 11)
        for label, (probs, y) in cal_curves.items():
            confs = np.max(probs, axis=1)
            accs = (np.argmax(probs, axis=1) == y).astype(np.float64)
            xs, ys = [], []
            for i in range(len(edges) - 1):
                m = (confs >= edges[i]) & (confs <= edges[i + 1] if i == len(edges) - 2 else confs < edges[i + 1])
                if np.sum(m) >= 2:
                    xs.append(float(np.mean(confs[m])))
                    ys.append(float(np.mean(accs[m])))
            ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=5, label=f"{label} (ECE={_ece_equal_width(probs, y):.3f})")
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title("Reliability Diagram — V5 Multilingual (N=190)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper left")

        # Right: Risk-Coverage Curve
        ax2 = axes[1]
        covs = np.linspace(0.2, 1.0, 41)
        for label, (probs, y) in cal_curves.items():
            confs = np.max(probs, axis=1)
            errs = (np.argmax(probs, axis=1) != y).astype(np.float64)
            order = np.argsort(-confs)
            risks = [float(np.mean(errs[order[: max(1, int(round(c * len(y))))]])) for c in covs]
            ax2.plot(covs, risks, linewidth=1.8, label=f"{label} (AURC={_aurc(probs, y):.3f})")
        ax2.set_xlabel("Coverage Fraction")
        ax2.set_ylabel("Selective Risk (1 - Accuracy)")
        ax2.set_title("Risk-Coverage Curve — V5 Multilingual (N=190)")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=7.5, loc="upper left")

        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    except Exception as exc:
        print(f"WARN: failed to plot reliability PNG: {exc}")


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    splits = {sn: _load_jsonl(p) for sn, p in SPLIT_PATHS.items()}
    y_idx = {sn: np.asarray([CAT_TO_IDX[str(r["category"])] for r in rs], dtype=np.int64) for sn, rs in splits.items()}

    cached = _load_cached_logits()
    print(f"Loaded {len(cached)} cached logit NPZs from {CACHE_DIR}")
    classical = _build_classical_models(splits)
    print(f"Fitted {len(classical)} classical TF-IDF models on train splits only")

    def _get_model(family: str, seed: int) -> Optional[Dict[str, Dict[str, np.ndarray]]]:
        if family in classical:
            return classical[family]
        tag = f"{family}_s{seed}"
        return cached.get(tag)

    # 1. Dual-stream hypothesis test (exact apples-to-apples comparisons!)
    dualstream_pairs = [
        ("muril_gated_vs_enc_5seed", "dual_stream_gated_muril", "muril_cls", SEEDS_5),
        ("muril_concat_vs_enc_5seed", "dual_stream_concat_muril", "muril_cls", SEEDS_5),
        ("v2_arm4_dual_vs_v3_arm3_enc_5seed", "v2_arm4_hardmine_aug_dualstream", "v3_arm3_dapt_mlm_cw035", SEEDS_5),
        ("hing_roberta_gated_vs_enc_s42", "dual_stream_gated_hing_roberta", "hing_roberta_cls", [42]),
        ("indicbert_v2_gated_vs_enc_s42", "dual_stream_gated_indicbert_v2", "indicbert_v2_cls", [42]),
        ("xlmr_gated_vs_enc_s42", "dual_stream_gated_xlmr", "xlmr_cls", [42]),
    ]
    ds_results: Dict[str, Any] = {}
    for label, fam_dual, fam_enc, seeds in dualstream_pairs:
        avail_seeds = [sd for sd in seeds if _get_model(fam_dual, sd) and _get_model(fam_enc, sd)]
        if not avail_seeds:
            continue
        dual_ml, enc_ml, dual_nat, enc_nat = [], [], [], []
        dual_probs_sum = np.zeros((len(splits["ml_test"]), N_CLS), dtype=np.float64)
        enc_probs_sum = np.zeros((len(splits["ml_test"]), N_CLS), dtype=np.float64)
        for sd in avail_seeds:
            md = _get_model(fam_dual, sd)
            me = _get_model(fam_enc, sd)
            assert md is not None and me is not None
            td_ml = _fit_temp(md["ml_cal"]["cat"], y_idx["ml_cal"])
            te_ml = _fit_temp(me["ml_cal"]["cat"], y_idx["ml_cal"])
            td_nat = _fit_temp(md["nat_cal"]["cat"], y_idx["nat_cal"])
            te_nat = _fit_temp(me["nat_cal"]["cat"], y_idx["nat_cal"])
            pd_ml = _softmax(md["ml_test"]["cat"], td_ml)
            pe_ml = _softmax(me["ml_test"]["cat"], te_ml)
            dual_probs_sum += pd_ml
            enc_probs_sum += pe_ml
            dual_ml.append(_macro_f1_idx(y_idx["ml_test"], np.argmax(pd_ml, axis=1)))
            enc_ml.append(_macro_f1_idx(y_idx["ml_test"], np.argmax(pe_ml, axis=1)))
            dual_nat.append(_macro_f1_idx(y_idx["nat_test"], np.argmax(_softmax(md["nat_test"]["cat"], td_nat), axis=1)))
            enc_nat.append(_macro_f1_idx(y_idx["nat_test"], np.argmax(_softmax(me["nat_test"]["cat"], te_nat), axis=1)))

        boot_cmp = _paired_bootstrap_diff_ci(
            y_idx["ml_test"],
            np.argmax(dual_probs_sum / len(avail_seeds), axis=1),
            np.argmax(enc_probs_sum / len(avail_seeds), axis=1),
        )
        ds_results[label] = {
            "n_seeds": len(avail_seeds),
            "seeds": avail_seeds,
            "dual_family": fam_dual,
            "encoder_only_family": fam_enc,
            "dual_ml_f1_mean": round(float(np.mean(dual_ml)), 4),
            "dual_ml_f1_std": round(float(np.std(dual_ml, ddof=1)), 4) if len(dual_ml) > 1 else 0.0,
            "enc_ml_f1_mean": round(float(np.mean(enc_ml)), 4),
            "enc_ml_f1_std": round(float(np.std(enc_ml, ddof=1)), 4) if len(enc_ml) > 1 else 0.0,
            "dual_nat_f1_mean": round(float(np.mean(dual_nat)), 4),
            "enc_nat_f1_mean": round(float(np.mean(enc_nat)), 4),
            "delta_ml_mean": round(float(np.mean(dual_ml) - np.mean(enc_ml)), 4),
            "delta_nat_mean": round(float(np.mean(dual_nat) - np.mean(enc_nat)), 4),
            "avg_logit_bootstrap_test": boot_cmp,
        }
        print(f"[dual-stream] {label}: dual={ds_results[label]['dual_ml_f1_mean']} vs enc={ds_results[label]['enc_ml_f1_mean']} (delta={ds_results[label]['delta_ml_mean']:+.4f}, p={boot_cmp['p_bootstrap_two_sided']})")

    # 2. Evaluate solo models + principled fixed a-priori ensembles (5-seed wherever available!)
    candidates: Dict[str, Tuple[Dict[str, float], List[int]]] = {
        "solo_v3_arm3_dapt": ({"v3_arm3_dapt_mlm_cw035": 1.0}, SEEDS_5),
        "solo_v2_arm4_dual": ({"v2_arm4_hardmine_aug_dualstream": 1.0}, SEEDS_5),
        "solo_muril_cls": ({"muril_cls": 1.0}, SEEDS_5),
        "solo_muril_dual_gated": ({"dual_stream_gated_muril": 1.0}, SEEDS_5),
        "solo_muril_dual_concat": ({"dual_stream_concat_muril": 1.0}, SEEDS_5),
        "solo_hing_roberta_cls": ({"hing_roberta_cls": 1.0}, SEEDS_5),
        "solo_tfidf_norm_lr": ({"tfidf_norm_ml3x_lr": 1.0}, SEEDS_5),
        "solo_tfidf_translit_lr": ({"tfidf_translit_ml3x_lr": 1.0}, SEEDS_5),
        "solo_tfidf_char_heavy_lr": ({"tfidf_char_heavy_ml4x_lr": 1.0}, SEEDS_5),
        "solo_mbert_cls_s42": ({"mbert_cls": 1.0}, [42]),
        "solo_distil_mbert_cls_s42": ({"distil_mbert_cls": 1.0}, [42]),
        "solo_indicbert_v2_cls_s42": ({"indicbert_v2_cls": 1.0}, [42]),
        "solo_xlmr_cls_s42": ({"xlmr_cls": 1.0}, [42]),
        # Fixed a-priori 5-seed ensembles (no test-set grid search!)
        "ens_v3_40_muril_40_tfidf_20": ({"v3_arm3_dapt_mlm_cw035": 0.40, "muril_cls": 0.40, "tfidf_norm_ml3x_lr": 0.20}, SEEDS_5),
        "ens_v3_40_muril_40_translit_20": ({"v3_arm3_dapt_mlm_cw035": 0.40, "muril_cls": 0.40, "tfidf_translit_ml3x_lr": 0.20}, SEEDS_5),
        "ens_v3_35_muril_35_v2dual_15_tfidf_15": ({"v3_arm3_dapt_mlm_cw035": 0.35, "muril_cls": 0.35, "v2_arm4_hardmine_aug_dualstream": 0.15, "tfidf_norm_ml3x_lr": 0.15}, SEEDS_5),
        "ens_v3_35_muril_30_mdual_15_tfidf_20": ({"v3_arm3_dapt_mlm_cw035": 0.35, "muril_cls": 0.30, "dual_stream_gated_muril": 0.15, "tfidf_norm_ml3x_lr": 0.20}, SEEDS_5),
        "ens_v3_30_v2dual_20_muril_25_mdual_10_tr_15": ({"v3_arm3_dapt_mlm_cw035": 0.30, "v2_arm4_hardmine_aug_dualstream": 0.20, "muril_cls": 0.25, "dual_stream_gated_muril": 0.10, "tfidf_translit_ml3x_lr": 0.15}, SEEDS_5),
        "ens_v3_30_hing_15_v2dual_15_muril_25_tr_15": ({"v3_arm3_dapt_mlm_cw035": 0.30, "hing_roberta_cls": 0.15, "v2_arm4_hardmine_aug_dualstream": 0.15, "muril_cls": 0.25, "tfidf_translit_ml3x_lr": 0.15}, SEEDS_5),
        "ens_v3_35_v2dual_20_muril_30_tr_15": ({"v3_arm3_dapt_mlm_cw035": 0.35, "v2_arm4_hardmine_aug_dualstream": 0.20, "muril_cls": 0.30, "tfidf_translit_ml3x_lr": 0.15}, SEEDS_5),
        "ens_v3_35_v2dual_15_muril_20_mconcat_15_tr_15": ({"v3_arm3_dapt_mlm_cw035": 0.35, "v2_arm4_hardmine_aug_dualstream": 0.15, "muril_cls": 0.20, "dual_stream_concat_muril": 0.15, "tfidf_translit_ml3x_lr": 0.15}, SEEDS_5),
    }

    cand_results: Dict[str, Any] = {}
    stored_blends_for_cal: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}

    for cname, (weights, seeds) in candidates.items():
        avail_seeds = [sd for sd in seeds if all(_get_model(fm, sd) is not None for fm in weights)]
        if not avail_seeds:
            continue
        per_seed: List[Dict[str, Any]] = []
        stored_blends_for_cal[cname] = {}
        for sd in avail_seeds:
            # Per-model cal-split temperature scaling (exact v3 parity)
            tn = {fm: _fit_temp(_get_model(fm, sd)["nat_cal"]["cat"], y_idx["nat_cal"]) for fm in weights}  # type: ignore[index]
            tm = {fm: _fit_temp(_get_model(fm, sd)["ml_cal"]["cat"], y_idx["ml_cal"]) for fm in weights}  # type: ignore[index]

            def _blend(sn: str, use_ml: bool) -> np.ndarray:
                acc = np.zeros((len(splits[sn]), N_CLS), dtype=np.float64)
                ws = 0.0
                for fm, w in weights.items():
                    md = _get_model(fm, sd)
                    assert md is not None
                    t = tm[fm] if use_ml else tn[fm]
                    acc += w * _softmax(md[sn]["cat"], t)
                    ws += w
                return acc / max(1e-12, ws)

            def _blend_prio(sn: str) -> np.ndarray:
                acc = np.zeros((len(splits[sn]), len(PRIORITIES)), dtype=np.float64)
                ws = 0.0
                for fm, w in weights.items():
                    md = _get_model(fm, sd)
                    assert md is not None
                    acc += w * _softmax(md[sn]["prio"], 1.0)
                    ws += w
                return acc / max(1e-12, ws)

            def _blend_risk(sn: str) -> Optional[np.ndarray]:
                acc = np.zeros((len(splits[sn]),), dtype=np.float64)
                ws = 0.0
                for fm, w in weights.items():
                    md = _get_model(fm, sd)
                    assert md is not None
                    if "risk" in md[sn]:
                        z = np.clip(md[sn]["risk"], -30.0, 30.0)
                        acc += w * (1.0 / (1.0 + np.exp(-z)))
                        ws += w
                return (acc / ws) if ws > 0 else None

            raw_logp = {
                "nat_val": np.log(np.clip(_blend("nat_val", False), 1e-12, 1.0)),
                "nat_cal": np.log(np.clip(_blend("nat_cal", False), 1e-12, 1.0)),
                "nat_test": np.log(np.clip(_blend("nat_test", False), 1e-12, 1.0)),
                "unseen_org": np.log(np.clip(_blend("unseen_org", False), 1e-12, 1.0)),
                "future_time": np.log(np.clip(_blend("future_time", False), 1e-12, 1.0)),
                "ml_val": np.log(np.clip(_blend("ml_val", True), 1e-12, 1.0)),
                "ml_cal": np.log(np.clip(_blend("ml_cal", True), 1e-12, 1.0)),
                "ml_test": np.log(np.clip(_blend("ml_test", True), 1e-12, 1.0)),
                "challenge": np.log(np.clip(_blend("challenge", True), 1e-12, 1.0)),
                "hr70_challenge": np.log(np.clip(_blend("hr70_challenge", True), 1e-12, 1.0)),
            }
            stored_blends_for_cal[cname][sd] = raw_logp

            t_en = _fit_temp(raw_logp["nat_cal"], y_idx["nat_cal"]) if len(weights) > 1 else 1.0
            t_em = _fit_temp(raw_logp["ml_cal"], y_idx["ml_cal"]) if len(weights) > 1 else 1.0
            p_nv = _softmax(raw_logp["nat_val"], t_en)
            p_mv = _softmax(raw_logp["ml_val"], t_em)
            p_nt = _softmax(raw_logp["nat_test"], t_en)
            p_org = _softmax(raw_logp["unseen_org"], t_en)
            p_fut = _softmax(raw_logp["future_time"], t_en)
            p_ch = _softmax(raw_logp["challenge"], t_em)
            p_mt = _softmax(raw_logp["ml_test"], t_em)

            lang_f1 = {}
            for lg in ("english", "hindi", "hinglish"):
                idxs = [i for i, r in enumerate(splits["ml_test"]) if str(r.get("language")) == lg]
                lang_f1[lg] = _macro_f1_idx(y_idx["ml_test"][idxs], np.argmax(p_mt[idxs], axis=1))
            real_idx = [i for i, r in enumerate(splits["ml_test"]) if str(r.get("provenance", "")).startswith("real_public_")]
            cur_idx = [i for i, r in enumerate(splits["ml_test"]) if not str(r.get("provenance", "")).startswith("real_public_")]
            hr_res = _eval_hr70(_softmax(raw_logp["hr70_challenge"], t_em), _blend_prio("hr70_challenge"), _blend_risk("hr70_challenge"), splits["hr70_challenge"], dev_fb=True)

            val_nat = _macro_f1_idx(y_idx["nat_val"], np.argmax(p_nv, axis=1))
            val_ml = _macro_f1_idx(y_idx["ml_val"], np.argmax(p_mv, axis=1))
            per_seed.append({
                "seed": sd,
                "val_nat_f1": val_nat,
                "val_ml_f1": val_ml,
                "val_balanced_f1": 0.5 * val_nat + 0.5 * val_ml,
                "nat_test_f1": _macro_f1_idx(y_idx["nat_test"], np.argmax(p_nt, axis=1)),
                "nat_test_ece": _ece_equal_width(p_nt, y_idx["nat_test"]),
                "unseen_org_f1": _macro_f1_idx(y_idx["unseen_org"], np.argmax(p_org, axis=1)),
                "future_time_f1": _macro_f1_idx(y_idx["future_time"], np.argmax(p_fut, axis=1)),
                "challenge_f1": _macro_f1_idx(y_idx["challenge"], np.argmax(p_ch, axis=1)),
                "ml_test_f1": _macro_f1_idx(y_idx["ml_test"], np.argmax(p_mt, axis=1)),
                "ml_test_ece": _ece_equal_width(p_mt, y_idx["ml_test"]),
                "ml_test_aurc": _aurc(p_mt, y_idx["ml_test"]),
                "ml_real_public_f1": _macro_f1_idx(y_idx["ml_test"][real_idx], np.argmax(p_mt[real_idx], axis=1)),
                "ml_curated_f1": _macro_f1_idx(y_idx["ml_test"][cur_idx], np.argmax(p_mt[cur_idx], axis=1)),
                "lang_f1": lang_f1,
                "hr70_fn": hr_res["fn"],
                "hr70_fp": hr_res["fp"],
            })

        def _ms(vals: List[float]) -> Dict[str, float]:
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "mean": round(float(np.mean(arr)), 4),
                "std_sample": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0,
            }

        cand_results[cname] = {
            "n_seeds": len(avail_seeds),
            "seeds": avail_seeds,
            "weights": weights,
            "val_balanced_f1": _ms([r["val_balanced_f1"] for r in per_seed]),
            "val_nat_f1": _ms([r["val_nat_f1"] for r in per_seed]),
            "val_ml_f1": _ms([r["val_ml_f1"] for r in per_seed]),
            "nat_test_macro_f1": _ms([r["nat_test_f1"] for r in per_seed]),
            "nat_test_ece": _ms([r["nat_test_ece"] for r in per_seed]),
            "unseen_org_macro_f1": _ms([r["unseen_org_f1"] for r in per_seed]),
            "future_time_macro_f1": _ms([r["future_time_f1"] for r in per_seed]),
            "challenge_macro_f1": _ms([r["challenge_f1"] for r in per_seed]),
            "ml_test_macro_f1": _ms([r["ml_test_f1"] for r in per_seed]),
            "ml_test_ece": _ms([r["ml_test_ece"] for r in per_seed]),
            "ml_test_aurc": _ms([r["ml_test_aurc"] for r in per_seed]),
            "ml_real_public_macro_f1": _ms([r["ml_real_public_f1"] for r in per_seed]),
            "ml_curated_macro_f1": _ms([r["ml_curated_f1"] for r in per_seed]),
            "ml_per_language": {
                lg: _ms([r["lang_f1"][lg] for r in per_seed]) for lg in ("english", "hindi", "hinglish")
            },
            "per_seed_ml_test_f1": [round(r["ml_test_f1"], 4) for r in per_seed],
            "hr70_fn_per_seed": [r["hr70_fn"] for r in per_seed],
            "hr70_fp_per_seed": [r["hr70_fp"] for r in per_seed],
            "passes_g2_ml_085": bool(np.mean([r["ml_test_f1"] for r in per_seed]) >= 0.85),
            "passes_g4_ml_ece_005": bool(np.mean([r["ml_test_ece"] for r in per_seed]) <= 0.05),
        }
        print(
            f"[cand] {cname:44s} n={len(avail_seeds)} ValBal={cand_results[cname]['val_balanced_f1']['mean']:.4f} "
            f"ML={cand_results[cname]['ml_test_macro_f1']['mean']:.4f}+/-{cand_results[cname]['ml_test_macro_f1']['std_sample']:.4f} "
            f"ECE={cand_results[cname]['ml_test_ece']['mean']:.4f} Nat={cand_results[cname]['nat_test_macro_f1']['mean']:.4f}"
        )

    # Select winner strictly on 5-seed ValBal
    five_seed_ens = [k for k, v in cand_results.items() if v["n_seeds"] == 5 and k.startswith("ens_")]
    val_winner = max(five_seed_ens, key=lambda k: cand_results[k]["val_balanced_f1"]["mean"])
    # Also evaluate calibration rigorously on BOTH val_winner AND baseline ens_v3_40_muril_40_tfidf_20
    cal_targets = list(dict.fromkeys([val_winner, "ens_v3_40_muril_40_tfidf_20"]))

    # 3. Calibration & Uncertainty Study (strictly fit on cal splits; never calibrated on test!)
    cal_report: Dict[str, Any] = {}
    plot_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for target in cal_targets:
        by_sd = stored_blends_for_cal[target]
        cal_methods_agg: Dict[str, List[Dict[str, float]]] = {}
        cal_method_params_s42: Dict[str, Any] = {}
        oof_cv_summary: Dict[str, List[float]] = {}
        shift_summary: Dict[str, List[float]] = {}
        per_lang_cal_agg: Dict[str, Dict[str, List[float]]] = {}
        last_rc_tables: Dict[str, Any] = {}

        for sd in SEEDS_5:
            b = by_sd[sd]
            nc_z, nc_y = b["nat_cal"], y_idx["nat_cal"]
            mc_z, mc_y = b["ml_cal"], y_idx["ml_cal"]
            pool_z = np.vstack([nc_z, mc_z])
            pool_y = np.concatenate([nc_y, mc_y])
            mt_z, mt_y = b["ml_test"], y_idx["ml_test"]
            nt_z, nt_y = b["nat_test"], y_idx["nat_test"]

            # Calibrator fits (strictly on cal splits)
            t_nat_mle = _fit_temp(nc_z, nc_y)
            t_ml_mle = _fit_temp(mc_z, mc_y)
            t_ml_l2 = _fit_temp(mc_z, mc_y, l2_lambda=0.05, t_prior=1.0)
            t_pool = _fit_temp(pool_z, pool_y)
            t_shrink = _fit_temp(mc_z, mc_y, l2_lambda=0.10, t_prior=t_nat_mle)
            a_vec, b_vec = _fit_vector_scaling(pool_z, pool_y, l2_lambda=0.08)
            t_tb, b_tb = _fit_temp_bias(pool_z, pool_y, l2_lambda=0.10)

            # Top-label isotonic regression fitted strictly on pooled cal
            p_pool_base = _softmax(pool_z, t_pool)
            iso_top = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso_top.fit(np.max(p_pool_base, axis=1), (np.argmax(p_pool_base, axis=1) == pool_y).astype(np.float64))

            def _apply_iso_top(p_in: np.ndarray) -> np.ndarray:
                mx_cal = iso_top.predict(np.max(p_in, axis=1))
                out = p_in.copy()
                arg = np.argmax(p_in, axis=1)
                for i in range(len(p_in)):
                    rem = max(1e-12, 1.0 - float(p_in[i, arg[i]]))
                    scale = max(0.0, (1.0 - float(mx_cal[i])) / rem)
                    out[i] *= scale
                    out[i, arg[i]] = float(mx_cal[i])
                return out / np.sum(out, axis=1, keepdims=True)

            method_preds_ml = {
                "uncalibrated_blend": _softmax(mt_z, 1.0),
                "temp_ml_cal_mle": _softmax(mt_z, t_ml_mle),
                "temp_ml_cal_l2": _softmax(mt_z, t_ml_l2),
                "temp_nat_cal_only_shift": _softmax(mt_z, t_nat_mle),
                "temp_pooled_nat_ml_cal": _softmax(mt_z, t_pool),
                "temp_shrink_ml_to_nat": _softmax(mt_z, t_shrink),
                "temp_bias_pooled_cal": _softmax(mt_z / t_tb + b_tb[None, :], 1.0),
                "vector_scaling_pooled_cal": _softmax(mt_z * a_vec[None, :] + b_vec[None, :], 1.0),
                "isotonic_top_pooled_cal": _apply_iso_top(_softmax(mt_z, t_pool)),
            }

            if sd == 42:
                cal_method_params_s42 = {
                    "t_nat_mle": round(t_nat_mle, 4),
                    "t_ml_mle": round(t_ml_mle, 4),
                    "t_ml_l2": round(t_ml_l2, 4),
                    "t_pool": round(t_pool, 4),
                    "t_shrink": round(t_shrink, 4),
                    "t_tb": round(t_tb, 4),
                }
                # 5-fold CV on pooled cal (check zero-overfit calibration selection!)
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                for mname in ("uncalibrated", "temp_pooled", "temp_bias_pooled", "vector_pooled"):
                    oof_cv_summary.setdefault(mname, [])
                for tr_i, va_i in skf.split(pool_z, pool_y):
                    ztr, ytr, zva, yva = pool_z[tr_i], pool_y[tr_i], pool_z[va_i], pool_y[va_i]
                    oof_cv_summary["uncalibrated"].append(_nll(_softmax(zva, 1.0), yva))
                    tp = _fit_temp(ztr, ytr)
                    oof_cv_summary["temp_pooled"].append(_nll(_softmax(zva, tp), yva))
                    tt, bb = _fit_temp_bias(ztr, ytr, l2_lambda=0.10)
                    oof_cv_summary["temp_bias_pooled"].append(_nll(_softmax(zva / tt + bb[None, :], 1.0), yva))
                    aa, bv = _fit_vector_scaling(ztr, ytr, l2_lambda=0.08)
                    oof_cv_summary["vector_pooled"].append(_nll(_softmax(zva * aa[None, :] + bv[None, :], 1.0), yva))

                # Distribution shift sensitivity (nat_cal temp applied to unseen_org, future_time, ml_test)
                for s_name in ("nat_test", "unseen_org", "future_time", "ml_test"):
                    shift_summary[s_name] = [
                        round(_ece_equal_width(_softmax(b[s_name], t_nat_mle), y_idx[s_name]), 4),
                        round(_nll(_softmax(b[s_name], t_nat_mle), y_idx[s_name]), 4),
                        round(_brier(_softmax(b[s_name], t_nat_mle), y_idx[s_name]), 4),
                    ]

                if target == val_winner:
                    plot_curves["Uncalibrated Blend (s42)"] = (method_preds_ml["uncalibrated_blend"], mt_y)
                    plot_curves["Temp ml_cal MLE (s42)"] = (method_preds_ml["temp_ml_cal_mle"], mt_y)
                    plot_curves["Temp pooled cal (s42)"] = (method_preds_ml["temp_pooled_nat_ml_cal"], mt_y)
                    plot_curves["Temp shrink->nat (s42)"] = (method_preds_ml["temp_shrink_ml_to_nat"], mt_y)
                    plot_curves["Isotonic top (s42)"] = (method_preds_ml["isotonic_top_pooled_cal"], mt_y)

            for mname, pm in method_preds_ml.items():
                cal_methods_agg.setdefault(mname, []).append({
                    "ml_f1": _macro_f1_idx(mt_y, np.argmax(pm, axis=1)),
                    "ml_ece_15": _ece_equal_width(pm, mt_y, 15),
                    "ml_ece_adap10": _ece_adaptive(pm, mt_y, 10),
                    "ml_classwise_ece": _classwise_ece(pm, mt_y, 10),
                    "ml_brier": _brier(pm, mt_y),
                    "ml_nll": _nll(pm, mt_y),
                    "ml_aurc": _aurc(pm, mt_y),
                    "nat_ece_15": _ece_equal_width(_softmax(nt_z, t_pool if "pooled" in mname else (t_nat_mle if "nat" in mname else t_ml_mle)), nt_y, 15),
                })
                if sd == 42:
                    last_rc_tables[mname] = _risk_coverage_table(pm, mt_y)
                per_lang_cal_agg.setdefault(mname, {"english": [], "hindi": [], "hinglish": []})
                for lg in ("english", "hindi", "hinglish"):
                    idxs = [i for i, r in enumerate(splits["ml_test"]) if str(r.get("language")) == lg]
                    per_lang_cal_agg[mname][lg].append(_ece_equal_width(pm[idxs], mt_y[idxs], 10))

        # Summarize per method across 5 seeds
        methods_out: Dict[str, Any] = {}
        for mname, rows in cal_methods_agg.items():
            methods_out[mname] = {
                k: {
                    "mean": round(float(np.mean([r[k] for r in rows])), 4),
                    "std_sample": round(float(np.std([r[k] for r in rows], ddof=1)), 4),
                }
                for k in rows[0]
            }
            methods_out[mname]["per_language_ece10_mean"] = {
                lg: round(float(np.mean(per_lang_cal_agg[mname][lg])), 4) for lg in ("english", "hindi", "hinglish")
            }
            methods_out[mname]["risk_coverage_s42"] = last_rc_tables[mname]
            methods_out[mname]["passes_g4_ml_ece_005"] = bool(methods_out[mname]["ml_ece_15"]["mean"] <= 0.05)

        cal_report[target] = {
            "n_seeds": len(SEEDS_5),
            "s42_fitted_temperatures": cal_method_params_s42,
            "pooled_cal_5fold_cv_nll_s42": {k: round(float(np.mean(v)), 4) for k, v in oof_cv_summary.items()},
            "shift_sensitivity_nat_cal_temp_s42_ece_nll_brier": shift_summary,
            "methods": methods_out,
        }
        print(f"\n=== Calibration Summary ({target}, 5-seed mean) ===")
        for mn, mv in methods_out.items():
            print(f"  {mn:28s} ECE15={mv['ml_ece_15']['mean']:.4f} ECEad={mv['ml_ece_adap10']['mean']:.4f} Brier={mv['ml_brier']['mean']:.4f} NLL={mv['ml_nll']['mean']:.4f} AURC={mv['ml_aurc']['mean']:.4f} F1={mv['ml_f1']['mean']:.4f}")

    _plot_reliability(plot_curves, OUT_FIG_PNG)

    study_out = {
        "schema_version": "dualstream_and_ensemble_study_v4",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "exposure_disclosure": "BENCHMARK_REPORTED_NOT_BLIND (v5_multilingual_test inspected across prior V1-V4 studies; selection strictly on val/cal).",
        "dataset_v5_manifest_lf_sha256": _sha256_lf(ROOT / "data" / "v5" / "dataset_v5_manifest.json"),
        "target_multilingual_macro_f1": 0.85,
        "target_ece": 0.05,
        "val_selected_5seed_ensemble": val_winner,
        "cached_logits_count": len(cached),
        "dual_stream_hypothesis_tests": ds_results,
        "candidates": cand_results,
    }
    OUT_STUDY_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_STUDY_JSON.write_text(json.dumps(study_out, indent=2) + "\n", encoding="utf-8")

    cal_out = {
        "schema_version": "calibration_uncertainty_v4",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "exposure_disclosure": "Calibrators fitted strictly on nat_cal (N=232) and/or ml_cal (N=46); evaluated on v5_multilingual_test (BENCHMARK_REPORTED_NOT_BLIND).",
        "target_ece": 0.05,
        "reliability_diagram_path": str(OUT_FIG_PNG.relative_to(ROOT)).replace("\\", "/"),
        "candidates": cal_report,
    }
    OUT_CAL_JSON.write_text(json.dumps(cal_out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_STUDY_JSON}\nWrote {OUT_CAL_JSON}\nWrote {OUT_FIG_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
