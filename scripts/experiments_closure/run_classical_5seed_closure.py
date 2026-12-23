#!/usr/bin/env python3
"""Leak-free 5-seed classical ML benchmark on BOTH research (data/v5/) and commercial subset (data/v5_commercial_subset/).

Strictly keeps research benchmark and commercial subset SEPARATE.
Canonical seeds: [7, 42, 99, 1337, 2026].
Model weights/blends and temperature calibration are fit strictly on val/cal splits (zero test peeking!).

Saves:
  evidence/multilingual_closure/classical_5seed_closure.json
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import detect_language
from src.utils.constants import CATEGORIES, PRIORITIES

OUT_JSON = ROOT / "evidence" / "multilingual_closure" / "classical_5seed_closure.json"
OUT_PRED_NPZ_DIR = ROOT / "evidence" / "multilingual_closure" / "preds"
SEEDS: Tuple[int, ...] = (7, 42, 99, 1337, 2026)

# Deterministic phonetic Devanagari -> Latin transliteration map (training-only ablation!)
_DEV_MAP = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "अं": "an", "अः": "ah",
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ं": "n", "ँ": "n", "ः": "h",
    "्": "", "़": "", "।": ".", "॥": ".",
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4", "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}
_DEV_RE = re.compile(r"[\u0900-\u097F]")


def transliterate_devanagari_simple(text: str) -> str:
    norm = unicodedata.normalize("NFC", text)
    out: List[str] = []
    for ch in norm:
        out.append(_DEV_MAP.get(ch, ch))
    return re.sub(r"\s+", " ", "".join(out)).strip()


def has_devanagari(text: str) -> bool:
    return bool(_DEV_RE.search(text))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_ece_brier(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_idx).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_idx)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = ((conf >= lo) & (conf <= hi)) if i == 0 else ((conf > lo) & (conf <= hi))
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(conf[mask].mean()) - float(correct[mask].mean()))
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(n), y_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return round(float(ece), 4), round(brier, 4)


def fit_temp_from_probs(probs: np.ndarray, y_idx: np.ndarray) -> float:
    log_p = np.log(np.clip(probs, 1e-12, 1.0))

    def nll(temp: float) -> float:
        scaled = softmax(log_p / temp, axis=1)
        return float(-np.mean(np.log(np.clip(scaled[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def apply_temp(probs: np.ndarray, temp: float) -> np.ndarray:
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    return softmax(log_p / temp, axis=1)


def bootstrap_macro_f1_ci(y_true: List[str], y_pred: List[str], labels: List[str], n_boot: int = 1000, seed: int = 42) -> List[float]:
    rng = np.random.default_rng(seed)
    lab_to_i = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    yt = np.array([lab_to_i.get(c, -1) for c in y_true], dtype=np.int64)
    yp = np.array([lab_to_i.get(c, -1) for c in y_pred], dtype=np.int64)
    n = len(yt)
    scores = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        t = yt[idx]
        p = yp[idx]
        tp = np.bincount(t[t == p], minlength=k)[:k]
        tc = np.bincount(t[t >= 0], minlength=k)[:k]
        pc = np.bincount(p[p >= 0], minlength=k)[:k]
        present = tc > 0
        denom = tc[present] + pc[present]
        f1s = np.where(denom > 0, 2.0 * tp[present] / denom, 0.0)
        scores[b] = float(f1s.mean()) if f1s.size > 0 else 0.0
    return [round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)]


def mean_std_ci_seeds(vals: List[float]) -> Dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    # 95% t-interval for df=4 (t=2.776)
    t_crit = 2.7764451051977987 if len(arr) == 5 else 1.96
    half = t_crit * std / max(1.0, math.sqrt(len(arr)))
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_t": [round(mean - half, 4), round(mean + half, 4)],
        "per_seed": [round(float(v), 4) for v in vals],
    }


def eval_split(
    rows: List[Dict[str, Any]],
    probs: np.ndarray,
    classes: List[str],
    cat_to_idx: Dict[str, int],
    *,
    compute_slices: bool = False,
    compute_boot: bool = False,
    boot_seed: int = 42,
) -> Dict[str, Any]:
    y_true = [r["category"] for r in rows]
    y_pred = [classes[int(i)] for i in probs.argmax(axis=1)]
    present = sorted(set(y_true))
    y_idx = np.array([cat_to_idx[c] for c in y_true], dtype=np.int64)
    acc = float(accuracy_score(y_true, y_pred))
    mf1 = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    ece, brier = compute_ece_brier(probs, y_idx)
    res: Dict[str, Any] = {
        "n": len(rows),
        "unique_classes": len(present),
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "ece": ece,
        "brier": brier,
    }
    if compute_boot:
        res["bootstrap_ci95_macro_f1"] = bootstrap_macro_f1_ci(y_true, y_pred, present, n_boot=1000, seed=boot_seed)
    if compute_slices:
        by_lang: Dict[str, float] = {}
        for lang in sorted({r.get("language", "unknown") for r in rows}):
            idx = [i for i, r in enumerate(rows) if r.get("language", "unknown") == lang]
            yt = [y_true[i] for i in idx]
            yp = [y_pred[i] for i in idx]
            by_lang[lang] = round(float(f1_score(yt, yp, labels=sorted(set(yt)), average="macro", zero_division=0)), 4)
        by_script: Dict[str, float] = {}
        for sc in sorted({r.get("script_type", "unknown") for r in rows}):
            idx = [i for i, r in enumerate(rows) if r.get("script_type", "unknown") == sc]
            yt = [y_true[i] for i in idx]
            yp = [y_pred[i] for i in idx]
            by_script[sc] = round(float(f1_score(yt, yp, labels=sorted(set(yt)), average="macro", zero_division=0)), 4)
        by_prov: Dict[str, float] = {}
        for pv in ["real_public", "curated_stress"]:
            idx = [i for i, r in enumerate(rows) if (str(r.get("provenance", "")).startswith("curated_") == (pv == "curated_stress"))]
            if idx:
                yt = [y_true[i] for i in idx]
                yp = [y_pred[i] for i in idx]
                by_prov[pv] = round(float(f1_score(yt, yp, labels=sorted(set(yt)), average="macro", zero_division=0)), 4)
        res["by_language_macro_f1"] = by_lang
        res["by_script_macro_f1"] = by_script
        res["by_provenance_macro_f1"] = by_prov
    return res


def eval_challenge_policy(
    rows: List[Dict[str, Any]],
    probs: np.ndarray,
    classes: List[str],
    enforce_dev: bool,
) -> Dict[str, Any]:
    policy = HumanEscalationPolicy()
    tp = tn = fp = fn = 0
    fn_ids = []
    for i, r in enumerate(rows):
        pred_cat = classes[int(probs[i].argmax())]
        conf = float(probs[i].max())
        lang = detect_language(r["text"])
        req_human, _reason, _cal_conf, _fcat, _fprio = policy.evaluate_escalation(
            text=r["text"],
            category=pred_cat,
            priority=str(r.get("priority", "medium")),
            raw_confidence=conf,
            language=lang,
            is_parse_error=False,
            enforce_devanagari_fallback=enforce_dev,
            model_requires_human=False,
        )
        gt = bool(r.get("requires_human", False))
        pr = bool(req_human)
        if gt and pr:
            tp += 1
        elif not gt and not pr:
            tn += 1
        elif gt and not pr:
            fn += 1
            fn_ids.append(r["id"])
        else:
            fp += 1
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "fn_ids": fn_ids}


def make_vectorizer(kind: str) -> Any:
    if kind == "char_wb":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=80000)
    if kind == "word_char":
        return FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=30000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=60000)),
        ])
    if kind == "devanagari_char_word":
        return FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=30000)),
            ("char_wb", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), sublinear_tf=True, min_df=2, max_features=70000)),
            ("char_raw", TfidfVectorizer(analyzer="char", ngram_range=(1, 4), sublinear_tf=True, min_df=2, max_features=50000)),
        ])
    raise ValueError(kind)


def align_probs(probs: np.ndarray, model_classes: Sequence[str], target_classes: List[str]) -> np.ndarray:
    out = np.zeros((probs.shape[0], len(target_classes)), dtype=np.float64)
    idx_map = {c: i for i, c in enumerate(target_classes)}
    for j, c in enumerate(model_classes):
        if c in idx_map:
            out[:, idx_map[c]] = probs[:, j]
    return out


def measure_cpu_latency(predict_fn: Callable[[str], Any], sample_texts: List[str], warmup: int = 20, runs: int = 100) -> Dict[str, float]:
    for i in range(warmup):
        predict_fn(sample_texts[i % len(sample_texts)])
    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        predict_fn(sample_texts[i % len(sample_texts)])
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "p50_ms": round(float(np.percentile(times, 50)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        "mean_ms": round(float(np.mean(times)), 3),
    }


def run_benchmark_suite(suite_name: str, base_dir: Path, save_preds: bool = False) -> Dict[str, Any]:
    t_suite0 = time.perf_counter()
    split_paths = {
        "nat_train": base_dir / "natural/train.jsonl",
        "nat_val": base_dir / "natural/val.jsonl",
        "nat_cal": base_dir / "natural/cal.jsonl",
        "nat_test": base_dir / "natural/test.jsonl",
        "unseen_org": base_dir / "natural/test_unseen_org.jsonl",
        "future_time": base_dir / "natural/test_future_time.jsonl",
        "ml_train": base_dir / "multilingual/train.jsonl",
        "ml_val": base_dir / "multilingual/val.jsonl",
        "ml_cal": base_dir / "multilingual/cal.jsonl",
        "ml_test": base_dir / "multilingual/test.jsonl",
        "v5_challenge": base_dir / "challenge/enriched_safety_challenge_v5.jsonl",
        "hr70_challenge": ROOT / "data/evaluation/high_risk_challenge_set.jsonl",
    }
    splits = {k: load_jsonl(p) for k, p in split_paths.items()}
    hashes = {k: {"path": str(p.relative_to(ROOT)).replace("\\", "/"), "count": len(splits[k]), "sha256": sha256_file(p)} for k, p in split_paths.items()}

    classes = sorted(CATEGORIES)
    cat_to_idx = {c: i for i, c in enumerate(classes)}

    train_nat = splits["nat_train"]
    train_ml = splits["ml_train"]
    train_rows = train_nat + train_ml
    train_texts = [r["text"] for r in train_rows]
    y_train = [r["category"] for r in train_rows]
    sw_1x = np.ones(len(train_rows), dtype=np.float64)
    sw_5x = np.array([1.0] * len(train_nat) + [5.0] * len(train_ml), dtype=np.float64)

    # Training-only transliteration augmentation for Devanagari rows (ablation!)
    aug_rows = list(train_rows)
    aug_sw = list(sw_5x)
    aug_added = 0
    for r in train_ml:
        if has_devanagari(r["text"]):
            tl = transliterate_devanagari_simple(r["text"])
            if tl and tl != r["text"]:
                aug_rows.append({**r, "text": tl})
                aug_sw.append(2.5)  # half-weight synthetic transliteration copy
                aug_added += 1
    aug_texts = [r["text"] for r in aug_rows]
    aug_y = [r["category"] for r in aug_rows]
    aug_sw_arr = np.array(aug_sw, dtype=np.float64)

    val_rows = splits["nat_val"] + splits["ml_val"]
    val_y_idx = np.array([cat_to_idx[r["category"]] for r in val_rows], dtype=np.int64)
    cal_rows = splits["nat_cal"] + splits["ml_cal"]
    cal_y_idx = np.array([cat_to_idx[r["category"]] for r in cal_rows], dtype=np.int64)

    eval_names = ["nat_val", "ml_val", "nat_cal", "ml_cal", "nat_test", "ml_test", "unseen_org", "future_time", "hr70_challenge", "v5_challenge"]

    model_specs = [
        ("tfidf_word_char_lr_1x", "word_char", "lr", sw_1x, False),
        ("tfidf_word_char_lr_5x", "word_char", "lr", sw_5x, False),
        ("tfidf_char_wb_lr_5x", "char_wb", "lr", sw_5x, False),
        ("tfidf_devanagari_char_word_lr_5x", "devanagari_char_word", "lr", sw_5x, False),
        ("tfidf_translit_aug_lr_5x", "word_char", "lr", aug_sw_arr, True),
        ("tfidf_char_wb_translit_aug_lr_5x", "char_wb", "lr", aug_sw_arr, True),
        ("tfidf_word_char_ridge_5x", "word_char", "ridge", sw_5x, False),
        ("calibrated_linear_svm_5x", "word_char", "svm", sw_5x, False),
        ("tfidf_char_wb_svm_5x", "char_wb", "svm", sw_5x, False),
        ("sgd_log_loss_5x", "word_char", "sgd", sw_5x, False),
    ]

    # Store per-model per-seed probs for ensemble construction
    model_results: Dict[str, Any] = {}
    cached_probs: Dict[str, List[Dict[str, np.ndarray]]] = defaultdict(list)

    # Pre-fit vectorizers once per (kind, use_aug) for speed (deterministic, train-only!)
    vec_cache: Dict[Tuple[str, bool], Tuple[Any, Any, Dict[str, Any]]] = {}
    for _, vkind, _, _, use_aug in model_specs:
        key = (vkind, use_aug)
        if key not in vec_cache:
            vec = make_vectorizer(vkind)
            X_tr = vec.fit_transform(aug_texts if use_aug else train_texts)
            X_ev = {name: vec.transform([r["text"] for r in splits[name]]) for name in eval_names}
            vec_cache[key] = (vec, X_tr, X_ev)

    sample_texts = [r["text"] for r in splits["ml_test"][:40]]

    for mname, vkind, algo, sw, use_aug in model_specs:
        t_m0 = time.perf_counter()
        vec, X_tr, X_ev = vec_cache[(vkind, use_aug)]
        y_tr = aug_y if use_aug else y_train

        per_seed_metrics: Dict[str, List[float]] = defaultdict(list)
        per_seed_details: List[Dict[str, Any]] = []
        latencies = []

        for seed in SEEDS:
            if algo == "lr":
                clf = LogisticRegression(C=3.0, max_iter=2000, class_weight="balanced", random_state=seed)
                clf.fit(X_tr, y_tr, sample_weight=sw)
                mclasses = list(clf.classes_)
                raw_ev = {k: align_probs(clf.predict_proba(X_ev[k]), mclasses, classes) for k in eval_names}
            elif algo == "sgd":
                clf = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=2000, class_weight="balanced", random_state=seed)
                clf.fit(X_tr, y_tr, sample_weight=sw)
                mclasses = list(clf.classes_)
                raw_ev = {k: align_probs(clf.predict_proba(X_ev[k]), mclasses, classes) for k in eval_names}
            elif algo == "svm":
                base = LinearSVC(C=1.0, class_weight="balanced", random_state=seed, max_iter=5000)
                cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
                clf = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=cv)
                clf.fit(X_tr, y_tr, sample_weight=sw)
                mclasses = list(clf.classes_)
                raw_ev = {k: align_probs(clf.predict_proba(X_ev[k]), mclasses, classes) for k in eval_names}
            elif algo == "ridge":
                base = RidgeClassifier(alpha=1.0, class_weight="balanced", random_state=seed)
                cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
                clf = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=cv)
                clf.fit(X_tr, y_tr, sample_weight=sw)
                mclasses = list(clf.classes_)
                raw_ev = {k: align_probs(clf.predict_proba(X_ev[k]), mclasses, classes) for k in eval_names}
            else:
                raise ValueError(algo)

            # Temperature scaling fit strictly on cal (nat_cal + ml_cal)
            cal_probs_raw = np.vstack([raw_ev["nat_cal"], raw_ev["ml_cal"]])
            temp = fit_temp_from_probs(cal_probs_raw, cal_y_idx)
            cal_ev = {k: apply_temp(v, temp) for k, v in raw_ev.items()}
            cached_probs[mname].append(cal_ev)

            if seed == 42:
                latencies.append(measure_cpu_latency(lambda t: clf.predict_proba(vec.transform([t])), sample_texts))

            ml_res = eval_split(splits["ml_test"], cal_ev["ml_test"], classes, cat_to_idx, compute_slices=True, compute_boot=(seed == 42), boot_seed=seed)
            ml_val_res = eval_split(splits["ml_val"], cal_ev["ml_val"], classes, cat_to_idx)
            nat_val_res = eval_split(splits["nat_val"], cal_ev["nat_val"], classes, cat_to_idx)
            nat_res = eval_split(splits["nat_test"], cal_ev["nat_test"], classes, cat_to_idx, compute_boot=(seed == 42), boot_seed=seed)
            uo_res = eval_split(splits["unseen_org"], cal_ev["unseen_org"], classes, cat_to_idx)
            ft_res = eval_split(splits["future_time"], cal_ev["future_time"], classes, cat_to_idx)
            hr70_t = eval_challenge_policy(splits["hr70_challenge"], cal_ev["hr70_challenge"], classes, True)
            hr70_f = eval_challenge_policy(splits["hr70_challenge"], cal_ev["hr70_challenge"], classes, False)

            per_seed_metrics["ml_test_f1"].append(ml_res["macro_f1"])
            per_seed_metrics["ml_test_acc"].append(ml_res["accuracy"])
            per_seed_metrics["ml_test_ece"].append(ml_res["ece"])
            per_seed_metrics["ml_test_brier"].append(ml_res["brier"])
            per_seed_metrics["ml_val_f1"].append(ml_val_res["macro_f1"])
            per_seed_metrics["nat_val_f1"].append(nat_val_res["macro_f1"])
            per_seed_metrics["nat_test_f1"].append(nat_res["macro_f1"])
            per_seed_metrics["nat_test_ece"].append(nat_res["ece"])
            per_seed_metrics["unseen_org_f1"].append(uo_res["macro_f1"])
            per_seed_metrics["future_time_f1"].append(ft_res["macro_f1"])
            per_seed_metrics["hr70_fn_dev_true"].append(hr70_t["fn"])
            per_seed_metrics["hr70_fn_dev_false"].append(hr70_f["fn"])
            per_seed_metrics["temperature"].append(round(temp, 4))
            for lang, lv in ml_res["by_language_macro_f1"].items():
                per_seed_metrics[f"lang_{lang}_f1"].append(lv)
            for sc, sv in ml_res["by_script_macro_f1"].items():
                per_seed_metrics[f"script_{sc}_f1"].append(sv)
            for pv, pvv in ml_res["by_provenance_macro_f1"].items():
                per_seed_metrics[f"prov_{pv}_f1"].append(pvv)

            per_seed_details.append({
                "seed": seed,
                "temperature": round(temp, 4),
                "ml_test": ml_res,
                "nat_test": nat_res,
                "ml_val": ml_val_res,
                "nat_val": nat_val_res,
                "unseen_org": uo_res,
                "future_time": ft_res,
                "hr70_dev_true": hr70_t,
                "hr70_dev_false": hr70_f,
            })

        summary = {k: mean_std_ci_seeds(v) for k, v in per_seed_metrics.items()}
        model_results[mname] = {
            "vectorizer": vkind,
            "algo": algo,
            "translit_aug_added_rows": aug_added if use_aug else 0,
            "runtime_s": round(time.perf_counter() - t_m0, 2),
            "cpu_latency_seed42": latencies[0] if latencies else None,
            "summary_5seed": summary,
            "seed42_bootstrap_ci95_ml_test": per_seed_details[1]["ml_test"].get("bootstrap_ci95_macro_f1"),
            "seed42_bootstrap_ci95_nat_test": per_seed_details[1]["nat_test"].get("bootstrap_ci95_macro_f1"),
            "per_seed": per_seed_details,
        }
        print(
            f"[{suite_name}] {mname:34s} | ML={summary['ml_test_f1']['mean']:.4f}±{summary['ml_test_f1']['std']:.4f} "
            f"| Nat={summary['nat_test_f1']['mean']:.4f} | UO={summary['unseen_org_f1']['mean']:.4f} "
            f"| ECE={summary['ml_test_ece']['mean']:.4f} | hr70(F)={summary['hr70_fn_dev_false']['per_seed']}",
            flush=True,
        )

    # Validation-weighted soft-vote ensemble across top diverse classical families
    # Weights tuned strictly on (0.5 * nat_val_f1 + 0.5 * ml_val_f1) on seed=42!
    ens_members = ["tfidf_char_wb_lr_5x", "tfidf_word_char_lr_5x", "calibrated_linear_svm_5x", "tfidf_word_char_ridge_5x"]
    best_w = None
    best_val_score = -1.0
    grid = [
        (0.25, 0.25, 0.25, 0.25),
        (0.40, 0.20, 0.25, 0.15),
        (0.50, 0.15, 0.25, 0.10),
        (0.50, 0.20, 0.30, 0.00),
        (0.60, 0.10, 0.30, 0.00),
        (0.40, 0.00, 0.40, 0.20),
        (0.34, 0.33, 0.33, 0.00),
    ]
    for w in grid:
        p_nv = sum(wi * cached_probs[m][1]["nat_val"] for wi, m in zip(w, ens_members))
        p_mv = sum(wi * cached_probs[m][1]["ml_val"] for wi, m in zip(w, ens_members))
        nv_f1 = eval_split(splits["nat_val"], p_nv, classes, cat_to_idx)["macro_f1"]
        mv_f1 = eval_split(splits["ml_val"], p_mv, classes, cat_to_idx)["macro_f1"]
        sc = 0.5 * nv_f1 + 0.5 * mv_f1
        if sc > best_val_score:
            best_val_score = sc
            best_w = w

    ens_metrics: Dict[str, List[float]] = defaultdict(list)
    ens_details = []
    for s_idx, seed in enumerate(SEEDS):
        raw_ev = {
            k: sum(wi * cached_probs[m][s_idx][k] for wi, m in zip(best_w, ens_members))
            for k in eval_names
        }
        cal_probs_raw = np.vstack([raw_ev["nat_cal"], raw_ev["ml_cal"]])
        temp = fit_temp_from_probs(cal_probs_raw, cal_y_idx)
        cal_ev = {k: apply_temp(v, temp) for k, v in raw_ev.items()}

        ml_res = eval_split(splits["ml_test"], cal_ev["ml_test"], classes, cat_to_idx, compute_slices=True, compute_boot=(seed == 42), boot_seed=seed)
        nat_res = eval_split(splits["nat_test"], cal_ev["nat_test"], classes, cat_to_idx, compute_boot=(seed == 42), boot_seed=seed)
        uo_res = eval_split(splits["unseen_org"], cal_ev["unseen_org"], classes, cat_to_idx)
        ft_res = eval_split(splits["future_time"], cal_ev["future_time"], classes, cat_to_idx)
        hr70_t = eval_challenge_policy(splits["hr70_challenge"], cal_ev["hr70_challenge"], classes, True)
        hr70_f = eval_challenge_policy(splits["hr70_challenge"], cal_ev["hr70_challenge"], classes, False)

        ens_metrics["ml_test_f1"].append(ml_res["macro_f1"])
        ens_metrics["ml_test_acc"].append(ml_res["accuracy"])
        ens_metrics["ml_test_ece"].append(ml_res["ece"])
        ens_metrics["ml_test_brier"].append(ml_res["brier"])
        ens_metrics["nat_test_f1"].append(nat_res["macro_f1"])
        ens_metrics["nat_test_ece"].append(nat_res["ece"])
        ens_metrics["unseen_org_f1"].append(uo_res["macro_f1"])
        ens_metrics["future_time_f1"].append(ft_res["macro_f1"])
        ens_metrics["hr70_fn_dev_true"].append(hr70_t["fn"])
        ens_metrics["hr70_fn_dev_false"].append(hr70_f["fn"])
        for lang, lv in ml_res["by_language_macro_f1"].items():
            ens_metrics[f"lang_{lang}_f1"].append(lv)
        for sc, sv in ml_res["by_script_macro_f1"].items():
            ens_metrics[f"script_{sc}_f1"].append(sv)
        for pv, pvv in ml_res["by_provenance_macro_f1"].items():
            ens_metrics[f"prov_{pv}_f1"].append(pvv)
        ens_details.append({"seed": seed, "temperature": round(temp, 4), "ml_test": ml_res, "nat_test": nat_res, "hr70_dev_false": hr70_f})

        if save_preds:
            OUT_PRED_NPZ_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                OUT_PRED_NPZ_DIR / f"classical_ens_{suite_name}_seed{seed}.npz",
                classes=np.array(classes),
                nat_val=cal_ev["nat_val"],
                ml_val=cal_ev["ml_val"],
                nat_cal=cal_ev["nat_cal"],
                ml_cal=cal_ev["ml_cal"],
                nat_test=cal_ev["nat_test"],
                ml_test=cal_ev["ml_test"],
                unseen_org=cal_ev["unseen_org"],
                future_time=cal_ev["future_time"],
                hr70_challenge=cal_ev["hr70_challenge"],
                v5_challenge=cal_ev["v5_challenge"],
            )

    ens_summary = {k: mean_std_ci_seeds(v) for k, v in ens_metrics.items()}
    model_results["soft_vote_ensemble_val_weighted"] = {
        "members": ens_members,
        "selected_weights_val_only": dict(zip(ens_members, best_w)),
        "val_balanced_score_seed42": round(best_val_score, 4),
        "summary_5seed": ens_summary,
        "seed42_bootstrap_ci95_ml_test": ens_details[1]["ml_test"].get("bootstrap_ci95_macro_f1"),
        "seed42_bootstrap_ci95_nat_test": ens_details[1]["nat_test"].get("bootstrap_ci95_macro_f1"),
        "per_seed": ens_details,
    }
    print(
        f"[{suite_name}] {'soft_vote_ensemble_val_weighted':34s} | ML={ens_summary['ml_test_f1']['mean']:.4f}±{ens_summary['ml_test_f1']['std']:.4f} "
        f"| Nat={ens_summary['nat_test_f1']['mean']:.4f} | UO={ens_summary['unseen_org_f1']['mean']:.4f} "
        f"| w={dict(zip(ens_members, best_w))}",
        flush=True,
    )

    return {
        "dataset_suite": suite_name,
        "dataset_dir": str(base_dir.relative_to(ROOT)).replace("\\", "/"),
        "train_nat_count": len(train_nat),
        "train_ml_count": len(train_ml),
        "train_translit_aug_added": aug_added,
        "dataset_hashes": hashes,
        "total_runtime_s": round(time.perf_counter() - t_suite0, 2),
        "models": model_results,
    }


def main() -> None:
    t0 = time.perf_counter()
    research = run_benchmark_suite("v5_research", ROOT / "data/v5", save_preds=True)
    commercial = run_benchmark_suite("v5_commercial_subset", ROOT / "data/v5_commercial_subset", save_preds=False)

    payload = {
        "schema_version": "classical_5seed_closure_v1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(SEEDS),
        "strict_separation_note": "data/v5/ (research) and data/v5_commercial_subset/ (commercial) evaluated completely independently.",
        "total_runtime_s": round(time.perf_counter() - t0, 2),
        "suites": {
            "v5_research": research,
            "v5_commercial_subset": commercial,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes) in {payload['total_runtime_s']}s")


if __name__ == "__main__":
    main()
