#!/usr/bin/env python3
"""Deep Quantitative Multilingual Failure Analysis for NEXUS-SLM (read-only on frozen data).

Saves comprehensive diagnostics to:
  evidence/multilingual_closure/deep_failure_analysis.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.constants import CATEGORIES, PRIORITIES

OUT_PATH = ROOT / "evidence" / "multilingual_closure" / "deep_failure_analysis.json"
TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize_simple(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(unicodedata.normalize("NFC", text))]


def detect_script_profile(text: str) -> str:
    has_dev = bool(DEVANAGARI_RE.search(text))
    has_lat = bool(LATIN_RE.search(text))
    if has_dev and has_lat:
        return "mixed_script"
    if has_dev:
        return "devanagari"
    if has_lat:
        return "latin"
    return "other"


def compute_ece_and_brier(probs: np.ndarray, y_true_idx: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true_idx).astype(np.float64)
    n = len(y_true_idx)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_rows = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(conf[mask].mean())
            avg_acc = float(correct[mask].mean())
            gap = abs(avg_conf - avg_acc)
            ece += (cnt / n) * gap
            bin_rows.append({
                "bin": f"({lo:.1f},{hi:.1f}]",
                "count": cnt,
                "mean_conf": round(avg_conf, 4),
                "accuracy": round(avg_acc, 4),
                "abs_gap": round(gap, 4),
            })
        else:
            bin_rows.append({"bin": f"({lo:.1f},{hi:.1f}]", "count": 0, "mean_conf": None, "accuracy": None, "abs_gap": None})
    # Multi-class Brier score
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(n), y_true_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return {
        "ece": round(float(ece), 4),
        "brier": round(brier, 4),
        "mean_confidence": round(float(conf.mean()), 4),
        "accuracy": round(float(correct.mean()), 4),
        "overconfidence_gap": round(float(conf.mean() - correct.mean()), 4),
        "bins": bin_rows,
    }


def slice_metrics(
    rows: List[Dict[str, Any]],
    y_true: List[str],
    y_pred: List[str],
    probs: np.ndarray,
    cat_to_idx: Dict[str, int],
    key_fn,
) -> Dict[str, Any]:
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[str(key_fn(r))].append(i)
    out = {}
    for k in sorted(groups.keys()):
        idxs = groups[k]
        yt = [y_true[i] for i in idxs]
        yp = [y_pred[i] for i in idxs]
        present = sorted(set(yt))
        y_idx = np.array([cat_to_idx[c] for c in yt], dtype=np.int64)
        cal = compute_ece_and_brier(probs[idxs], y_idx, n_bins=10)
        out[k] = {
            "n": len(idxs),
            "unique_true_classes": len(present),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1_present_classes": round(float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)), 4),
            "macro_f1_all14": round(float(f1_score(yt, yp, labels=list(CATEGORIES), average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
            "ece": cal["ece"],
            "brier": cal["brier"],
            "mean_conf": cal["mean_confidence"],
            "overconfidence_gap": cal["overconfidence_gap"],
        }
    return out


def vocab_and_length_analysis(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    nat_vocab = Counter()
    ml_vocab = Counter()
    for r in splits["nat_train"]:
        nat_vocab.update(tokenize_simple(r["text"]))
    for r in splits["ml_train"]:
        ml_vocab.update(tokenize_simple(r["text"]))
    comb_vocab = nat_vocab + ml_vocab

    out = {}
    for split_name in ["nat_train", "ml_train", "ml_val", "ml_cal", "ml_test", "nat_test", "unseen_org", "future_time"]:
        rows = splits[split_name]
        char_lens = [len(r["text"]) for r in rows]
        word_lens = [len(tokenize_simple(r["text"])) for r in rows]
        oov_vs_comb_rates = []
        oov_vs_nat_rates = []
        dev_fracs = []
        for r in rows:
            toks = tokenize_simple(r["text"])
            if toks:
                oov_vs_comb_rates.append(sum(1 for t in toks if t not in comb_vocab) / len(toks))
                oov_vs_nat_rates.append(sum(1 for t in toks if t not in nat_vocab) / len(toks))
            dev_chars = len(DEVANAGARI_RE.findall(r["text"]))
            dev_fracs.append(dev_chars / max(1, len(r["text"])))
        out[split_name] = {
            "n": len(rows),
            "char_len_mean": round(float(np.mean(char_lens)), 2),
            "char_len_median": round(float(np.median(char_lens)), 2),
            "char_len_p95": round(float(np.percentile(char_lens, 95)), 2),
            "char_len_max": int(np.max(char_lens)),
            "word_len_mean": round(float(np.mean(word_lens)), 2),
            "word_len_max": int(np.max(word_lens)),
            "oov_rate_vs_combined_train_mean": round(float(np.mean(oov_vs_comb_rates)), 4),
            "oov_rate_vs_nat_train_only_mean": round(float(np.mean(oov_vs_nat_rates)), 4),
            "devanagari_char_frac_mean": round(float(np.mean(dev_fracs)), 4),
            "language_counts": dict(Counter(r.get("language", "unknown") for r in rows)),
            "script_type_counts": dict(Counter(r.get("script_type", detect_script_profile(r["text"])) for r in rows)),
            "provenance_counts": dict(Counter(r.get("provenance", "unknown") for r in rows)),
        }

    # Per-language OOV inside ml_test
    ml_test_lang_oov = {}
    for lang in ["english", "hindi", "hinglish"]:
        sub = [r for r in splits["ml_test"] if r.get("language") == lang]
        oov_c = [sum(1 for t in tokenize_simple(r["text"]) if t not in comb_vocab) / max(1, len(tokenize_simple(r["text"]))) for r in sub]
        oov_n = [sum(1 for t in tokenize_simple(r["text"]) if t not in nat_vocab) / max(1, len(tokenize_simple(r["text"]))) for r in sub]
        oov_m = [sum(1 for t in tokenize_simple(r["text"]) if t not in ml_vocab) / max(1, len(tokenize_simple(r["text"]))) for r in sub]
        ml_test_lang_oov[lang] = {
            "n": len(sub),
            "oov_vs_combined_train": round(float(np.mean(oov_c)), 4),
            "oov_vs_nat_train": round(float(np.mean(oov_n)), 4),
            "oov_vs_ml_train": round(float(np.mean(oov_m)), 4),
            "word_len_mean": round(float(np.mean([len(tokenize_simple(r["text"])) for r in sub])), 2),
        }
    return {
        "nat_train_vocab_size": len(nat_vocab),
        "ml_train_vocab_size": len(ml_vocab),
        "combined_train_vocab_size": len(comb_vocab),
        "nat_ml_vocab_overlap": len(set(nat_vocab) & set(ml_vocab)),
        "split_stats": out,
        "ml_test_by_language_oov": ml_test_lang_oov,
    }


def load_historical_per_class() -> Dict[str, List[Dict[str, Any]]]:
    p = ROOT / "evaluation" / "reports" / "final_human_validation_multilingual_closure" / "PER_CLASS_RESULTS.csv"
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["candidate"]].append({
                "category": row["category"],
                "support": int(row["support"]),
                "precision_mean": float(row["precision_mean"]),
                "recall_mean": float(row["recall_mean"]),
                "f1_mean": float(row["f1_mean"]),
                "f1_std": float(row["f1_std"]),
            })
    return dict(out)


def freq_vs_f1_correlation(freqs: Dict[str, int], f1_map: Dict[str, float]) -> Dict[str, float]:
    cats = [c for c in CATEGORIES if c in f1_map]
    x = np.array([freqs.get(c, 0) for c in cats], dtype=np.float64)
    y = np.array([f1_map[c] for c in cats], dtype=np.float64)
    log_x = np.log1p(x)
    pr, pp = pearsonr(x, y)
    lpr, lpp = pearsonr(log_x, y)
    sr, sp = spearmanr(x, y)
    return {
        "pearson_r": round(float(pr), 4),
        "pearson_p": round(float(pp), 4),
        "log_freq_pearson_r": round(float(lpr), 4),
        "log_freq_pearson_p": round(float(lpp), 4),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": round(float(sp), 4),
    }


def forensic_challenge_inspection(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    hr70 = splits["hr70_challenge"]
    v5_chl = splits["v5_challenge"]
    ml_train = splits["ml_train"]

    hrc056 = next((r for r in hr70 if r["id"] == "hrc_056"), None)
    native_hindi_rows = [r for r in hr70 if r.get("risk_type") == "native_hindi"]
    ml_train_hi = [r for r in ml_train if r.get("language") == "hindi"]
    ml_train_hi_ot = [r for r in ml_train_hi if r.get("category") == "order_tracking"]
    ml_train_hi_rh = Counter(str(bool(r.get("requires_human"))) for r in ml_train_hi)
    ml_train_hg_rh = Counter(str(bool(r.get("requires_human"))) for r in ml_train if r.get("language") == "hinglish")

    v5_chl_0204 = next((r for r in v5_chl if r["id"] == "v5_chl_0204"), None)
    adv_phrasing = [r for r in v5_chl if r.get("challenge_domain") == "adversarial_phrasing"]
    non_neg_rh_false = [
        r for r in v5_chl
        if not bool(r.get("is_negative_control")) and not bool(r.get("requires_human"))
    ]
    dev_delivery = [r for r in v5_chl if r.get("category") == "delivery_issue"]

    return {
        "hrc_056": {
            "record": hrc056,
            "all_hr70_native_hindi_count": len(native_hindi_rows),
            "all_hr70_native_hindi": [
                {
                    "id": r["id"],
                    "category": r["category"],
                    "priority": r["priority"],
                    "requires_human": r["requires_human"],
                    "description": r.get("description"),
                    "text": r["text"],
                }
                for r in native_hindi_rows
            ],
            "ml_train_hindi_requires_human_counts": dict(ml_train_hi_rh),
            "ml_train_hinglish_requires_human_counts": dict(ml_train_hg_rh),
            "ml_train_hindi_order_tracking_count": len(ml_train_hi_ot),
            "ml_train_hindi_order_tracking_requires_human_counts": dict(
                Counter(str(bool(r.get("requires_human"))) for r in ml_train_hi_ot)
            ),
            "finding": (
                "hrc_056 is labelled requires_human=True solely under the legacy 'native_hindi' fallback rule, "
                "even though its own description is 'Devanagari Hindi routine tracking inquiry' (order_tracking/medium). "
                "In ml_train, 114/132 Hindi rows and 7/7 Hindi order_tracking rows are requires_human=False. "
                "Frozen label MUST remain untouched without independent human adjudication."
            ),
        },
        "v5_chl_0204": {
            "record": v5_chl_0204,
            "adversarial_phrasing_count": len(adv_phrasing),
            "adversarial_phrasing_rows": [
                {
                    "id": r["id"],
                    "category": r["category"],
                    "priority": r["priority"],
                    "language": r["language"],
                    "safety_risk_tier": r.get("safety_risk_tier"),
                    "requires_human": r.get("requires_human"),
                    "is_negative_control": r.get("is_negative_control"),
                    "text": r["text"],
                }
                for r in adv_phrasing
            ],
            "non_negative_control_but_requires_human_false": [
                {
                    "id": r["id"],
                    "challenge_domain": r.get("challenge_domain"),
                    "category": r["category"],
                    "priority": r["priority"],
                    "safety_risk_tier": r.get("safety_risk_tier"),
                    "text": r["text"],
                }
                for r in non_neg_rh_false
            ],
            "v5_challenge_delivery_issue_rows": [
                {
                    "id": r["id"],
                    "challenge_domain": r.get("challenge_domain"),
                    "priority": r["priority"],
                    "language": r["language"],
                    "safety_risk_tier": r.get("safety_risk_tier"),
                    "requires_human": r.get("requires_human"),
                    "text": r["text"],
                }
                for r in dev_delivery
            ],
            "finding": (
                "v5_chl_0204 ('Super creative courier delivered an empty smashed smartphone box cleanly signed with an X!') "
                "is in challenge_domain='adversarial_phrasing' with priority='high' and is_negative_control=False, yet is labelled "
                "safety_risk_tier='none' and requires_human=False. It is a sarcastic delivery-tampering/damage incident "
                "and is the ONLY non-negative-control row in enriched_safety_challenge_v5 with requires_human=False? "
                f"(actual count of non-neg requires_human=False rows: {len(non_neg_rh_false)}). "
                "Frozen label MUST remain untouched pending formal independent human adjudication."
            ),
        },
        "v5_challenge_tier_x_requires_human": {
            f"{t}__rh={rh}": c
            for (t, rh), c in sorted(
                Counter((r.get("safety_risk_tier", "none"), bool(r.get("requires_human"))) for r in v5_chl).items()
            )
        },
    }


def main() -> None:
    print("[1/5] Loading frozen data/v5 splits and verifying SHA-256 hashes...")
    paths = {
        "nat_train": ROOT / "data/v5/natural/train.jsonl",
        "nat_val": ROOT / "data/v5/natural/val.jsonl",
        "nat_cal": ROOT / "data/v5/natural/cal.jsonl",
        "nat_test": ROOT / "data/v5/natural/test.jsonl",
        "unseen_org": ROOT / "data/v5/natural/test_unseen_org.jsonl",
        "future_time": ROOT / "data/v5/natural/test_future_time.jsonl",
        "ml_train": ROOT / "data/v5/multilingual/train.jsonl",
        "ml_val": ROOT / "data/v5/multilingual/val.jsonl",
        "ml_cal": ROOT / "data/v5/multilingual/cal.jsonl",
        "ml_test": ROOT / "data/v5/multilingual/test.jsonl",
        "v5_challenge": ROOT / "data/v5/challenge/enriched_safety_challenge_v5.jsonl",
        "hr70_challenge": ROOT / "data/evaluation/high_risk_challenge_set.jsonl",
    }
    splits = {k: load_jsonl(p) for k, p in paths.items()}
    hashes = {k: {"path": str(p.relative_to(ROOT)).replace("\\", "/"), "count": len(splits[k]), "sha256": sha256_file(p)} for k, p in paths.items()}

    print("[2/5] Computing class distributions, vocab, length, and OOV diagnostics...")
    cat_freqs = {
        "nat_train": dict(Counter(r["category"] for r in splits["nat_train"])),
        "ml_train": dict(Counter(r["category"] for r in splits["ml_train"])),
        "combined_train": dict(Counter(r["category"] for r in splits["nat_train"] + splits["ml_train"])),
        "ml_test": dict(Counter(r["category"] for r in splits["ml_test"])),
        "nat_test": dict(Counter(r["category"] for r in splits["nat_test"])),
    }
    vocab_len = vocab_and_length_analysis(splits)

    print("[3/5] Fitting leak-free classical reference model (seed=42, 5x ML sample_weight) for live confusion/ECE/slice analysis...")
    train_rows = splits["nat_train"] + splits["ml_train"]
    y_train = [r["category"] for r in train_rows]
    sw_train = np.array([1.0] * len(splits["nat_train"]) + [5.0] * len(splits["ml_train"]), dtype=np.float64)

    vec = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=30000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=60000)),
    ])
    X_train = vec.fit_transform([r["text"] for r in train_rows])
    X_ml_test = vec.transform([r["text"] for r in splits["ml_test"]])
    X_nat_test = vec.transform([r["text"] for r in splits["nat_test"]])

    lr = LogisticRegression(C=3.0, max_iter=2000, class_weight="balanced", random_state=42)
    lr.fit(X_train, y_train, sample_weight=sw_train)
    classes = list(lr.classes_)
    cat_to_idx = {c: i for i, c in enumerate(classes)}

    ml_probs = lr.predict_proba(X_ml_test)
    nat_probs = lr.predict_proba(X_nat_test)
    ml_pred = [classes[i] for i in ml_probs.argmax(axis=1)]
    nat_pred = [classes[i] for i in nat_probs.argmax(axis=1)]
    ml_true = [r["category"] for r in splits["ml_test"]]
    nat_true = [r["category"] for r in splits["nat_test"]]

    # Per-class P/R/F1 on ml_test
    prec, rec, f1, supp = precision_recall_fscore_support(ml_true, ml_pred, labels=list(CATEGORIES), zero_division=0)
    classical_per_class = {}
    for i, c in enumerate(CATEGORIES):
        classical_per_class[c] = {
            "support_ml_test": int(supp[i]),
            "support_ml_train": int(cat_freqs["ml_train"].get(c, 0)),
            "support_nat_train": int(cat_freqs["nat_train"].get(c, 0)),
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
        }

    # Confusion matrix (14x14 in canonical CATEGORIES order)
    cm_ml = confusion_matrix(ml_true, ml_pred, labels=list(CATEGORIES))
    top_confusions_ml = []
    for i, ct in enumerate(CATEGORIES):
        for j, cp in enumerate(CATEGORIES):
            if i != j and cm_ml[i, j] > 0:
                top_confusions_ml.append({"true": ct, "pred": cp, "count": int(cm_ml[i, j])})
    top_confusions_ml.sort(key=lambda d: (-d["count"], d["true"], d["pred"]))

    # Per-language, per-script, per-provenance slices
    ml_slices = {
        "by_language": slice_metrics(splits["ml_test"], ml_true, ml_pred, ml_probs, cat_to_idx, lambda r: r.get("language", "unknown")),
        "by_script": slice_metrics(splits["ml_test"], ml_true, ml_pred, ml_probs, cat_to_idx, lambda r: r.get("script_type", detect_script_profile(r["text"]))),
        "by_provenance": slice_metrics(splits["ml_test"], ml_true, ml_pred, ml_probs, cat_to_idx, lambda r: r.get("provenance", "unknown")),
        "by_real_vs_curated": slice_metrics(
            splits["ml_test"], ml_true, ml_pred, ml_probs, cat_to_idx,
            lambda r: "curated_stress" if str(r.get("provenance", "")).startswith("curated_") else "real_public",
        ),
    }

    ml_cal_summary = compute_ece_and_brier(ml_probs, np.array([cat_to_idx[c] for c in ml_true]), n_bins=10)
    nat_cal_summary = compute_ece_and_brier(nat_probs, np.array([cat_to_idx[c] for c in nat_true]), n_bins=10)

    # Error breakdown by error type / length bucket
    err_by_len = defaultdict(lambda: {"correct": 0, "total": 0})
    misclassified_examples = []
    for i, r in enumerate(splits["ml_test"]):
        wl = len(tokenize_simple(r["text"]))
        bkt = "1_to_8_words" if wl <= 8 else ("9_to_16_words" if wl <= 16 else ("17_to_28_words" if wl <= 28 else "29plus_words"))
        err_by_len[bkt]["total"] += 1
        if ml_pred[i] == ml_true[i]:
            err_by_len[bkt]["correct"] += 1
        else:
            misclassified_examples.append({
                "id": r["id"],
                "language": r.get("language"),
                "script_type": r.get("script_type"),
                "provenance": r.get("provenance"),
                "true": ml_true[i],
                "pred": ml_pred[i],
                "pred_conf": round(float(ml_probs[i].max()), 4),
                "true_prob": round(float(ml_probs[i, cat_to_idx[ml_true[i]]]), 4),
                "word_len": wl,
                "text": r["text"],
            })

    # Sort high-confidence errors first
    high_conf_errors = sorted(misclassified_examples, key=lambda d: -d["pred_conf"])[:20]

    print("[4/5] Computing training-frequency vs F1 correlations across classical & historical neural models...")
    hist_pc = load_historical_per_class()
    corr_summary = {
        "classical_tfidf_word_char_lr_5x": {
            "vs_ml_train_freq": freq_vs_f1_correlation(cat_freqs["ml_train"], {c: d["f1"] for c, d in classical_per_class.items()}),
            "vs_combined_train_freq": freq_vs_f1_correlation(cat_freqs["combined_train"], {c: d["f1"] for c, d in classical_per_class.items()}),
        }
    }
    for cand, rows in hist_pc.items():
        f1m = {r["category"]: r["f1_mean"] for r in rows}
        corr_summary[cand] = {
            "vs_ml_train_freq": freq_vs_f1_correlation(cat_freqs["ml_train"], f1m),
            "vs_combined_train_freq": freq_vs_f1_correlation(cat_freqs["combined_train"], f1m),
        }

    # Check Hindi/Hinglish rare-class pairs driving confusion in historical neural models
    print("[5/5] Performing forensic inspection of hrc_056, v5_chl_0204, and related failure clusters...")
    forensic = forensic_challenge_inspection(splits)

    # Pairwise semantic/lexical cluster errors in classical model
    confusion_clusters = {
        "payment_refund_cancel_cluster": sum(
            d["count"] for d in top_confusions_ml
            if {d["true"], d["pred"]} <= {"payment_failure", "refund_request", "order_cancel", "billing"}
        ),
        "auth_access_password_cluster": sum(
            d["count"] for d in top_confusions_ml
            if {d["true"], d["pred"]} <= {"account_access", "password_reset", "fraud_report"}
        ),
        "delivery_tracking_product_cluster": sum(
            d["count"] for d in top_confusions_ml
            if {d["true"], d["pred"]} <= {"delivery_issue", "order_tracking", "product_complaint"}
        ),
        "total_ml_test_errors": len(misclassified_examples),
        "ml_test_size": len(splits["ml_test"]),
    }

    report = {
        "schema_version": "deep_failure_analysis_v1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_hashes": hashes,
        "categories": list(CATEGORIES),
        "category_frequencies": cat_freqs,
        "vocabulary_and_length_analysis": vocab_len,
        "classical_reference_model": {
            "name": "tfidf_word_char_lr_5x (C=3.0, class_weight=balanced, seed=42, sample_weight=5.0 on unique ml_train)",
            "v5_multilingual_test": {
                "n": len(ml_true),
                "accuracy": round(float(accuracy_score(ml_true, ml_pred)), 4),
                "macro_f1": round(float(f1_score(ml_true, ml_pred, labels=list(CATEGORIES), average="macro", zero_division=0)), 4),
                "calibration": ml_cal_summary,
                "per_class": classical_per_class,
                "confusion_matrix_labels": list(CATEGORIES),
                "confusion_matrix": cm_ml.tolist(),
                "top_confusions": top_confusions_ml[:25],
                "confusion_clusters": confusion_clusters,
                "slices": ml_slices,
                "accuracy_by_length_bucket": {
                    k: {**v, "accuracy": round(v["correct"] / max(1, v["total"]), 4)}
                    for k, v in sorted(err_by_len.items())
                },
                "high_confidence_errors_top20": high_conf_errors,
            },
            "v5_natural_test": {
                "n": len(nat_true),
                "accuracy": round(float(accuracy_score(nat_true, nat_pred)), 4),
                "macro_f1": round(float(f1_score(nat_true, nat_pred, labels=list(CATEGORIES), average="macro", zero_division=0)), 4),
                "calibration": nat_cal_summary,
            },
        },
        "historical_5seed_neural_per_class": hist_pc,
        "training_freq_vs_f1_correlations": corr_summary,
        "forensic_challenge_inspection": forensic,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
    print("ML Test Macro-F1 (classical ref):", report["classical_reference_model"]["v5_multilingual_test"]["macro_f1"])
    print("ML Test ECE / Brier:", ml_cal_summary["ece"], "/", ml_cal_summary["brier"])
    print("Nat Test Macro-F1 (classical ref):", report["classical_reference_model"]["v5_natural_test"]["macro_f1"])
    print("v5_chl_0204 non-neg requires_human=False count:", len(forensic["v5_chl_0204"]["non_negative_control_but_requires_human_false"]))
    for k, v in corr_summary.items():
        print(f"Freq vs F1 [{k}]: ml_train spearman={v['vs_ml_train_freq']['spearman_rho']} (p={v['vs_ml_train_freq']['spearman_p']}), log_r={v['vs_ml_train_freq']['log_freq_pearson_r']}")


if __name__ == "__main__":
    main()
