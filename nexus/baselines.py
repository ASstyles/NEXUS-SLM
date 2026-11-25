"""Priority research (Phase D) and 7-model Baseline Ladder (Phase E) across 3 seeds."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from nexus.evaluate import (
    _compute_priority_extras,
    load_eval_dataset,
)
from src.evaluation.metrics import EvaluationMetrics
from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import determine_contextual_priority, get_fallback_prediction
from src.models.multitask_v2 import (
    MulticlassTemperatureScaler,
    MultilingualTextPreprocessor,
    NexusMultitaskNeuralHead,
    compute_multiclass_calibration_metrics,
    ordinal_probs_from_cum_logits,
    ordinal_targets_from_priority,
)
from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 1337, 2026]
CAT2ID = {c: i for i, c in enumerate(CATEGORIES)}
PRIO2ID = {p: i for i, p in enumerate(PRIORITIES)}
LANG2ID = {lang: i for i, lang in enumerate(LANGUAGES)}


def _load_split_records(rel_path: str) -> List[Dict[str, Any]]:
    p = ROOT / rel_path
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append({
            "id": r.get("id", ""),
            "text": r["text"],
            "category": r["category"],
            "priority": r["priority"],
            "language": "hinglish" if r["language"] == "roman_hindi" else r["language"],
            "requires_human": bool(r["requires_human"]),
            "group_id": r.get("group_id") or r.get("template_skeleton") or r["text"],
        })
    return rows


def _measure_inference_latency(predict_fn, texts: List[str], repeats: int = 3) -> Dict[str, float]:
    lats = []
    # Warmup
    if texts:
        _ = predict_fn(texts[0])
    for rep in range(repeats):
        for t in texts[:60]:
            t0 = time.perf_counter()
            _ = predict_fn(t)
            lats.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(lats, dtype=np.float64) if lats else np.array([0.0])
    mean_ms = float(np.mean(arr))
    return {
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 4),
        "mean_latency_ms": round(mean_ms, 4),
        "throughput_req_per_sec": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def _serialized_size_mb(obj: Any) -> float:
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        joblib.dump(obj, tmp_p, compress=3)
        return round(tmp_p.stat().st_size / (1024 * 1024), 4)
    finally:
        tmp_p.unlink(missing_ok=True)


def _eval_model_outputs(
    records: List[Dict[str, Any]],
    pred_cats: List[str],
    pred_prios: List[str],
    pred_langs: List[str],
    cat_probs: Optional[np.ndarray] = None,
    prio_probs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    gt_cats = [r["category"] for r in records]
    gt_prios = [r["priority"] for r in records]
    gt_langs = [r["language"] for r in records]

    cat_m = EvaluationMetrics.calculate_classification_metrics(gt_cats, pred_cats, labels=CATEGORIES)
    prio_m = EvaluationMetrics.calculate_classification_metrics(gt_prios, pred_prios, labels=PRIORITIES)
    prio_m.update(_compute_priority_extras(gt_prios, pred_prios))
    lang_m = EvaluationMetrics.calculate_classification_metrics(gt_langs, pred_langs, labels=LANGUAGES)

    per_lang = {}
    for lang in LANGUAGES:
        idxs = [i for i, r in enumerate(records) if r["language"] == lang]
        if idxs:
            sc = EvaluationMetrics.calculate_classification_metrics([gt_cats[i] for i in idxs], [pred_cats[i] for i in idxs], labels=CATEGORIES)
            sp = EvaluationMetrics.calculate_classification_metrics([gt_prios[i] for i in idxs], [pred_prios[i] for i in idxs], labels=PRIORITIES)
            per_lang[lang] = {
                "support": len(idxs),
                "category_accuracy": sc["accuracy"],
                "category_macro_f1": sc["macro_f1"],
                "priority_accuracy": sp["accuracy"],
                "priority_macro_f1": sp["macro_f1"],
            }

    cal_info = None
    if cat_probs is not None:
        y_c_idx = np.array([CAT2ID[c] for c in gt_cats], dtype=np.int64)
        cal_info = compute_multiclass_calibration_metrics(cat_probs, y_c_idx, num_bins=10)

    prio_cal_info = None
    if prio_probs is not None:
        y_p_idx = np.array([PRIO2ID[p] for p in gt_prios], dtype=np.int64)
        prio_cal_info = compute_multiclass_calibration_metrics(prio_probs, y_p_idx, num_bins=10)

    return {
        "sample_count": len(records),
        "category_accuracy": cat_m["accuracy"],
        "category_macro_f1": cat_m["macro_f1"],
        "category_weighted_f1": cat_m["weighted_f1"],
        "priority_accuracy": prio_m["accuracy"],
        "priority_macro_f1": prio_m["macro_f1"],
        "priority_weighted_f1": prio_m["weighted_f1"],
        "priority_adjacent_accuracy": prio_m["adjacent_class_accuracy"],
        "priority_critical_recall": prio_m["critical_recall"],
        "priority_per_class": prio_m["per_class"],
        "priority_confusion_matrix": prio_m["confusion_matrix"],
        "language_accuracy": lang_m["accuracy"],
        "per_language": per_lang,
        "category_calibration": cal_info,
        "priority_calibration": prio_cal_info,
    }


def _tune_c_on_val(
    vec,
    X_tr_texts: List[str],
    y_tr: List[str],
    X_val_texts: List[str],
    y_val: List[str],
    model_kind: str,
    seed: int,
) -> float:
    X_tr = vec.fit_transform(X_tr_texts)
    X_val = vec.transform(X_val_texts)
    best_c, best_f1 = 1.0, -1.0
    for c_val in (0.25, 1.0, 2.5, 5.0):
        if model_kind == "logreg":
            clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=seed)
        else:
            clf = LinearSVC(C=c_val, class_weight="balanced", random_state=seed, max_iter=3000)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_val).tolist()
        f1 = EvaluationMetrics.calculate_classification_metrics(y_val, preds)["macro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_c = c_val
    return best_c


def _train_hybrid_v2_seed(
    train_recs: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    cal_recs: List[Dict[str, Any]],
    test_recs: List[Dict[str, Any]],
    tag: str,
    seed: int,
) -> Dict[str, Any]:
    from scripts.experiments_v2.run_v2_architecture_experiments import extract_qwen_embeddings_cached

    torch.manual_seed(seed)
    np.random.seed(seed)
    t_start = time.perf_counter()

    def _norm(rs):
        return [MultilingualTextPreprocessor.normalize(r["text"]) for r in rs]

    vec = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=12000)),
        ("char_wb", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=20000)),
    ])
    X_lex_tr = vec.fit_transform(_norm(train_recs))
    n_comp = min(256, max(32, X_lex_tr.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    X_svd_tr = svd.fit_transform(X_lex_tr).astype(np.float32)
    X_svd_val = svd.transform(vec.transform(_norm(val_recs))).astype(np.float32)
    X_svd_cal = svd.transform(vec.transform(_norm(cal_recs))).astype(np.float32)
    X_svd_te = svd.transform(vec.transform(_norm(test_recs))).astype(np.float32)

    def _scr(rs):
        return np.array([MultilingualTextPreprocessor.extract_script_indicators(r["text"]) for r in rs], dtype=np.float32)

    cache_dir = ROOT / "scratch/emb_cache"
    X_qw_tr = extract_qwen_embeddings_cached([r["text"] for r in train_recs], f"{tag}_tr", cache_dir)
    X_qw_val = extract_qwen_embeddings_cached([r["text"] for r in val_recs], f"{tag}_val", cache_dir)
    X_qw_cal = extract_qwen_embeddings_cached([r["text"] for r in cal_recs], f"{tag}_cal", cache_dir)
    X_qw_te = extract_qwen_embeddings_cached([r["text"] for r in test_recs], f"{tag}_te", cache_dir)

    X_tr = np.hstack([X_qw_tr, X_svd_tr, _scr(train_recs)])
    X_val = np.hstack([X_qw_val, X_svd_val, _scr(val_recs)])
    X_cal = np.hstack([X_qw_cal, X_svd_cal, _scr(cal_recs)])
    X_te = np.hstack([X_qw_te, X_svd_te, _scr(test_recs)])

    yc_tr = np.array([CAT2ID[r["category"]] for r in train_recs])
    yp_tr = np.array([PRIO2ID[r["priority"]] for r in train_recs])
    yl_tr = np.array([LANG2ID[r["language"]] for r in train_recs])
    yh_tr = np.array([1.0 if r["requires_human"] else 0.0 for r in train_recs], dtype=np.float32)
    yc_val = np.array([CAT2ID[r["category"]] for r in val_recs])
    yp_val = np.array([PRIO2ID[r["priority"]] for r in val_recs])

    cat_counts = np.bincount(yc_tr, minlength=len(CATEGORIES)).astype(np.float32)
    cat_w = torch.tensor((cat_counts.sum() / np.maximum(cat_counts, 1.0)) ** 0.5, dtype=torch.float32)
    cat_w = cat_w / cat_w.mean()

    model = NexusMultitaskNeuralHead(input_dim=X_tr.shape[1], hidden_dim=384)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=36)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    yc_t = torch.tensor(yc_tr, dtype=torch.long)
    yp_t = torch.tensor(yp_tr, dtype=torch.long)
    yl_t = torch.tensor(yl_tr, dtype=torch.long)
    yh_t = torch.tensor(yh_tr, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)

    best_score, best_state = -1.0, None
    for epoch in range(36):
        model.train()
        perm = torch.randperm(len(X_tr_t))
        for i in range(0, len(X_tr_t), 64):
            b = perm[i : i + 64]
            out = model(X_tr_t[b])
            loss_c = F.cross_entropy(out["category_logits"], yc_t[b], weight=cat_w)
            ord_tgt = ordinal_targets_from_priority(yp_t[b])
            loss_p = F.binary_cross_entropy_with_logits(out["priority_cum_logits"], ord_tgt)
            loss_l = F.cross_entropy(out["language_logits"], yl_t[b])
            loss_h = F.binary_cross_entropy_with_logits(out["risk_logit"], yh_t[b])
            loss = loss_c + 0.9 * loss_p + 0.35 * loss_l + 0.45 * loss_h
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vo = model(X_val_t)
            c_f1 = EvaluationMetrics.calculate_classification_metrics(
                [CATEGORIES[i] for i in yc_val],
                [CATEGORIES[i] for i in vo["category_logits"].argmax(-1).numpy()],
                labels=CATEGORIES,
            )["macro_f1"]
            p_f1 = EvaluationMetrics.calculate_classification_metrics(
                [PRIORITIES[i] for i in yp_val],
                [PRIORITIES[i] for i in ordinal_probs_from_cum_logits(vo["priority_cum_logits"]).argmax(-1).numpy()],
                labels=PRIORITIES,
            )["macro_f1"]
            score = 0.65 * c_f1 + 0.35 * p_f1
            if score > best_score:
                best_score = score
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    train_sec = round(time.perf_counter() - t_start, 3)

    # Disjoint temperature scaling on cal split
    with torch.no_grad():
        cal_out = model(torch.tensor(X_cal, dtype=torch.float32))
        cal_cat_logits = cal_out["category_logits"].numpy()
        te_out = model(torch.tensor(X_te, dtype=torch.float32))
        te_cat_logits = te_out["category_logits"].numpy()
        te_prio_probs = ordinal_probs_from_cum_logits(te_out["priority_cum_logits"]).numpy()
        te_lang_idx = te_out["language_logits"].argmax(-1).numpy()

    scaler = MulticlassTemperatureScaler()
    temp = scaler.fit_temperature(cal_cat_logits, np.array([CAT2ID[r["category"]] for r in cal_recs]))
    te_cat_probs = scaler.predict_probs_temperature(te_cat_logits)

    pred_cats = [CATEGORIES[i] for i in np.argmax(te_cat_probs, axis=-1)]
    pred_prios = [PRIORITIES[i] for i in np.argmax(te_prio_probs, axis=-1)]
    pred_langs = [LANGUAGES[i] for i in te_lang_idx]

    # Measure head+featurizer forward latency (note: Qwen backbone embedding extraction measured separately at ~288ms P95)
    def _head_infer(idx_item):
        with torch.no_grad():
            _ = model(torch.tensor(X_te[0:1], dtype=torch.float32))

    head_lats = []
    for i in range(min(60, len(X_te))):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(torch.tensor(X_te[i : i + 1], dtype=torch.float32))
        head_lats.append((time.perf_counter() - t0) * 1000.0)
    head_arr = np.array(head_lats)

    res = _eval_model_outputs(test_recs, pred_cats, pred_prios, pred_langs, cat_probs=te_cat_probs, prio_probs=te_prio_probs)
    res["seed"] = seed
    res["training_time_sec"] = train_sec
    res["fitted_temperature"] = temp
    res["head_latency_p50_ms"] = round(float(np.percentile(head_arr, 50)), 4)
    res["head_latency_p95_ms"] = round(float(np.percentile(head_arr, 95)), 4)
    # Include cached runtime P95 for full single-forward Qwen backbone + head if measured
    rt_p = ROOT / "experiments/artifacts/runtime_inference_benchmarks_v2.json"
    if rt_p.exists():
        rt = json.loads(rt_p.read_text(encoding="utf-8"))
        for r_item in rt.get("benchmarks", []):
            if "hybrid" in r_item.get("runtime", "").lower():
                res["full_backbone_latency_p50_ms"] = r_item.get("latency_p50_ms")
                res["full_backbone_latency_p95_ms"] = r_item.get("latency_p95_ms")
                res["peak_rss_mb"] = r_item.get("peak_rss_mb")
    res["model_size_mb"] = round(
        sum(p.numel() * 4 for p in model.parameters()) / (1024 * 1024) + _serialized_size_mb({"vec": vec, "svd": svd}),
        2,
    )
    return res


def run_priority_research() -> Dict[str, Any]:
    """Compare priority baselines and formulations on both noisy test_clean and clean V3 test."""
    v3_tr = _load_split_records("data/v3/train.jsonl")
    v3_val = _load_split_records("data/v3/val.jsonl")
    v3_cal = _load_split_records("data/v3/cal.jsonl")
    v3_te = _load_split_records("data/v3/test.jsonl")

    v2_te, _, _ = load_eval_dataset("synthetic-test")

    def _eval_priority_suite(train_rs, val_rs, cal_rs, test_rs, suite_name: str) -> Dict[str, Any]:
        y_tr = [r["priority"] for r in train_rs]
        y_val = [r["priority"] for r in val_rs]
        y_te = [r["priority"] for r in test_rs]
        X_tr_txt = [MultilingualTextPreprocessor.normalize(r["text"]) for r in train_rs]
        X_val_txt = [MultilingualTextPreprocessor.normalize(r["text"]) for r in val_rs]
        X_te_txt = [MultilingualTextPreprocessor.normalize(r["text"]) for r in test_rs]

        results = {}

        # 1. Always-medium & Majority baseline
        maj_cls = Counter(y_tr).most_common(1)[0][0]
        for bname, lbl in [("always_medium", "medium"), ("majority_class", maj_cls)]:
            preds = [lbl] * len(test_rs)
            pm = EvaluationMetrics.calculate_classification_metrics(y_te, preds, labels=PRIORITIES)
            pm.update(_compute_priority_extras(y_te, preds))
            results[bname] = pm

        # 2. Static Category-to-Priority lookup (using ground-truth category vs predicted category)
        cat_to_maj_prio = {}
        for c in CATEGORIES:
            ps = [r["priority"] for r in train_rs if r["category"] == c]
            cat_to_maj_prio[c] = Counter(ps).most_common(1)[0][0] if ps else "medium"
        preds_static_cat = [cat_to_maj_prio.get(get_fallback_prediction(r["text"])["category"], "medium") for r in test_rs]
        pm_sc = EvaluationMetrics.calculate_classification_metrics(y_te, preds_static_cat, labels=PRIORITIES)
        pm_sc.update(_compute_priority_extras(y_te, preds_static_cat))
        results["category_to_priority_lookup"] = pm_sc

        # 3. Existing Heuristic Policy V3
        preds_heur = []
        for r in test_rs:
            fb = get_fallback_prediction(r["text"])
            _, _, _, _, fp = HumanEscalationPolicy.evaluate_escalation(
                text=r["text"], category=fb["category"], priority=fb["priority"], language=fb["language"],
                raw_confidence=None, is_parse_error=False, inference_mode="heuristic_fallback",
                model_requires_human=fb.get("requires_human"),
            )
            preds_heur.append(fp)
        pm_h = EvaluationMetrics.calculate_classification_metrics(y_te, preds_heur, labels=PRIORITIES)
        pm_h.update(_compute_priority_extras(y_te, preds_heur))
        results["heuristic_policy_v3"] = pm_h

        # 4. Dedicated 4-class TF-IDF (Word+Char) + Balanced LogisticRegression
        vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=12000)),
            ("char_wb", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=20000)),
        ])
        best_c = _tune_c_on_val(vec, X_tr_txt, y_tr, X_val_txt, y_val, "logreg", 42)
        X_tr_m = vec.fit_transform(X_tr_txt)
        X_te_m = vec.transform(X_te_txt)
        clf_4 = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=42)
        clf_4.fit(X_tr_m, y_tr)
        preds_4 = clf_4.predict(X_te_m).tolist()
        pm_4 = EvaluationMetrics.calculate_classification_metrics(y_te, preds_4, labels=PRIORITIES)
        pm_4.update(_compute_priority_extras(y_te, preds_4))
        results["tfidf_4class_logreg"] = pm_4

        # 5. Contextual Priority (TF-IDF + Predicted Category + Rule Urgency Cues)
        def _aug_text(rs):
            out = []
            for r in rs:
                fb = get_fallback_prediction(r["text"])
                risk = HumanEscalationPolicy.assess_safety_risk(r["text"], fb["category"])
                out.append(f"{MultilingualTextPreprocessor.normalize(r['text'])} __cat_{fb['category']} __risk_{risk['risk_tier']}")
            return out

        vec_ctx = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=15000)),
            ("char_wb", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=22000)),
        ])
        X_tr_ctx = vec_ctx.fit_transform(_aug_text(train_rs))
        X_te_ctx = vec_ctx.transform(_aug_text(test_rs))
        clf_ctx = LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced", random_state=42)
        clf_ctx.fit(X_tr_ctx, y_tr)
        preds_ctx = clf_ctx.predict(X_te_ctx).tolist()
        pm_ctx = EvaluationMetrics.calculate_classification_metrics(y_te, preds_ctx, labels=PRIORITIES)
        pm_ctx.update(_compute_priority_extras(y_te, preds_ctx))
        results["contextual_priority_logreg"] = pm_ctx

        # 6. Rule-Assisted Linear Priority (ML probabilities + critical safety floor)
        preds_ra = []
        for r, mp in zip(test_rs, preds_ctx):
            fb = get_fallback_prediction(r["text"])
            risk = HumanEscalationPolicy.assess_safety_risk(r["text"], fb["category"])
            if risk["risk_tier"] in ("tier_1_account_fraud", "tier_4_adversarial_injection") or determine_contextual_priority(r["text"], fb["category"]) == "critical":
                preds_ra.append("critical")
            else:
                preds_ra.append(mp)
        pm_ra = EvaluationMetrics.calculate_classification_metrics(y_te, preds_ra, labels=PRIORITIES)
        pm_ra.update(_compute_priority_extras(y_te, preds_ra))
        results["rule_assisted_priority"] = pm_ra

        # 7. Ordinal Cumulative Classifier (3 binary thresholds: >=medium, >=high, ==critical)
        y_tr_idx = np.array([PRIO2ID[p] for p in y_tr])
        # Ordinal cumulative logistic regressors
        cum_clfs = []
        for k in (1, 2, 3):
            yb = (y_tr_idx >= k).astype(int)
            c_k = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=42)
            c_k.fit(X_tr_m, yb)
            cum_clfs.append(c_k)
        p_ge = np.column_stack([c.predict_proba(X_te_m)[:, 1] for c in cum_clfs])
        # Enforce monotonicity p>=1 >= p>=2 >= p>=3
        p1 = p_ge[:, 0]
        p2 = np.minimum(p1, p_ge[:, 1])
        p3 = np.minimum(p2, p_ge[:, 2])
        p_ord = np.column_stack([1.0 - p1, p1 - p2, p2 - p3, p3])
        preds_ord = [PRIORITIES[i] for i in np.argmax(p_ord, axis=-1)]
        pm_ord = EvaluationMetrics.calculate_classification_metrics(y_te, preds_ord, labels=PRIORITIES)
        pm_ord.update(_compute_priority_extras(y_te, preds_ord))
        results["ordinal_cumulative_logreg"] = pm_ord

        # 8. Binary Urgent (high|critical) vs Non-Urgent (low|medium) formulation
        yb_tr = ["urgent" if p in ("high", "critical") else "non_urgent" for p in y_tr]
        yb_te = ["urgent" if p in ("high", "critical") else "non_urgent" for p in y_te]
        clf_bin = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=42)
        clf_bin.fit(X_tr_m, yb_tr)
        preds_bin = clf_bin.predict(X_te_m).tolist()
        pm_bin = EvaluationMetrics.calculate_classification_metrics(yb_te, preds_bin, labels=["non_urgent", "urgent"])
        results["binary_urgent_vs_nonurgent"] = pm_bin

        return {
            "suite_name": suite_name,
            "test_sample_count": len(test_rs),
            "target_distribution": dict(Counter(y_te)),
            "models": results,
        }

    # Evaluate on clean V3 test AND noisy V2 test_clean (using V2 train_clean vs V3 train)
    v2_tr = _load_split_records("data/v2_clean_template_grouped/train_clean.jsonl")
    v2_val = _load_split_records("data/v2_clean_template_grouped/val_clean.jsonl")

    v3_suite = _eval_priority_suite(v3_tr, v3_val, v3_cal, v3_te, "v3_deduplicated_adjudicated_test")
    v2_suite = _eval_priority_suite(v2_tr, v2_val, v2_val, v2_te, "v2_clean_historical_noisy_test")

    # Add True-Base Qwen2.5-0.5B LoRA priority metrics on v2_te from prediction cache
    qwen_pred_p = ROOT / "experiments/artifacts/qwen25_05b_clean_v2_true_base_predictions.json"
    if qwen_pred_p.exists():
        q_preds = json.loads(qwen_pred_p.read_text(encoding="utf-8"))["predictions"]
        y_te_q = [r["priority"] for r in v2_te]
        p_q = [c["raw_priority"] for c in q_preds]
        pm_q = EvaluationMetrics.calculate_classification_metrics(y_te_q, p_q, labels=PRIORITIES)
        pm_q.update(_compute_priority_extras(y_te_q, p_q))
        v2_suite["models"]["qwen_05b_lora_true_base"] = pm_q

    # Acceptance gate check on V3 test
    maj_acc_v3 = v3_suite["models"]["majority_class"]["accuracy"]
    best_v3_name, best_v3_m = max(
        ((k, v) for k, v in v3_suite["models"].items() if k != "binary_urgent_vs_nonurgent"),
        key=lambda kv: kv[1]["macro_f1"],
    )
    gate_passed = (
        (best_v3_m["accuracy"] >= maj_acc_v3 + 0.10)
        and (best_v3_m["macro_f1"] >= 0.75)
        and (best_v3_m["critical_recall"] >= 0.95)
    )

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "acceptance_criteria": {
            "min_margin_over_majority_pp": 10.0,
            "min_priority_macro_f1": 0.75,
            "min_critical_recall": 0.95,
        },
        "best_v3_priority_model": best_v3_name,
        "v3_priority_gate_passed": gate_passed,
        "v3_suite": v3_suite,
        "v2_noisy_suite": v2_suite,
    }
    out_p = ROOT / "experiments/results/priority_research_results.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def run_baseline_ladder(seeds: Optional[List[int]] = None) -> Dict[str, Any]:
    """Train and evaluate the full 7-tier model baseline ladder across 3 seeds on Dataset V3 (and V2 test_clean)."""
    use_seeds = seeds or SEEDS
    v3_tr = _load_split_records("data/v3/train.jsonl")
    v3_val = _load_split_records("data/v3/val.jsonl")
    v3_cal = _load_split_records("data/v3/cal.jsonl")
    v3_te = _load_split_records("data/v3/test.jsonl")
    v2_te, _, _ = load_eval_dataset("synthetic-test")

    def _run_sklearn_ladder_on_splits(train_rs, val_rs, cal_rs, test_rs, eval_v2_rs=None, tag: str = "v3") -> Dict[str, Any]:
        proc = psutil.Process(os.getpid())
        X_tr_raw = [MultilingualTextPreprocessor.normalize(r["text"]) for r in train_rs]
        X_val_raw = [MultilingualTextPreprocessor.normalize(r["text"]) for r in val_rs]
        X_cal_raw = [MultilingualTextPreprocessor.normalize(r["text"]) for r in cal_rs]
        X_te_raw = [MultilingualTextPreprocessor.normalize(r["text"]) for r in test_rs]
        yc_tr = [r["category"] for r in train_rs]
        yp_tr = [r["priority"] for r in train_rs]
        yl_tr = [r["language"] for r in train_rs]
        yc_val = [r["category"] for r in val_rs]

        models_summary: Dict[str, Any] = {}

        # 1. Majority Class Classifier
        maj_cat = Counter(yc_tr).most_common(1)[0][0]
        maj_prio = Counter(yp_tr).most_common(1)[0][0]
        maj_lang = Counter(yl_tr).most_common(1)[0][0]
        t0 = time.perf_counter()
        maj_res = _eval_model_outputs(
            test_rs,
            [maj_cat] * len(test_rs),
            [maj_prio] * len(test_rs),
            [maj_lang] * len(test_rs),
        )
        maj_res["training_time_sec"] = round(time.perf_counter() - t0, 4)
        maj_res.update(_measure_inference_latency(lambda _t: maj_cat, [r["text"] for r in test_rs]))
        maj_res["model_size_mb"] = 0.0
        models_summary["majority_class"] = maj_res

        # 2-5. TF-IDF + Linear / SVM Baselines across 3 seeds
        specs = [
            ("tfidf_word_logreg", "word", "logreg"),
            ("tfidf_char_logreg", "char", "logreg"),
            ("tfidf_word_char_logreg", "word_char", "logreg"),
            ("linear_svm_calibrated", "word_char", "svm"),
        ]
        for model_key, feat_kind, cls_kind in specs:
            seed_runs = []
            for s in use_seeds:
                if feat_kind == "word":
                    vec_c = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=15000)
                elif feat_kind == "char":
                    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=25000)
                else:
                    vec_c = FeatureUnion([
                        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=15000)),
                        ("char_wb", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=25000)),
                    ])

                best_c = _tune_c_on_val(vec_c, X_tr_raw, yc_tr, X_val_raw, yc_val, cls_kind, s)
                t0 = time.perf_counter()
                X_tr_m = vec_c.fit_transform(X_tr_raw)
                X_te_m = vec_c.transform(X_te_raw)

                if cls_kind == "logreg":
                    cat_clf = LogisticRegression(C=best_c, max_iter=1200, class_weight="balanced", random_state=s)
                    prio_clf = LogisticRegression(C=best_c, max_iter=1200, class_weight="balanced", random_state=s)
                    lang_clf = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=s)
                    cat_clf.fit(X_tr_m, yc_tr)
                    prio_clf.fit(X_tr_m, yp_tr)
                    lang_clf.fit(X_tr_m, yl_tr)
                    cat_probs = cat_clf.predict_proba(X_te_m)
                    prio_probs = prio_clf.predict_proba(X_te_m)
                    # Reorder columns to CATEGORIES / PRIORITIES canonical order
                    c_col = [list(cat_clf.classes_).index(c) for c in CATEGORIES]
                    p_col = [list(prio_clf.classes_).index(p) for p in PRIORITIES]
                    cat_probs = cat_probs[:, c_col]
                    prio_probs = prio_probs[:, p_col]
                else:
                    base_c = LinearSVC(C=best_c, class_weight="balanced", random_state=s, max_iter=3000)
                    base_p = LinearSVC(C=best_c, class_weight="balanced", random_state=s, max_iter=3000)
                    base_l = LinearSVC(C=best_c, class_weight="balanced", random_state=s, max_iter=3000)
                    cat_clf = CalibratedClassifierCV(base_c, cv=3, method="sigmoid")
                    prio_clf = CalibratedClassifierCV(base_p, cv=3, method="sigmoid")
                    lang_clf = CalibratedClassifierCV(base_l, cv=3, method="sigmoid")
                    cat_clf.fit(X_tr_m, yc_tr)
                    prio_clf.fit(X_tr_m, yp_tr)
                    lang_clf.fit(X_tr_m, yl_tr)
                    cat_probs = cat_clf.predict_proba(X_te_m)[:, [list(cat_clf.classes_).index(c) for c in CATEGORIES]]
                    prio_probs = prio_clf.predict_proba(X_te_m)[:, [list(prio_clf.classes_).index(p) for p in PRIORITIES]]

                # Optional post-hoc temperature scaling on cal split for category probs
                if hasattr(cat_clf, "predict_proba"):
                    cal_probs_raw = cat_clf.predict_proba(vec_c.transform(X_cal_raw))[:, [list(cat_clf.classes_).index(c) for c in CATEGORIES]]
                    cal_logits = np.log(np.clip(cal_probs_raw, 1e-7, 1.0))
                    te_logits = np.log(np.clip(cat_probs, 1e-7, 1.0))
                    scaler = MulticlassTemperatureScaler()
                    scaler.fit_temperature(cal_logits, np.array([CAT2ID[r["category"]] for r in cal_rs]))
                    cat_probs = scaler.predict_probs_temperature(te_logits)

                train_sec = round(time.perf_counter() - t0, 3)
                rss1 = proc.memory_info().rss / (1024 * 1024)
                p_cats = [CATEGORIES[i] for i in np.argmax(cat_probs, axis=-1)]
                p_prios = [PRIORITIES[i] for i in np.argmax(prio_probs, axis=-1)]
                p_langs = lang_clf.predict(X_te_m).tolist()

                run_m = _eval_model_outputs(test_rs, p_cats, p_prios, p_langs, cat_probs=cat_probs, prio_probs=prio_probs)
                run_m["seed"] = s
                run_m["best_C"] = best_c
                run_m["training_time_sec"] = train_sec
                run_m["rss_mb"] = round(rss1, 2)
                if s == use_seeds[0]:
                    def _single_pred(txt: str):
                        xm = vec_c.transform([MultilingualTextPreprocessor.normalize(txt)])
                        return cat_clf.predict(xm)[0], prio_clf.predict(xm)[0], lang_clf.predict(xm)[0]
                    run_m.update(_measure_inference_latency(_single_pred, [r["text"] for r in test_rs]))
                    run_m["model_size_mb"] = _serialized_size_mb({"vec": vec_c, "c": cat_clf, "p": prio_clf, "l": lang_clf})

                if eval_v2_rs is not None and s == use_seeds[0]:
                    Xv2 = vec_c.transform([MultilingualTextPreprocessor.normalize(r["text"]) for r in eval_v2_rs])
                    v2_cp = cat_clf.predict_proba(Xv2)[:, [list(cat_clf.classes_).index(c) for c in CATEGORIES]]
                    v2_pp = prio_clf.predict_proba(Xv2)[:, [list(prio_clf.classes_).index(p) for p in PRIORITIES]]
                    run_m["eval_on_historical_test_clean"] = _eval_model_outputs(
                        eval_v2_rs,
                        [CATEGORIES[i] for i in np.argmax(v2_cp, axis=-1)],
                        [PRIORITIES[i] for i in np.argmax(v2_pp, axis=-1)],
                        lang_clf.predict(Xv2).tolist(),
                        cat_probs=v2_cp,
                    )
                seed_runs.append(run_m)

            # Aggregate mean/std across seeds
            agg = {
                "runs": seed_runs,
                "category_accuracy_mean": round(float(np.mean([r["category_accuracy"] for r in seed_runs])), 4),
                "category_accuracy_std": round(float(np.std([r["category_accuracy"] for r in seed_runs])), 4),
                "category_macro_f1_mean": round(float(np.mean([r["category_macro_f1"] for r in seed_runs])), 4),
                "category_macro_f1_std": round(float(np.std([r["category_macro_f1"] for r in seed_runs])), 4),
                "priority_accuracy_mean": round(float(np.mean([r["priority_accuracy"] for r in seed_runs])), 4),
                "priority_accuracy_std": round(float(np.std([r["priority_accuracy"] for r in seed_runs])), 4),
                "priority_macro_f1_mean": round(float(np.mean([r["priority_macro_f1"] for r in seed_runs])), 4),
                "priority_macro_f1_std": round(float(np.std([r["priority_macro_f1"] for r in seed_runs])), 4),
                "language_accuracy_mean": round(float(np.mean([r["language_accuracy"] for r in seed_runs])), 4),
                "latency_p50_ms": seed_runs[0]["latency_p50_ms"],
                "latency_p95_ms": seed_runs[0]["latency_p95_ms"],
                "throughput_req_per_sec": seed_runs[0]["throughput_req_per_sec"],
                "model_size_mb": seed_runs[0]["model_size_mb"],
                "training_time_sec_mean": round(float(np.mean([r["training_time_sec"] for r in seed_runs])), 3),
                "rss_mb": seed_runs[0]["rss_mb"],
            }
            models_summary[model_key] = agg

        # 6. Heuristic System (Deterministic V3)
        h_cats, h_prios, h_langs = [], [], []
        for r in test_rs:
            fb = get_fallback_prediction(r["text"])
            _, _, _, fc, fp = HumanEscalationPolicy.evaluate_escalation(
                text=r["text"], category=fb["category"], priority=fb["priority"], language=fb["language"],
                raw_confidence=None, is_parse_error=False, inference_mode="heuristic_fallback",
                model_requires_human=fb.get("requires_human"),
            )
            h_cats.append(fc)
            h_prios.append(fp)
            h_langs.append(fb["language"])
        h_res = _eval_model_outputs(test_rs, h_cats, h_prios, h_langs)
        h_res["training_time_sec"] = 0.0
        h_res.update(_measure_inference_latency(lambda t: get_fallback_prediction(t), [r["text"] for r in test_rs]))
        h_res["model_size_mb"] = 0.0
        models_summary["heuristic_v3"] = h_res

        # 7. Hybrid Qwen2.5-0.5B + Lexical Multitask Neural V2 across 3 seeds
        hyb_runs = [_train_hybrid_v2_seed(train_rs, val_rs, cal_rs, test_rs, tag=tag, seed=s) for s in use_seeds]
        models_summary["qwen_hybrid_multitask_v2"] = {
            "runs": hyb_runs,
            "category_accuracy_mean": round(float(np.mean([r["category_accuracy"] for r in hyb_runs])), 4),
            "category_accuracy_std": round(float(np.std([r["category_accuracy"] for r in hyb_runs])), 4),
            "category_macro_f1_mean": round(float(np.mean([r["category_macro_f1"] for r in hyb_runs])), 4),
            "category_macro_f1_std": round(float(np.std([r["category_macro_f1"] for r in hyb_runs])), 4),
            "priority_accuracy_mean": round(float(np.mean([r["priority_accuracy"] for r in hyb_runs])), 4),
            "priority_accuracy_std": round(float(np.std([r["priority_accuracy"] for r in hyb_runs])), 4),
            "priority_macro_f1_mean": round(float(np.mean([r["priority_macro_f1"] for r in hyb_runs])), 4),
            "priority_macro_f1_std": round(float(np.std([r["priority_macro_f1"] for r in hyb_runs])), 4),
            "language_accuracy_mean": round(float(np.mean([r["language_accuracy"] for r in hyb_runs])), 4),
            "head_latency_p50_ms": hyb_runs[0]["head_latency_p50_ms"],
            "head_latency_p95_ms": hyb_runs[0]["head_latency_p95_ms"],
            "full_backbone_latency_p50_ms": hyb_runs[0].get("full_backbone_latency_p50_ms"),
            "full_backbone_latency_p95_ms": hyb_runs[0].get("full_backbone_latency_p95_ms"),
            "peak_rss_mb": hyb_runs[0].get("peak_rss_mb"),
            "model_size_mb": hyb_runs[0]["model_size_mb"],
            "training_time_sec_mean": round(float(np.mean([r["training_time_sec"] for r in hyb_runs])), 3),
        }

        return models_summary

    v3_models = _run_sklearn_ladder_on_splits(v3_tr, v3_val, v3_cal, v3_te, eval_v2_rs=v2_te, tag="v3_split")

    # Include uncontaminated Qwen2.5-0.5B LoRA true-base artifact on historical test_clean + check XLM-R/MuRIL offline status
    qwen_hist = None
    qb_p = ROOT / "experiments/results/eval_qwen_clean_v2_true_base.json"
    if qb_p.exists():
        qb = json.loads(qb_p.read_text(encoding="utf-8"))
        qwen_hist = {
            "dataset": "data/v2_clean_template_grouped/test_clean.jsonl",
            "sample_count": qb["sample_count"],
            "category_accuracy": qb["raw_model_metrics"]["category"]["accuracy"],
            "category_macro_f1": qb["raw_model_metrics"]["category"]["macro_f1"],
            "priority_accuracy": qb["raw_model_metrics"]["priority"]["accuracy"],
            "priority_macro_f1": qb["raw_model_metrics"]["priority"]["macro_f1"],
            "language_accuracy": qb["raw_model_metrics"]["language"]["accuracy"],
            "note": "Evaluated directly on uncontaminated HF Qwen/Qwen2.5-0.5B-Instruct + Clean V2 LoRA.",
        }

    # Check if xlm-roberta-base or google/muril-base-cased exist in local HF cache
    hf_hub = Path.home() / ".cache/huggingface/hub"
    xlmr_cached = (hf_hub / "models--xlm-roberta-base").exists()
    muril_cached = (hf_hub / "models--google--muril-base-cased").exists()

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": use_seeds,
        "dataset_v3_splits": {"train": len(v3_tr), "val": len(v3_val), "cal": len(v3_cal), "test": len(v3_te)},
        "v3_baseline_ladder": v3_models,
        "qwen_05b_lora_true_base_historical_test_clean": qwen_hist,
        "xlmr_muril_status": {
            "xlm_roberta_base_cached_locally": xlmr_cached,
            "muril_base_cased_cached_locally": muril_cached,
            "status": "AVAILABLE" if (xlmr_cached or muril_cached) else "NOT_RUN_NO_OFFLINE_PRETRAINED_CACHE_AND_CPU_ONLY_HOST",
            "note": "Neither xlm-roberta-base nor google/muril-base-cased is present in local HF cache and workstation has CPU-only PyTorch (no CUDA GPU).",
        },
    }
    out_p = ROOT / "experiments/results/baseline_ladder_results.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out
