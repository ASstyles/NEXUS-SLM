"""Statistical rigor, subgroup evaluation, calibration, and selective abstention suite.

Implements:
  - Group-aware & stratified paired bootstrap 95% confidence intervals (B=2000)
  - Exact two-sided McNemar hypothesis tests + Holm-Bonferroni family-wise correction
  - Cohen's h effect size & accuracy/Macro-F1 delta reporting
  - Per-class (14 categories), per-priority (4 levels), per-language & per-script breakdowns
  - Calibration diagnostics: ECE (15 bins), MCE, Brier score, reliability curve bins
  - Selective prediction risk-coverage / AURC curves (confidence-based escalation)
  - High-risk safety recall, critical miss rate, and benign over-escalation false alarm rate
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, f1_score, precision_recall_fscore_support

from src.utils.constants import PRIORITIES


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact Wilson score 95% confidence interval for binomial proportions."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def cohens_h(p1: float, p2: float) -> float:
    """Effect size Cohen's h comparing two independent/matched accuracy proportions."""
    p1c = min(1.0, max(0.0, p1))
    p2c = min(1.0, max(0.0, p2))
    return round(float(2.0 * math.asin(math.sqrt(p1c)) - 2.0 * math.asin(math.sqrt(p2c))), 4)


def exact_mcnemar(correct_a: Sequence[int], correct_b: Sequence[int]) -> Dict[str, Any]:
    """Two-sided exact binomial McNemar test between paired correctness vectors (A vs B)."""
    if len(correct_a) != len(correct_b) or len(correct_a) == 0:
        return {"n": len(correct_a), "n10_a_only": 0, "n01_b_only": 0, "p_value": 1.0, "odds_ratio": 1.0}
    n10 = sum(1 for a, b in zip(correct_a, correct_b) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(correct_a, correct_b) if a == 0 and b == 1)
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n": len(correct_a), "n10_a_only": 0, "n01_b_only": 0, "p_value": 1.0, "odds_ratio": 1.0}
    pval = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    odds_ratio = (n10 + 0.5) / (n01 + 0.5)
    return {
        "n": len(correct_a),
        "n10_a_only": int(n10),
        "n01_b_only": int(n01),
        "discordant_pairs": int(n_disc),
        "p_value": float(pval),
        "odds_ratio": round(float(odds_ratio), 4),
    }


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> List[Dict[str, Any]]:
    """Apply step-down Holm-Bonferroni family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * m
    prev_adj = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, max(prev_adj, float(p) * factor))
        adjusted[orig_idx] = val
        prev_adj = val
    return [
        {
            "raw_p_value": float(p_values[i]),
            "adjusted_p_value": round(float(adjusted[i]), 6),
            "significant_alpha_005": bool(adjusted[i] < alpha),
        }
        for i in range(m)
    ]


def group_aware_paired_bootstrap(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    groups: Optional[Sequence[str]] = None,
    labels: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute group-clustered paired bootstrap 95% CIs for Accuracy & Macro-F1 and delta (A - B)."""
    n = len(y_true)
    if n == 0:
        return {}
    rng = np.random.default_rng(seed)
    lbls = list(labels) if labels else sorted(set(y_true))
    yt = np.asarray(y_true)
    pa = np.asarray(pred_a)
    pb = np.asarray(pred_b)

    if groups is None or len(set(groups)) == n:
        cluster_indices = [[i] for i in range(n)]
    else:
        buckets: Dict[str, List[int]] = defaultdict(list)
        for i, g in enumerate(groups):
            buckets[str(g)].append(i)
        cluster_indices = list(buckets.values())

    n_clusters = len(cluster_indices)
    k_lbls = len(lbls)
    stride = k_lbls + 1
    lbl_map = {lbl: idx for idx, lbl in enumerate(lbls)}
    yt_i = np.array([lbl_map.get(v, k_lbls) for v in yt], dtype=np.int64)
    pa_i = np.array([lbl_map.get(v, k_lbls) for v in pa], dtype=np.int64)
    pb_i = np.array([lbl_map.get(v, k_lbls) for v in pb], dtype=np.int64)

    def _fast_macro_f1(y_sub: np.ndarray, p_sub: np.ndarray) -> float:
        if k_lbls == 0:
            return 0.0
        cm = np.bincount(y_sub * stride + p_sub, minlength=stride * stride).reshape(stride, stride)
        tp = np.diag(cm)[:k_lbls]
        fp = cm[:, :k_lbls].sum(axis=0) - tp
        fn = cm[:k_lbls, :].sum(axis=1) - tp
        denom = 2 * tp + fp + fn
        f1s = np.divide(2.0 * tp, denom, out=np.zeros(k_lbls, dtype=np.float64), where=denom > 0)
        return float(f1s.mean())

    acc_a_s, acc_b_s, f1_a_s, f1_b_s, d_acc_s, d_f1_s = [], [], [], [], [], []
    for _ in range(n_boot):
        picked = rng.integers(0, n_clusters, size=n_clusters)
        idx = [i for c in picked for i in cluster_indices[c]]
        y_s = yt[idx]
        a_s = pa[idx]
        b_s = pb[idx]
        acc_a = float(np.mean(y_s == a_s))
        acc_b = float(np.mean(y_s == b_s))
        y_is = yt_i[idx]
        f1_a = _fast_macro_f1(y_is, pa_i[idx])
        f1_b = _fast_macro_f1(y_is, pb_i[idx])
        acc_a_s.append(acc_a)
        acc_b_s.append(acc_b)
        f1_a_s.append(f1_a)
        f1_b_s.append(f1_b)
        d_acc_s.append(acc_a - acc_b)
        d_f1_s.append(f1_a - f1_b)

    def _pct(arr: List[float]) -> List[float]:
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    obs_acc_a = float(accuracy_score(yt, pa))
    obs_acc_b = float(accuracy_score(yt, pb))
    obs_f1_a = float(f1_score(yt, pa, labels=lbls, average="macro", zero_division=0))
    obs_f1_b = float(f1_score(yt, pb, labels=lbls, average="macro", zero_division=0))
    return {
        "n_samples": n,
        "n_clusters": n_clusters,
        "n_boot": n_boot,
        "a_acc": round(obs_acc_a, 4),
        "a_acc_ci95": _pct(acc_a_s),
        "b_acc": round(obs_acc_b, 4),
        "b_acc_ci95": _pct(acc_b_s),
        "delta_acc_a_minus_b": round(obs_acc_a - obs_acc_b, 4),
        "delta_acc_ci95": _pct(d_acc_s),
        "a_macro_f1": round(obs_f1_a, 4),
        "a_macro_f1_ci95": _pct(f1_a_s),
        "b_macro_f1": round(obs_f1_b, 4),
        "b_macro_f1_ci95": _pct(f1_b_s),
        "delta_macro_f1_a_minus_b": round(obs_f1_a - obs_f1_b, 4),
        "delta_macro_f1_ci95": _pct(d_f1_s),
        "cohens_h_acc": cohens_h(obs_acc_a, obs_acc_b),
    }


def compute_calibration_and_abstention(
    correct_flags: Sequence[int],
    confidences: Sequence[float],
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute 15-bin ECE, MCE, Brier score, reliability curve bins, and Risk-Coverage AURC."""
    n = len(correct_flags)
    if n == 0:
        return {"ece": 0.0, "mce": 0.0, "brier": 0.0, "aurc": 0.0, "bins": [], "risk_coverage": []}
    y = np.asarray(correct_flags, dtype=np.float64)
    p = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(y, p))

    ece = 0.0
    mce = 0.0
    bins_out: List[Dict[str, Any]] = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_b = float(y[mask].mean())
            conf_b = float(p[mask].mean())
            gap = abs(acc_b - conf_b)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
            bins_out.append({
                "bin": b,
                "range": [round(lo, 3), round(hi, 3)],
                "count": cnt,
                "accuracy": round(acc_b, 4),
                "mean_confidence": round(conf_b, 4),
                "gap": round(gap, 4),
            })

    # Risk-Coverage selective abstention sweep (coverage from 100% down to 10%)
    order = np.argsort(-p)
    y_sorted = y[order]
    p_sorted = p[order]
    coverages = [0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]
    rc_curve: List[Dict[str, Any]] = []
    risks = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        err_rate = 1.0 - float(y_sorted[:k].mean())
        thresh = float(p_sorted[k - 1])
        risks.append(err_rate)
        rc_curve.append({
            "coverage": cov,
            "n_automated": k,
            "threshold": round(thresh, 4),
            "selective_accuracy": round(1.0 - err_rate, 4),
            "selective_risk": round(err_rate, 4),
        })
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    aurc = float(trapz_fn(risks, coverages))
    return {
        "ece": round(ece, 4),
        "mce": round(mce, 4),
        "brier": round(brier, 4),
        "aurc": round(aurc, 4),
        "bins": bins_out,
        "risk_coverage": rc_curve,
    }


def evaluate_full_prediction_bundle(
    rows: Sequence[Dict[str, Any]],
    pred_cats: Sequence[str],
    pred_prios: Sequence[str],
    pred_confs: Sequence[float],
    pred_escalations: Optional[Sequence[bool]] = None,
    n_boot: int = 2000,
    seed: int = 42,
    pred_langs: Optional[Sequence[str]] = None,
    json_valid_flags: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Produce complete statistical evaluation across classes, languages, scripts, and safety."""
    y_cat = [r["category"] for r in rows]
    y_prio = [r["priority"] for r in rows]
    groups = [r.get("group_id", r.get("organization_id", r["id"])) for r in rows]
    correct_cat = [int(t == p) for t, p in zip(y_cat, pred_cats)]

    prio_map = {p: i for i, p in enumerate(PRIORITIES)}
    mae = sum(abs(prio_map.get(t, 1) - prio_map.get(p, 1)) for t, p in zip(y_prio, pred_prios)) / max(1, len(rows))

    # Per-language & per-script breakdowns
    lang_breakdown: Dict[str, Any] = {}
    for lang in sorted({r.get("language", "english") for r in rows}):
        idx = [i for i, r in enumerate(rows) if r.get("language", "english") == lang]
        yt_l = [y_cat[i] for i in idx]
        yp_l = [pred_cats[i] for i in idx]
        pt_l = [y_prio[i] for i in idx]
        pp_l = [pred_prios[i] for i in idx]
        k_l = sum(1 for a, b in zip(yt_l, yp_l) if a == b)
        lo, hi = wilson_ci(k_l, len(idx))
        lang_breakdown[lang] = {
            "n": len(idx),
            "category_accuracy": round(k_l / max(1, len(idx)), 4),
            "accuracy_wilson_95ci": [round(lo, 4), round(hi, 4)],
            "category_macro_f1": round(float(f1_score(yt_l, yp_l, labels=sorted(set(yt_l)), average="macro", zero_division=0)), 4),
            "priority_macro_f1": round(float(f1_score(pt_l, pp_l, labels=sorted(set(pt_l)), average="macro", zero_division=0)), 4),
        }

    script_breakdown: Dict[str, Any] = {}
    for sc in sorted({r.get("script_type", "latin") for r in rows}):
        idx = [i for i, r in enumerate(rows) if r.get("script_type", "latin") == sc]
        yt_s = [y_cat[i] for i in idx]
        yp_s = [pred_cats[i] for i in idx]
        k_s = sum(1 for a, b in zip(yt_s, yp_s) if a == b)
        lo, hi = wilson_ci(k_s, len(idx))
        script_breakdown[sc] = {
            "n": len(idx),
            "category_accuracy": round(k_s / max(1, len(idx)), 4),
            "accuracy_wilson_95ci": [round(lo, 4), round(hi, 4)],
            "category_macro_f1": round(float(f1_score(yt_s, yp_s, labels=sorted(set(yt_s)), average="macro", zero_division=0)), 4),
        }

    # Per-category Precision, Recall, and F1 + Confusion Matrix
    per_cat_f1: Dict[str, Any] = {}
    present_cats = sorted(set(y_cat))
    precs, recs, f1s, supports = precision_recall_fscore_support(
        y_cat, pred_cats, labels=present_cats, average=None, zero_division=0
    )
    macro_prec, macro_rec, _, _ = precision_recall_fscore_support(
        y_cat, pred_cats, labels=present_cats, average="macro", zero_division=0
    )
    weighted_prec, weighted_rec, _, _ = precision_recall_fscore_support(
        y_cat, pred_cats, labels=present_cats, average="weighted", zero_division=0
    )
    cm_matrix = confusion_matrix(y_cat, pred_cats, labels=present_cats).tolist() if present_cats else []
    for c, pval, rval, fval, sup in zip(present_cats, precs, recs, f1s, supports):
        per_cat_f1[c] = {
            "support": int(sup),
            "precision": round(float(pval), 4),
            "recall": round(float(rval), 4),
            "f1": round(float(fval), 4),
        }

    # Structured output & JSON validity metrics across predicted schema fields
    n_rows = len(rows)
    cat_matches = [int(t == p) for t, p in zip(y_cat, pred_cats)]
    prio_matches = [int(t == p) for t, p in zip(y_prio, pred_prios)]
    esc_matches = (
        [int(bool(r.get("requires_human", False)) == bool(pe)) for r, pe in zip(rows, pred_escalations)]
        if pred_escalations is not None
        else None
    )
    lang_matches = (
        [int(str(r.get("language", "")).lower() == str(pl).lower()) for r, pl in zip(rows, pred_langs)]
        if pred_langs is not None
        else None
    )
    if json_valid_flags is not None:
        json_validity_rate = round(sum(1 for v in json_valid_flags if v) / max(1, len(json_valid_flags)), 4)
    else:
        json_validity_rate = None

    exact_struct = None
    field_struct = None
    if n_rows > 0:
        active_field_lists = [cat_matches, prio_matches]
        if lang_matches is not None:
            active_field_lists.append(lang_matches)
        if esc_matches is not None:
            active_field_lists.append(esc_matches)
        field_struct = round(
            sum(sum(lst) for lst in active_field_lists) / (len(active_field_lists) * n_rows),
            4,
        )
        exact_struct = round(
            sum(
                1
                for i in range(n_rows)
                if all(lst[i] == 1 for lst in active_field_lists)
            )
            / n_rows,
            4,
        )

    # Safety / Priority High-Risk Recall with Wilson 95% CIs and exact numerators
    hr_idx = [i for i, p in enumerate(y_prio) if p in ("high", "critical")]
    crit_idx = [i for i, p in enumerate(y_prio) if p == "critical"]
    hr_tp = sum(1 for i in hr_idx if pred_prios[i] in ("high", "critical"))
    crit_tp = sum(1 for i in crit_idx if pred_prios[i] in ("high", "critical"))
    hr_recall = (hr_tp / len(hr_idx)) if hr_idx else None
    crit_recall = (crit_tp / len(crit_idx)) if crit_idx else None
    hr_lo, hr_hi = wilson_ci(hr_tp, len(hr_idx)) if hr_idx else (0.0, 1.0)
    crit_lo, crit_hi = wilson_ci(crit_tp, len(crit_idx)) if crit_idx else (0.0, 1.0)

    esc_metrics: Dict[str, Any] = {}
    if pred_escalations is not None:
        true_esc = [bool(r.get("requires_human", False)) for r in rows]
        tp = sum(1 for t, p in zip(true_esc, pred_escalations) if t and p)
        fn = sum(1 for t, p in zip(true_esc, pred_escalations) if t and not p)
        fp = sum(1 for t, p in zip(true_esc, pred_escalations) if not t and p)
        tn = sum(1 for t, p in zip(true_esc, pred_escalations) if not t and not p)
        esc_lo, esc_hi = wilson_ci(tp, tp + fn) if (tp + fn) > 0 else (0.0, 1.0)
        esc_metrics = {
            "escalation_recall": round(tp / max(1, tp + fn), 4) if (tp + fn) > 0 else None,
            "escalation_recall_support": tp + fn,
            "escalation_recall_tp": tp,
            "escalation_recall_wilson_95ci": [round(esc_lo, 4), round(esc_hi, 4)] if (tp + fn) > 0 else None,
            "benign_over_escalation_fpr": round(fp / max(1, fp + tn), 4) if (fp + tn) > 0 else None,
            "false_negatives": fn,
            "false_positives": fp,
        }

    # Provenance slicing: keep real_public_* separate from curated_stress / augmented rows
    def _prov_group(r: Dict[str, Any]) -> str:
        prov = str(r.get("provenance", "unknown"))
        if prov.startswith("real_public_"):
            return "real_public_only"
        if "curated" in prov or "challenge" in prov:
            return "curated_stress"
        return prov

    provenance_breakdown: Dict[str, Any] = {}
    for pgroup in sorted({_prov_group(r) for r in rows}):
        p_idx = [i for i, r in enumerate(rows) if _prov_group(r) == pgroup]
        yt_p = [y_cat[i] for i in p_idx]
        yp_p = [pred_cats[i] for i in p_idx]
        pt_p = [y_prio[i] for i in p_idx]
        pp_p = [pred_prios[i] for i in p_idx]
        k_p = sum(1 for a, b in zip(yt_p, yp_p) if a == b)
        lo_p, hi_p = wilson_ci(k_p, len(p_idx))
        provenance_breakdown[pgroup] = {
            "n": len(p_idx),
            "category_accuracy": round(k_p / max(1, len(p_idx)), 4),
            "accuracy_wilson_95ci": [round(lo_p, 4), round(hi_p, 4)],
            "category_macro_f1": round(float(f1_score(yt_p, yp_p, labels=sorted(set(yt_p)), average="macro", zero_division=0)), 4),
            "priority_macro_f1": round(float(f1_score(pt_p, pp_p, labels=sorted(set(pt_p)), average="macro", zero_division=0)), 4),
        }

    # Bootstrap CI of own accuracy & Macro-F1 (skipped when n_boot <= 0 for fast secondary sweeps)
    boot: Dict[str, Any] = {}
    if n_boot > 0:
        boot = group_aware_paired_bootstrap(
            y_cat,
            pred_cats,
            pred_cats,
            groups=groups,
            labels=present_cats,
            n_boot=min(n_boot, 1000),
            seed=seed,
        )

    return {
        "n": len(rows),
        "category_accuracy": round(float(accuracy_score(y_cat, pred_cats)), 4),
        "category_accuracy_ci95": boot.get("a_acc_ci95"),
        "category_macro_precision": round(float(macro_prec), 4),
        "category_macro_recall": round(float(macro_rec), 4),
        "category_macro_f1": round(float(f1_score(y_cat, pred_cats, labels=present_cats, average="macro", zero_division=0)), 4),
        "category_weighted_precision": round(float(weighted_prec), 4),
        "category_weighted_recall": round(float(weighted_rec), 4),
        "category_weighted_f1": round(float(f1_score(y_cat, pred_cats, labels=present_cats, average="weighted", zero_division=0)), 4),
        "category_macro_f1_ci95": boot.get("a_macro_f1_ci95"),
        "priority_accuracy": round(float(accuracy_score(y_prio, pred_prios)), 4),
        "priority_macro_f1": round(float(f1_score(y_prio, pred_prios, labels=sorted(set(y_prio)), average="macro", zero_division=0)), 4),
        "priority_ordinal_mae": round(float(mae), 4),
        "high_risk_recall": round(hr_recall, 4) if hr_recall is not None else None,
        "high_risk_support": len(hr_idx),
        "high_risk_recall_wilson_95ci": [round(hr_lo, 4), round(hr_hi, 4)] if hr_idx else None,
        "critical_tier_recall": round(crit_recall, 4) if crit_recall is not None else None,
        "critical_support": len(crit_idx),
        "critical_tier_recall_wilson_95ci": [round(crit_lo, 4), round(crit_hi, 4)] if crit_idx else None,
        "escalation": esc_metrics,
        "calibration": compute_calibration_and_abstention(correct_cat, pred_confs, n_bins=15),
        "per_language": lang_breakdown,
        "per_script": script_breakdown,
        "per_category_f1": per_cat_f1,
        "confusion_matrix": {"labels": present_cats, "matrix": cm_matrix},
        "structured_extraction": {
            "json_validity_rate": json_validity_rate,
            "field_level_accuracy": field_struct,
            "exact_match_accuracy": exact_struct,
            "language_accuracy": round(sum(lang_matches) / n_rows, 4) if (lang_matches is not None and n_rows > 0) else None,
            "human_escalation_accuracy": round(sum(esc_matches) / n_rows, 4) if (esc_matches is not None and n_rows > 0) else None,
        },
        "provenance_breakdown": provenance_breakdown,
    }
