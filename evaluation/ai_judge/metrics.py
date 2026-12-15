"""Statistical agreement, reference evaluation, and 4-finalist comparison metrics for GAP-02A."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from evaluation.inter_annotator_agreement import compute_fleiss_kappa
from nexus.human_eval_portal import compute_cohens_kappa_extended
from src.utils.constants import CATEGORIES, PRIORITIES

COHORTS: Tuple[str, ...] = ("english", "hindi", "hinglish")
FINALIST_MODELS: Tuple[str, ...] = (
    "hing_roberta_cls",
    "muril_cls",
    "dual_stream_gated_muril",
    "dual_stream_concat_muril",
)


def _bootstrap_ci(
    indices: Sequence[int],
    metric_fn: Callable[[List[int]], Optional[float]],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Compute deterministic non-parametric bootstrap 95% confidence interval."""
    n = len(indices)
    if n < 2:
        return None
    base_val = metric_fn(list(indices))
    if base_val is None:
        return None
    rng = random.Random(int(seed))
    boot_vals: List[float] = []
    for _ in range(max(50, int(n_resamples))):
        sample_idx = [indices[rng.randrange(n)] for _ in range(n)]
        v = metric_fn(sample_idx)
        if v is not None:
            boot_vals.append(float(v))
    if len(boot_vals) < 10:
        return None
    boot_vals.sort()
    lo_i = max(0, int(0.025 * len(boot_vals)))
    hi_i = min(len(boot_vals) - 1, int(0.975 * len(boot_vals)))
    return {
        "estimate": round(float(base_val), 4),
        "ci95_low": round(float(boot_vals[lo_i]), 4),
        "ci95_high": round(float(boot_vals[hi_i]), 4),
        "n_items": n,
        "n_resamples": len(boot_vals),
        "seed": int(seed),
    }


def _resolve_majority(vals: Sequence[Optional[str]]) -> Tuple[Optional[str], str]:
    """Classify three-judge vote cleanly without inventing a winner under 3-way ties."""
    clean = [v for v in vals if v is not None]
    if len(clean) < 2:
        return None, "INSUFFICIENT_VALID_JUDGES"
    counts = Counter(clean)
    top_val, top_cnt = counts.most_common(1)[0]
    if len(clean) == 3 and top_cnt == 3:
        return top_val, "UNANIMOUS_3OF3"
    if top_cnt >= 2:
        return top_val, "MAJORITY_2OF3"
    return None, "THREE_WAY_DISAGREEMENT_UNRESOLVED"


def _extract_task_value(record: Dict[str, Any], task: str) -> Optional[str]:
    if record.get("validation_status") != "VALID" or record.get("abstained"):
        return None
    if task == "requires_human":
        rh = record.get("requires_human")
        if rh is None:
            return None
        return "true" if bool(rh) else "false"
    if task == "category":
        val = record.get("predicted_category")
        return str(val) if val else None
    if task == "priority":
        val = record.get("predicted_priority")
        return str(val) if val else None
    return None


def _compute_task_agreement_slice(
    samples_slice: Sequence[Dict[str, Any]],
    judge_ids: Tuple[str, str, str],
    task: str,
    possible_labels: Sequence[str],
    *,
    seed: int = 42,
    bootstrap_resamples: int = 500,
) -> Dict[str, Any]:
    ja, jb, jc = judge_ids
    n_tot = len(samples_slice)
    unanimous = 0
    majority_2of3 = 0
    majority_total = 0
    unresolved_3way = 0
    insufficient_votes = 0
    invalid_responses = 0
    abstentions = 0

    complete_triples: List[Tuple[str, str, str]] = []
    pair_ab: List[Tuple[str, str]] = []
    pair_ac: List[Tuple[str, str]] = []
    pair_bc: List[Tuple[str, str]] = []

    for s in samples_slice:
        by_j = s["judges"]
        for jid in judge_ids:
            r = by_j.get(jid)
            if r is not None:
                st = r.get("validation_status")
                if st in {"INVALID_SCHEMA", "API_ERROR"}:
                    invalid_responses += 1
                elif r.get("abstained") or st == "ABSTAINED":
                    abstentions += 1

        va = _extract_task_value(by_j.get(ja) or {}, task)
        vb = _extract_task_value(by_j.get(jb) or {}, task)
        vc = _extract_task_value(by_j.get(jc) or {}, task)

        _, outcome = _resolve_majority([va, vb, vc])
        if outcome == "UNANIMOUS_3OF3":
            unanimous += 1
            majority_total += 1
        elif outcome == "MAJORITY_2OF3":
            majority_2of3 += 1
            majority_total += 1
        elif outcome == "THREE_WAY_DISAGREEMENT_UNRESOLVED":
            unresolved_3way += 1
        else:
            insufficient_votes += 1

        if va is not None and vb is not None and vc is not None:
            complete_triples.append((va, vb, vc))
        if va is not None and vb is not None:
            pair_ab.append((va, vb))
        if va is not None and vc is not None:
            pair_ac.append((va, vc))
        if vb is not None and vc is not None:
            pair_bc.append((vb, vc))

    def _pair_stats(pairs: Sequence[Tuple[str, str]], label: str) -> Dict[str, Any]:
        if not pairs:
            return {"pair": label, "n": 0, "cohen_kappa": None, "ci95": None}
        la = [x for x, _ in pairs]
        lb = [y for _, y in pairs]
        weighting = "linear" if task == "priority" else "unweighted"
        ck = compute_cohens_kappa_extended(la, lb, possible_labels, weighting)

        def _boot_kappa(idxs: List[int]) -> Optional[float]:
            sub_a = [la[i] for i in idxs]
            sub_b = [lb[i] for i in idxs]
            return compute_cohens_kappa_extended(sub_a, sub_b, possible_labels, weighting).get("kappa")

        ci = _bootstrap_ci(range(len(pairs)), _boot_kappa, n_resamples=bootstrap_resamples, seed=seed)
        return {"pair": label, "n": len(pairs), "cohen_kappa": ck, "bootstrap_ci95": ci}

    fleiss = (
        compute_fleiss_kappa(complete_triples, possible_labels)
        if complete_triples
        else {"kappa": None, "n_items": 0, "n_raters": 3}
    )

    total_expected_calls = n_tot * 3
    valid_3 = len(complete_triples)
    return {
        "n_samples": n_tot,
        "valid_3judge_samples": valid_3,
        "unanimous_3of3_count": unanimous,
        "exact_2of3_majority_count": majority_2of3,
        "valid_majority_total_count": majority_total,
        "three_way_disagreement_unresolved_count": unresolved_3way,
        "insufficient_valid_judge_samples": insufficient_votes,
        "invalid_judge_responses": invalid_responses,
        "abstained_judge_responses": abstentions,
        "unanimity_pct": round((unanimous / n_tot) * 100.0, 2) if n_tot else None,
        "majority_agreement_pct": round((majority_total / n_tot) * 100.0, 2) if n_tot else None,
        "disagreement_pct": round((unresolved_3way / n_tot) * 100.0, 2) if n_tot else None,
        "abstention_pct": round((abstentions / total_expected_calls) * 100.0, 2) if total_expected_calls else None,
        "invalid_response_pct": round((invalid_responses / total_expected_calls) * 100.0, 2) if total_expected_calls else None,
        "pairwise_cohen_kappa": {
            f"{ja}_vs_{jb}": _pair_stats(pair_ab, f"{ja}_vs_{jb}"),
            f"{ja}_vs_{jc}": _pair_stats(pair_ac, f"{ja}_vs_{jc}"),
            f"{jb}_vs_{jc}": _pair_stats(pair_bc, f"{jb}_vs_{jc}"),
        },
        "fleiss_kappa_complete_triples": {
            **fleiss,
            "assumption_note": (
                "Computed strictly over complete 3-judge valid non-abstained sample triples without imputation."
            ),
        },
    }


def compute_judge_agreement(
    judge_records: Sequence[Dict[str, Any]],
    *,
    judge_ids: Tuple[str, str, str] = ("judge_a", "judge_b", "judge_c"),
    sample_cohorts: Optional[Dict[str, str]] = None,
    verified_reference_ids: Optional[set[str]] = None,
    seed: int = 42,
    bootstrap_resamples: int = 500,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Compute per-task and per-cohort AI judge agreement statistics and disagreement rows."""
    by_sample: Dict[str, Dict[str, Any]] = {}
    for rec in judge_records:
        sid = str(rec["sample_id"])
        cohort = str(rec.get("cohort") or (sample_cohorts or {}).get(sid) or "unknown").lower()
        slot = by_sample.setdefault(sid, {"sample_id": sid, "cohort": cohort, "judges": {}})
        slot["judges"][str(rec["judge_id"])] = rec

    sample_list = list(by_sample.values())
    if not sample_list:
        empty_report = {
            "status": "NO_JUDGE_EVALUATIONS_RECORDED",
            "evaluated_samples": 0,
            "tasks": {},
            "by_cohort": {c: {"evaluated_samples": 0, "tasks": {}} for c in COHORTS},
        }
        return empty_report, [], {}

    task_specs: Tuple[Tuple[str, Sequence[str]], ...] = (
        ("category", CATEGORIES),
        ("priority", PRIORITIES),
        ("requires_human", ("false", "true")),
    )

    overall_tasks: Dict[str, Any] = {}
    for tname, tlabels in task_specs:
        overall_tasks[tname] = _compute_task_agreement_slice(
            sample_list, judge_ids, tname, tlabels, seed=seed, bootstrap_resamples=bootstrap_resamples
        )

    by_cohort_report: Dict[str, Any] = {}
    for cname in COHORTS:
        cslice = [s for s in sample_list if s["cohort"] == cname]
        ctasks: Dict[str, Any] = {}
        if cslice:
            for tname, tlabels in task_specs:
                ctasks[tname] = _compute_task_agreement_slice(
                    cslice, judge_ids, tname, tlabels, seed=seed, bootstrap_resamples=bootstrap_resamples
                )
        by_cohort_report[cname] = {"evaluated_samples": len(cslice), "tasks": ctasks}

    # Build sample-level consensus & non-text disagreement table
    majority_by_id: Dict[str, Dict[str, Any]] = {}
    disagreement_rows: List[Dict[str, Any]] = []
    ja, jb, jc = judge_ids
    verified_refs = verified_reference_ids or set()

    for s in sorted(sample_list, key=lambda x: x["sample_id"]):
        sid = s["sample_id"]
        by_j = s["judges"]
        maj_rec: Dict[str, Any] = {"sample_id": sid, "cohort": s["cohort"]}
        any_disagree = False
        unresolved_any = False

        for tname in ("category", "priority", "requires_human"):
            va = _extract_task_value(by_j.get(ja) or {}, tname)
            vb = _extract_task_value(by_j.get(jb) or {}, tname)
            vc = _extract_task_value(by_j.get(jc) or {}, tname)
            m_val, m_type = _resolve_majority([va, vb, vc])
            maj_rec[tname] = m_val
            maj_rec[f"{tname}_consensus_type"] = m_type
            if m_type != "UNANIMOUS_3OF3":
                any_disagree = True
            if m_type == "THREE_WAY_DISAGREEMENT_UNRESOLVED":
                unresolved_any = True

        majority_by_id[sid] = maj_rec
        if any_disagree:
            disagreement_rows.append(
                {
                    "sample_id": sid,
                    "cohort": s["cohort"],
                    "judge_a_category": _extract_task_value(by_j.get(ja) or {}, "category") or "",
                    "judge_b_category": _extract_task_value(by_j.get(jb) or {}, "category") or "",
                    "judge_c_category": _extract_task_value(by_j.get(jc) or {}, "category") or "",
                    "category_majority": maj_rec["category"] or "UNRESOLVED",
                    "category_disagreement_type": maj_rec["category_consensus_type"],
                    "judge_a_priority": _extract_task_value(by_j.get(ja) or {}, "priority") or "",
                    "judge_b_priority": _extract_task_value(by_j.get(jb) or {}, "priority") or "",
                    "judge_c_priority": _extract_task_value(by_j.get(jc) or {}, "priority") or "",
                    "priority_majority": maj_rec["priority"] or "UNRESOLVED",
                    "judge_a_requires_human": _extract_task_value(by_j.get(ja) or {}, "requires_human") or "",
                    "judge_b_requires_human": _extract_task_value(by_j.get(jb) or {}, "requires_human") or "",
                    "judge_c_requires_human": _extract_task_value(by_j.get(jc) or {}, "requires_human") or "",
                    "requires_human_majority": maj_rec["requires_human"] or "UNRESOLVED",
                    "verified_reference_exists": sid in verified_refs,
                    "unresolved": unresolved_any,
                }
            )

    report = {
        "status": "COMPUTED_OVER_VALIDATED_RESPONSES",
        "evaluated_samples": len(sample_list),
        "judge_ids": list(judge_ids),
        "correlated_error_disclosure": (
            "LLM judges can agree on shared systematic errors; majority consensus does NOT prove human-level truth."
        ),
        "tasks": overall_tasks,
        "by_cohort": by_cohort_report,
    }
    return report, disagreement_rows, majority_by_id


def _compute_classification_slice(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels_order: Sequence[str],
    *,
    seed: int = 42,
    bootstrap_resamples: int = 500,
) -> Dict[str, Any]:
    if not y_true:
        return {"n": 0}
    present = sorted((set(y_true) | set(y_pred)) & set(labels_order)) or sorted(set(y_true) | set(y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="weighted", zero_division=0)
    pc_p, pc_r, pc_f1, pc_s = precision_recall_fscore_support(y_true, y_pred, labels=present, average=None, zero_division=0)
    per_class = {
        lbl: {
            "support": int(s),
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
        }
        for lbl, p, r, f, s in zip(present, pc_p, pc_r, pc_f1, pc_s)
    }

    def _boot_macro_f1(idxs: List[int]) -> Optional[float]:
        yt = [y_true[i] for i in idxs]
        yp = [y_pred[i] for i in idxs]
        pl = sorted(set(yt) | set(yp))
        _, _, score, _ = precision_recall_fscore_support(yt, yp, labels=pl, average="macro", zero_division=0)
        return float(score)

    def _boot_acc(idxs: List[int]) -> Optional[float]:
        yt = [y_true[i] for i in idxs]
        yp = [y_pred[i] for i in idxs]
        return float(accuracy_score(yt, yp))

    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4),
        "weighted_f1": round(float(wf1), 4),
        "accuracy_bootstrap_ci95": _bootstrap_ci(range(len(y_true)), _boot_acc, n_resamples=bootstrap_resamples, seed=seed),
        "macro_f1_bootstrap_ci95": _bootstrap_ci(range(len(y_true)), _boot_macro_f1, n_resamples=bootstrap_resamples, seed=seed),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": present,
            "matrix": confusion_matrix(y_true, y_pred, labels=present).tolist(),
        },
    }


def evaluate_against_reference(
    *,
    reference_by_id: Dict[str, Dict[str, str]],
    predictions_by_id: Dict[str, Dict[str, str]],
    sample_cohorts: Dict[str, str],
    provenance_verified: bool,
    comparison_label: str = "VERIFIED_GOLD_REFERENCE",
    seed: int = 42,
    bootstrap_resamples: int = 500,
) -> Dict[str, Any]:
    """Compare predictions against reference labels; returns explicit BLOCKED status when provenance is unverified."""
    if not provenance_verified:
        return {
            "status": "BLOCKED_REFERENCE_LABEL_PROVENANCE",
            "comparison_label": comparison_label,
            "evaluated_count": 0,
            "reason": (
                "Trusted independent human gold reference labels do not exist for the frozen 300-sample cohort "
                "(160 author-curated + 140 deterministic-mapped upstream V5 source labels; 0/300 GAP-02 human labels)."
            ),
        }

    common_ids = sorted(sid for sid in reference_by_id if sid in predictions_by_id)
    if not common_ids:
        return {"status": "NO_OVERLAPPING_PREDICTIONS", "comparison_label": comparison_label, "evaluated_count": 0}

    task_specs: Tuple[Tuple[str, Sequence[str]], ...] = (
        ("category", CATEGORIES),
        ("priority", PRIORITIES),
        ("requires_human", ("false", "true")),
    )
    tasks_out: Dict[str, Any] = {}
    for tname, labels in task_specs:
        pairs = [
            (reference_by_id[sid][tname], predictions_by_id[sid][tname])
            for sid in common_ids
            if reference_by_id[sid].get(tname) and predictions_by_id[sid].get(tname)
        ]
        yt = [a for a, _ in pairs]
        yp = [b for _, b in pairs]
        tasks_out[tname] = _compute_classification_slice(yt, yp, labels, seed=seed, bootstrap_resamples=bootstrap_resamples)

    by_cohort_out: Dict[str, Any] = {}
    for cname in COHORTS:
        cids = [sid for sid in common_ids if sample_cohorts.get(sid) == cname]
        ctasks: Dict[str, Any] = {}
        for tname, labels in task_specs:
            pairs = [
                (reference_by_id[sid][tname], predictions_by_id[sid][tname])
                for sid in cids
                if reference_by_id[sid].get(tname) and predictions_by_id[sid].get(tname)
            ]
            ctasks[tname] = _compute_classification_slice(
                [a for a, _ in pairs], [b for _, b in pairs], labels, seed=seed, bootstrap_resamples=bootstrap_resamples
            )
        by_cohort_out[cname] = {
            "sample_count": len(cids),
            "small_subgroup_uncertainty_note": f"n={len(cids)} cohort subgroup",
            "tasks": ctasks,
        }

    return {
        "status": "EVALUATED",
        "comparison_label": comparison_label,
        "evaluated_count": len(common_ids),
        "missing_prediction_count": len(reference_by_id) - len(common_ids),
        "tasks": tasks_out,
        "by_cohort": by_cohort_out,
    }


def _paired_bootstrap_delta(
    ref_map: Dict[str, str],
    primary_map: Dict[str, str],
    other_map: Dict[str, str],
    *,
    seed: int = 42,
    n_resamples: int = 500,
) -> Optional[Dict[str, Any]]:
    ids = sorted(sid for sid in ref_map if sid in primary_map and sid in other_map)
    if len(ids) < 2:
        return None
    base_p = accuracy_score([ref_map[i] for i in ids], [primary_map[i] for i in ids])
    base_o = accuracy_score([ref_map[i] for i in ids], [other_map[i] for i in ids])
    delta = float(base_p - base_o)

    rng = random.Random(int(seed))
    deltas: List[float] = []
    n = len(ids)
    for _ in range(max(50, int(n_resamples))):
        samp = [ids[rng.randrange(n)] for _ in range(n)]
        ap = accuracy_score([ref_map[i] for i in samp], [primary_map[i] for i in samp])
        ao = accuracy_score([ref_map[i] for i in samp], [other_map[i] for i in samp])
        deltas.append(float(ap - ao))
    deltas.sort()
    return {
        "n_paired": n,
        "accuracy_delta_primary_minus_other": round(delta, 4),
        "ci95_low": round(deltas[max(0, int(0.025 * len(deltas)))], 4),
        "ci95_high": round(deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))], 4),
        "seed": int(seed),
    }


def compare_four_finalists(
    *,
    frozen_models_predictions: Dict[str, Dict[str, Dict[str, Any]]],
    llm_majority_by_id: Dict[str, Dict[str, Any]],
    verified_reference_by_id: Dict[str, Dict[str, str]],
    provenance_verified: bool,
    sample_cohorts: Dict[str, str],
    primary_model: str = "hing_roberta_cls",
    seed: int = 42,
    bootstrap_resamples: int = 500,
) -> Dict[str, Any]:
    """Evaluate all 4 frozen transformer finalists separately vs verified reference and AI surrogate majority."""
    model_norm_preds: Dict[str, Dict[str, Dict[str, str]]] = {}
    coverage: Dict[str, Dict[str, int]] = {}
    total_target = len(sample_cohorts)

    for mkey in FINALIST_MODELS:
        raw_map = frozen_models_predictions.get(mkey) or {}
        norm_map: Dict[str, Dict[str, str]] = {}
        for sid in sample_cohorts:
            if sid in raw_map:
                rec = raw_map[sid]
                norm_map[sid] = {
                    "category": str(rec.get("pred_cat") or ""),
                    "priority": str(rec.get("pred_prio") or ""),
                    "requires_human": "true" if bool(rec.get("esc")) else "false",
                }
        model_norm_preds[mkey] = norm_map
        coverage[mkey] = {
            "expected_samples": total_target,
            "present_predictions": len(norm_map),
            "missing_predictions": total_target - len(norm_map),
        }

    vs_verified_ref: Dict[str, Any] = {}
    for mkey in FINALIST_MODELS:
        vs_verified_ref[mkey] = evaluate_against_reference(
            reference_by_id=verified_reference_by_id,
            predictions_by_id=model_norm_preds[mkey],
            sample_cohorts=sample_cohorts,
            provenance_verified=provenance_verified,
            comparison_label="VERIFIED_GOLD_REFERENCE",
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
        )

    # AI majority surrogate comparison (MODEL_VS_LLM_JUDGE_AGREEMENT)
    valid_cat_maj = {
        sid: {"category": rec["category"], "priority": rec.get("priority") or "", "requires_human": rec.get("requires_human") or ""}
        for sid, rec in llm_majority_by_id.items()
        if rec.get("category") is not None
    }
    vs_llm_majority: Dict[str, Any] = {}
    paired_deltas: Dict[str, Any] = {}

    if not valid_cat_maj:
        for mkey in FINALIST_MODELS:
            vs_llm_majority[mkey] = {
                "status": "PENDING_LIVE_AI_JUDGE_EXECUTION",
                "metric_type": "MODEL_VS_LLM_JUDGE_AGREEMENT",
                "evaluated_count": 0,
            }
    else:
        for mkey in FINALIST_MODELS:
            vs_llm_majority[mkey] = evaluate_against_reference(
                reference_by_id=valid_cat_maj,
                predictions_by_id=model_norm_preds[mkey],
                sample_cohorts=sample_cohorts,
                provenance_verified=True,
                comparison_label="MODEL_VS_LLM_JUDGE_AGREEMENT",
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
            )
            vs_llm_majority[mkey]["surrogate_disclosure"] = (
                "Macro F1 here measures agreement with three-LLM-judge majority consensus (surrogate agreement), "
                "NOT verified human ground-truth accuracy."
            )
        ref_cats = {sid: rec["category"] for sid, rec in valid_cat_maj.items()}
        prim_cats = {sid: rec["category"] for sid, rec in model_norm_preds.get(primary_model, {}).items()}
        for mkey in FINALIST_MODELS:
            if mkey != primary_model:
                other_cats = {sid: rec["category"] for sid, rec in model_norm_preds.get(mkey, {}).items()}
                paired_deltas[f"{primary_model}_vs_{mkey}"] = _paired_bootstrap_delta(
                    ref_cats, prim_cats, other_cats, seed=seed, n_resamples=bootstrap_resamples
                )

    return {
        "primary_candidate": primary_model,
        "primary_candidate_status": "EXPERIMENTAL_NOT_PROMOTED",
        "prediction_coverage": coverage,
        "vs_verified_original_reference": {
            "status": "EVALUATED" if provenance_verified else "BLOCKED_REFERENCE_LABEL_PROVENANCE",
            "models": vs_verified_ref,
        },
        "vs_llm_judge_majority": {
            "label": "MODEL_VS_LLM_JUDGE_AGREEMENT",
            "status": "EVALUATED" if valid_cat_maj else "PENDING_LIVE_AI_JUDGE_EXECUTION",
            "models": vs_llm_majority,
            "paired_bootstrap_category_accuracy_deltas": paired_deltas,
        },
    }
