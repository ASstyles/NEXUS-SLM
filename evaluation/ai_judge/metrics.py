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
    """Classify three-judge outcomes while strictly separating complete 3-judge triples from partial 2-judge cases."""
    clean = [v for v in vals if v is not None]
    if len(clean) == 3:
        counts = Counter(clean)
        top_val, top_cnt = counts.most_common(1)[0]
        if top_cnt == 3:
            return top_val, "UNANIMOUS_3OF3"
        if top_cnt == 2:
            return top_val, "MAJORITY_2OF3"
        return None, "THREE_WAY_DISAGREEMENT_UNRESOLVED"
    if len(clean) == 2:
        if clean[0] == clean[1]:
            return clean[0], "PARTIAL_2OF2_AGREE"
        return None, "PARTIAL_2JUDGE_SPLIT_UNRESOLVED"
    return None, "INSUFFICIENT_VALID_JUDGES"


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
    unresolved_3way = 0
    partial_2of2_agree = 0
    partial_2judge_split = 0
    insufficient_votes = 0
    invalid_responses = 0
    abstentions = 0

    complete_three_judge_cases = 0
    cases_with_one_abstention = 0
    cases_with_one_failed_response = 0
    cases_with_multiple_missing_responses = 0

    complete_triples: List[Tuple[str, str, str]] = []
    pair_ab: List[Tuple[str, str]] = []
    pair_ac: List[Tuple[str, str]] = []
    pair_bc: List[Tuple[str, str]] = []

    for s in samples_slice:
        by_j = s["judges"]
        slot_abst = 0
        slot_fail_or_missing = 0
        for jid in judge_ids:
            r = by_j.get(jid)
            if r is not None:
                st = r.get("validation_status")
                if st in {"INVALID_SCHEMA", "API_ERROR", "RUNTIME_ERROR"}:
                    invalid_responses += 1
                elif r.get("abstained") or st == "ABSTAINED":
                    abstentions += 1
            rec = r or {}
            if _extract_task_value(rec, task) is None:
                st_rec = rec.get("validation_status")
                if rec.get("abstained") or st_rec == "ABSTAINED":
                    slot_abst += 1
                else:
                    slot_fail_or_missing += 1

        va = _extract_task_value(by_j.get(ja) or {}, task)
        vb = _extract_task_value(by_j.get(jb) or {}, task)
        vc = _extract_task_value(by_j.get(jc) or {}, task)
        n_valid_here = sum(1 for v in (va, vb, vc) if v is not None)
        if n_valid_here == 3:
            complete_three_judge_cases += 1
        elif n_valid_here == 2 and slot_abst == 1:
            cases_with_one_abstention += 1
        elif n_valid_here == 2 and slot_fail_or_missing == 1:
            cases_with_one_failed_response += 1
        else:
            cases_with_multiple_missing_responses += 1

        _, outcome = _resolve_majority([va, vb, vc])
        if outcome == "UNANIMOUS_3OF3":
            unanimous += 1
        elif outcome == "MAJORITY_2OF3":
            majority_2of3 += 1
        elif outcome == "THREE_WAY_DISAGREEMENT_UNRESOLVED":
            unresolved_3way += 1
        elif outcome == "PARTIAL_2OF2_AGREE":
            partial_2of2_agree += 1
        elif outcome == "PARTIAL_2JUDGE_SPLIT_UNRESOLVED":
            partial_2judge_split += 1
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
            return {"pair": label, "n": 0, "cohen_kappa": None, "bootstrap_ci95": None}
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
    fleiss_ci = (
        _bootstrap_ci(
            range(len(complete_triples)),
            lambda idxs: compute_fleiss_kappa([complete_triples[i] for i in idxs], possible_labels).get("kappa"),
            n_resamples=bootstrap_resamples,
            seed=seed,
        )
        if complete_triples
        else None
    )

    total_expected_calls = n_tot * 3
    valid_3 = len(complete_triples)
    partial_2_total = partial_2of2_agree + partial_2judge_split
    majority_3of3_or_2of3 = unanimous + majority_2of3
    majority_total_all = majority_3of3_or_2of3 + partial_2of2_agree
    unresolved_all = unresolved_3way + partial_2judge_split
    return {
        "n_samples": n_tot,
        "valid_3judge_samples": valid_3,
        "partial_2judge_samples": partial_2_total,
        "insufficient_valid_judge_samples": insufficient_votes,
        "vote_completeness_breakdown": {
            "complete_three_judge_cases": complete_three_judge_cases,
            "cases_with_one_abstention": cases_with_one_abstention,
            "cases_with_one_failed_response": cases_with_one_failed_response,
            "cases_with_multiple_missing_responses": cases_with_multiple_missing_responses,
        },
        "complete_triples_breakdown": {
            "denominator_n": valid_3,
            "unanimous_3of3_count": unanimous,
            "exact_2of3_majority_count": majority_2of3,
            "three_way_disagreement_unresolved_count": unresolved_3way,
            "unanimous_pct_of_complete": round((unanimous / valid_3) * 100.0, 2) if valid_3 else None,
            "majority_or_unanimous_pct_of_complete": round((majority_3of3_or_2of3 / valid_3) * 100.0, 2) if valid_3 else None,
            "three_way_disagreement_pct_of_complete": round((unresolved_3way / valid_3) * 100.0, 2) if valid_3 else None,
        },
        "partial_2judge_breakdown": {
            "denominator_n": partial_2_total,
            "partial_2of2_agree_count": partial_2of2_agree,
            "partial_2judge_split_unresolved_count": partial_2judge_split,
        },
        "unanimous_3of3_count": unanimous,
        "exact_2of3_majority_count": majority_2of3,
        "partial_2of2_agree_count": partial_2of2_agree,
        "partial_2judge_split_unresolved_count": partial_2judge_split,
        "valid_majority_total_count": majority_total_all,
        "complete_triple_consensus_count": majority_3of3_or_2of3,
        "three_way_disagreement_unresolved_count": unresolved_3way,
        "total_unresolved_disagreement_count": unresolved_all,
        "invalid_judge_responses": invalid_responses,
        "abstained_judge_responses": abstentions,
        "unanimity_pct": round((unanimous / n_tot) * 100.0, 2) if n_tot else None,
        "unanimity_pct_of_complete_triples": round((unanimous / valid_3) * 100.0, 2) if valid_3 else None,
        "majority_agreement_pct": round((majority_total_all / n_tot) * 100.0, 2) if n_tot else None,
        "disagreement_pct": round((unresolved_3way / n_tot) * 100.0, 2) if n_tot else None,
        "three_way_disagreement_pct_of_complete_triples": round((unresolved_3way / valid_3) * 100.0, 2) if valid_3 else None,
        "abstention_pct": round((abstentions / total_expected_calls) * 100.0, 2) if total_expected_calls else None,
        "invalid_response_pct": round((invalid_responses / total_expected_calls) * 100.0, 2) if total_expected_calls else None,
        "pairwise_cohen_kappa": {
            f"{ja}_vs_{jb}": _pair_stats(pair_ab, f"{ja}_vs_{jb}"),
            f"{ja}_vs_{jc}": _pair_stats(pair_ac, f"{ja}_vs_{jc}"),
            f"{jb}_vs_{jc}": _pair_stats(pair_bc, f"{jb}_vs_{jc}"),
        },
        "pairwise_cohen_kappa_complete_triples": {
            f"{ja}_vs_{jb}": _pair_stats([(a, b) for a, b, _ in complete_triples], f"{ja}_vs_{jb}"),
            f"{ja}_vs_{jc}": _pair_stats([(a, c) for a, _, c in complete_triples], f"{ja}_vs_{jc}"),
            f"{jb}_vs_{jc}": _pair_stats([(b, c) for _, b, c in complete_triples], f"{jb}_vs_{jc}"),
        },
        "fleiss_kappa_complete_triples": {
            **fleiss,
            "excluded_incomplete_items": n_tot - valid_3,
            "bootstrap_ci95": fleiss_ci,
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
            if m_type in {"THREE_WAY_DISAGREEMENT_UNRESOLVED", "PARTIAL_2JUDGE_SPLIT_UNRESOLVED"}:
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
        "per_judge_summary": compute_per_judge_summary(judge_records, judge_ids=judge_ids, sample_cohorts=sample_cohorts),
        "tasks": overall_tasks,
        "by_cohort": by_cohort_report,
    }
    return report, disagreement_rows, majority_by_id


def compute_per_judge_summary(
    judge_records: Sequence[Dict[str, Any]],
    *,
    judge_ids: Sequence[str] = ("judge_a", "judge_b", "judge_c"),
    sample_cohorts: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Compute per-judge completion, latency, token usage, and label distribution summaries."""
    by_judge: Dict[str, List[Dict[str, Any]]] = {jid: [] for jid in judge_ids}
    for rec in judge_records:
        jid = str(rec.get("judge_id") or "")
        by_judge.setdefault(jid, []).append(rec)

    summary: Dict[str, Any] = {}
    for jid, recs in by_judge.items():
        valid_recs = [r for r in recs if r.get("validation_status") == "VALID" and not r.get("abstained")]
        abstained_recs = [r for r in recs if r.get("validation_status") == "ABSTAINED" or r.get("abstained")]
        invalid_schema_recs = [r for r in recs if r.get("validation_status") == "INVALID_SCHEMA"]
        error_recs = [r for r in recs if r.get("validation_status") in {"API_ERROR", "RUNTIME_ERROR"}]

        latencies = sorted(float(r["latency_ms"]) for r in recs if r.get("latency_ms") is not None)
        confs = [float(r["confidence"]) for r in valid_recs if r.get("confidence") is not None]
        in_toks = sum(int(r["input_tokens"]) for r in recs if r.get("input_tokens") is not None)
        out_toks = sum(int(r["output_tokens"]) for r in recs if r.get("output_tokens") is not None)

        p95_lat = None
        if latencies:
            idx = min(len(latencies) - 1, max(0, int(0.95 * (len(latencies) - 1))))
            p95_lat = round(latencies[idx], 2)

        by_cohort: Dict[str, Dict[str, int]] = {}
        for cname in COHORTS:
            crecs = [
                r
                for r in recs
                if str(r.get("cohort") or (sample_cohorts or {}).get(str(r.get("sample_id")), "")).lower() == cname
            ]
            by_cohort[cname] = {
                "total": len(crecs),
                "valid": sum(1 for r in crecs if r.get("validation_status") == "VALID" and not r.get("abstained")),
                "abstained": sum(1 for r in crecs if r.get("validation_status") == "ABSTAINED" or r.get("abstained")),
                "failed": sum(
                    1 for r in crecs if r.get("validation_status") in {"INVALID_SCHEMA", "API_ERROR", "RUNTIME_ERROR"}
                ),
            }

        n_tot = len(recs)
        summary[jid] = {
            "total_records": n_tot,
            "valid_count": len(valid_recs),
            "abstained_count": len(abstained_recs),
            "invalid_schema_count": len(invalid_schema_recs),
            "runtime_or_api_error_count": len(error_recs),
            "valid_rate_pct": round((len(valid_recs) / n_tot) * 100.0, 2) if n_tot else None,
            "mean_confidence": round(sum(confs) / len(confs), 4) if confs else None,
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "p95_latency_ms": p95_lat,
            "total_input_tokens": in_toks,
            "total_output_tokens": out_toks,
            "category_distribution": dict(
                Counter(str(r.get("predicted_category")) for r in valid_recs if r.get("predicted_category"))
            ),
            "priority_distribution": dict(
                Counter(str(r.get("predicted_priority")) for r in valid_recs if r.get("predicted_priority"))
            ),
            "requires_human_distribution": dict(
                Counter("true" if bool(r.get("requires_human")) else "false" for r in valid_recs if r.get("requires_human") is not None)
            ),
            "by_cohort": by_cohort,
        }
    return summary


def extract_failed_and_unresolved(
    judge_records: Sequence[Dict[str, Any]],
    disagreement_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize failed judge responses, abstentions, and unresolved 3-way disagreements without raw ticket text."""
    failed: List[Dict[str, Any]] = []
    abstained: List[Dict[str, Any]] = []
    for rec in judge_records:
        st = str(rec.get("validation_status") or "")
        if st in {"INVALID_SCHEMA", "API_ERROR", "RUNTIME_ERROR"}:
            failed.append(
                {
                    "sample_id": rec.get("sample_id"),
                    "cohort": rec.get("cohort"),
                    "judge_id": rec.get("judge_id"),
                    "model_id": rec.get("model_id"),
                    "validation_status": st,
                    "attempts": rec.get("attempts"),
                    "error_reason": rec.get("error_reason"),
                }
            )
        elif st == "ABSTAINED" or rec.get("abstained"):
            abstained.append(
                {
                    "sample_id": rec.get("sample_id"),
                    "cohort": rec.get("cohort"),
                    "judge_id": rec.get("judge_id"),
                    "model_id": rec.get("model_id"),
                    "evidence_justification": rec.get("evidence_justification"),
                }
            )

    unresolved = [row for row in disagreement_rows if bool(row.get("unresolved"))]
    return {
        "counts": {
            "failed_evaluations": len(failed),
            "abstained_evaluations": len(abstained),
            "total_disagreement_samples": len(disagreement_rows),
            "unresolved_disagreement_samples": len(unresolved),
        },
        "failed_evaluations": failed,
        "abstained_evaluations": abstained,
        "unresolved_disagreements": unresolved,
    }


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
        tp_c: Counter[str] = Counter()
        pred_c: Counter[str] = Counter()
        true_c: Counter[str] = Counter()
        for i in idxs:
            t = y_true[i]
            p = y_pred[i]
            true_c[t] += 1
            pred_c[p] += 1
            if t == p:
                tp_c[t] += 1
        pl = set(true_c.keys()) | set(pred_c.keys())
        if not pl:
            return 0.0
        total_f1 = 0.0
        for lbl in pl:
            denom = pred_c[lbl] + true_c[lbl]
            if denom > 0:
                total_f1 += (2.0 * tp_c[lbl]) / denom
        return total_f1 / len(pl)

    def _boot_acc(idxs: List[int]) -> Optional[float]:
        if not idxs:
            return 0.0
        hits = sum(1 for i in idxs if y_true[i] == y_pred[i])
        return hits / len(idxs)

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
    upstream_reference_by_id: Optional[Dict[str, Dict[str, str]]] = None,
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

    out_cmp: Dict[str, Any] = {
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

    if upstream_reference_by_id:
        eval_ids = set(llm_majority_by_id.keys())
        scoped_upstream_ref = (
            {sid: rec for sid, rec in upstream_reference_by_id.items() if sid in eval_ids}
            if eval_ids
            else dict(upstream_reference_by_id)
        )
        llm_consensus_preds = {
            sid: {
                "category": rec.get("category") or "",
                "priority": rec.get("priority") or "",
                "requires_human": rec.get("requires_human") or "",
            }
            for sid, rec in llm_majority_by_id.items()
            if rec.get("category") is not None
        }
        finalists_vs_upstream: Dict[str, Any] = {}
        for mkey in FINALIST_MODELS:
            finalists_vs_upstream[mkey] = evaluate_against_reference(
                reference_by_id=scoped_upstream_ref,
                predictions_by_id=model_norm_preds[mkey],
                sample_cohorts=sample_cohorts,
                provenance_verified=True,
                comparison_label="UNVERIFIED_UPSTREAM_V5_REFERENCE_CAVEATED",
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
            )
        llm_vs_upstream = (
            evaluate_against_reference(
                reference_by_id=scoped_upstream_ref,
                predictions_by_id=llm_consensus_preds,
                sample_cohorts=sample_cohorts,
                provenance_verified=True,
                comparison_label="UNVERIFIED_UPSTREAM_V5_REFERENCE_CAVEATED",
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
            )
            if llm_consensus_preds
            else {
                "status": "PENDING_LIVE_AI_JUDGE_EXECUTION",
                "comparison_label": "UNVERIFIED_UPSTREAM_V5_REFERENCE_CAVEATED",
                "evaluated_count": 0,
            }
        )
        out_cmp["vs_unverified_upstream_reference_with_provenance_caveats"] = {
            "status": "EVALUATED_WITH_UNVERIFIED_UPSTREAM_PROVENANCE_CAVEAT",
            "verified_human_gold_labels": 0,
            "original_human_track_status": "GAP-02: NOT_COMPLETED (0/300)",
            "provenance_caveat": (
                "Existing ground_truth_* labels in evaluation/annotation_dataset_template.csv are NOT independent "
                "external human gold annotations (160 author-curated + 140 deterministic-mapped upstream V5 source labels; "
                "0/300 GAP-02 human labels). Metrics below are descriptive provenance-caveated baselines only and cannot "
                "satisfy G1-G8 promotion criteria."
            ),
            "evaluated_sample_scope_count": len(scoped_upstream_ref),
            "llm_judge_majority": llm_vs_upstream,
            "models": finalists_vs_upstream,
        }

    return out_cmp
