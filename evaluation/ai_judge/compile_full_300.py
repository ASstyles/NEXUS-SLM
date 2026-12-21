"""Offline compiler for all 14 GAP-02A full 300-sample artifacts in evaluation/ai_judge/full_300_v1/."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evaluation.ai_judge.adapters import check_judge_independence, load_judge_configs
from evaluation.ai_judge.metrics import (
    COHORTS,
    FINALIST_MODELS,
    _compute_classification_slice,
    _extract_task_value,
    compare_four_finalists,
    compute_judge_agreement,
    extract_failed_and_unresolved,
)
from evaluation.ai_judge.rubric import PROMPT_VERSION, compute_rubric_sha256, load_rubric
from evaluation.ai_judge.runner import _extract_upstream_reference, write_checksums_file
from src.pilot.privacy_redactor import PrivacyRedactor
from src.utils.constants import CATEGORIES, PRIORITIES

EXPECTED_ORIGINAL_TEMPLATE_SHA256 = "7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc"
EXPECTED_CLEAN_FULL_SHA256 = "6400676f019f200fdbd16204520e1d7776fe4d7241e35d5ac5b4ec41b3528385"

ARTIFACT_FILENAMES: Tuple[str, ...] = (
    "execution_manifest.json",
    "dataset_verification.json",
    "model_predictions.jsonl",
    "per_judge_metrics.json",
    "per_language_metrics.json",
    "agreement_report.json",
    "disagreements.csv",
    "model_comparison.json",
    "statistical_analysis.json",
    "runtime_gpu_report.json",
    "failed_and_unresolved.json",
    "evaluation_summary.md",
    "limitations.md",
    "checksums.sha256",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _exact_mcnemar_test(y_ref: Sequence[str], y_a: Sequence[str], y_b: Sequence[str]) -> Dict[str, Any]:
    """Exact two-sided McNemar test using binomial tail sum on discordant pairs."""
    n = min(len(y_ref), len(y_a), len(y_b))
    n10 = sum(1 for r, a, b in zip(y_ref, y_a, y_b) if (a == r) and (b != r))
    n01 = sum(1 for r, a, b in zip(y_ref, y_a, y_b) if (a != r) and (b == r))
    disc = n10 + n01
    if disc == 0:
        return {"n_paired": n, "a_only_correct": n10, "b_only_correct": n01, "discordant_pairs": 0, "exact_p_value": 1.0}
    k = min(n10, n01)
    # Exact two-sided binomial p-value for Binomial(disc, 0.5)
    tail = sum(math.comb(disc, i) for i in range(k + 1)) * (0.5**disc)
    p_val = min(1.0, 2.0 * tail)
    return {
        "n_paired": n,
        "a_only_correct": n10,
        "b_only_correct": n01,
        "discordant_pairs": disc,
        "exact_p_value": round(float(p_val), 6),
        "significant_alpha_0_05": bool(p_val < 0.05),
    }


def _load_clean_full_inputs(
    csv_path: Path,
    licence_matrix_path: Path,
    frozen_predictions_path: Path,
) -> Tuple[List[Dict[str, str]], Dict[str, str], Dict[str, str], Dict[str, Dict[str, Dict[str, Any]]]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = [dict(r) for r in csv.DictReader(f)]
    sample_cohorts = {r["sample_id"]: (r.get("cohort") or "").strip().lower() for r in rows}

    origins: Dict[str, str] = {}
    with licence_matrix_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sid = str(r["sample_id"])
            prov = str(r.get("provenance") or "").strip()
            origins[sid] = (
                "natural_public_banking77_english_only"
                if prov == "real_public_polyai_banking77"
                else "repository_authored_curated_synthetic"
            )

    frozen_raw = json.loads(frozen_predictions_path.read_text(encoding="utf-8"))
    frozen_models: Dict[str, Dict[str, Dict[str, Any]]] = {
        str(k): dict(v.get("predictions_by_sample_id") or {}) for k, v in (frozen_raw.get("models") or {}).items()
    }
    return rows, sample_cohorts, origins, frozen_models


def _slice_judge_accuracy(
    *,
    recs: Sequence[Dict[str, Any]],
    ref_map: Dict[str, Dict[str, str]],
    sample_ids: Sequence[str],
    seed: int = 42,
    bootstrap_resamples: int = 1000,
) -> Dict[str, Any]:
    by_sid = {str(r["sample_id"]): r for r in recs}
    valid_ids = [sid for sid in sample_ids if sid in by_sid and _extract_task_value(by_sid[sid], "category") is not None]
    out: Dict[str, Any] = {"valid_evaluated_count": len(valid_ids), "total_slice_count": len(sample_ids)}
    for task, labels in (("category", CATEGORIES), ("priority", PRIORITIES), ("requires_human", ("false", "true"))):
        pairs = [
            (ref_map[sid][task], _extract_task_value(by_sid[sid], task))
            for sid in valid_ids
            if sid in ref_map and ref_map[sid].get(task) and _extract_task_value(by_sid[sid], task) is not None
        ]
        yt = [a for a, _ in pairs]
        yp = [str(b) for _, b in pairs]
        out[task] = _compute_classification_slice(yt, yp, labels, seed=seed, bootstrap_resamples=bootstrap_resamples)
    return out


def _evaluate_origin_splits(
    *,
    judge_records: Sequence[Dict[str, Any]],
    frozen_models: Dict[str, Dict[str, Dict[str, Any]]],
    llm_majority_by_id: Dict[str, Dict[str, Any]],
    upstream_ref: Dict[str, Dict[str, str]],
    origins_by_id: Dict[str, str],
    judge_ids: Tuple[str, str, str],
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute separate evaluation slices for natural Banking77 (n=98) vs curated/synthetic (n=202)."""
    by_j_records: Dict[str, List[Dict[str, Any]]] = {jid: [] for jid in judge_ids}
    for r in judge_records:
        by_j_records.setdefault(str(r["judge_id"]), []).append(r)

    splits_out: Dict[str, Any] = {}
    origin_names = ("natural_public_banking77_english_only", "repository_authored_curated_synthetic")
    for oname in origin_names:
        sids = sorted(sid for sid, o in origins_by_id.items() if o == oname)
        llm_maj_cat = {
            sid: {
                "category": llm_majority_by_id[sid]["category"],
                "priority": llm_majority_by_id[sid].get("priority") or "",
                "requires_human": llm_majority_by_id[sid].get("requires_human") or "",
            }
            for sid in sids
            if sid in llm_majority_by_id and llm_majority_by_id[sid].get("category") is not None
        }
        up_slice = {sid: upstream_ref[sid] for sid in sids if sid in upstream_ref}

        judges_vs_up: Dict[str, Any] = {}
        for jid in judge_ids:
            judges_vs_up[jid] = _slice_judge_accuracy(
                recs=by_j_records.get(jid, []),
                ref_map=up_slice,
                sample_ids=sids,
                seed=seed,
                bootstrap_resamples=1000,
            )

        models_vs_maj: Dict[str, Any] = {}
        models_vs_up: Dict[str, Any] = {}
        for mkey in FINALIST_MODELS:
            raw_m = frozen_models.get(mkey) or {}
            preds = {
                sid: {
                    "category": str(raw_m[sid].get("pred_cat") or ""),
                    "priority": str(raw_m[sid].get("pred_prio") or ""),
                    "requires_human": "true" if bool(raw_m[sid].get("esc")) else "false",
                }
                for sid in sids
                if sid in raw_m
            }
            models_vs_maj[mkey] = {
                task: _compute_classification_slice(
                    [llm_maj_cat[s][task] for s in sorted(llm_maj_cat) if s in preds and llm_maj_cat[s].get(task)],
                    [preds[s][task] for s in sorted(llm_maj_cat) if s in preds and llm_maj_cat[s].get(task)],
                    labels,
                    seed=seed,
                    bootstrap_resamples=1000,
                )
                for task, labels in (("category", CATEGORIES), ("priority", PRIORITIES), ("requires_human", ("false", "true")))
            }
            models_vs_up[mkey] = {
                task: _compute_classification_slice(
                    [up_slice[s][task] for s in sorted(up_slice) if s in preds],
                    [preds[s][task] for s in sorted(up_slice) if s in preds],
                    labels,
                    seed=seed,
                    bootstrap_resamples=1000,
                )
                for task, labels in (("category", CATEGORIES), ("priority", PRIORITIES), ("requires_human", ("false", "true")))
            }

        splits_out[oname] = {
            "sample_count": len(sids),
            "llm_majority_valid_category_count": len(llm_maj_cat),
            "judges_vs_unverified_upstream_reference": judges_vs_up,
            "finalists_vs_llm_judge_majority": models_vs_maj,
            "finalists_vs_unverified_upstream_reference": models_vs_up,
        }
    return splits_out


def compile_full_300_artifacts(
    *,
    output_dir: Path = Path("evaluation/ai_judge/full_300_v1"),
    batches_source_dir: Optional[Path] = None,
    csv_path: Path = Path("evaluation/ai_judge/clean_full_v1/pilot_dataset.csv"),
    licence_matrix_path: Path = Path("evaluation/ai_judge/clean_full_v1/sample_licence_matrix.csv"),
    frozen_predictions_path: Path = Path("evaluation/ai_judge/clean_full_v1/four_model_predictions_300.json"),
    config_path: Path = Path("evaluation/ai_judge/judge_config.kaggle.yaml"),
    rubric_path: Path = Path("evaluation/ai_judge/rubric.yaml"),
    original_template_path: Path = Path("evaluation/annotation_dataset_template.csv"),
    seed: int = 42,
) -> Dict[str, Any]:
    """Compile and checksum all 14 deliverable artifacts from persisted judge predictions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    preds_path = output_dir / "judge_predictions.jsonl"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing judge predictions checkpoint: {preds_path}")

    records = [json.loads(ln) for ln in preds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    judge_order = {"judge_a": 0, "judge_b": 1, "judge_c": 2}
    records.sort(key=lambda r: (judge_order.get(str(r.get("judge_id")), 99), str(r.get("sample_id"))))

    # Write canonical model_predictions.jsonl ensuring zero raw ticket fields
    clean_preds_lines: List[str] = []
    for rec in records:
        rec_clean = {k: v for k, v in rec.items() if k not in {"anonymized_ticket", "outbound_payload"}}
        clean_preds_lines.append(json.dumps(rec_clean, ensure_ascii=False))
    (output_dir / "model_predictions.jsonl").write_text("\n".join(clean_preds_lines) + "\n", encoding="utf-8")

    rows, sample_cohorts, origins_by_id, frozen_models = _load_clean_full_inputs(
        csv_path, licence_matrix_path, frozen_predictions_path
    )
    pii_triggers = sum(sum(PrivacyRedactor.redact_sensitive_data(r["anonymized_ticket"])[1].values()) for r in rows)
    dataset_sha = _sha256_file(csv_path)
    orig_sha = _sha256_file(original_template_path) if original_template_path.exists() else None
    frozen_sha = _sha256_file(frozen_predictions_path)
    rubric_sha = compute_rubric_sha256(rubric_path)
    rubric_obj = load_rubric(rubric_path)
    judges_cfg, controls = load_judge_configs(config_path)
    judge_ids: Tuple[str, str, str] = ("judge_a", "judge_b", "judge_c")

    # Agreement report & disagreements CSV
    agreement_report, disagreement_rows, majority_by_id = compute_judge_agreement(
        records,
        judge_ids=judge_ids,
        sample_cohorts=sample_cohorts,
        verified_reference_ids=set(),
        seed=seed,
        bootstrap_resamples=1000,
    )
    (output_dir / "agreement_report.json").write_text(json.dumps(agreement_report, indent=2) + "\n", encoding="utf-8")

    dis_cols = [
        "sample_id",
        "cohort",
        "judge_a_category",
        "judge_b_category",
        "judge_c_category",
        "category_majority",
        "category_disagreement_type",
        "judge_a_priority",
        "judge_b_priority",
        "judge_c_priority",
        "priority_majority",
        "judge_a_requires_human",
        "judge_b_requires_human",
        "judge_c_requires_human",
        "requires_human_majority",
        "verified_reference_exists",
        "unresolved",
    ]
    with (output_dir / "disagreements.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dis_cols)
        w.writeheader()
        w.writerows(disagreement_rows)

    upstream_ref = _extract_upstream_reference(rows)
    model_cmp = compare_four_finalists(
        frozen_models_predictions=frozen_models,
        llm_majority_by_id=majority_by_id,
        verified_reference_by_id={},
        provenance_verified=False,
        sample_cohorts=sample_cohorts,
        primary_model="hing_roberta_cls",
        seed=seed,
        bootstrap_resamples=1000,
        upstream_reference_by_id=upstream_ref,
    )
    model_cmp["dataset_composition_disclosure"] = {
        "natural_public_banking77_english_only": sum(
            1 for v in origins_by_id.values() if v == "natural_public_banking77_english_only"
        ),
        "repository_authored_curated_synthetic": sum(
            1 for v in origins_by_id.values() if v == "repository_authored_curated_synthetic"
        ),
        "note": "Combined 300-sample averages blend 98 real Banking77 queries with 202 curated/synthetic prompts.",
    }
    origin_splits = _evaluate_origin_splits(
        judge_records=records,
        frozen_models=frozen_models,
        llm_majority_by_id=majority_by_id,
        upstream_ref=upstream_ref,
        origins_by_id=origins_by_id,
        judge_ids=judge_ids,
        seed=seed,
    )
    model_cmp["by_origin_split"] = origin_splits
    (output_dir / "model_comparison.json").write_text(json.dumps(model_cmp, indent=2) + "\n", encoding="utf-8")

    # Per-judge detailed metrics (completion, latency percentiles, tokens, cohorts, origins, vs consensus & upstream)
    all_sids = [r["sample_id"] for r in rows]
    maj_cat_ref = {
        sid: {
            "category": rec["category"],
            "priority": rec.get("priority") or "",
            "requires_human": rec.get("requires_human") or "",
        }
        for sid, rec in majority_by_id.items()
        if rec.get("category") is not None
    }
    by_j_recs: Dict[str, List[Dict[str, Any]]] = {jid: [] for jid in judge_ids}
    for r in records:
        by_j_recs.setdefault(str(r["judge_id"]), []).append(r)

    per_judge_out: Dict[str, Any] = {}
    for cfg in judges_cfg:
        jid = cfg.judge_id
        jrecs = by_j_recs.get(jid, [])
        base_sum = dict((agreement_report.get("per_judge_summary") or {}).get(jid) or {})
        lats = sorted(float(r["latency_ms"]) for r in jrecs if r.get("latency_ms") is not None)
        med_lat = round(lats[len(lats) // 2], 2) if lats else None
        abstained_cnt = base_sum.get("abstained_count", 0)
        total_cnt = base_sum.get("total_records", 0)
        failed_cnt = base_sum.get("invalid_schema_count", 0) + base_sum.get("runtime_or_api_error_count", 0)
        cohort_slices = {
            c: _slice_judge_accuracy(
                recs=jrecs,
                ref_map=upstream_ref,
                sample_ids=[s for s, ch in sample_cohorts.items() if ch == c],
                seed=seed,
                bootstrap_resamples=500,
            )
            for c in COHORTS
        }
        origin_slices = {
            oname: _slice_judge_accuracy(
                recs=jrecs,
                ref_map=upstream_ref,
                sample_ids=[s for s, o in origins_by_id.items() if o == oname],
                seed=seed,
                bootstrap_resamples=500,
            )
            for oname in ("natural_public_banking77_english_only", "repository_authored_curated_synthetic")
        }
        per_judge_out[jid] = {
            "model_id": cfg.model_id,
            "model_family": cfg.model_family,
            "revision": cfg.revision,
            "license_name": cfg.license_name,
            "use_cache_override": cfg.use_cache,
            **base_sum,
            "failed_count": failed_cnt,
            "median_latency_ms": med_lat,
            "abstention_rate_pct": round((abstained_cnt / total_cnt) * 100.0, 2) if total_cnt else None,
            "failure_rate_pct": round((failed_cnt / total_cnt) * 100.0, 2) if total_cnt else None,
            "total_attempts_across_samples": sum(int(r.get("attempts") or 1) for r in jrecs),
            "vs_llm_majority_agreement": _slice_judge_accuracy(
                recs=jrecs, ref_map=maj_cat_ref, sample_ids=all_sids, seed=seed, bootstrap_resamples=1000
            ),
            "vs_unverified_upstream_reference": _slice_judge_accuracy(
                recs=jrecs, ref_map=upstream_ref, sample_ids=all_sids, seed=seed, bootstrap_resamples=1000
            ),
            "by_cohort_vs_upstream_reference": cohort_slices,
            "by_origin_vs_upstream_reference": origin_slices,
        }
    (output_dir / "per_judge_metrics.json").write_text(json.dumps(per_judge_out, indent=2) + "\n", encoding="utf-8")

    # Per-language metrics + natural vs curated origin breakdown
    per_lang_out: Dict[str, Any] = {
        "dataset_composition_note": model_cmp["dataset_composition_disclosure"],
        "cohorts": {},
        "by_origin_split": origin_splits,
    }
    for cname in COHORTS:
        cids = sorted(s for s, ch in sample_cohorts.items() if ch == cname)
        per_lang_out["cohorts"][cname] = {
            "sample_count": len(cids),
            "origin_breakdown": dict(Counter(origins_by_id[s] for s in cids)),
            "agreement": (agreement_report.get("by_cohort") or {}).get(cname, {}),
            "per_judge": {jid: per_judge_out[jid]["by_cohort_vs_upstream_reference"][cname] for jid in judge_ids},
            "four_finalists_vs_llm_majority": {
                m: ((model_cmp["vs_llm_judge_majority"]["models"].get(m) or {}).get("by_cohort") or {}).get(cname, {})
                for m in FINALIST_MODELS
            },
            "four_finalists_vs_unverified_upstream": {
                m: ((model_cmp["vs_unverified_upstream_reference_with_provenance_caveats"]["models"].get(m) or {}).get("by_cohort") or {}).get(cname, {})
                for m in FINALIST_MODELS
            },
        }
    (output_dir / "per_language_metrics.json").write_text(json.dumps(per_lang_out, indent=2) + "\n", encoding="utf-8")

    # Statistical analysis: bootstrap CIs + McNemar paired tests
    paired_mcnemar_vs_maj: Dict[str, Any] = {}
    paired_mcnemar_vs_up: Dict[str, Any] = {}
    prim = "hing_roberta_cls"
    maj_ids = sorted(maj_cat_ref.keys())
    up_ids = sorted(upstream_ref.keys())
    for other in FINALIST_MODELS:
        if other == prim:
            continue
        prim_map = frozen_models.get(prim) or {}
        oth_map = frozen_models.get(other) or {}
        paired_mcnemar_vs_maj[f"{prim}_vs_{other}"] = _exact_mcnemar_test(
            [maj_cat_ref[s]["category"] for s in maj_ids],
            [str((prim_map.get(s) or {}).get("pred_cat") or "") for s in maj_ids],
            [str((oth_map.get(s) or {}).get("pred_cat") or "") for s in maj_ids],
        )
        paired_mcnemar_vs_up[f"{prim}_vs_{other}"] = _exact_mcnemar_test(
            [upstream_ref[s]["category"] for s in up_ids],
            [str((prim_map.get(s) or {}).get("pred_cat") or "") for s in up_ids],
            [str((oth_map.get(s) or {}).get("pred_cat") or "") for s in up_ids],
        )

    statistical_out = {
        "schema_version": "gap02a_full_300_statistical_analysis_v2",
        "seed": seed,
        "bootstrap_resamples": 1000,
        "sample_count": len(rows),
        "task_vote_completeness_breakdown": {
            t: {
                "valid_3judge_samples": agreement_report["tasks"][t]["valid_3judge_samples"],
                "partial_2judge_samples": agreement_report["tasks"][t]["partial_2judge_samples"],
                "insufficient_valid_judge_samples": agreement_report["tasks"][t]["insufficient_valid_judge_samples"],
                **agreement_report["tasks"][t]["vote_completeness_breakdown"],
                "complete_triples_breakdown": agreement_report["tasks"][t]["complete_triples_breakdown"],
                "partial_2judge_breakdown": agreement_report["tasks"][t]["partial_2judge_breakdown"],
            }
            for t in ("category", "priority", "requires_human")
        },
        "fleiss_kappa_complete_triples": {
            t: (agreement_report["tasks"][t]["fleiss_kappa_complete_triples"])
            for t in ("category", "priority", "requires_human")
        },
        "pairwise_cohen_kappa": {
            t: (agreement_report["tasks"][t]["pairwise_cohen_kappa"])
            for t in ("category", "priority", "requires_human")
        },
        "pairwise_cohen_kappa_complete_triples": {
            t: (agreement_report["tasks"][t]["pairwise_cohen_kappa_complete_triples"])
            for t in ("category", "priority", "requires_human")
        },
        "paired_bootstrap_category_accuracy_deltas_vs_llm_majority": model_cmp["vs_llm_judge_majority"][
            "paired_bootstrap_category_accuracy_deltas"
        ],
        "mcnemar_exact_category_vs_llm_majority": paired_mcnemar_vs_maj,
        "mcnemar_exact_category_vs_unverified_upstream": paired_mcnemar_vs_up,
        "origin_split_summary": {
            oname: {
                "sample_count": sdata["sample_count"],
                "llm_majority_valid_category_count": sdata["llm_majority_valid_category_count"],
            }
            for oname, sdata in origin_splits.items()
        },
    }
    (output_dir / "statistical_analysis.json").write_text(
        json.dumps(statistical_out, indent=2) + "\n", encoding="utf-8"
    )

    # Failed & unresolved (redact generic check; keep clean non-ticket metadata)
    failed_report = extract_failed_and_unresolved(records, disagreement_rows)
    (output_dir / "failed_and_unresolved.json").write_text(
        json.dumps(failed_report, indent=2) + "\n", encoding="utf-8"
    )

    # Runtime GPU report aggregated across per-judge batches + optional retry batch
    src_broot = batches_source_dir or output_dir
    batch_tracker_path = src_broot / "batch_executions.json"
    batch_tracker = json.loads(batch_tracker_path.read_text(encoding="utf-8")) if batch_tracker_path.exists() else {"batches": {}}
    sessions: List[Dict[str, Any]] = []
    env_probe: Dict[str, Any] = {}
    for jid in judge_ids:
        bdir = src_broot / "batches" / jid
        rt_p = bdir / "runtime_gpu_report.json"
        if rt_p.exists():
            rt_data = json.loads(rt_p.read_text(encoding="utf-8"))
            if not env_probe and rt_data.get("environment_probe"):
                env_probe = rt_data["environment_probe"]
            for s in rt_data.get("judge_sessions") or []:
                s_copy = dict(s)
                s_copy["kaggle_version_id"] = (batch_tracker.get("batches") or {}).get(jid, {}).get("execution_version_id")
                s_copy["phase"] = "INITIAL_300X3"
                sessions.append(s_copy)
    retry_recon_path = output_dir / "retry_reconciliation_summary.json"
    retry_recon = json.loads(retry_recon_path.read_text(encoding="utf-8")) if retry_recon_path.exists() else None
    retry_rt_p = output_dir / "batches_retry" / "retry_runtime_gpu_report.json"
    if retry_rt_p.exists():
        rt_retry = json.loads(retry_rt_p.read_text(encoding="utf-8"))
        for s in rt_retry.get("judge_sessions") or []:
            s_copy = dict(s)
            s_copy["kaggle_version_id"] = (retry_recon or {}).get("kaggle_retry_version_id")
            s_copy["phase"] = "RETRY_FAILED_ONLY"
            sessions.append(s_copy)
    total_load_s = round(sum(float(s.get("load_time_s") or 0.0) for s in sessions), 4)
    total_inf_s = round(sum(float(s.get("inference_wall_time_s") or 0.0) for s in sessions), 4)
    total_unload_s = round(sum(float(s.get("unload_time_s") or 0.0) for s in sessions), 4)
    peak_vram = max(
        (float((s.get("vram_before_unload") or {}).get("peak_allocated_gb") or 0.0) for s in sessions),
        default=0.0,
    )
    runtime_gpu_out = {
        "schema_version": "gap02a_full_300_runtime_gpu_report_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend_mode": "kaggle_open_weight_hf",
        "sequential_batched_kaggle_versions": {
            jid: (batch_tracker.get("batches") or {}).get(jid, {}).get("execution_version_id") for jid in judge_ids
        },
        "total_load_time_s": total_load_s,
        "total_inference_wall_time_s": total_inf_s,
        "total_unload_time_s": total_unload_s,
        "combined_gpu_wall_time_s": round(total_load_s + total_inf_s + total_unload_s, 4),
        "peak_allocated_vram_gb_across_batches": round(peak_vram, 3),
        "environment_probe": env_probe,
        "judge_sessions": sessions,
    }
    (output_dir / "runtime_gpu_report.json").write_text(json.dumps(runtime_gpu_out, indent=2) + "\n", encoding="utf-8")

    # Dataset verification artifact
    dataset_verif_out = {
        "schema_version": "gap02a_dataset_verification_v1",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "clean_full_csv_path": csv_path.as_posix(),
        "clean_full_csv_sha256": dataset_sha,
        "expected_clean_full_sha256": EXPECTED_CLEAN_FULL_SHA256,
        "sha256_matches": dataset_sha == EXPECTED_CLEAN_FULL_SHA256,
        "total_rows": len(rows),
        "unique_sample_ids": len({r["sample_id"] for r in rows}),
        "cohort_counts": dict(Counter(sample_cohorts.values())),
        "origin_counts": dict(Counter(origins_by_id.values())),
        "outbound_pii_regex_triggers": pii_triggers,
        "original_template_path": original_template_path.as_posix(),
        "original_template_sha256": orig_sha,
        "original_template_untouched": orig_sha == EXPECTED_ORIGINAL_TEMPLATE_SHA256,
        "frozen_four_model_predictions_sha256": frozen_sha,
    }
    (output_dir / "dataset_verification.json").write_text(json.dumps(dataset_verif_out, indent=2) + "\n", encoding="utf-8")

    # Execution manifest
    st_counts = Counter(str(r.get("validation_status")) for r in records)
    valid_total = int(st_counts.get("VALID", 0))
    abstained_total = int(st_counts.get("ABSTAINED", 0))
    failed_total = (
        int(st_counts.get("INVALID_SCHEMA", 0))
        + int(st_counts.get("API_ERROR", 0))
        + int(st_counts.get("RUNTIME_ERROR", 0))
    )
    exec_manifest = {
        "schema_version": "gap02a_full_300_execution_manifest_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "track_id": "GAP-02A — AUTOMATED MULTI-JUDGE AI EVALUATION",
        "governance": {
            "GAP-02": "NOT_COMPLETED (0/300)",
            "GAP-02A": "FULL_300_EXECUTED",
            "primary_candidate": "hing_roberta_cls",
            "primary_candidate_status": "EXPERIMENTAL_NOT_PROMOTED",
            "attribution": "Built with glm-4",
            "external_processing_approved_during_execution": True,
            "persisted_config_default_approved": False,
        },
        "kaggle_notebook": {
            "kernel_id": "aviralsangal12/nexus-gap02a-synthetic-qual",
            "url": "https://www.kaggle.com/code/aviralsangal12/nexus-gap02a-synthetic-qual",
            "is_private": True,
            "historical_versions_preserved": [3, 4, 5],
            "clean_full_batch_versions": runtime_gpu_out["sequential_batched_kaggle_versions"],
        },
        "inputs": {
            "dataset_csv": csv_path.as_posix(),
            "dataset_sha256": dataset_sha,
            "frozen_predictions": frozen_predictions_path.as_posix(),
            "frozen_predictions_sha256": frozen_sha,
            "rubric_version": str(rubric_obj.get("rubric_version", "v1.0.0")),
            "prompt_version": PROMPT_VERSION,
            "rubric_sha256": rubric_sha,
        },
        "judge_independence": check_judge_independence(judges_cfg),
        "totals": {
            "expected_evaluations": 900,
            "recorded_evaluations": len(records),
            "valid_count": valid_total,
            "abstained_count": abstained_total,
            "successful_evaluations": valid_total + abstained_total,
            "failed_evaluations": failed_total,
            "commercial_api_cost_usd": 0.0,
        },
        "batches": batch_tracker.get("batches", {}),
        "retry_reconciliation": retry_recon,
    }
    (output_dir / "execution_manifest.json").write_text(json.dumps(exec_manifest, indent=2) + "\n", encoding="utf-8")

    # Summary Markdown (zero raw ticket text, explicit composition & governance disclosures)
    _write_summary_and_limitations(
        output_dir=output_dir,
        exec_manifest=exec_manifest,
        per_judge_out=per_judge_out,
        agreement_report=agreement_report,
        model_cmp=model_cmp,
        origin_splits=origin_splits,
        runtime_gpu_out=runtime_gpu_out,
        failed_report=failed_report,
        statistical_out=statistical_out,
    )

    chk_targets = [f for f in ARTIFACT_FILENAMES if f != "checksums.sha256"]
    for extra in ("original_failures_preserved.jsonl", "retry_attempts.jsonl", "retry_reconciliation_summary.json"):
        if (output_dir / extra).exists():
            chk_targets.append(extra)
    write_checksums_file(output_dir, chk_targets)
    return exec_manifest


def _write_summary_and_limitations(
    *,
    output_dir: Path,
    exec_manifest: Dict[str, Any],
    per_judge_out: Dict[str, Any],
    agreement_report: Dict[str, Any],
    model_cmp: Dict[str, Any],
    origin_splits: Dict[str, Any],
    runtime_gpu_out: Dict[str, Any],
    failed_report: Dict[str, Any],
    statistical_out: Dict[str, Any],
) -> None:
    tot = exec_manifest["totals"]
    bvers = exec_manifest["kaggle_notebook"]["clean_full_batch_versions"]
    sum_lines = [
        "# NEXUS-SLM GAP-02A — Full 300-Sample AI Evaluation Summary",
        "",
        f"- **Generated At (UTC):** `{exec_manifest['generated_at_utc']}`",
        f"- **Kaggle Private Notebook:** `{exec_manifest['kaggle_notebook']['kernel_id']}` (batch versions `{bvers}`; historical qualification versions `3, 4, 5` preserved)",
        f"- **Dataset:** `evaluation/ai_judge/clean_full_v1/pilot_dataset.csv` (`sha256: {exec_manifest['inputs']['dataset_sha256']}`)",
        "- **Dataset Composition Disclosure:** `98` natural public queries (`PolyAI/banking77`, `CC-BY-4.0`, English-only) + `202` repository-authored curated/synthetic tickets (`Apache-2.0`, EN/HI/HG stress); cohort balance `100` English / `100` Hindi / `100` Hinglish.",
        "- **Governance Status:** `GAP-02 = NOT_COMPLETED (0/300 human pairs)` | `GAP-02A = FULL_300_EXECUTED` | `hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED`",
        f"- **Evaluations Recorded:** `{tot['recorded_evaluations']} / {tot['expected_evaluations']}` (`VALID={tot['valid_count']}`, `ABSTAINED={tot['abstained_count']}`, `FAILED={tot['failed_evaluations']}`, commercial API cost `${tot['commercial_api_cost_usd']:.2f}`)",
        "- **Required Model Attribution:** Built with glm-4 (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license`).",
        "",
        "## Per-Judge Reliability & Performance (Kaggle Tesla T4, 4-bit NF4 FP16)",
        "",
        "| Judge | Model | Version | Valid | Abstained | Failed | Mean Latency (ms) | Peak VRAM (GB) | Cat Acc vs Upstream* |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sess_by_j = {s["judge_id"]: s for s in runtime_gpu_out.get("judge_sessions") or []}
    for jid in ("judge_a", "judge_b", "judge_c"):
        pj = per_judge_out[jid]
        sess = sess_by_j.get(jid) or {}
        pv = ((sess.get("vram_before_unload") or {}).get("peak_allocated_gb"))
        up_cat = ((pj.get("vs_unverified_upstream_reference") or {}).get("category") or {}).get("accuracy")
        sum_lines.append(
            f"| `{jid}` | `{pj['model_id']}` | v{bvers.get(jid)} | {pj['valid_count']} | {pj['abstained_count']} | "
            f"{pj['failed_count']} | {pj.get('mean_latency_ms')} | {pv} | {up_cat} |"
        )

    sum_lines.extend(
        [
            "",
            "*`Upstream` refers to `clean_full_v1` deterministic/curated labels, NOT verified external human gold truth.",
        ]
    )
    if exec_manifest.get("retry_reconciliation"):
        rr = exec_manifest["retry_reconciliation"]
        sum_lines.extend(
            [
                "",
                "## Retry & Accounting Reconciliation (v1 -> v2)",
                "",
                f"- **Original v1 (`900` attempts):** `VALID={rr['v1_unchanged_valid']}`, `ABSTAINED={rr['v1_unchanged_abstained']}`, `FAILED={rr['orig_failures_retried']}`",
                f"- **Targeted Failed-Only Retry (`14` slots, Kaggle v{rr.get('kaggle_retry_version_id')}):** recovered `VALID={rr['recovered_valid']}`, recovered `ABSTAINED={rr['recovered_abstained']}`, remaining `FAILED={rr['still_failed']}`",
                f"- **Final Reconciled v2 (`{rr['final_total']}` slots):** `VALID={rr['final_valid']}`, `ABSTAINED={rr['final_abstained']}` (unchanged `{rr['v1_unchanged_abstained']}` Qwen abstentions + `{rr['recovered_abstained']}` retry abstentions), `FAILED={rr['final_failed']}`",
            ]
        )
    sum_lines.extend(
        [
            "",
            "## Three-Judge Consensus & Inter-Judge Agreement (Strict Complete-Triple Denominators)",
            "",
            "### Vote Completeness Decomposition (Summing to `300` Samples per Task)",
            "",
            "| Task | Complete 3-Judge | One Abstention (2 Valid) | One Failure (2 Valid) | Multiple Missing (<=1 Valid) | Total |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for t in ("category", "priority", "requires_human"):
        vc = agreement_report["tasks"][t]["vote_completeness_breakdown"]
        tot_vc = (
            vc["complete_three_judge_cases"]
            + vc["cases_with_one_abstention"]
            + vc["cases_with_one_failed_response"]
            + vc["cases_with_multiple_missing_responses"]
        )
        sum_lines.append(
            f"| `{t}` | {vc['complete_three_judge_cases']} | {vc['cases_with_one_abstention']} | "
            f"{vc['cases_with_one_failed_response']} | {vc['cases_with_multiple_missing_responses']} | {tot_vc} |"
        )
    sum_lines.extend(
        [
            "",
            "### Complete 3-Judge Outcomes (`n = Complete 3-Judge` ONLY) & Partial 2-Judge Splits Separated",
            "",
            "| Task | Complete n | Unanimous 3/3 | Exact 2/3 Maj | 3-Way Disagree | Partial 2/2 Agree | Partial 2-Judge Split | Insuff | Fleiss' kappa (95% CI) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for t in ("category", "priority", "requires_human"):
        ts = agreement_report["tasks"][t]
        fk_obj = ts.get("fleiss_kappa_complete_triples") or {}
        fk = fk_obj.get("kappa")
        fk_ci = fk_obj.get("bootstrap_ci95") or {}
        fk_str = f"{fk} [{fk_ci.get('ci95_low')}, {fk_ci.get('ci95_high')}]" if fk is not None and fk_ci else f"{fk}"
        sum_lines.append(
            f"| `{t}` | {ts['valid_3judge_samples']} | {ts['unanimous_3of3_count']} | "
            f"{ts['exact_2of3_majority_count']} | {ts['three_way_disagreement_unresolved_count']} | "
            f"{ts['partial_2of2_agree_count']} | {ts['partial_2judge_split_unresolved_count']} | "
            f"{ts['insufficient_valid_judge_samples']} | {fk_str} |"
        )

    sum_lines.extend(
        [
            "",
            "## Finalist Models vs AI Consensus Surrogate (`MODEL_VS_LLM_JUDGE_AGREEMENT`) & Unverified Upstream*",
            "",
            "| Finalist Model | vs AI Maj Cat Acc | vs AI Maj Macro-F1 | vs Upstream Cat Acc (All 300) | Natural Banking77 (n=98) Cat Acc vs Upstream | Curated/Synthetic (n=202) Cat Acc vs Upstream |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    llm_m = model_cmp["vs_llm_judge_majority"]["models"]
    up_m = model_cmp["vs_unverified_upstream_reference_with_provenance_caveats"]["models"]
    nat_up = origin_splits["natural_public_banking77_english_only"]["finalists_vs_unverified_upstream_reference"]
    cur_up = origin_splits["repository_authored_curated_synthetic"]["finalists_vs_unverified_upstream_reference"]
    for mkey in FINALIST_MODELS:
        mc_llm = ((llm_m.get(mkey) or {}).get("tasks") or {}).get("category") or {}
        mc_up = ((up_m.get(mkey) or {}).get("tasks") or {}).get("category") or {}
        n_acc = (nat_up.get(mkey) or {}).get("category", {}).get("accuracy")
        c_acc = (cur_up.get(mkey) or {}).get("category", {}).get("accuracy")
        sum_lines.append(
            f"| `{mkey}` | {mc_llm.get('accuracy')} | {mc_llm.get('macro_f1')} | "
            f"{mc_up.get('accuracy')} | {n_acc} | {c_acc} |"
        )

    sum_lines.extend(
        [
            "",
            "## Paired Statistical Tests (`hing_roberta_cls` vs Alternatives, Category Accuracy)",
            "",
            "| Comparison | vs AI Maj McNemar p | vs Upstream McNemar p |",
            "|---|---:|---:|",
        ]
    )
    for cmp_key, mres in statistical_out["mcnemar_exact_category_vs_llm_majority"].items():
        up_p = statistical_out["mcnemar_exact_category_vs_unverified_upstream"][cmp_key]["exact_p_value"]
        sum_lines.append(f"| `{cmp_key}` | {mres['exact_p_value']} | {up_p} |")

    sum_lines.extend(
        [
            "",
            "## Failed & Unresolved Counts",
            "",
            f"- Failed schema/runtime evaluations: `{failed_report['counts']['failed_evaluations']}`",
            f"- Judge abstentions: `{failed_report['counts']['abstained_evaluations']}`",
            f"- Non-unanimous / partial samples in `disagreements.csv`: `{failed_report['counts']['total_disagreement_samples']}`",
            f"- Unresolved disagreements (3-way complete triples + 2-judge 1-1 splits, excl. <=1-vote insufficient): `{failed_report['counts']['unresolved_disagreement_samples']}`",
        ]
    )
    (output_dir / "evaluation_summary.md").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    lim_lines = [
        "# NEXUS-SLM GAP-02A — Methodological Limitations & Governance Constraints",
        "",
        "1. **No External Human Ground Truth (`GAP-02 = NOT_COMPLETED`):** `0 / 300` paired external human annotations exist. Three-judge LLM consensus is an automated surrogate baseline and MUST NOT be reported as human inter-annotator agreement or gold accuracy.",
        "2. **Candidate Promotion Status:** `hing_roberta_cls` remains `EXPERIMENTAL_NOT_PROMOTED`; gates `G1–G8` are unchanged and unmet pending human evaluation and multilingual benchmark improvements.",
        "3. **Dataset Provenance Split Disclosure:** `clean_full_v1` combines `98` real public queries from `PolyAI/banking77` (`CC-BY-4.0`, English only) with `202` repository-authored curated/synthetic tickets (`Apache-2.0`, EN/HI/HG stress tests). Aggregate metrics blend real English queries with synthetic multilingual stress cases; inspect `by_origin_split` before generalizing.",
        "4. **LLM Judge Limitations (Quantized 4-bit T4 Inference & Shared Runtime):** All three judges (`Qwen2.5-7B-Instruct`, `AFM-4.5B`, `GLM-4-9B-Chat-HF`) ran quantized (`4bit_nf4`, `float16`) sequentially on a single Kaggle Tesla T4 GPU under one blind prompt rubric. Shared instruction-following bias, abstention behavior, or schema validation failures reduce effective complete-triple sample sizes.",
        "5. **Upstream Reference Caveat:** Comparisons against `clean_full_v1` `ground_truth_*` reflect upstream V5 deterministic/curated taxonomy mappings rather than independent blind clinical/support adjudication.",
        "6. **Model License Terms:** `zai-org/glm-4-9b-chat-hf` is governed by `glm-4-9b-license` (academic/non-commercial research permitted; commercial deployment requires upstream registration). Required attribution: **Built with glm-4**.",
    ]
    (output_dir / "limitations.md").write_text("\n".join(lim_lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile full_300 artifacts from judge_predictions.jsonl")
    parser.add_argument("--output-dir", default="evaluation/ai_judge/full_300_v2")
    parser.add_argument("--batches-source-dir", default="evaluation/ai_judge/full_300_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = compile_full_300_artifacts(
        output_dir=Path(args.output_dir),
        batches_source_dir=Path(args.batches_source_dir) if args.batches_source_dir else None,
        seed=args.seed,
    )
    print(json.dumps(manifest["totals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
