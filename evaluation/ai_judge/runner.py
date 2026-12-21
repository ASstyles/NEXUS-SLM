"""Checkpointed sequential runner, resume manager, GPU memory lifecycle, and SHA-256 checksums."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evaluation.ai_judge.adapters import (
    KAGGLE_HF_PROVIDERS,
    BaseJudgeAdapter,
    build_blind_outbound_payload,
    build_judge_adapter,
    check_judge_independence,
    is_external_processing_approved,
    load_judge_configs,
)
from evaluation.ai_judge.kaggle_backend import probe_kaggle_gpu_environment
from evaluation.ai_judge.metrics import (
    compare_four_finalists,
    compute_judge_agreement,
    extract_failed_and_unresolved,
)
from evaluation.ai_judge.rubric import DEFAULT_RUBRIC_PATH, PROMPT_VERSION, compute_rubric_sha256, load_rubric


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums_file(output_dir: Path, filenames: List[str], checksum_name: str = "checksums.sha256") -> Path:
    """Compute reproducible SHA-256 digests for all existing GAP-02A artifacts inside output_dir."""
    lines: List[str] = []
    for fname in sorted(set(filenames)):
        fpath = output_dir / fname
        if fpath.exists() and fpath.is_file():
            lines.append(f"{_sha256_file(fpath)}  {fname}")
    out = output_dir / checksum_name
    out.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return out


def _stratified_subset(rows: List[Dict[str, str]], max_samples: int) -> List[Dict[str, str]]:
    """Select balanced subset across english, hindi, and hinglish cohorts deterministically."""
    if max_samples <= 0 or max_samples >= len(rows):
        return list(rows)
    by_cohort: Dict[str, List[Dict[str, str]]] = {"english": [], "hindi": [], "hinglish": []}
    for r in rows:
        c = (r.get("cohort") or "").strip().lower()
        by_cohort.setdefault(c, []).append(r)
    selected: List[Dict[str, str]] = []
    idx = 0
    while len(selected) < max_samples:
        progressed = False
        for cname in ("english", "hindi", "hinglish"):
            bucket = by_cohort.get(cname) or []
            if idx < len(bucket) and len(selected) < max_samples:
                selected.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return selected


def _extract_upstream_reference(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    """Extract non-independent upstream V5 ground_truth_* columns strictly for provenance-caveated comparison."""
    out: Dict[str, Dict[str, str]] = {}
    for r in rows:
        sid = str(r.get("sample_id") or "").strip()
        cat = str(r.get("ground_truth_category") or "").strip()
        prio = str(r.get("ground_truth_priority") or "").strip().lower()
        rh_raw = str(r.get("ground_truth_requires_human") or "").strip().lower()
        if not sid or not cat or not prio or rh_raw not in {"true", "false"}:
            continue
        out[sid] = {
            "category": cat,
            "priority": prio,
            "requires_human": rh_raw,
        }
    return out


def _build_markdown_report(
    *,
    manifest: Dict[str, Any],
    agreement_report: Dict[str, Any],
    model_comparison: Dict[str, Any],
    runtime_report: Dict[str, Any],
    failed_report: Dict[str, Any],
) -> str:
    em = manifest["execution_metrics"]
    lines = [
        "# NEXUS-SLM GAP-02A Multi-Judge AI Evaluation Summary",
        "",
        f"- **Run Status:** `{manifest['run_status']}`",
        f"- **Backend Mode:** `{manifest['backend_mode']}`",
        f"- **Human Evaluation Track:** `{manifest['original_human_track_status']}` (AI judges do not count as human reviewers)",
        f"- **Primary Candidate Governance:** `{manifest['primary_candidate_status']}`",
        f"- **Selected Samples:** `{manifest['selected_sample_count']}` / `{manifest['dataset_total_rows']}`",
        f"- **Evaluations This Run / Persisted:** `{em['logical_evaluations_this_run']}` / `{em['total_persisted_records']}`",
        f"- **Successful (VALID + ABSTAINED) / Failed:** `{em['successful_evaluations']}` / `{em['invalid_or_error_responses']}`",
        f"- **Commercial API Spend (USD):** `${em['actual_cost_usd']:.4f}`",
        "",
        "## Per-Judge Summary",
        "",
        "| Judge | Valid | Abstained | Failed | Mean Latency (ms) | Input Tok | Output Tok |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for jid, stats in (agreement_report.get("per_judge_summary") or {}).items():
        lines.append(
            f"| `{jid}` | {stats.get('valid_count', 0)} | {stats.get('abstained_count', 0)} | "
            f"{(stats.get('invalid_schema_count', 0) + stats.get('runtime_or_api_error_count', 0))} | "
            f"{stats.get('mean_latency_ms') or 'N/A'} | {stats.get('total_input_tokens', 0)} | {stats.get('total_output_tokens', 0)} |"
        )

    lines.extend(["", "## Three-Judge Agreement", ""])
    tasks = agreement_report.get("tasks") or {}
    if tasks:
        lines.append("| Task | Unanimous 3/3 | Majority 2/3 | Unresolved 3-Way | Fleiss' kappa |")
        lines.append("|---|---:|---:|---:|---:|")
        for tname in ("category", "priority", "requires_human"):
            t = tasks.get(tname) or {}
            fk = (t.get("fleiss_kappa_complete_triples") or {}).get("kappa")
            lines.append(
                f"| `{tname}` | {t.get('unanimous_3of3_count', 0)} | {t.get('exact_2of3_majority_count', 0)} | "
                f"{t.get('three_way_disagreement_unresolved_count', 0)} | {fk if fk is not None else 'null'} |"
            )
    else:
        lines.append("_No judge evaluations recorded yet._")

    lines.extend(["", "## Model-vs-LLM Consensus (`MODEL_VS_LLM_JUDGE_AGREEMENT`)", ""])
    llm_cmp = (model_comparison.get("vs_llm_judge_majority") or {}).get("models") or {}
    lines.append("| Finalist Model | Status | Category Acc | Category Macro-F1 | Priority Acc | Escalation Acc |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for mkey, mval in llm_cmp.items():
        mtasks = mval.get("tasks") or {}
        cat_t = mtasks.get("category") or {}
        prio_t = mtasks.get("priority") or {}
        esc_t = mtasks.get("requires_human") or {}
        lines.append(
            f"| `{mkey}` | `{mval.get('status')}` | {cat_t.get('accuracy', 'N/A')} | "
            f"{cat_t.get('macro_f1', 'N/A')} | {prio_t.get('accuracy', 'N/A')} | {esc_t.get('accuracy', 'N/A')} |"
        )

    lines.extend(
        [
            "",
            "## Reference Provenance, Governance & Attribution",
            "",
            f"- `vs_verified_original_reference`: `{model_comparison['vs_verified_original_reference']['status']}` (`0/300` GAP-02 human gold labels).",
            f"- `failed_evaluations`: `{failed_report['counts']['failed_evaluations']}`, `unresolved_disagreement_samples`: `{failed_report['counts']['unresolved_disagreement_samples']}`.",
            f"- `total_run_wall_time_s`: `{runtime_report.get('total_run_wall_time_s', 0.0)}`",
            "- **License Attribution (Judge C):** Built with glm-4 (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license` — academic research permitted; commercial use requires registration).",
        ]
    )
    return "\n".join(lines) + "\n"


class MultiJudgeEvaluator:
    """Sequential, checkpointed, fail-closed multi-judge AI evaluation orchestrator."""

    def __init__(
        self,
        *,
        csv_path: Path | str = Path("evaluation/annotation_dataset_template.csv"),
        frozen_predictions_path: Path | str = Path("evidence/human_evaluation/gap02/frozen_model_predictions.json"),
        config_path: Path | str = Path("evaluation/ai_judge/judge_config.example.yaml"),
        rubric_path: Path | str = DEFAULT_RUBRIC_PATH,
        output_dir: Path | str = Path("evaluation/ai_judge"),
        adapters: Optional[List[BaseJudgeAdapter]] = None,
        is_test_fixture: bool = False,
        expected_dataset_sha256: Optional[str] = None,
        seed: int = 42,
    ):
        self.csv_path = Path(csv_path)
        self.frozen_predictions_path = Path(frozen_predictions_path)
        self.config_path = Path(config_path)
        self.rubric_path = Path(rubric_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.is_test_fixture = bool(is_test_fixture)
        self.expected_dataset_sha256 = expected_dataset_sha256
        self.seed = int(seed)

        self.rubric = load_rubric(self.rubric_path)
        self.rubric_sha256 = compute_rubric_sha256(self.rubric_path)

        if adapters is not None:
            self.adapters: List[BaseJudgeAdapter] = list(adapters)
            self.configs = [a.config for a in self.adapters]
            self.exec_controls: Dict[str, Any] = {}
        else:
            self.configs, self.exec_controls = load_judge_configs(self.config_path)
            max_ret = int(self.exec_controls.get("max_retries_per_request", 2))
            timeout_s = float(self.exec_controls.get("timeout_seconds", 30.0))
            self.adapters = [
                build_judge_adapter(
                    cfg,
                    rubric_path=self.rubric_path,
                    timeout_seconds=timeout_s,
                    max_retries=max_ret,
                    seed=self.seed,
                )
                for cfg in self.configs
            ]

    def _load_dataset(self) -> List[Dict[str, str]]:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Missing 300-sample evaluation CSV: {self.csv_path}")
        if self.expected_dataset_sha256:
            actual = _sha256_file(self.csv_path).lower()
            expected = self.expected_dataset_sha256.strip().lower()
            if actual != expected:
                raise ValueError(f"Dataset SHA-256 mismatch: expected {expected}, got {actual}.")
        with self.csv_path.open("r", encoding="utf-8", newline="") as f:
            return [dict(r) for r in csv.DictReader(f)]

    def _load_frozen_models(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        if not self.frozen_predictions_path.exists():
            return {}
        data = json.loads(self.frozen_predictions_path.read_text(encoding="utf-8"))
        out: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for mkey, md in (data.get("models") or {}).items():
            out[str(mkey)] = dict(md.get("predictions_by_sample_id") or {})
        return out

    def _load_existing_checkpoint(self, preds_path: Path) -> Tuple[List[Dict[str, Any]], set[Tuple[str, str]], float]:
        records: List[Dict[str, Any]] = []
        done_pairs: set[Tuple[str, str]] = set()
        spent = 0.0
        if not preds_path.exists():
            return records, done_pairs, spent
        for raw in preds_path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            obj = json.loads(s)
            records.append(obj)
            done_pairs.add((str(obj["sample_id"]), str(obj["judge_id"])))
            if obj.get("estimated_cost_usd") is not None:
                spent += float(obj["estimated_cost_usd"])
        return records, done_pairs, spent

    def _uses_sequential_model_loading(self) -> bool:
        if "sequential_model_loading" in self.exec_controls:
            return bool(self.exec_controls["sequential_model_loading"])
        return any(cfg.provider in KAGGLE_HF_PROVIDERS for cfg in self.configs)

    def run(
        self,
        *,
        dry_run: bool = True,
        pilot: bool = False,
        max_samples: Optional[int] = None,
        max_requests: Optional[int] = None,
        max_cost_usd: Optional[float] = None,
        verified_reference_by_id: Optional[Dict[str, Dict[str, str]]] = None,
        provenance_verified: bool = False,
        seed: int = 42,
        include_upstream_reference_comparison: bool = True,
        judge_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Run blind three-judge evaluation (or fail-closed dry-run validation without inference)."""
        t_run_start = time.perf_counter()
        all_rows = self._load_dataset()
        target_max_samples = max_samples if max_samples is not None else (20 if pilot else len(all_rows))
        selected_rows = _stratified_subset(all_rows, int(target_max_samples))
        sample_cohorts = {r["sample_id"]: (r.get("cohort") or "").strip().lower() for r in all_rows}

        req_limit = max_requests if max_requests is not None else int(self.exec_controls.get("max_requests", 900))
        cost_limit = max_cost_usd if max_cost_usd is not None else float(self.exec_controls.get("max_cost_usd", 15.0))

        preds_path = self.output_dir / "judge_predictions.jsonl"
        existing_records, done_pairs, spent_usd = self._load_existing_checkpoint(preds_path)

        ext_approved = is_external_processing_approved()
        adapter_statuses = [a.get_status() for a in self.adapters]
        any_missing_creds = any(not a.is_configured() for a in self.adapters)
        independence_info = check_judge_independence(self.configs)
        is_kaggle_mode = any(cfg.provider in KAGGLE_HF_PROVIDERS for cfg in self.configs)
        gpu_probe = probe_kaggle_gpu_environment()

        api_requests_this_run = 0
        logical_evaluations_this_run = 0
        new_records_written = 0
        stop_reason: Optional[str] = None
        prompt_sample_hashes: List[str] = []
        runtime_sessions: List[Dict[str, Any]] = []

        # Validate PII redaction & blind prompts deterministically across selected rows (local-only)
        total_pii_triggers = 0
        payload_by_sid: Dict[str, Dict[str, Any]] = {}
        for row in selected_rows:
            sid = row["sample_id"]
            payload = build_blind_outbound_payload(
                sample_id=sid,
                raw_ticket_text=row["anonymized_ticket"],
                cohort=row.get("cohort"),
                rubric=self.rubric,
                source_row=row,
            )
            payload_by_sid[sid] = payload
            total_pii_triggers += sum(payload["redaction_counts"].values())
            prompt_sample_hashes.append(hashlib.sha256(payload["prompt"].encode("utf-8")).hexdigest()[:16])

        if dry_run:
            if not ext_approved:
                run_status = "BLOCKED_EXTERNAL_AUTHORIZATION"
            elif any_missing_creds:
                run_status = "BLOCKED_RUNTIME_GPU_CONFIGURATION" if is_kaggle_mode else "BLOCKED_PROVIDER_CONFIGURATION"
            else:
                run_status = "DRY_RUN_VALIDATED_READY"
            if not preds_path.exists():
                preds_path.write_text("", encoding="utf-8")
        elif not ext_approved:
            run_status = "BLOCKED_EXTERNAL_AUTHORIZATION"
            stop_reason = "NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED is not 'true'."
            if not preds_path.exists():
                preds_path.write_text("", encoding="utf-8")
        elif any_missing_creds:
            run_status = "BLOCKED_RUNTIME_GPU_CONFIGURATION" if is_kaggle_mode else "BLOCKED_PROVIDER_CONFIGURATION"
            stop_reason = (
                "Kaggle GPU / Hugging Face runtime requirements unmet."
                if is_kaggle_mode
                else "Missing external AI provider API credentials."
            )
            if not preds_path.exists():
                preds_path.write_text("", encoding="utf-8")
        else:
            sequential_models = self._uses_sequential_model_loading()
            target_judge_set = {str(j).strip() for j in judge_ids if str(j).strip()} if judge_ids else None
            run_adapters = (
                [a for a in self.adapters if a.config.judge_id in target_judge_set]
                if target_judge_set is not None
                else list(self.adapters)
            )
            with preds_path.open("a", encoding="utf-8") as pf:
                if sequential_models:
                    for adapter in run_adapters:
                        pending_rows = [
                            row
                            for row in selected_rows
                            if (row["sample_id"], adapter.config.judge_id) not in done_pairs
                        ]
                        if not pending_rows:
                            runtime_sessions.append(
                                {
                                    "judge_id": adapter.config.judge_id,
                                    "model_id": adapter.config.model_id,
                                    "skipped_already_checkpointed": True,
                                    "samples_evaluated": 0,
                                }
                            )
                            continue
                        if api_requests_this_run >= req_limit:
                            stop_reason = f"Reached max_requests cap ({req_limit})."
                            break
                        if cost_limit > 0 and spent_usd >= cost_limit:
                            stop_reason = f"Reached max_cost_usd ceiling (${cost_limit:.4f})."
                            break

                        adapter.open_session()
                        try:
                            for row in pending_rows:
                                sid = row["sample_id"]
                                cohort = (row.get("cohort") or "").strip().lower()
                                pair_key = (sid, adapter.config.judge_id)
                                if api_requests_this_run >= req_limit:
                                    stop_reason = f"Reached max_requests cap ({req_limit})."
                                    break
                                if cost_limit > 0 and spent_usd >= cost_limit:
                                    stop_reason = f"Reached max_cost_usd ceiling (${cost_limit:.4f})."
                                    break

                                res = adapter.evaluate_sample(
                                    sample_id=sid,
                                    cohort=cohort,
                                    outbound_payload=payload_by_sid[sid],
                                    is_test_fixture=self.is_test_fixture,
                                )
                                api_requests_this_run += int(res.attempts)
                                logical_evaluations_this_run += 1
                                if res.estimated_cost_usd is not None:
                                    spent_usd += float(res.estimated_cost_usd)
                                rec_dict = res.to_dict()
                                pf.write(json.dumps(rec_dict, ensure_ascii=False) + "\n")
                                pf.flush()
                                existing_records.append(rec_dict)
                                done_pairs.add(pair_key)
                                new_records_written += 1
                        finally:
                            session_info = adapter.close_session()
                            if session_info is not None:
                                runtime_sessions.append(session_info)
                        if stop_reason is not None:
                            break
                else:
                    for row in selected_rows:
                        sid = row["sample_id"]
                        cohort = (row.get("cohort") or "").strip().lower()
                        payload = payload_by_sid[sid]
                        for adapter in run_adapters:
                            pair_key = (sid, adapter.config.judge_id)
                            if pair_key in done_pairs:
                                continue
                            if api_requests_this_run >= req_limit:
                                stop_reason = f"Reached max_requests cap ({req_limit})."
                                break
                            if cost_limit > 0 and spent_usd >= cost_limit:
                                stop_reason = f"Reached max_cost_usd ceiling (${cost_limit:.4f})."
                                break

                            res = adapter.evaluate_sample(
                                sample_id=sid,
                                cohort=cohort,
                                outbound_payload=payload,
                                is_test_fixture=self.is_test_fixture,
                            )
                            api_requests_this_run += int(res.attempts)
                            logical_evaluations_this_run += 1
                            if res.estimated_cost_usd is not None:
                                spent_usd += float(res.estimated_cost_usd)
                            rec_dict = res.to_dict()
                            pf.write(json.dumps(rec_dict, ensure_ascii=False) + "\n")
                            pf.flush()
                            existing_records.append(rec_dict)
                            done_pairs.add(pair_key)
                            new_records_written += 1
                        if stop_reason is not None:
                            break

            completed_all_selected = all(
                (r["sample_id"], a.config.judge_id) in done_pairs for r in selected_rows for a in self.adapters
            )
            if stop_reason is not None or not completed_all_selected:
                run_status = "PARTIAL_CHECKPOINTED_STOPPED"
            elif len(selected_rows) == len(all_rows):
                run_status = "FULL_EVALUATION_COMPLETE"
            elif pilot or len(selected_rows) <= 20:
                run_status = "PILOT_COMPLETE"
            else:
                run_status = "PARTIAL_EVALUATION_COMPLETE"

        judge_ids_tuple = (
            self.configs[0].judge_id if len(self.configs) > 0 else "judge_a",
            self.configs[1].judge_id if len(self.configs) > 1 else "judge_b",
            self.configs[2].judge_id if len(self.configs) > 2 else "judge_c",
        )
        agreement_report, disagreement_rows, majority_by_id = compute_judge_agreement(
            existing_records,
            judge_ids=judge_ids_tuple,
            sample_cohorts=sample_cohorts,
            verified_reference_ids=set(verified_reference_by_id.keys())
            if (provenance_verified and verified_reference_by_id)
            else set(),
            seed=seed,
        )

        # Write disagreements CSV cleanly (zero ticket text)
        dis_path = self.output_dir / "disagreements.csv"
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
        with dis_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=dis_cols)
            w.writeheader()
            w.writerows(disagreement_rows)

        upstream_ref = _extract_upstream_reference(selected_rows) if include_upstream_reference_comparison else None
        frozen_models = self._load_frozen_models()
        model_cmp = compare_four_finalists(
            frozen_models_predictions=frozen_models,
            llm_majority_by_id=majority_by_id,
            verified_reference_by_id=verified_reference_by_id or {},
            provenance_verified=provenance_verified,
            sample_cohorts=sample_cohorts,
            primary_model="hing_roberta_cls",
            seed=seed,
            upstream_reference_by_id=upstream_ref,
        )

        failed_report = extract_failed_and_unresolved(existing_records, disagreement_rows)
        total_wall_s = round(time.perf_counter() - t_run_start, 4)
        peak_vram_gb = max(
            (
                float((s.get("vram_before_unload") or {}).get("peak_allocated_gb") or 0.0)
                for s in runtime_sessions
            ),
            default=0.0,
        )
        runtime_report = {
            "schema_version": "gap02a_runtime_gpu_report_v1",
            "generated_at_utc": _utc_now_iso(),
            "backend_mode": "kaggle_open_weight_hf" if is_kaggle_mode else "http_provider_api",
            "sequential_model_loading": self._uses_sequential_model_loading(),
            "total_run_wall_time_s": total_wall_s,
            "peak_allocated_vram_gb_across_sessions": round(peak_vram_gb, 3),
            "environment_probe": gpu_probe,
            "judge_sessions": runtime_sessions,
        }

        (self.output_dir / "agreement_report.json").write_text(
            json.dumps(agreement_report, indent=2) + "\n", encoding="utf-8"
        )
        (self.output_dir / "model_comparison.json").write_text(
            json.dumps(model_cmp, indent=2) + "\n", encoding="utf-8"
        )
        (self.output_dir / "failed_and_unresolved.json").write_text(
            json.dumps(failed_report, indent=2) + "\n", encoding="utf-8"
        )
        (self.output_dir / "runtime_gpu_report.json").write_text(
            json.dumps(runtime_report, indent=2) + "\n", encoding="utf-8"
        )

        status_counts = Counter(str(r.get("validation_status")) for r in existing_records)
        manifest = {
            "schema_version": "gap02a_run_manifest_v1",
            "track_id": "GAP-02A — AUTOMATED MULTI-JUDGE AI EVALUATION",
            "original_human_track_status": "GAP-02: NOT_COMPLETED (0/300)",
            "primary_candidate_status": "hing_roberta_cls: EXPERIMENTAL_NOT_PROMOTED",
            "backend_mode": "kaggle_open_weight_hf" if is_kaggle_mode else "http_provider_api",
            "run_status": run_status,
            "generated_at_utc": _utc_now_iso(),
            "dry_run": dry_run,
            "seed": int(seed),
            "external_processing_approved": ext_approved,
            "dataset_csv_path": str(self.csv_path.as_posix()),
            "dataset_csv_sha256": _sha256_file(self.csv_path),
            "dataset_total_rows": len(all_rows),
            "selected_sample_count": len(selected_rows),
            "selected_sample_ids_sha256": hashlib.sha256(
                "\n".join(r["sample_id"] for r in selected_rows).encode("utf-8")
            ).hexdigest(),
            "rubric_path": str(self.rubric_path.as_posix()),
            "rubric_version": str(self.rubric.get("rubric_version", "v1.0.0")),
            "prompt_version": PROMPT_VERSION,
            "rubric_sha256": self.rubric_sha256,
            "prompt_hashes_sample": prompt_sample_hashes[:5],
            "pii_redaction_triggers_during_build": total_pii_triggers,
            "judge_independence": independence_info,
            "judges": adapter_statuses,
            "runtime_gpu_summary": {
                "cuda_available": gpu_probe["cuda_available"],
                "device_count": gpu_probe["device_count"],
                "device_names": [d["name"] for d in gpu_probe["devices"]],
                "recommended_precision": gpu_probe["recommended_precision"],
                "total_run_wall_time_s": total_wall_s,
                "peak_allocated_vram_gb": round(peak_vram_gb, 3),
                "session_revisions": [
                    {
                        "judge_id": s.get("judge_id"),
                        "model_id": s.get("model_id"),
                        "model_revision_resolved": s.get("model_revision_resolved"),
                        "tokenizer_revision_resolved": s.get("tokenizer_revision_resolved"),
                        "quantization": s.get("quantization"),
                    }
                    for s in runtime_sessions
                    if not s.get("skipped_already_checkpointed")
                ],
            },
            "execution_metrics": {
                "api_requests_this_run": api_requests_this_run,
                "logical_evaluations_this_run": logical_evaluations_this_run,
                "new_records_written": new_records_written,
                "total_persisted_records": len(existing_records),
                "successful_evaluations": int(status_counts.get("VALID", 0)) + int(status_counts.get("ABSTAINED", 0)),
                "invalid_or_error_responses": (
                    int(status_counts.get("INVALID_SCHEMA", 0))
                    + int(status_counts.get("API_ERROR", 0))
                    + int(status_counts.get("RUNTIME_ERROR", 0))
                ),
                "actual_cost_usd": round(spent_usd, 6),
                "max_requests_limit": req_limit,
                "max_cost_usd_limit": cost_limit,
                "stop_reason": stop_reason,
            },
            "reference_provenance": {
                "verified_external_human_labels": 0 if not provenance_verified else len(verified_reference_by_id or {}),
                "provenance_verified": provenance_verified,
            },
        }
        (self.output_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        (self.output_dir / "evaluation_summary.md").write_text(
            _build_markdown_report(
                manifest=manifest,
                agreement_report=agreement_report,
                model_comparison=model_cmp,
                runtime_report=runtime_report,
                failed_report=failed_report,
            ),
            encoding="utf-8",
        )
        return {
            "manifest": manifest,
            "agreement_report": agreement_report,
            "model_comparison": model_cmp,
            "runtime_gpu_report": runtime_report,
            "failed_and_unresolved": failed_report,
        }
