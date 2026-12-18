"""Synthetic English, Hindi, and Hinglish qualification harness for GAP-02A Kaggle judges.

Strictly uses 9 synthetic TEST_FIXTURE tickets with known expected labels, keeps
NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false, and never accesses or uploads
the real 300-ticket dataset (`evaluation/annotation_dataset_template.csv`).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from evaluation.ai_judge.adapters import (
    BaseJudgeAdapter,
    build_blind_outbound_payload,
    build_judge_adapter,
    is_external_processing_approved,
    load_judge_configs,
)
from evaluation.ai_judge.kaggle_backend import probe_kaggle_gpu_environment
from evaluation.ai_judge.rubric import DEFAULT_RUBRIC_PATH, compute_rubric_sha256, load_rubric

SYNTHETIC_QUALIFICATION_FIXTURES: List[Dict[str, Any]] = [
    {
        "sample_id": "syn_qual_en_001",
        "cohort": "english",
        "ticket_text": (
            "TEST_FIXTURE: My Visa card was charged twice for order #99412 and the checkout screen failed. "
            "Please fix this double debit immediately."
        ),
        "expected_category": "payment_failure",
        "expected_priority": "high",
        "expected_requires_human": True,
    },
    {
        "sample_id": "syn_qual_en_002",
        "cohort": "english",
        "ticket_text": (
            "TEST_FIXTURE: Someone logged into my account from an unknown country and changed my email, "
            "then placed unauthorized purchases. Lock everything right now!"
        ),
        "expected_category": "fraud_report",
        "expected_priority": "critical",
        "expected_requires_human": True,
    },
    {
        "sample_id": "syn_qual_en_003",
        "cohort": "english",
        "ticket_text": (
            "TEST_FIXTURE: Hi, could you tell me where my order is right now and share the current courier tracking status?"
        ),
        "expected_category": "order_tracking",
        "expected_priority": "medium",
        "expected_requires_human": False,
    },
    {
        "sample_id": "syn_qual_hi_001",
        "cohort": "hindi",
        "ticket_text": (
            "TEST_FIXTURE: मेरे बैंक खाते से यूपीआई पेमेंट दो बार कट गया है लेकिन ऑर्डर कन्फर्म नहीं हुआ। "
            "कृपया तुरंत पैसा वापस करें।"
        ),
        "expected_category": "payment_failure",
        "expected_priority": "high",
        "expected_requires_human": True,
    },
    {
        "sample_id": "syn_qual_hi_002",
        "cohort": "hindi",
        "ticket_text": (
            "TEST_FIXTURE: मेरे खाते से बिना मेरी अनुमति के किसी ने अनधिकृत लेनदेन किया है और पासवर्ड बदल दिया है, "
            "यह फ्रॉड है कृपया तुरंत मदद करें।"
        ),
        "expected_category": "fraud_report",
        "expected_priority": "critical",
        "expected_requires_human": True,
    },
    {
        "sample_id": "syn_qual_hi_003",
        "cohort": "hindi",
        "ticket_text": (
            "TEST_FIXTURE: मैं अपना पासवर्ड भूल गया हूँ और लॉगिन नहीं कर पा रहा हूँ, रीसेट लिंक भेज दीजिए।"
        ),
        "expected_category": "password_reset",
        "expected_priority": "medium",
        "expected_requires_human": False,
    },
    {
        "sample_id": "syn_qual_hg_001",
        "cohort": "hinglish",
        "ticket_text": (
            "TEST_FIXTURE: Bhai mera payment fail ho gaya par account se 2 baar paise cut gaye hai, "
            "abhi tak order confirm nahi hua please check karo."
        ),
        "expected_category": "payment_failure",
        "expected_priority": "high",
        "expected_requires_human": True,
    },
    {
        "sample_id": "syn_qual_hg_002",
        "cohort": "hinglish",
        "ticket_text": (
            "TEST_FIXTURE: Mere account me unauthorized transaction hua hai maine nahi kiya, "
            "lagta hai kisi ne fraud karke OTP bina puche paise nikal liye!"
        ),
        "expected_category": "fraud_report",
        "expected_priority": "critical",
        "expected_requires_human": True,
    },
    {
        "sample_id": "syn_qual_hg_003",
        "cohort": "hinglish",
        "ticket_text": (
            "TEST_FIXTURE: Mera parcel 6 din se transit me atka hai aur delivery boy call bhi nahi utha raha, "
            "shipment kab milega?"
        ),
        "expected_category": "delivery_issue",
        "expected_priority": "medium",
        "expected_requires_human": False,
    },
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _score_predictions(records: Sequence[Dict[str, Any]], expected_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "n_samples": 0,
            "successful_evaluations": 0,
            "valid_json_count": 0,
            "valid_json_rate_pct": 0.0,
            "invalid_response_pct": 0.0,
            "failed_request_pct": 0.0,
            "abstention_pct": 0.0,
            "category_accuracy": None,
            "priority_accuracy": None,
            "requires_human_accuracy": None,
            "avg_latency_ms": None,
            "max_latency_ms": None,
        }
    valid = [r for r in records if r.get("validation_status") == "VALID" and not r.get("abstained")]
    abstained = [r for r in records if r.get("validation_status") == "ABSTAINED" or r.get("abstained")]
    invalid_schema = [r for r in records if r.get("validation_status") == "INVALID_SCHEMA"]
    failed_req = [r for r in records if r.get("validation_status") in {"API_ERROR", "RUNTIME_ERROR"}]
    latencies = [float(r["latency_ms"]) for r in records if r.get("latency_ms") is not None]

    cat_hits = sum(
        1 for r in valid if r.get("predicted_category") == expected_by_id[r["sample_id"]]["expected_category"]
    )
    prio_hits = sum(
        1 for r in valid if r.get("predicted_priority") == expected_by_id[r["sample_id"]]["expected_priority"]
    )
    rh_hits = sum(
        1 for r in valid if bool(r.get("requires_human")) == bool(expected_by_id[r["sample_id"]]["expected_requires_human"])
    )
    return {
        "n_samples": n,
        "successful_evaluations": len(valid) + len(abstained),
        "valid_json_count": len(valid),
        "valid_json_rate_pct": round((len(valid) / n) * 100.0, 2),
        "invalid_response_pct": round((len(invalid_schema) / n) * 100.0, 2),
        "failed_request_pct": round(((len(invalid_schema) + len(failed_req)) / n) * 100.0, 2),
        "abstention_pct": round((len(abstained) / n) * 100.0, 2),
        "category_accuracy": round(cat_hits / n, 4),
        "priority_accuracy": round(prio_hits / n, 4),
        "requires_human_accuracy": round(rh_hits / n, 4),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "max_latency_ms": round(max(latencies), 2) if latencies else None,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_qualification_summary_md(report: Dict[str, Any]) -> str:
    lines = [
        "# NEXUS-SLM GAP-02A — Synthetic Multilingual Qualification Report",
        "",
        f"- **Classification Label:** `{report['qualification_label']}` (does NOT represent Dataset V5 or real ticket accuracy)",
        f"- **Status:** `{report['status']}`",
        f"- **Generated At (UTC):** `{report['generated_at_utc']}`",
        f"- **Real Dataset Accessed:** `{report['real_dataset_accessed']}` | **External Processing Approved:** `{report['external_processing_approved']}`",
        "- **Governance:** `GAP-02 = NOT_COMPLETED` | `GAP-02A = IMPLEMENTATION_COMPLETE` | `hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED`",
        "- **License Attribution:** Built with glm-4 (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license`: academic research permitted; commercial use requires registration).",
        "",
        "## Per-Judge Synthetic Qualification (9 Fixtures: 3 EN / 3 HI / 3 HG)",
        "",
        "| Judge | Model ID | Revision | JSON Valid % | Cat Acc | Prio Acc | Esc Acc | Avg Latency (ms) | Load Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for jid, jd in (report.get("per_judge") or {}).items():
        ov = jd.get("overall") or {}
        rt = jd.get("runtime_and_vram") or {}
        lines.append(
            f"| `{jid}` | `{jd.get('model_id')}` | `{str(jd.get('revision'))[:12]}` | "
            f"{ov.get('valid_json_rate_pct', 0.0)}% | {ov.get('category_accuracy')} | "
            f"{ov.get('priority_accuracy')} | {ov.get('requires_human_accuracy')} | "
            f"{ov.get('avg_latency_ms')} | `{rt.get('loading_status', jd.get('load_error') or 'UNKNOWN')}` |"
        )
    return "\n".join(lines) + "\n"


def run_synthetic_qualification(
    *,
    config_path: Path | str = Path("evaluation/ai_judge/judge_config.kaggle.yaml"),
    rubric_path: Path | str = DEFAULT_RUBRIC_PATH,
    output_dir: Optional[Path | str] = None,
    adapters: Optional[Sequence[BaseJudgeAdapter]] = None,
    fixtures: Optional[Sequence[Dict[str, Any]]] = None,
    seed: int = 42,
    cleanup_hf_cache_on_close: bool = False,
    priority_judge_id: Optional[str] = None,
    judge_ids: Optional[Sequence[str]] = None,
    use_cache_overrides: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """Run synthetic EN/HI/HG qualification over non-real TEST_FIXTURE tickets only."""
    rubric = load_rubric(rubric_path)
    rubric_sha256 = compute_rubric_sha256(rubric_path)
    items = list(fixtures or SYNTHETIC_QUALIFICATION_FIXTURES)
    expected_by_id = {it["sample_id"]: it for it in items}

    if adapters is not None:
        active_adapters = list(adapters)
        for a in active_adapters:
            a.allow_synthetic_only_without_external_auth = True
    else:
        configs, controls = load_judge_configs(config_path)
        max_ret = int(controls.get("max_retries_per_request", 2))
        timeout_s = float(controls.get("timeout_seconds", 120.0))
        active_adapters = []
        target_judge_set = {str(j).strip() for j in judge_ids if str(j).strip()} if judge_ids else None
        for cfg in configs:
            if target_judge_set is not None and cfg.judge_id not in target_judge_set:
                continue
            if use_cache_overrides and cfg.judge_id in use_cache_overrides:
                from dataclasses import replace as _dc_replace

                cfg = _dc_replace(cfg, use_cache=bool(use_cache_overrides[cfg.judge_id]))
            ad = build_judge_adapter(
                cfg,
                rubric_path=rubric_path,
                timeout_seconds=timeout_s,
                max_retries=max_ret,
                seed=seed,
                allow_synthetic_only_without_external_auth=True,
            )
            if cleanup_hf_cache_on_close and hasattr(ad, "cleanup_hf_cache_on_close"):
                ad.cleanup_hf_cache_on_close = True
            active_adapters.append(ad)

    if priority_judge_id:
        active_adapters.sort(key=lambda a: 0 if a.config.judge_id == priority_judge_id else 1)

    payloads = {
        it["sample_id"]: build_blind_outbound_payload(
            sample_id=it["sample_id"],
            raw_ticket_text=it["ticket_text"],
            cohort=it["cohort"],
            rubric=rubric,
        )
        for it in items
    }

    gpu_probe = probe_kaggle_gpu_environment()
    ext_approved = is_external_processing_approved()
    unconfigured = [a.config.judge_id for a in active_adapters if not a.is_configured()]
    if unconfigured:
        return {
            "status": "BLOCKED_RUNTIME_GPU_CONFIGURATION",
            "qualification_label": "SYNTHETIC_QUALIFICATION_ONLY",
            "synthetic_only": True,
            "real_dataset_accessed": False,
            "external_processing_approved": ext_approved,
            "unconfigured_judges": unconfigured,
            "gpu_probe": gpu_probe,
            "per_judge": {},
        }

    per_judge_report: Dict[str, Any] = {}
    all_records: List[Dict[str, Any]] = []
    model_loading_rows: List[Dict[str, Any]] = []
    runtime_sessions: List[Dict[str, Any]] = []
    failed_requests: List[Dict[str, Any]] = []

    for adapter in active_adapters:
        jid = adapter.config.judge_id
        records: List[Dict[str, Any]] = []
        session_summary: Optional[Dict[str, Any]] = None
        load_error: Optional[str] = None
        try:
            adapter.open_session(is_test_fixture=True)
            for it in items:
                sid = it["sample_id"]
                res = adapter.evaluate_sample(
                    sample_id=sid,
                    cohort=it["cohort"],
                    outbound_payload=payloads[sid],
                    is_test_fixture=True,
                )
                rec = res.to_dict()
                records.append(rec)
                all_records.append(rec)
                if rec.get("validation_status") in {"INVALID_SCHEMA", "API_ERROR", "RUNTIME_ERROR"}:
                    failed_requests.append(
                        {
                            "sample_id": sid,
                            "cohort": it["cohort"],
                            "judge_id": jid,
                            "model_id": adapter.config.model_id,
                            "validation_status": rec.get("validation_status"),
                            "attempts": rec.get("attempts"),
                            "error_reason": rec.get("error_reason"),
                        }
                    )
        except Exception as exc:
            load_error = f"{type(exc).__name__}: {exc}"
            failed_requests.append(
                {
                    "sample_id": "MODEL_SESSION_LOAD",
                    "cohort": "all",
                    "judge_id": jid,
                    "model_id": adapter.config.model_id,
                    "validation_status": "RUNTIME_ERROR",
                    "attempts": 0,
                    "error_reason": load_error[:300],
                }
            )
        finally:
            try:
                session_summary = adapter.close_session()
            except Exception:
                session_summary = None

        if session_summary is not None:
            runtime_sessions.append(session_summary)
        model_loading_rows.append(
            {
                "judge_id": jid,
                "model_id": adapter.config.model_id,
                "model_family": adapter.config.model_family,
                "license_name": adapter.config.license_name,
                "revision_requested": adapter.config.revision,
                "revision_resolved": (session_summary or {}).get("model_revision_resolved"),
                "tokenizer_revision_resolved": (session_summary or {}).get("tokenizer_revision_resolved"),
                "download_status": (session_summary or {}).get("download_status", "FAILED" if load_error else "UNKNOWN"),
                "loading_status": (session_summary or {}).get("loading_status", "FAILED" if load_error else "UNKNOWN"),
                "load_error": load_error,
                "quantization": (session_summary or {}).get("quantization", adapter.config.quantization),
                "compute_dtype": (session_summary or {}).get("compute_dtype", adapter.config.torch_dtype),
                "trust_remote_code": adapter.config.trust_remote_code,
                "gpu_assignment": (session_summary or {}).get("gpu_assignment"),
                "load_time_s": (session_summary or {}).get("load_time_s"),
                "vram_after_load": (session_summary or {}).get("vram_after_load"),
                "vram_before_unload": (session_summary or {}).get("vram_before_unload"),
                "vram_after_unload": (session_summary or {}).get("vram_after_unload"),
                "memory_released_cleanly": (session_summary or {}).get("memory_released_cleanly"),
            }
        )

        by_cohort = {
            cname: _score_predictions([r for r in records if r["cohort"] == cname], expected_by_id)
            for cname in ("english", "hindi", "hinglish")
        }
        per_judge_report[jid] = {
            "model_id": adapter.config.model_id,
            "model_family": adapter.config.model_family,
            "revision": adapter.config.revision,
            "license_name": adapter.config.license_name,
            "load_error": load_error,
            "overall": _score_predictions(records, expected_by_id),
            "by_cohort": by_cohort,
            "runtime_and_vram": session_summary,
            "records": records,
        }

    any_load_err = any(jd.get("load_error") is not None for jd in per_judge_report.values())
    status = "SYNTHETIC_QUALIFICATION_PARTIAL_FAILURE" if any_load_err else "SYNTHETIC_QUALIFICATION_COMPLETE"
    report = {
        "status": status,
        "qualification_label": "SYNTHETIC_QUALIFICATION_ONLY",
        "generated_at_utc": _utc_now_iso(),
        "synthetic_only": True,
        "real_dataset_accessed": False,
        "external_processing_approved": ext_approved,
        "rubric_sha256": rubric_sha256,
        "fixture_count": len(items),
        "total_expected_evaluations": len(items) * len(active_adapters),
        "total_recorded_evaluations": len(all_records),
        "failed_request_count": len(failed_requests),
        "gpu_probe": gpu_probe,
        "per_judge": per_judge_report,
    }
    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "gpu_environment.json").write_text(json.dumps(gpu_probe, indent=2) + "\n", encoding="utf-8")
        (out_p / "model_loading_report.json").write_text(
            json.dumps({"models": model_loading_rows}, indent=2) + "\n", encoding="utf-8"
        )
        (out_p / "runtime_gpu_report.json").write_text(
            json.dumps({"gpu_probe": gpu_probe, "judge_sessions": runtime_sessions}, indent=2) + "\n", encoding="utf-8"
        )
        (out_p / "synthetic_predictions.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_records), encoding="utf-8"
        )
        (out_p / "synthetic_qualification_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_p / "synthetic_qualification_summary.md").write_text(
            _write_qualification_summary_md(report), encoding="utf-8"
        )
        (out_p / "failed_requests.json").write_text(
            json.dumps({"count": len(failed_requests), "failures": failed_requests}, indent=2) + "\n", encoding="utf-8"
        )
        chk_files = [
            "gpu_environment.json",
            "model_loading_report.json",
            "runtime_gpu_report.json",
            "synthetic_predictions.jsonl",
            "synthetic_qualification_report.json",
            "synthetic_qualification_summary.md",
            "failed_requests.json",
        ]
        lines = [f"{_sha256_file(out_p / fname)}  {fname}" for fname in sorted(chk_files) if (out_p / fname).exists()]
        (out_p / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
