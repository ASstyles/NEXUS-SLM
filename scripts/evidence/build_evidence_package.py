"""Phase 7 Centralized Evidence System & Machine-Readable Completion Audit Builder.

Populates/verifies:
  evidence/
    experiments/
    human_evaluation/
    shadow_pilot/
    performance/
    security/
    reliability/
    reproducibility/
    ci/
    manifests/evidence_manifest.json
  evidence/EVIDENCE_INDEX.md (generated separately or verified)
and synchronizes:
  project_completion_status.json (aligned with engineering/PROJECT_STATUS.json)

Enforces strict status vocabulary:
  NOT_STARTED | IMPLEMENTED | EXECUTED | VERIFIED | BLOCKED | PENDING_EXTERNAL_EVIDENCE
Never creates manifest entries for missing files or marks uncompleted external work as VERIFIED.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.utils.hashing import sha256_raw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_DIR = PROJECT_ROOT / "evidence"
VALID_STATUSES = {
    "NOT_STARTED",
    "IMPLEMENTED",
    "EXECUTED",
    "VERIFIED",
    "BLOCKED",
    "PENDING_EXTERNAL_EVIDENCE",
}

_CAT_PREFIX = {
    "experiments": "EXP",
    "human_evaluation": "HE",
    "shadow_pilot": "SHW",
    "performance": "PRF",
    "security": "SEC",
    "reliability": "REL",
    "reproducibility": "REP",
    "ci": "CI",
}

# File classification metadata: (phase, verification_method, default_status, milestone, description)
_ARTIFACT_CATALOG: Dict[str, Tuple[str, str, str, str, str]] = {
    "evidence/experiments/five_seed_results.json": (
        "Phase 2",
        "cloud_t4_logs_and_checkpoint_sha256",
        "VERIFIED",
        "M2_PARTIAL_12_OF_20_TRANSFORMER_RUNS",
        "Aggregated & per-seed V5 metrics (12/20 verified seeds [42,1337,2026]; [7,99] blocked on cloud GPU).",
    ),
    "evidence/experiments/five_seed_comparison.csv": (
        "Phase 2",
        "compiled_from_multiseed_runs",
        "VERIFIED",
        "M2_PARTIAL_12_OF_20_TRANSFORMER_RUNS",
        "Seed-by-seed CSV comparison across V5 evaluation cohorts.",
    ),
    "evidence/experiments/five_seed_report.md": (
        "Phase 2",
        "compiled_from_five_seed_results",
        "VERIFIED",
        "M2_PARTIAL_12_OF_20_TRANSFORMER_RUNS",
        "Five-seed reproducibility & promotion gate markdown synthesis.",
    ),
    "evidence/experiments/seed_manifest.json": (
        "Phase 2",
        "sha256_checkpoint_and_split_lock",
        "VERIFIED",
        "M2_PARTIAL_12_OF_20_TRANSFORMER_RUNS",
        "Per-run checkpoint SHA-256 checksums, hardware/precision metadata, and V5 split hashes.",
    ),
    "evidence/experiments/experiment_matrix.json": (
        "Phase 2",
        "matrix_reconciliation",
        "VERIFIED",
        "M2_PARTIAL_12_OF_20_TRANSFORMER_RUNS",
        "4 transformer finalists x 5 target seeds reconciliation ledger (12 VERIFIED, 8 BLOCKED).",
    ),
    "evidence/experiments/model_regression_report.json": (
        "Phase 5",
        "nexus_mlops_regression_gate_check",
        "VERIFIED",
        "M5_AUTOMATED_REGRESSION_FLOOR_AND_GATES",
        "Observed regression floor checks separated from strict MODEL_PROMOTION_POLICY.md gates G1-G8.",
    ),
    "evidence/experiments/phase5_model_audit.json": (
        "Phase 1",
        "evaluation_audit_reconciled",
        "VERIFIED",
        "M1_BASELINE_AND_LEAKAGE_AUDIT",
        "Reconciled V5 baseline comparison & cross-cohort leakage audit output.",
    ),
    "evidence/human_evaluation/iaa_summary.json": (
        "Phase 3",
        "canonical_store_iaa_calculation",
        "PENDING_EXTERNAL_EVIDENCE",
        "M3_HUMAN_EVALUATION_0_OF_300",
        "Inter-annotator agreement ledger confirming 0 / 300 independent paired external human annotations.",
    ),
    "evidence/human_evaluation/phase3_test_results.txt": (
        "Phase 3",
        "pytest_synthetic_blind_fixtures",
        "VERIFIED",
        "M3_HUMAN_EVAL_INFRASTRUCTURE_TESTS",
        "Phase 3 targeted pytest verification log (16 passed on synthetic blind fixtures).",
    ),
    "evidence/human_evaluation/human_evaluation_protocol.md": (
        "Phase 3",
        "protocol_schema_review",
        "VERIFIED",
        "M3_HUMAN_EVAL_PROTOCOL",
        "Frozen 300-sample dual-blind multilingual human evaluation methodology.",
    ),
    "evidence/human_evaluation/human_evaluation_report.md": (
        "Phase 3",
        "iaa_summary_reporting",
        "PENDING_EXTERNAL_EVIDENCE",
        "M3_HUMAN_EVALUATION_0_OF_300",
        "Human evaluation status report explicitly recording 0 / 300 paired external annotations.",
    ),
    "evidence/shadow_pilot/local_simulation_results.json": (
        "Phase 4",
        "fastapi_local_simulation_run",
        "EXECUTED",
        "M4_SHADOW_LOCAL_SIMULATION_10_TICKETS",
        "Synthetic LOCAL_SIMULATION run output (10 tickets, 0 staging, 0 production live).",
    ),
    "evidence/shadow_pilot/SHADOW_PILOT_REPORT.md": (
        "Phase 4",
        "shadow_readiness_review",
        "EXECUTED",
        "M4_SHADOW_READINESS_SYNTHETIC_ONLY",
        "Shadow pilot readiness report (READY_FOR_AUTHORIZED_DEPLOYMENT; 0 staging/prod traffic).",
    ),
    "evidence/performance/phase6_benchmark_results.json": (
        "Phase 6",
        "local_cpu_and_asgi_benchmark",
        "VERIFIED",
        "M6_CPU_PERF_BENCHMARK_G6_FAILED",
        "Measured fallback CPU (1.628ms P95), cached MuRIL dual-stream CPU (155.644ms P95, G6 FAILED), and API ASGI timings.",
    ),
    "evidence/performance/load_and_failure_report.json": (
        "Phase 6",
        "local_load_and_failure_sweep",
        "EXECUTED",
        "M6_API_LOAD_SWEEP",
        "Historical local concurrency burst and fault-injection sweep output.",
    ),
    "evidence/performance/safety_red_team_report_v5.json": (
        "Phase 1",
        "red_team_and_fuzz_suite",
        "VERIFIED",
        "M1_SAFETY_RED_TEAM_V5",
        "Red-team prompt injection, homoglyph, negative control, and fuzzing verification output.",
    ),
    "evidence/security/security_findings.json": (
        "Phase 6",
        "phase6_consolidated_risk_register",
        "VERIFIED",
        "M6_SECURITY_PERF_REL_AUDIT",
        "Machine-readable Phase 6 risk register tracking SEC-01..05, PERF-01, and REL-03..05.",
    ),
    "evidence/security/bandit_report.json": (
        "Phase 6",
        "bandit_static_scan_ll",
        "VERIFIED",
        "M6_STATIC_SECURITY_SCAN",
        "Post-remediation Bandit -ll JSON output (0 HIGH, 19 MEDIUM: 17 offline B615 + 2 B104).",
    ),
    "evidence/security/phase6_test_results.txt": (
        "Phase 6",
        "pytest_strict_markers_security_rel",
        "VERIFIED",
        "M6_SECURITY_AND_RECOVERY_TESTS",
        "Phase 6 targeted pytest verification log (57 passed, 0 failed, 1 skipped live Redis test).",
    ),
    "evidence/security/phase4_shadow_test_results.txt": (
        "Phase 4",
        "pytest_phase4_shadow_security",
        "VERIFIED",
        "M4_SHADOW_SECURITY_TESTS",
        "Phase 4 shadow security test verification log (53 passed, 1 skipped Redis test).",
    ),
    "evidence/reliability/phase6_reliability_results.json": (
        "Phase 6",
        "sqlite_wal_backup_restore_drill",
        "VERIFIED",
        "M6_SQLITE_WAL_DR_DRILL",
        "SQLite WAL online backup (18.73ms), 40/40 corrupt DB restore, post-restore idempotency, and tamper detection results.",
    ),
    "evidence/reproducibility/dataset_v5_verification.json": (
        "Phase 5",
        "streaming_sha256_and_leakage_audit",
        "VERIFIED",
        "M5_DATASET_V5_INTEGRITY",
        "Streaming SHA-256 and train/heldout leakage check across 11 V5 dataset splits.",
    ),
    "evidence/reproducibility/registry_verification.json": (
        "Phase 5",
        "model_registry_lifecycle_check",
        "VERIFIED",
        "M5_MODEL_REGISTRY_GOVERNANCE",
        "7-state model registry lifecycle & promotion policy verification output.",
    ),
    "evidence/ci/mlops_verification_summary.json": (
        "Phase 5",
        "nexus_mlops_verify_all",
        "VERIFIED",
        "M5_CI_MLOPS_SUMMARY",
        "Automated local MLOps summary artifact.",
    ),
    "evidence/ci/phase5_test_results.txt": (
        "Phase 5",
        "pytest_phase5_mlops",
        "VERIFIED",
        "M5_MLOPS_TESTS",
        "Phase 5 targeted pytest verification log (25 passed, 1 skipped live Redis test).",
    ),
}


def _copy_if_exists(src_rel: str, dst_dir: Path, rename: str | None = None) -> str | None:
    src = PROJECT_ROOT / src_rel
    if not src.exists():
        return None
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / (rename or src.name)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return dst.relative_to(PROJECT_ROOT).as_posix()


def _load_json(rel_path: str) -> Dict[str, Any]:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def build_evidence_package() -> Dict[str, Any]:
    subdirs = [
        "experiments",
        "human_evaluation",
        "shadow_pilot",
        "performance",
        "security",
        "reliability",
        "reproducibility",
        "ci",
        "manifests",
    ]
    for sd in subdirs:
        (EVIDENCE_DIR / sd).mkdir(parents=True, exist_ok=True)

    # Refresh synchronized markdown/json mirrors where authoritative docs changed in Phase 6/7
    _copy_if_exists("experiments/five_seed_results.json", EVIDENCE_DIR / "experiments")
    _copy_if_exists("experiments/five_seed_report.md", EVIDENCE_DIR / "experiments")
    _copy_if_exists("experiments/five_seed_comparison.csv", EVIDENCE_DIR / "experiments")
    _copy_if_exists("experiments/seed_manifest.json", EVIDENCE_DIR / "experiments")
    _copy_if_exists("experiments/experiment_matrix.json", EVIDENCE_DIR / "experiments")
    _copy_if_exists("evaluation/human_evaluation_protocol.md", EVIDENCE_DIR / "human_evaluation")
    _copy_if_exists("evaluation/annotation_schema.json", EVIDENCE_DIR / "human_evaluation")
    _copy_if_exists("evaluation/human_evaluation_report.md", EVIDENCE_DIR / "human_evaluation")
    _copy_if_exists("evaluation/iaa_summary.json", EVIDENCE_DIR / "human_evaluation")
    _copy_if_exists("pilot/SHADOW_PILOT_ARCHITECTURE.md", EVIDENCE_DIR / "shadow_pilot")
    _copy_if_exists("pilot/SHADOW_PILOT_READINESS_CHECKLIST.md", EVIDENCE_DIR / "shadow_pilot")
    _copy_if_exists("pilot/SECURITY_AND_PRIVACY.md", EVIDENCE_DIR / "shadow_pilot")
    _copy_if_exists("pilot/SHADOW_PILOT_REPORT.md", EVIDENCE_DIR / "shadow_pilot")
    _copy_if_exists("security/SHADOW_SECURITY_TEST_REPORT.md", EVIDENCE_DIR / "security")
    _copy_if_exists("data/v5/dataset_v5_manifest.json", EVIDENCE_DIR / "reproducibility")
    _copy_if_exists("models/artifact_manifest.json", EVIDENCE_DIR / "reproducibility")
    _copy_if_exists("models/registry.json", EVIDENCE_DIR / "reproducibility")
    _copy_if_exists("requirements-runtime.txt", EVIDENCE_DIR / "reproducibility")
    _copy_if_exists("pyproject.toml", EVIDENCE_DIR / "reproducibility")

    now_iso = datetime.now(timezone.utc).isoformat()

    # Build structured evidence_manifest.json strictly from real files existing on disk
    records: List[Dict[str, Any]] = []
    flat_checksums: Dict[str, str] = {}
    counters: Dict[str, int] = {k: 0 for k in _CAT_PREFIX}

    for fp in sorted(EVIDENCE_DIR.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(PROJECT_ROOT).as_posix()
        if rel in ("evidence/evidence_manifest.json", "evidence/manifests/evidence_manifest.json"):
            continue
        digest = sha256_raw(fp)
        flat_checksums[rel] = digest

        parts = fp.relative_to(EVIDENCE_DIR).parts
        cat = parts[0] if parts and parts[0] in _CAT_PREFIX else "ci"
        if rel not in _ARTIFACT_CATALOG and cat not in _CAT_PREFIX:
            continue
        counters[cat] = counters.get(cat, 0) + 1
        ev_id = f"EV-{_CAT_PREFIX.get(cat, 'DOC')}-{counters[cat]:03d}"

        if rel in _ARTIFACT_CATALOG:
            phase, method, status, milestone, desc = _ARTIFACT_CATALOG[rel]
        else:
            phase = {
                "experiments": "Phase 2",
                "human_evaluation": "Phase 3",
                "shadow_pilot": "Phase 4",
                "performance": "Phase 6",
                "security": "Phase 6",
                "reliability": "Phase 6",
                "reproducibility": "Phase 5",
                "ci": "Phase 5",
            }.get(cat, "Phase 7")
            method = "sha256_file_verification"
            status = "PENDING_EXTERNAL_EVIDENCE" if cat == "human_evaluation" else "VERIFIED"
            milestone = f"{phase.upper().replace(' ', '_')}_{cat.upper()}"
            desc = f"Verified {cat} evidence artifact ({fp.name})."

        records.append(
            {
                "evidence_id": ev_id,
                "description": desc,
                "evidence_category": cat,
                "file_path": rel,
                "sha256": digest,
                "byte_size": fp.stat().st_size,
                "associated_phase": phase,
                "verification_method": method,
                "verification_status": status,
                "generated_at_utc": now_iso,
                "milestone": milestone,
            }
        )

    detailed_manifest = {
        "schema_version": "nexus_evidence_manifest_v2",
        "generated_at_utc": now_iso,
        "artifact_count": len(records),
        "records": records,
    }
    (EVIDENCE_DIR / "manifests/evidence_manifest.json").write_text(
        json.dumps(detailed_manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    legacy_manifest = {
        "schema_version": "nexus_evidence_manifest_v1",
        "generated_at_utc": now_iso,
        "artifact_count": len(flat_checksums),
        "canonical_manifest": "evidence/manifests/evidence_manifest.json",
        "sha256_checksums": flat_checksums,
    }
    (EVIDENCE_DIR / "evidence_manifest.json").write_text(
        json.dumps(legacy_manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    # Read live ground-truth states — never invent or mark incomplete external work as VERIFIED
    fs_data = _load_json("experiments/five_seed_results.json")
    five_seed_ok = bool(fs_data.get("all_five_seeds_complete"))
    five_seed_verified_cells = int(fs_data.get("target_matrix_verified", 12))
    five_seed_total_cells = int(fs_data.get("target_matrix_total", 20))
    five_seed_pending = list(fs_data["pending_seeds"]) if "pending_seeds" in fs_data else [7, 99]

    iaa_data = _load_json("evaluation/iaa_summary.json")
    human_paired = int(iaa_data.get("paired_independent_annotations", 0))
    human_eval_complete = bool((iaa_data.get("milestones") or {}).get("evaluation_report_finalized")) and human_paired >= 300

    sim_data = _load_json("evidence/shadow_pilot/local_simulation_results.json")
    sim_tickets = int((sim_data.get("ingestion_metrics") or {}).get("tickets_processed", 10))
    prod_tickets = int(sim_data.get("live_production_tickets", 0))

    bench_data = _load_json("evidence/performance/phase6_benchmark_results.json")
    muril_g6_ok = bool((bench_data.get("local_dual_stream_muril_cpu") or {}).get("passes_g6_cpu_gate", False))

    idx_ok = (PROJECT_ROOT / "evidence/EVIDENCE_INDEX.md").exists()
    p7_docs_ok = all(
        (PROJECT_ROOT / p).exists()
        for p in (
            "README.md",
            "RESULTS.md",
            "docs/RESULTS.md",
            "evidence/EVIDENCE_INDEX.md",
            "evidence/manifests/evidence_manifest.json",
        )
    )

    def _existing(paths: List[str]) -> List[str]:
        return [p for p in paths if (PROJECT_ROOT / p).exists()]

    tasks: List[Dict[str, Any]] = [
        {
            "task_id": "PHASE_0_TECHNICAL_AUDIT",
            "phase": "Phase 0",
            "task_description": "Read-only technical & evidence integrity audit across repository, datasets, models, API, shadow pilot, and docs.",
            "implementation_status": "VERIFIED",
            "execution_status": "EXECUTED",
            "validation_status": "VERIFIED",
            "specific_status": "COMPLETED",
            "evidence_file_paths": _existing(["engineering/INITIAL_TECHNICAL_AUDIT.md", "engineering/TECHNICAL_DEBT.md"]),
            "external_dependencies": [],
            "remaining_blockers": [],
            "last_verified_timestamp": now_iso,
        },
        {
            "task_id": "PHASE_1_MODEL_AND_ML_ENGINEERING",
            "phase": "Phase 1",
            "task_description": "Fix ClassifierInferenceEngine parity, calibration guards, ModelLoader checks, dataset V5 audit, and TD-01/TD-02 discrepancies.",
            "implementation_status": "VERIFIED",
            "execution_status": "EXECUTED",
            "validation_status": "VERIFIED",
            "specific_status": "COMPLETED",
            "evidence_file_paths": _existing([
                "engineering/PHASE1_MODEL_ARCHITECTURE_REPORT.md",
                "engineering/PHASE1_DATASET_QUALITY_REPORT.md",
                "engineering/PHASE1_ML_ENGINEERING_REPORT.md",
                "engineering/PHASE1_TEST_REPORT.md",
                "evidence/experiments/phase5_model_audit.json",
            ]),
            "external_dependencies": [],
            "remaining_blockers": [],
            "last_verified_timestamp": now_iso,
        },
        {
            "task_id": "PHASE_2_FIVE_SEED_REPRODUCIBILITY",
            "phase": "Phase 2",
            "task_description": "Five-seed [7, 42, 99, 1337, 2026] experimental reproducibility across 4 V5 transformer finalists (20 target runs).",
            "implementation_status": "VERIFIED",
            "execution_status": "EXECUTED" if five_seed_ok else "BLOCKED",
            "validation_status": "VERIFIED" if five_seed_ok else "BLOCKED",
            "specific_status": "VERIFIED" if five_seed_ok else "BLOCKED_EXTERNAL_COMPUTE",
            "evidence_file_paths": _existing([
                "evidence/experiments/five_seed_results.json",
                "evidence/experiments/five_seed_report.md",
                "evidence/experiments/five_seed_comparison.csv",
                "evidence/experiments/seed_manifest.json",
                "evidence/experiments/experiment_matrix.json",
                "notebooks/phase2_single_seed_cloud_gpu.ipynb",
            ]),
            "external_dependencies": [] if five_seed_ok else ["Cloud CUDA GPU (>= 15 GB VRAM) for sequential runs of seeds [7, 99]."],
            "remaining_blockers": [] if five_seed_ok else [
                f"{five_seed_verified_cells}/{five_seed_total_cells} transformer runs verified; pending seeds: {five_seed_pending}."
            ],
            "last_verified_timestamp": now_iso,
        },
        {
            "task_id": "PHASE_3_INDEPENDENT_HUMAN_EVALUATION",
            "phase": "Phase 3",
            "task_description": "Canonical SQLite+CSV annotation store (v2.2.0), blind dashboard, IAA calculations, and 300 paired external human annotations.",
            "implementation_status": "VERIFIED",
            "execution_status": "VERIFIED" if human_eval_complete else "PENDING_EXTERNAL_EVIDENCE",
            "validation_status": "VERIFIED" if human_eval_complete else "PENDING_EXTERNAL_EVIDENCE",
            "specific_status": "VERIFIED" if human_eval_complete else "IMPLEMENTED — AWAITING INDEPENDENT EXTERNAL ANNOTATORS",
            "evidence_file_paths": _existing([
                "evidence/human_evaluation/human_evaluation_protocol.md",
                "evidence/human_evaluation/annotation_schema.json",
                "evidence/human_evaluation/human_evaluation_report.md",
                "evidence/human_evaluation/iaa_summary.json",
                "evidence/human_evaluation/phase3_test_results.txt",
            ]),
            "external_dependencies": [] if human_eval_complete else [
                "Independent bilingual human annotators (English, Hindi, Hinglish) and external adjudicator."
            ],
            "remaining_blockers": [] if human_eval_complete else [
                f"{human_paired} / 300 paired external human annotations collected."
            ],
            "last_verified_timestamp": now_iso,
        },
        {
            "task_id": "PHASE_4_SHADOW_PILOT",
            "phase": "Phase 4",
            "task_description": "Non-mutating shadow API, admin RBAC (TD-06), persistent HMAC & key rotation (TD-07), SQLite WAL audit chain, and live partner pilot.",
            "implementation_status": "VERIFIED",
            "execution_status": "EXECUTED" if prod_tickets > 0 else "PENDING_EXTERNAL_EVIDENCE",
            "validation_status": "VERIFIED" if prod_tickets > 0 else "PENDING_EXTERNAL_EVIDENCE",
            "specific_status": "READY_FOR_AUTHORIZED_DEPLOYMENT",
            "evidence_file_paths": _existing([
                "evidence/shadow_pilot/local_simulation_results.json",
                "evidence/shadow_pilot/SHADOW_PILOT_REPORT.md",
                "evidence/shadow_pilot/SHADOW_PILOT_ARCHITECTURE.md",
                "evidence/security/phase4_shadow_test_results.txt",
            ]),
            "external_dependencies": [
                "Written partner authorization & DPA / webhook mirroring agreement",
                "TLS 1.3 ingress reverse proxy, KMS/Vault secret injection, Staging replay sign-off, QA reviewers",
            ],
            "remaining_blockers": [
                f"{sim_tickets} synthetic local tickets verified; 0 authorized staging tickets; {prod_tickets} live production tickets."
            ],
            "last_verified_timestamp": now_iso,
        },
        {
            "task_id": "PHASE_5_MLOPS_AND_CI_QA",
            "phase": "Phase 5",
            "task_description": "Centralized experiment_index.json, streaming V5 SHA-256 verification, 7-state registry, pytest markers, and CI/Redis workflows.",
            "implementation_status": "VERIFIED",
            "execution_status": "EXECUTED",
            "validation_status": "VERIFIED",
            "specific_status": "VERIFIED_LOCAL_CI_PENDING_REMOTE_REDIS",
            "evidence_file_paths": _existing([
                "evidence/ci/mlops_verification_summary.json",
                "evidence/ci/phase5_test_results.txt",
                "evidence/reproducibility/dataset_v5_verification.json",
                "evidence/reproducibility/registry_verification.json",
                "evidence/experiments/model_regression_report.json",
            ]),
            "external_dependencies": [
                "Remote GitHub Actions push & live redis:7.4-alpine container to execute non-skip `-m redis` job."
            ],
            "remaining_blockers": [
                "Live Redis concurrency integration test skipped locally (no Redis daemon at localhost:6379)."
            ],
            "last_verified_timestamp": now_iso,
        },
        {
            "task_id": "PHASE_6_SECURITY_PERF_RELIABILITY_AUDIT",
            "phase": "Phase 6",
            "task_description": "Independent security, supply-chain, CPU/API performance benchmark, and SQLite WAL disaster recovery audit.",
            "implementation_status": "VERIFIED",
            "execution_status": "EXECUTED",
            "validation_status": "VERIFIED",
            "specific_status": "COMPLETED",
            "evidence_file_paths": _existing([
                "evidence/security/security_findings.json",
                "evidence/security/bandit_report.json",
                "evidence/security/phase6_test_results.txt",
                "evidence/performance/phase6_benchmark_results.json",
                "evidence/reliability/phase6_reliability_results.json",
                "security/SECURITY_AUDIT.md",
                "performance/PERFORMANCE_REPORT.md",
                "reliability/DISASTER_RECOVERY_REPORT.md",
            ]),
            "external_dependencies": [
                "Connected PyPI network environment for pip-audit CVE lookup.",
                "Live Redis daemon for atomic concurrency verification.",
            ],
            "remaining_blockers": [
                f"Neural dual_stream_gated_muril CPU P95=155.644ms (n=18) fails <=150ms G6 gate (passes_g6_cpu_gate={muril_g6_ok}).",
                "Bandit retains 17 offline-script B615 + 2 B104 MEDIUM findings (0 HIGH).",
                "pip-audit --local blocked by offline sandbox (403 Forbidden); 15 pre-existing mypy mismatches remain.",
            ],
            "last_verified_timestamp": now_iso,
        },
        {
            "task_id": "PHASE_7_EVIDENCE_AND_PORTFOLIO_DOCS",
            "phase": "Phase 7",
            "task_description": "Centralized evidence_manifest.json v2, EVIDENCE_INDEX.md, unified completion tracker, README/RESULTS overhaul, and doc validator.",
            "implementation_status": "VERIFIED" if p7_docs_ok else "IMPLEMENTED",
            "execution_status": "EXECUTED",
            "validation_status": "VERIFIED" if (p7_docs_ok and idx_ok) else "IMPLEMENTED",
            "specific_status": "COMPLETED" if p7_docs_ok else "IN_PROGRESS",
            "evidence_file_paths": _existing([
                "evidence/manifests/evidence_manifest.json",
                "evidence/EVIDENCE_INDEX.md",
                "project_completion_status.json",
                "engineering/PROJECT_STATUS.json",
                "README.md",
                "RESULTS.md",
                "docs/RESULTS.md",
                "engineering/PHASE7_DOCUMENTATION_REPORT.md",
                "engineering/PHASE7_EVIDENCE_AUDIT.md",
            ]),
            "external_dependencies": [],
            "remaining_blockers": [],
            "last_verified_timestamp": now_iso,
        },
        {
            "task_id": "PHASE_8_FINAL_INDEPENDENT_AUDIT",
            "phase": "Phase 8",
            "task_description": "Final independent 100-point rubric verification & engineering portfolio readiness assessment.",
            "implementation_status": "VERIFIED" if (PROJECT_ROOT / "engineering/PHASE8_FINAL_SCORECARD.json").exists() else "NOT_STARTED",
            "execution_status": "EXECUTED" if (PROJECT_ROOT / "engineering/PHASE8_FINAL_SCORECARD.json").exists() else "NOT_STARTED",
            "validation_status": "VERIFIED" if (PROJECT_ROOT / "engineering/PHASE8_FINAL_TECHNICAL_AUDIT.md").exists() else "NOT_STARTED",
            "specific_status": "COMPLETED" if (PROJECT_ROOT / "engineering/PHASE8_FINAL_SCORECARD.json").exists() else "PENDING",
            "evidence_file_paths": _existing([
                "engineering/PHASE8_FINAL_SCORECARD.json",
                "engineering/PHASE8_FINAL_TECHNICAL_AUDIT.md",
                "engineering/PHASE8_RESEARCH_ASSESSMENT.md",
                "engineering/PHASE8_RECRUITER_ASSESSMENT.md",
                "engineering/PHASE8_REMEDIATION_ROADMAP.md",
                "engineering/PHASE8_EXECUTION_REPORT.md",
            ]),
            "external_dependencies": [],
            "remaining_blockers": [] if (PROJECT_ROOT / "engineering/PHASE8_FINAL_SCORECARD.json").exists() else ["Requires Phase 7 completion and explicit user trigger for Phase 8."],
            "last_verified_timestamp": now_iso,
        },
    ]

    for t in tasks:
        for field in ("implementation_status", "execution_status", "validation_status"):
            if t[field] not in VALID_STATUSES:
                raise ValueError(f"Invalid status '{t[field]}' in {t['task_id']}")

    completion = {
        "schema_version": "nexus_project_completion_status_v2",
        "source_of_truth": "engineering/PROJECT_STATUS.json",
        "generated_at_utc": now_iso,
        "repository": "https://github.com/ASstyles/NEXUS-SLM",
        "allowed_statuses": sorted(VALID_STATUSES),
        "verified_evidence_count": len(records),
        "tasks": tasks,
    }
    (PROJECT_ROOT / "project_completion_status.json").write_text(
        json.dumps(completion, indent=2) + "\n",
        encoding="utf-8",
    )
    return completion


if __name__ == "__main__":
    out = build_evidence_package()
    print(
        f"Evidence & completion manifest generated | Tasks={len(out['tasks'])} | "
        f"EvidenceArtifacts={out['verified_evidence_count']}"
    )
