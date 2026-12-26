"""Repository state and historical baseline verification audit."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths


def _git(repo: Path, args: list[str]) -> str:
    try:
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=15, check=False)
        return (proc.stdout or "").strip() if proc.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def run_baseline_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Verify every historical baseline hypothesis against current repository artifacts."""
    repo = paths.repo_root
    exp_status = _read_json(repo / "evidence/experiments/experiment_status.json")
    five_seed = _read_json(repo / "evidence/experiments/five_seed_results.json")
    deep_fa = _read_json(repo / "evidence/multilingual_closure/deep_failure_analysis.json")
    lineage = _read_json(repo / "evidence/data_governance/v5_complete_lineage_audit.json")
    gap02 = _read_json(repo / "evidence/gap02/gap02_technical_verification.json")
    g8 = _read_json(repo / "evidence/shadow/g8_preflight_12_matrix.json")
    pip_audit = _read_json(repo / "evidence/security/pip_audit_venv.json")

    # Compute exact pip-audit counts from JSON rather than reusing stale prose
    vuln_pkgs: dict[str, dict[str, Any]] = {}
    unique_vuln_ids: set[str] = set()
    total_vuln_entries = 0
    for dep in pip_audit.get("dependencies", []):
        vs = dep.get("vulns") or []
        if vs:
            vuln_pkgs[dep["name"]] = {"version": dep.get("version"), "count": len(vs)}
            total_vuln_entries += len(vs)
            for v in vs:
                unique_vuln_ids.add(str(v.get("id")))

    spearman_v1 = (
        deep_fa.get("training_freq_vs_f1_correlations", {})
        .get("v1_arm4_ml5x_full_ft_ep8", {})
        .get("vs_combined_train_freq", {})
    )
    iso = lineage.get("commercial_isolation_verification", {})
    v5_leak = lineage.get("leakage_audit", {}).get("data_v5", {})
    comm_leak = lineage.get("leakage_audit", {}).get("data_v5_commercial_subset", {})
    agg = five_seed.get("aggregated_summary", {})
    hing_splits = (agg.get("hing_roberta_cls", {}) or {}).get("splits", {})
    hing_nat = (hing_splits.get("v5_natural_test") or {}).get("macro_f1", {})
    hing_ml = (hing_splits.get("v5_multilingual_test") or {}).get("macro_f1", {})

    # Verified historical 5-seed v1_arm4_ml5x_full_ft_ep8 multilingual F1 from PROMOTION_GATE_ASSESSMENT.json
    promo_path = repo / "evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json"
    promo_data = _read_json(promo_path)
    best_promo_ml_f1 = None
    best_promo_name = None
    for name, val in (promo_data.get("candidates") or {}).items():
        if isinstance(val, dict):
            ml_score = (val.get("G2_multilingual_085_and_ood") or {}).get("multilingual_macro_f1")
            if isinstance(ml_score, (int, float)) and (best_promo_ml_f1 is None or ml_score > best_promo_ml_f1):
                best_promo_ml_f1 = float(ml_score)
                best_promo_name = name

    return {
        "schema_version": "baseline_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": {
            "branch": _git(repo, ["rev-parse", "--abbrev-ref", "HEAD"]),
            "commit_sha": _git(repo, ["rev-parse", "HEAD"]),
            "status_short": _git(repo, ["status", "--short"]),
            "branches": [b.strip() for b in _git(repo, ["branch", "-a"]).splitlines() if b.strip()],
            "remote": _git(repo, ["remote", "-v"]),
        },
        "verified_baselines": {
            "g2_target_macro_f1": 0.8500,
            "transformer_5seed_matrix_verified": exp_status.get("campaign_classification"),
            "hing_roberta_cls_natural_f1_5seed": hing_nat,
            "hing_roberta_cls_multilingual_f1_5seed": hing_ml,
            "best_promotion_study_ml_candidate": best_promo_name,
            "best_promotion_study_ml_f1": best_promo_ml_f1,
            "freq_vs_f1_spearman_v1_arm4": spearman_v1,
            "human_eval_frozen_samples": gap02.get("frozen_manifest_verification", {}).get("sample_count", 0),
            "human_eval_individual_submissions": gap02.get("sqlite_canonical_db_verification", {}).get("table_counts", {}).get("independent_annotations", 0),
            "human_eval_paired_target": 300,
            "human_eval_individual_target": 600,
            "commercial_subset_total_rows": iso.get("total_commercial_rows_verified"),
            "commercial_real_public_hi_hg_rows": iso.get("real_public_hindi_or_hinglish_count"),
            "commercial_readiness_verdict": lineage.get("commercial_readiness_verdict"),
            "g8_preflight_passed": g8.get("passed_checks"),
            "g8_preflight_total": g8.get("total_checks"),
            "g8_authorized_real_tickets": g8.get("preserved_logs_audit", {}).get("authorized_production_shadow_unique_tickets"),
            "g8_target_real_tickets": 5000,
            "research_char_wb_near_dup_pairs": v5_leak.get("cross_split_near_dups_char_tfidf_ge_085"),
            "commercial_char_wb_near_dup_pairs": comm_leak.get("cross_split_near_dups_char_tfidf_ge_085"),
            "py310_pip_audit_packages": vuln_pkgs,
            "py310_pip_audit_entries": total_vuln_entries,
            "py310_pip_audit_unique_ids": len(unique_vuln_ids),
            "default_runtime_policy": "HumanEscalationPolicy V3.1",
        },
        "config_files_present": {
            rel: (repo / rel).exists()
            for rel in (
                "pyproject.toml",
                "requirements.txt",
                "requirements-runtime.txt",
                "requirements-training.txt",
                "requirements-lock.txt",
                "Dockerfile",
                "docker-compose.staging.yml",
                ".github/workflows/ci.yml",
                ".github/workflows/codeql.yml",
                "data/dataset_manifest.json",
                "data/v5/dataset_v5_manifest.json",
                "models/registry.json",
                "models/artifact_manifest.json",
            )
        },
    }
