"""Unit tests ensuring validate_external_readiness.py rejects premature or fabricated PASS claims."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.audit.validate_external_readiness import validate_external_readiness


def _seed_fake_repo(tmp_path: Path) -> Path:
    (tmp_path / "evaluation").mkdir(parents=True)
    (tmp_path / "evidence" / "shadow").mkdir(parents=True)
    (tmp_path / "evidence" / "data_quality").mkdir(parents=True)
    (tmp_path / "models").mkdir(parents=True)
    (tmp_path / "evaluation" / "reports" / "final_human_validation_multilingual_closure").mkdir(parents=True)

    (tmp_path / "evaluation" / "iaa_summary.json").write_text(
        json.dumps({"total_individual_submissions": 0, "paired_independent_annotations": 0, "pending_adjudication_count": 0, "provenance_error_count": 0, "iaa": {"cohen_kappa": None}}),
        encoding="utf-8",
    )
    (tmp_path / "evidence" / "shadow" / "g8_preflight_12_matrix.json").write_text(
        json.dumps({"passed_checks": 4, "total_checks": 12, "preserved_logs_audit": {"authorized_production_shadow_unique_tickets": 0}}),
        encoding="utf-8",
    )
    (tmp_path / "evidence" / "data_quality" / "commercial_rights_ledger.json").write_text(
        json.dumps({"legal_review_completed": False, "overall_commercial_status": "RESEARCH_ONLY"}),
        encoding="utf-8",
    )
    (tmp_path / "models" / "commercial_artifact_manifest.json").write_text(
        json.dumps({"publication_enabled": False}),
        encoding="utf-8",
    )
    (tmp_path / "evaluation" / "reports" / "final_human_validation_multilingual_closure" / "PROMOTION_GATE_ASSESSMENT.json").write_text(
        json.dumps({"final_model_status": "EXPERIMENTAL_NOT_PROMOTED", "candidates": {"baseline": {"all_gates_pass": False}}}),
        encoding="utf-8",
    )
    (tmp_path / "evidence" / "safety_eval").mkdir(parents=True)
    for sf in ("safety_tier_eval_report_v2.json", "safety_tier_eval_report_v3.json"):
        (tmp_path / "evidence" / "safety_eval" / sf).write_text(
            json.dumps({"blind_independent_evaluation_completed": False}),
            encoding="utf-8",
        )
    (tmp_path / "models" / "registry.json").write_text(
        json.dumps([{"version": "heuristic_fallback_v3", "lifecycle_state": "APPROVED"}]),
        encoding="utf-8",
    )
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text("name: ci\n", encoding="utf-8")
    (tmp_path / ".github" / "dependabot.yml").write_text("version: 2\n", encoding="utf-8")
    (tmp_path / "models" / "artifact_manifest.json").write_text(json.dumps({}), encoding="utf-8")
    return tmp_path


def test_live_repo_external_readiness_is_consistent() -> None:
    errs = validate_external_readiness()
    assert errs == [], f"Unexpected readiness errors: {errs}"


def test_validator_blocks_premature_pass_verified_across_all_4_areas(tmp_path: Path) -> None:
    repo = _seed_fake_repo(tmp_path)
    base = json.loads(Path("evidence/readiness/external_readiness.json").read_text(encoding="utf-8"))
    for k in base["areas"]:
        base["areas"][k]["status"] = "PASS_VERIFIED"
    rp = repo / "external_readiness.json"
    rp.write_text(json.dumps(base), encoding="utf-8")

    errs = validate_external_readiness(rp, repo_root=repo, check_commercial_subset_rows=False)
    joined = "\n".join(errs)
    assert "gap02_human_evaluation: CANNOT be PASS_VERIFIED" in joined
    assert "g8_shadow_deployment: CANNOT be PASS_VERIFIED" in joined
    assert "commercial_legal_clearance: CANNOT be PASS_VERIFIED" in joined
    assert "multilingual_generalization: CANNOT be PASS_VERIFIED" in joined
    assert "safety_gate: CANNOT be PASS_VERIFIED" in joined
    assert "model_promotion: CANNOT be PASS_VERIFIED" in joined
    assert len(errs) >= 6


def test_validator_blocks_publication_enabled_without_legal_signoff(tmp_path: Path) -> None:
    repo = _seed_fake_repo(tmp_path)
    (repo / "models" / "commercial_artifact_manifest.json").write_text(
        json.dumps({"publication_enabled": True}),
        encoding="utf-8",
    )
    base = json.loads(Path("evidence/readiness/external_readiness.json").read_text(encoding="utf-8"))
    rp = repo / "external_readiness.json"
    rp.write_text(json.dumps(base), encoding="utf-8")

    errs = validate_external_readiness(rp, repo_root=repo, check_commercial_subset_rows=False)
    assert any("publication_enabled=true" in e for e in errs)
