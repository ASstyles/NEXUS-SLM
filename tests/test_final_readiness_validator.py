"""Unit tests for the unified 9-gate final readiness validator."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.validate_final_readiness import REQUIRED_GATES, validate_final_readiness


def _sha_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _make_repo(tmp_path: Path, *, status: str = "BLOCKED_EXTERNAL", test_date: str = "2026-12-27T18:00:00Z") -> Path:
    ev = tmp_path / "ev.json"
    ev.write_text('{"ok": true}\n', encoding="utf-8")
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation" / "iaa_summary.json").write_text(json.dumps({"individual_submissions": 0, "paired_examples": 0}))
    (tmp_path / "evidence" / "readiness").mkdir(parents=True)
    (tmp_path / "evidence" / "readiness" / "external_readiness.json").write_text(json.dumps({
        "areas": {
            "g8_shadow_deployment": {"quantitative_progress": {"authorized_live_tickets": 0, "pilot_days_observed": 0, "preflight_passed_checks": 4}},
            "multilingual_generalization": {"quantitative_progress": {"best_verified_5seed_calibrated_ensemble_v3_ml_f1": 0.8118, "target_multilingual_macro_f1": 0.85}},
        }
    }))
    (tmp_path / "evidence" / "data_quality").mkdir(parents=True)
    (tmp_path / "evidence" / "data_quality" / "commercial_rights_ledger.json").write_text(json.dumps({"legal_review_completed": False, "overall_commercial_status": "RESEARCH_ONLY"}))
    (tmp_path / "evidence" / "research").mkdir(parents=True)
    (tmp_path / "evidence" / "research" / "locked_eval_protocol_v6.json").write_text(json.dumps({"collected_blind_rows": 0, "minimum_target_rows": 2400}))
    (tmp_path / "evidence" / "safety_eval").mkdir(parents=True)
    (tmp_path / "evidence" / "safety_eval" / "safety_tier_eval_report_v2.json").write_text(json.dumps({"blind_independent_evaluation_completed": False}))
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "commercial_artifact_manifest.json").write_text(json.dumps({"publication_enabled": False}))
    (tmp_path / "models" / "registry.json").write_text(json.dumps([{"version": "heuristic_fallback_v3", "lifecycle_state": "APPROVED"}]))

    manifest = {
        "schema_version": "final_readiness_v1",
        "gates": {
            g: {
                "status": status,
                "acceptance_criteria": ["test"],
                "current_value": "0",
                "required_value": "1",
                "evidence_path": "ev.json",
                "expected_sha256_lf": _sha_lf(ev),
                "test_date_utc": test_date,
                "owner": "owner",
                "remaining_blocker": "blocked" if status != "COMPLETE_VERIFIED" else "none",
                "next_action": "act",
            }
            for g in REQUIRED_GATES
        },
    }
    mp = tmp_path / "final_readiness.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mp


@pytest.mark.unit
def test_diagnostic_passes_when_truthful_and_strict_blocks_external(tmp_path: Path) -> None:
    mp = _make_repo(tmp_path, status="BLOCKED_EXTERNAL")
    now = datetime(2026, 12, 27, 19, 0, tzinfo=timezone.utc)
    diag = validate_final_readiness(mp, repo_root=tmp_path, strict=False, now_utc=now)
    assert diag["valid"] is True
    assert diag["release_ready"] is False
    assert diag["complete_gates"] == 0

    strict = validate_final_readiness(mp, repo_root=tmp_path, strict=True, now_utc=now)
    assert strict["valid"] is False
    assert len(strict["errors"]) == 9


@pytest.mark.unit
def test_blocks_fabricated_complete_verified_across_gates(tmp_path: Path) -> None:
    mp = _make_repo(tmp_path, status="COMPLETE_VERIFIED")
    res = validate_final_readiness(mp, repo_root=tmp_path, strict=True, now_utc=datetime(2026, 12, 27, 19, 0, tzinfo=timezone.utc))
    assert res["valid"] is False
    joined = "\n".join(res["errors"])
    for key in (
        "human_evaluation",
        "g8_shadow_pilot",
        "commercial_and_legal_clearance",
        "technical_validation",
        "blind_independent_evaluation",
        "model_promotion",
        "safety_and_security",
    ):
        assert key in joined


@pytest.mark.unit
def test_detects_missing_evidence_bad_sha_and_staleness(tmp_path: Path) -> None:
    mp = _make_repo(tmp_path, status="PARTIALLY_COMPLETE", test_date="2026-01-01T00:00:00Z")
    d = json.loads(mp.read_text(encoding="utf-8"))
    d["gates"]["software_development"]["expected_sha256_lf"] = "0" * 64
    d["gates"]["technical_validation"]["evidence_path"] = "does_not_exist.json"
    mp.write_text(json.dumps(d), encoding="utf-8")
    res = validate_final_readiness(mp, repo_root=tmp_path, strict=False, now_utc=datetime(2026, 12, 27, 19, 0, tzinfo=timezone.utc))
    assert res["valid"] is False
    assert any("SHA-256 mismatch" in e for e in res["errors"])
    assert any("not found" in e for e in res["errors"])
    assert len(res["warnings"]) == 9


@pytest.mark.unit
def test_safety_gate_follows_configured_evidence_path_dynamically(tmp_path: Path) -> None:
    mp = _make_repo(tmp_path, status="COMPLETE_VERIFIED")
    # Remove legacy v2 file and place a newer v4 report at configured evidence_path
    (tmp_path / "evidence" / "safety_eval" / "safety_tier_eval_report_v2.json").unlink()
    v4 = tmp_path / "evidence" / "safety_eval" / "safety_tier_eval_report_v4.json"
    v4.write_text(json.dumps({"blind_independent_evaluation_completed": False}), encoding="utf-8")
    d = json.loads(mp.read_text(encoding="utf-8"))
    d["gates"]["safety_and_security"]["evidence_path"] = "evidence/safety_eval/safety_tier_eval_report_v4.json"
    d["gates"]["safety_and_security"]["expected_sha256_lf"] = _sha_lf(v4)
    mp.write_text(json.dumps(d), encoding="utf-8")
    res = validate_final_readiness(mp, repo_root=tmp_path, strict=True, now_utc=datetime(2026, 12, 27, 19, 0, tzinfo=timezone.utc))
    assert res["valid"] is False
    assert any("safety_tier_eval_report_v4.json" in e for e in res["errors"])
