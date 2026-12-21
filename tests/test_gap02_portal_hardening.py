"""Hardening, immutability, security headers, rate-limit, qualification scorer,
and final evidence exporter tests for GAP-02 (isolated `tmp_path` only).
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from evaluation.annotation_dashboard import BlindAnnotationStore, build_fastapi_app
from evaluation.inter_annotator_agreement import CSV_COLUMNS, evaluate_human_annotation_csv
from scripts.evaluation.export_gap02_final_evidence import generate_final_evidence_package
from scripts.evaluation.reviewer_progress_dashboard import build_reviewer_progress_report
from scripts.evaluation.score_reviewer_qualification import score_qualification_responses


def _make_csv(csv_path: Path, n_per_cohort: int = 2) -> None:
    rows = []
    idx = 0
    for cohort in ("english", "hindi", "hinglish"):
        for _ in range(n_per_cohort):
            idx += 1
            rows.append(
                {
                    "sample_id": f"hard_{cohort[:2]}_{idx:03d}",
                    "split": "multilingual_test" if cohort != "english" else "natural_test",
                    "cohort": cohort,
                    "anonymized_ticket": f"[TEST_FIXTURE] {cohort} ticket #{idx}: UPI payment issue",
                    "ground_truth_category": "payment_failure",
                    "ground_truth_priority": "high",
                    "ground_truth_language": cohort,
                    "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                    "ground_truth_requires_human": "true",
                    "nexus_slm_pred_category": "payment_failure",
                    "nexus_slm_pred_priority": "high",
                    "nexus_slm_pred_language": cohort,
                    "nexus_slm_pred_requires_human": "true",
                    "nexus_slm_confidence": "0.92",
                    "human_annotation_category": "",
                    "human_annotation_priority": "",
                    "human_annotation_language": "",
                    "human_annotation_sentiment": "",
                    "human_annotation_requires_human": "",
                    "annotator_a_id": "",
                    "annotator_a_category": "",
                    "annotator_a_priority": "",
                    "annotator_a_language": "",
                    "annotator_a_sentiment": "",
                    "annotator_a_requires_human": "",
                    "annotator_a_timestamp": "",
                    "annotator_b_id": "",
                    "annotator_b_category": "",
                    "annotator_b_priority": "",
                    "annotator_b_language": "",
                    "annotator_b_sentiment": "",
                    "annotator_b_requires_human": "",
                    "annotator_b_timestamp": "",
                    "annotator_id": "",
                    "annotation_timestamp": "",
                    "adjudication_status": "PENDING",
                    "adjudication_notes": "",
                }
            )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_sqlite_wal_and_immutability_triggers(tmp_path: Path):
    csv_p = tmp_path / "t.csv"
    db_p = tmp_path / "t.sqlite3"
    _make_csv(csv_p, n_per_cohort=1)
    store = BlindAnnotationStore(csv_p, db_path=db_p)

    with sqlite3.connect(str(db_p)) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert mode.lower() == "wal"

    store.onboard_reviewer(
        annotator_id="rev_en_a",
        role="annotator_a",
        languages=["english"],
        consent_version="v2.2.0",
        coi_declared=True,
        no_ai_agreed=True,
        eligibility_verified=True,
        qualification_score=9,
        qualification_safety_passed=True,
    )
    store.onboard_reviewer(annotator_id="rev_en_b", role="annotator_b", languages=["english"])
    store.onboard_reviewer(annotator_id="adj_01", role="adjudicator", languages=["english"])

    sub_a = store.submit_blind_annotation(
        sample_id="hard_en_001",
        annotator_id="rev_en_a",
        slot="annotator_a",
        category="payment_failure",
        priority="high",
        language="english",
        sentiment="frustrated",
        requires_human=True,
    )
    store.submit_blind_annotation(
        sample_id="hard_en_001",
        annotator_id="rev_en_b",
        slot="annotator_b",
        category="billing",
        priority="medium",
        language="english",
        sentiment="negative",
        requires_human=False,
    )
    store.submit_adjudication(
        sample_id="hard_en_001",
        adjudicator_id="adj_01",
        category="payment_failure",
        priority="high",
        language="english",
        sentiment="frustrated",
        requires_human=True,
        notes="Resolved based on failed debit rubric.",
        require_all_five=True,
        require_reasoning=True,
    )

    # DB triggers block modifying or deleting original independent labels, adjudications, and audit_log
    with sqlite3.connect(str(db_p)) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("UPDATE independent_annotations SET category = 'general_query' WHERE annotation_id = ?", (sub_a["annotation_id"],))
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("DELETE FROM independent_annotations WHERE annotation_id = ?", (sub_a["annotation_id"],))
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("UPDATE adjudications SET final_category = 'general_query' WHERE sample_id = 'hard_en_001'")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("DELETE FROM adjudications WHERE sample_id = 'hard_en_001'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE audit_log SET actor_id = 'spoofed' WHERE seq = 1")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM audit_log WHERE seq = 1")

    # Flagging metadata update remains permitted
    flag_res = store.flag_annotation(annotation_id=sub_a["annotation_id"], admin_id="study_admin", reason="Audit sample spot check")
    assert flag_res["flagged_questionable"] is True
    assert store.verify_audit_chain()["valid"] is True


def test_production_fail_closed_security_headers_rate_limit_and_api_hardening(tmp_path: Path, monkeypatch):
    csv_p = tmp_path / "p.csv"
    db_p = tmp_path / "p.sqlite3"
    _make_csv(csv_p, n_per_cohort=1)

    # Fail-closed check in production mode
    monkeypatch.setenv("NEXUS_ENV", "production")
    with pytest.raises(RuntimeError, match="Refusing to start annotation portal"):
        build_fastapi_app(csv_p, db_path=db_p, require_auth=False)
    monkeypatch.delenv("NEXUS_ENV", raising=False)

    dummy_key = "hardening_admin_secret_key_min_32_chars"
    monkeypatch.setattr(
        "api.auth.get_config",
        lambda: SimpleNamespace(enforce_admin_auth=True, admin_api_key=dummy_key),
    )
    app = build_fastapi_app(csv_p, db_path=db_p, require_auth=True, rate_limit_per_minute=200)
    client = TestClient(app)
    admin_hdr = {"Authorization": f"Bearer {dummy_key}"}

    # Health & security headers
    rh = client.get("/health")
    assert rh.status_code == 200
    assert rh.headers["x-content-type-options"] == "nosniff"
    assert rh.headers["x-frame-options"] == "DENY"
    assert rh.headers["referrer-policy"] == "no-referrer"
    assert "strict-transport-security" in rh.headers
    assert "content-security-policy" in rh.headers

    # Status hides local filesystem csv_path and head hash
    rs = client.get("/api/status")
    assert rs.status_code == 200
    assert "csv_path" not in rs.json()
    assert "head_hash" not in rs.json()["audit_chain"]
    assert rs.headers["cache-control"] == "no-store"

    # Onboard, assign, verify cohort-filtered fallback, and test self-progress isolation
    tok_en = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_hdr,
        json={
            "annotator_id": "rev_en_01",
            "role": "annotator_a",
            "languages": ["english"],
            "coi_declared": True,
            "no_ai_agreed": True,
            "eligibility_verified": True,
            "qualification_score": 10,
            "qualification_safety_passed": True,
        },
    ).json()["api_token"]
    tok_hi = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_hdr,
        json={"annotator_id": "rev_hi_01", "role": "annotator_b", "languages": ["hindi"]},
    ).json()["api_token"]

    nxt_en = client.get("/api/next", params={"annotator_id": "rev_en_01"}, headers={"X-Reviewer-Token": tok_en}).json()["sample"]
    assert nxt_en["cohort"] == "english"

    # Self progress works only for own ID
    assert client.get("/api/me/progress", params={"annotator_id": "rev_en_01"}, headers={"X-Reviewer-Token": tok_en}).status_code == 200
    assert client.get("/api/me/progress", params={"annotator_id": "rev_hi_01"}, headers={"X-Reviewer-Token": tok_en}).status_code == 403

    # Missing required language/sentiment rejected on HTTP /api/submit
    bad_5 = client.post(
        "/api/submit",
        headers={"X-Reviewer-Token": tok_en},
        json={
            "sample_id": "hard_en_001",
            "annotator_id": "rev_en_01",
            "slot": "annotator_a",
            "category": "payment_failure",
            "priority": "high",
            "requires_human": True,
        },
    )
    assert bad_5.status_code == 422

    # format= alias on export works
    rexp = client.get("/api/admin/export?format=csv&include_model_predictions=false", headers=admin_hdr)
    assert rexp.status_code == 200
    assert "nexus_slm_pred_category" not in rexp.text.splitlines()[0]

    # Token rotate invalidates old token; revoke blocks new token
    rot = client.post("/api/admin/reviewers/rotate-token", headers=admin_hdr, json={"annotator_id": "rev_hi_01", "token_ttl_hours": 24})
    assert rot.status_code == 200
    new_tok_hi = rot.json()["api_token"]
    assert new_tok_hi != tok_hi
    assert client.get("/api/me/progress", params={"annotator_id": "rev_hi_01"}, headers={"X-Reviewer-Token": tok_hi}).status_code == 403
    assert client.get("/api/me/progress", params={"annotator_id": "rev_hi_01"}, headers={"X-Reviewer-Token": new_tok_hi}).status_code == 200

    rev = client.post("/api/admin/reviewers/revoke", headers=admin_hdr, json={"annotator_id": "rev_hi_01", "reason": "security_test"})
    assert rev.status_code == 200
    assert rev.json()["status"] == "REVOKED"
    assert client.get("/api/me/progress", params={"annotator_id": "rev_hi_01"}, headers={"X-Reviewer-Token": new_tok_hi}).status_code == 403

    # Admin backup + audit verify endpoints
    assert client.get("/api/admin/audit/verify", headers=admin_hdr).json()["valid"] is True
    assert client.post("/api/admin/backup", headers=admin_hdr).status_code == 200

    # Rate limit returns 429
    rl_app = build_fastapi_app(csv_p, db_path=tmp_path / "rl.sqlite3", require_auth=True, rate_limit_per_minute=2)
    rl_client = TestClient(rl_app)
    assert rl_client.get("/api/status").status_code == 200
    assert rl_client.get("/api/status").status_code == 200
    assert rl_client.get("/api/status").status_code == 429


def test_read_only_progress_does_not_rewrite_csv(tmp_path: Path):
    csv_p = tmp_path / "ro.csv"
    db_p = tmp_path / "ro.sqlite3"
    _make_csv(csv_p, n_per_cohort=1)
    store = BlindAnnotationStore(csv_p, db_path=db_p)
    before_sha = hashlib.sha256(csv_p.read_bytes()).hexdigest()
    store.get_progress_summary()
    after_sha = hashlib.sha256(csv_p.read_bytes()).hexdigest()
    assert before_sha == after_sha


def test_qualification_quiz_scorer():
    quiz = json.loads(Path("evaluation/human_evaluation/recruitment_package/qualification_assessment.json").read_text(encoding="utf-8"))
    perfect = {
        it["id"]: {"category": it["expected_category"], "priority": it["expected_priority"], "requires_human": it["expected_requires_human"]}
        for it in quiz["items"]
    }
    assert score_qualification_responses(perfect)["passed"] is True

    # 9/10 category but missed 1 mandatory safety item -> REJECT
    miss_safety = json.loads(json.dumps(perfect))
    miss_safety["qual_03"]["requires_human"] = False
    miss_safety["qual_01"]["category"] = "billing"
    res_fail_safety = score_qualification_responses(miss_safety)
    assert res_fail_safety["passed"] is False
    assert res_fail_safety["safety_requires_human_correct"] == 2

    # 7/10 category -> REJECT
    low_cat = json.loads(json.dumps(perfect))
    for k in ("qual_01", "qual_02", "qual_04"):
        low_cat[k]["category"] = "general_query"
    assert score_qualification_responses(low_cat)["passed"] is False


def test_final_evidence_exporter_generates_10_files_honestly(tmp_path: Path):
    csv_p = tmp_path / "ev.csv"
    db_p = tmp_path / "ev.sqlite3"
    out_dir = tmp_path / "evidence_pkg"
    _make_csv(csv_p, n_per_cohort=1)
    res = generate_final_evidence_package(csv_path=csv_p, db_path=db_p, out_dir=out_dir)
    assert res["lifecycle_status"] == "BLOCKED_EXTERNAL_DEPENDENCY"
    assert res["individual_submissions"] == 0
    assert res["complete_paired_samples"] == 0

    expected = [
        "FINAL_HUMAN_EVALUATION_REPORT.md",
        "IAA_REPORT.md",
        "MODEL_VS_HUMAN_REPORT.md",
        "ADJUDICATION_REPORT.md",
        "REVIEWER_COHORT_SUMMARY.json",
        "HUMAN_COLLECTION_FINAL_STATUS.json",
        "FINAL_ANNOTATION_MANIFEST.json",
        "DATA_INTEGRITY_REPORT.md",
        "SECURITY_AND_AUDIT_CHAIN_REPORT.md",
        "checksums.sha256",
    ]
    for name in expected:
        assert (out_dir / name).exists(), f"Missing {name}"

    # Verify checksums.sha256 matches actual bytes
    for line in (out_dir / "checksums.sha256").read_text(encoding="utf-8").strip().splitlines():
        expected_sha, fname = line.split("  ", 1)
        actual_sha = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        assert actual_sha == expected_sha

    # Verify IAA bundle includes confusion matrices & class prevalence on paired fixture
    store = BlindAnnotationStore(csv_p, db_path=db_p)
    store.onboard_reviewer(annotator_id="ann_a", role="annotator_a", languages=["english"])
    store.onboard_reviewer(annotator_id="ann_b", role="annotator_b", languages=["english"])
    store.submit_blind_annotation(
        sample_id="hard_en_001", annotator_id="ann_a", slot="annotator_a",
        category="payment_failure", priority="high", language="english", sentiment="frustrated", requires_human=True,
    )
    store.submit_blind_annotation(
        sample_id="hard_en_001", annotator_id="ann_b", slot="annotator_b",
        category="payment_failure", priority="high", language="english", sentiment="frustrated", requires_human=True,
    )
    summ = evaluate_human_annotation_csv(csv_p, required_count=1, min_kappa=0.80, db_path=db_p)
    assert summ["total_individual_submissions"] == 2
    assert "confusion_matrices" in summ["iaa"]
    assert "class_prevalence" in summ["iaa"]
    assert summ["model_vs_human"]["escalation_f1"] == 1.0
    assert summ["model_vs_human"]["critical_false_negatives"] == 0
    rep = build_reviewer_progress_report(csv_path=csv_p, db_path=db_p)
    assert rep["total_individual_submissions"] == 2
    assert rep["gate_checks"]["roster_6_primary_1_adjudicator"] is False


def test_annotation_portal_dockerfile_avoids_ds0031_and_preserves_runtime_auth():
    """Regression test for Trivy DS-0031: auth policy env must stay at runtime, never baked into Dockerfile ENV."""
    import yaml

    from src.utils.config import AppConfig

    dockerfile_path = Path("deploy/annotation_portal/Dockerfile.annotation_portal")
    compose_path = Path("deploy/annotation_portal/docker-compose.annotation.yml")
    df_text = dockerfile_path.read_text(encoding="utf-8")

    # 1. Parse logical instructions (joining backslash-continued lines) and check ENV / ARG blocks.
    logical_lines: list[str] = []
    buf = ""
    for raw in df_text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            buf += stripped
            logical_lines.append(buf.strip())
            buf = ""
    if buf.strip():
        logical_lines.append(buf.strip())

    env_and_arg_lines = [ln for ln in logical_lines if ln.upper().startswith(("ENV ", "ARG "))]
    for ln in env_and_arg_lines:
        assert "NEXUS_ENFORCE_ADMIN_AUTH" not in ln.upper(), f"DS-0031 regression: {ln}"
        assert "NEXUS_ADMIN_KEY" not in ln.upper(), f"Secret regression: {ln}"

    # 2. Startup command must retain --require-auth and run as non-root nexususer.
    cmd_lines = [ln for ln in logical_lines if ln.upper().startswith("CMD ")]
    assert len(cmd_lines) == 1
    assert "--require-auth" in cmd_lines[0]
    assert any(ln == "USER nexususer" for ln in logical_lines)
    assert any("NEXUS_ENV=production" in ln for ln in env_and_arg_lines)

    # 3. Docker Compose must retain NEXUS_ENFORCE_ADMIN_AUTH=true and mandatory runtime NEXUS_ADMIN_KEY.
    compose_cfg = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    portal_svc = compose_cfg["services"]["annotation-portal"]
    env_entries = [str(e) for e in portal_svc.get("environment", [])]
    assert "NEXUS_ENFORCE_ADMIN_AUTH=true" in env_entries
    assert "NEXUS_ENV=production" in env_entries
    assert any(e.startswith("NEXUS_ADMIN_KEY=${NEXUS_ADMIN_KEY:?") for e in env_entries)
    assert "no-new-privileges:true" in portal_svc.get("security_opt", [])
    assert "ALL" in portal_svc.get("cap_drop", [])

    # 4. Production AppConfig must default enforce_admin_auth=True and fail closed if disabled or secret missing.
    with pytest.raises(ValueError, match="cannot be disabled in production"):
        AppConfig(env="production", admin_api_key="", enforce_admin_auth=False)
    with pytest.raises(ValueError, match="is missing in production"):
        AppConfig(env="production", admin_api_key="", enforce_admin_auth=True)
    cfg_ok = AppConfig(env="production", admin_api_key="x" * 40)
    assert cfg_ok.enforce_admin_auth is True
