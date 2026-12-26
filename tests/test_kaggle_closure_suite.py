"""Regression & unit tests for Kaggle closure modules and newly patched GAP-02/G8/privacy fixes."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from api.reviewer_portal import router as reviewer_router
from evaluation.annotation_dashboard import build_fastapi_app
from evaluation.canonical_store import CanonicalAnnotationStore
from evaluation.inter_annotator_agreement import validate_annotator_provenance
from nexus.human_eval_portal import HumanEvalPortalStore
from scripts.kaggle_closure.calibration import (
    compute_brier_score,
    compute_ece,
    fit_temperature_scaling,
    optimize_abstention_threshold,
)
from scripts.kaggle_closure.checkpoint_manager import (
    CheckpointEntry,
    CheckpointManager,
    ExecutionLedger,
    atomic_write_json,
)
from scripts.kaggle_closure.duplicate_detection import _classify_pair, transliterate_deva_lite
from scripts.kaggle_closure.model_training import (
    FocalLoss,
    GPUJob,
    GPUJobQueue,
    build_discriminative_optimizer_groups,
    safe_hinglish_spell_variant,
    select_training_strategy,
)
from scripts.kaggle_closure.paths import resolve_closure_paths
from scripts.kaggle_closure.report_generator import REQUIRED_REPORTS, package_closure_bundle
from scripts.kaggle_closure.safety_audit import evaluate_promotion_gate
from src.pilot.preflight import run_deployment_preflight
from src.pilot.privacy_redactor import PrivacyRedactor
from src.pilot.qa_roster import ShadowQARoster
from src.pilot.shadow_pipeline import ShadowPipeline


@pytest.mark.unit
def test_checkpoint_manager_strict_resume_validation(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path / "manifest.json", tmp_path / "ckpts")
    ckpt_file = tmp_path / "ckpts" / "last.pt"
    ckpt_file.write_bytes(b"weights")
    from scripts.kaggle_closure.checkpoint_manager import config_fingerprint, sha256_file

    cfg = {"lr": 2e-5, "epochs": 3}
    eid = mgr.make_experiment_id(
        model="muril_cls", dataset_version="v5", dataset_checksum="abcdef123456", seed=42, training_config=cfg
    )
    mgr.register(
        CheckpointEntry(
            experiment_id=eid,
            model="muril_cls",
            dataset_version="v5",
            dataset_checksum="abcdef123456",
            split_id="ml_v5",
            seed=42,
            model_revision="rev1",
            tokenizer_revision="rev1",
            config_sha256=config_fingerprint(cfg),
            training_config=cfg,
            has_optimizer_state=True,
            has_scheduler_state=True,
            epoch=1,
            global_step=10,
            best_val_metric=0.71,
            best_checkpoint_path=str(ckpt_file),
            best_checkpoint_sha256=sha256_file(ckpt_file),
            last_checkpoint_path=str(ckpt_file),
            last_checkpoint_sha256=sha256_file(ckpt_file),
            gpu_info={"name": "cpu"},
            peak_vram_mb=0.0,
            completion_status="IN_PROGRESS",
            updated_at_utc="2026-12-26T00:00:00Z",
        )
    )
    ok, reason, _ = mgr.can_resume(experiment_id=eid, dataset_checksum="abcdef123456", training_config=cfg)
    assert ok and reason == "resume_eligible"
    ok_d, reason_d, _ = mgr.can_resume(experiment_id=eid, dataset_checksum="wrong_sha", training_config=cfg)
    assert not ok_d and reason_d == "dataset_checksum_mismatch"
    ok_c, reason_c, _ = mgr.can_resume(experiment_id=eid, dataset_checksum="abcdef123456", training_config={"lr": 5e-5})
    assert not ok_c and reason_c == "config_fingerprint_mismatch"
    ckpt_file.write_bytes(b"corrupted")
    ok_h, reason_h, _ = mgr.can_resume(experiment_id=eid, dataset_checksum="abcdef123456", training_config=cfg)
    assert not ok_h and reason_h == "checkpoint_sha256_corrupted"


@pytest.mark.unit
def test_execution_ledger_rejects_invalid_states(tmp_path: Path) -> None:
    ledger = ExecutionLedger(tmp_path / "ledger.json", commit_sha="abc123")
    with pytest.raises(ValueError):
        ledger.record_task(
            task_id="t1",
            workstream="A",
            status="FAKE_COMPLETE",
            start_time_utc="t0",
            end_time_utc="t1",
            inputs=[],
            outputs=[],
        )
    rec = ledger.record_task(
        task_id="t2",
        workstream="A",
        status="BLOCKED_EXTERNAL_DEPENDENCY",
        start_time_utc="t0",
        end_time_utc="t1",
        inputs=[],
        outputs=[],
        external_dependencies=["partner_dpa"],
    )
    assert rec["status"] == "BLOCKED_EXTERNAL_DEPENDENCY"
    assert json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))["tasks"]["t2"]["commit_sha"] == "abc123"


@pytest.mark.unit
def test_gpu_job_queue_and_training_helpers() -> None:
    with pytest.raises(ValueError):
        GPUJobQueue(max_parallel_per_gpu=2)
    q = GPUJobQueue(max_parallel_per_gpu=1)
    order: list[str] = []
    q.enqueue(GPUJob("j1", "muril_cls", 7, 10.0, lambda: (order.append("j1") or {"ok": True})))
    q.enqueue(GPUJob("j2", "hing_roberta_cls", 7, 8.0, lambda: (order.append("j2") or {"ok": True})))
    out = q.run_all()
    assert order == ["j1", "j2"]
    assert all(r["status"] == "COMPLETED" for r in out)

    loss_fn = FocalLoss(gamma=2.0, label_smoothing=0.05)
    loss = loss_fn(torch.randn(4, 14), torch.tensor([0, 3, 7, 13]))
    assert torch.isfinite(loss)

    tiny = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 14))
    groups = build_discriminative_optimizer_groups(tiny)
    assert len(groups) == 4
    assert select_training_strategy(3.8, "muril_cls")["mode"] == "frozen_encoder_or_linear_head_only"
    assert select_training_strategy(15.0, "hing_roberta_cls")["mode"] == "full_fine_tuning"

    safety_text = "Unauthorized fraud OTP stolen from my account!"
    assert safe_hinglish_spell_variant(safety_text, seed=1) == safety_text


@pytest.mark.unit
def test_calibration_and_promotion_gate() -> None:
    rng = np.random.default_rng(42)
    logits = rng.normal(size=(60, 4))
    labels = np.argmax(logits + rng.normal(scale=0.3, size=(60, 4)), axis=1)
    fit = fit_temperature_scaling(logits, labels)
    assert 0.1 <= fit["temperature"] <= 10.0
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    assert 0.0 <= compute_ece(probs, labels) <= 1.0
    assert 0.0 <= compute_brier_score(probs, labels) <= 2.0
    thr = optimize_abstention_threshold(probs, labels, target_error_rate=0.5)
    assert 0.30 <= thr["threshold"] <= 0.99

    # Promotion gate MUST refuse even with high F1 if external gates fail
    gate = evaluate_promotion_gate(
        g2_ml_macro_f1=0.90,
        g5_safety_passed=True,
        human_eval_pairs=0,
        commercial_rights_verified=False,
        g8_shadow_tickets=0,
    )
    assert not gate["promoted"]
    assert gate["active_default_policy"] == "HumanEscalationPolicy V3.1"


@pytest.mark.unit
def test_duplicate_classification_and_bundle_safety(tmp_path: Path) -> None:
    cls_name, _, _ = _classify_pair(
        raw_eq=False,
        norm_eq=True,
        char_sim=1.0,
        word_sim=1.0,
        xscript_sim=1.0,
        lang_a="english",
        lang_b="english",
        label_a="billing",
        label_b="refund_request",
        skel_eq=True,
        is_cross_split=True,
        leakage_type="cross_split_train_eval_leak",
    )
    assert cls_name == "label_conflict"
    assert "mera" == transliterate_deva_lite("मेरा")

    paths = resolve_closure_paths(repo_root=Path.cwd(), output_root=tmp_path / "out")
    paths.ensure_dirs()
    for fn in REQUIRED_REPORTS:
        (paths.reports_dir / fn).write_text("# report\n", encoding="utf-8")
    atomic_write_json(paths.environment_dir / "kaggle_runtime_report.json", {"ok": True})
    bundle = package_closure_bundle(paths)
    assert bundle["valid"]
    with zipfile.ZipFile(bundle["bundle_path"], "r") as zf:
        assert not any(".env" in n for n in zf.namelist())


@pytest.mark.unit
def test_gap02_patches_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # PATCH-GAP02-07: glm & ai_judge blocked
    assert not validate_annotator_provenance("glm_eval_01")[0]
    assert not validate_annotator_provenance("ai_judge_99")[0]

    # PATCH-GAP02-04: HumanEvalPortalStore blocks synthetic reviewer IDs
    he_store = HumanEvalPortalStore(tmp_path / "he_v2")
    with pytest.raises(ValueError):
        he_store.onboard_reviewer("ai_judge_01", "annotator_a", ["english"], True)

    # PATCH-GAP02-02: strict qualification gate on CanonicalAnnotationStore
    csv_p = tmp_path / "eval.csv"
    db_p = tmp_path / "eval.sqlite3"
    store = CanonicalAnnotationStore(csv_p, db_path=db_p)
    with pytest.raises(ValueError):
        store.onboard_reviewer(
            annotator_id="human_qual_fail",
            role="annotator_a",
            languages=["english"],
            enforce_qualification=True,
            qualification_score=5,
            qualification_safety_passed=False,
        )
    ok_rev = store.onboard_reviewer(
        annotator_id="human_qual_ok",
        role="annotator_a",
        languages=["english"],
        coi_declared=True,
        no_ai_agreed=True,
        eligibility_verified=True,
        qualification_score=9,
        qualification_safety_passed=True,
        enforce_qualification=True,
    )
    assert ok_rev["status"] == "ACTIVE"

    # PATCH-GAP02-05: admin export logs audit entry & study_admin excluded from /api/queue
    monkeypatch.setenv("NEXUS_ADMIN_KEY", "test-admin-key-with-at-least-32-chars-ok")
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key-with-at-least-32-chars-ok")
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    from src.utils.config import get_config

    monkeypatch.setattr(get_config(), "admin_api_key", "test-admin-key-with-at-least-32-chars-ok", raising=False)
    monkeypatch.setattr(get_config(), "enforce_admin_auth", True, raising=False)
    app = build_fastapi_app(csv_p, db_path=db_p, require_auth=True)
    client = TestClient(app)
    r_exp = client.get(
        "/api/admin/export?fmt=json",
        headers={"Authorization": "Bearer test-admin-key-with-at-least-32-chars-ok"},
    )
    assert r_exp.status_code == 200
    assert any(e["action"] == "EXPORT_RECORDS" for e in store.verify_audit_chain().get("entries_list", []) or []) or store.verify_audit_chain()["entries"] >= 2

    admin_rev = store.onboard_reviewer(annotator_id="study_adm_01", role="study_admin", languages=["english"])
    r_q = client.get("/api/queue?annotator_id=study_adm_01", headers={"X-Reviewer-Token": admin_rev["api_token"]})
    assert r_q.status_code == 403

    # PATCH-GAP02-03: /human-eval/v2/canonical/status redacts csv_path and head_hash
    monkeypatch.setenv("NEXUS_CANONICAL_EVAL_CSV", str(csv_p))
    from fastapi import FastAPI

    mini = FastAPI()
    mini.include_router(reviewer_router)
    r_stat = TestClient(mini).get("/human-eval/v2/canonical/status")
    assert r_stat.status_code == 200
    body = r_stat.json()
    assert "csv_path" not in body
    assert "head_hash" not in body.get("audit_chain", {})


@pytest.mark.unit
def test_g8_and_privacy_redactor_patches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # CODE-AUDIT-05: international phone redacted as [PHONE_REDACTED], not +[REDACTED_AADHAAR]
    scrubbed, counts = PrivacyRedactor.redact_sensitive_data("Call me on +919876543210 ASAP")
    assert "[PHONE_REDACTED]" in scrubbed
    assert "AADHAAR" not in scrubbed
    assert counts["phone"] >= 1

    # CODE-AUDIT-02 & CODE-AUDIT-06: bare VAULT_ADDR must NOT pass Check 7; unwritable/missing telemetry dir fails Check 12
    monkeypatch.setenv("VAULT_ADDR", "https://vault.example.internal")
    monkeypatch.setenv("NEXUS_VAULT_SECRETS_DIR", str(tmp_path / "missing_secrets"))
    monkeypatch.setenv("TELEMETRY_LOG_FILE", str(tmp_path / "no_such_dir" / "telemetry.jsonl"))
    pf = run_deployment_preflight(target_environment="AUTHORIZED_PRODUCTION_SHADOW", ping_live_redis=False)
    assert not pf["checks"]["7_vault_secret_management"]["passed"]
    assert not pf["checks"]["12_monitoring_backup_and_qa_roster"]["telemetry_dir_ready"]
    assert any("Telemetry directory" in i for i in pf["checks"]["12_monitoring_backup_and_qa_roster"]["issues"])

    # CODE-AUDIT-04: purge_expired_records removes expired shadow_reviews and old .jsonl.1 backup
    log_dir = tmp_path / "shadow"
    log_dir.mkdir()
    pred_log = log_dir / "pred.jsonl"
    rot_log = log_dir / "pred.jsonl.1"
    rot_log.write_text('{"old": true}\n', encoding="utf-8")
    old_ts = 1_500_000_000
    os.utime(rot_log, (old_ts, old_ts))
    pipe = ShadowPipeline(
        audit_log_path=str(log_dir / "esc.jsonl"),
        predictions_log_path=str(pred_log),
        reviews_log_path=str(log_dir / "rev.jsonl"),
        db_path=str(log_dir / "shadow.sqlite3"),
        environment_mode="LOCAL_SIMULATION",
        hmac_salt="unit-test-hmac-salt-with-32-chars-minimum",
    )
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(str(pipe.db_path))) as conn:
        conn.execute(
            "INSERT INTO shadow_reviews (review_id, ticket_id, environment_mode, reviewer_id, agreed_with_prediction, override, created_at) "
            "VALUES ('r_old', 't1', 'LOCAL_SIMULATION', 'rev1', 1, 0, '2020-01-01T00:00:00+00:00')"
        )
        conn.commit()
    purged = pipe.purge_expired_records(retention_days=30)
    assert purged["reviews_removed"] == 1
    assert purged["rotated_backups_removed"] == 1

    # CODE-AUDIT-03: ShadowQARoster authentication required on POST /shadow/review in AUTHORIZED_STAGING
    qa_db = log_dir / "qa_roster.sqlite3"
    roster = ShadowQARoster(qa_db)
    member = roster.register_reviewer(
        reviewer_id="qa_rev_01",
        role="shadow_reviewer",
        assignment_scope="AUTHORIZED_STAGING",
        languages=["english"],
    )
    auth_res = roster.authenticate_reviewer(
        member["api_token"], required_scope="AUTHORIZED_STAGING", allowed_roles=["shadow_reviewer"]
    )
    assert auth_res["reviewer_id"] == "qa_rev_01"

    # End-to-end HTTP check: POST /shadow/review in AUTHORIZED_STAGING requires X-Nexus-QA-Token
    from fastapi import FastAPI

    from api import shadow as shadow_mod

    stg_pipe = ShadowPipeline(
        audit_log_path=str(log_dir / "stg_esc.jsonl"),
        predictions_log_path=str(log_dir / "stg_pred.jsonl"),
        reviews_log_path=str(log_dir / "stg_rev.jsonl"),
        db_path=str(log_dir / "shadow.sqlite3"),
        environment_mode="AUTHORIZED_STAGING",
        authorization_granted=True,
        hmac_salt="unit-test-hmac-salt-with-32-chars-minimum",
    )
    monkeypatch.setattr(shadow_mod, "_shadow_pipeline_instance", stg_pipe)
    from src.utils.config import get_config

    monkeypatch.setattr(get_config(), "admin_api_key", "test-admin-key-with-at-least-32-chars-ok", raising=False)
    monkeypatch.setattr(get_config(), "enforce_admin_auth", True, raising=False)
    s_app = FastAPI()
    s_app.include_router(shadow_mod.router)
    sc = TestClient(s_app)
    hdrs = {"Authorization": "Bearer test-admin-key-with-at-least-32-chars-ok"}
    r_missing = sc.post(
        "/shadow/review",
        headers=hdrs,
        json={"ticket_id": "t_1", "reviewer_id": "qa_rev_01", "agreed_with_prediction": True},
    )
    assert r_missing.status_code == 401
    assert r_missing.headers.get("X-Nexus-Ticket-Mutated") == "false"
    r_bad_tok = sc.post(
        "/shadow/review",
        headers={**hdrs, "X-Nexus-QA-Token": "wrong-token"},
        json={"ticket_id": "t_1", "reviewer_id": "qa_rev_01", "agreed_with_prediction": True},
    )
    assert r_bad_tok.status_code == 403
    assert r_bad_tok.headers.get("X-Nexus-Ticket-Mutated") == "false"
