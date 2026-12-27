"""Comprehensive lifecycle, concurrency, crash-recovery, auth, and IAA tests for GAP-02."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evaluation.annotation_dashboard import build_fastapi_app
from evaluation.canonical_store import CanonicalAnnotationStore
from evaluation.inter_annotator_agreement import (
    _compute_iaa_bundle,
    evaluate_human_annotation_csv,
    write_annotation_template_csv,
)


def _mini_rows() -> list[dict[str, object]]:
    rows = []
    for idx in range(6):
        cohort = ("english", "hindi", "hinglish")[idx % 3]
        rows.append(
            {
                "sample_id": f"t_{idx:03d}",
                "split": "natural_test" if cohort == "english" else "multilingual_test",
                "cohort": cohort,
                "anonymized_ticket": f"Synthetic unit-test ticket {idx} for {cohort} refund check",
                "ground_truth_category": "refund_request",
                "ground_truth_priority": "medium",
                "ground_truth_language": cohort,
                "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                "ground_truth_requires_human": "false",
                "nexus_slm_pred_category": "refund_request",
                "nexus_slm_pred_priority": "medium",
                "nexus_slm_pred_language": cohort,
                "nexus_slm_pred_requires_human": "false",
                "nexus_slm_confidence": "0.91",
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
    return rows


def test_full_10_step_lifecycle_blindness_immutability_and_verified_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.utils.config import reload_config

    admin_key = "unit-test-gap02-admin-key-min-32-chars-ok"
    monkeypatch.setenv("NEXUS_ENV", "test")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", admin_key)
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    reload_config()

    csv_path = tmp_path / "study.csv"
    db_path = tmp_path / "study.sqlite3"
    write_annotation_template_csv(csv_path, rows=_mini_rows())
    app = build_fastapi_app(csv_path=csv_path, db_path=db_path, require_auth=True, rate_limit_per_minute=200)
    admin_h = {"Authorization": f"Bearer {admin_key}"}

    with TestClient(app) as client:
        # 1. Admin creates reviewers (6 primary + 1 adjudicator)
        tokens: dict[str, str] = {}
        for cohort, pair in (("english", ("rev_en_1", "rev_en_2")), ("hindi", ("rev_hi_1", "rev_hi_2")), ("hinglish", ("rev_hg_1", "rev_hg_2"))):
            for slot_idx, rid in enumerate(pair):
                r = client.post(
                    "/api/admin/reviewers/onboard",
                    headers=admin_h,
                    json={
                        "annotator_id": rid,
                        "role": "annotator_a" if slot_idx == 0 else "annotator_b",
                        "languages": [cohort],
                        "consent_acknowledged": True,
                        "coi_declared": True,
                        "no_ai_agreed": True,
                        "eligibility_verified": True,
                        "qualification_score": 9,
                        "qualification_safety_passed": True,
                    },
                )
                assert r.status_code == 200, r.text
                tokens[rid] = r.json()["api_token"]

        r_adj = client.post(
            "/api/admin/reviewers/onboard",
            headers=admin_h,
            json={
                "annotator_id": "adj_lead_01",
                "role": "adjudicator",
                "languages": ["english", "hindi", "hinglish"],
                "consent_acknowledged": True,
                "coi_declared": True,
                "no_ai_agreed": True,
                "eligibility_verified": True,
                "qualification_score": 10,
                "qualification_safety_passed": True,
            },
        )
        assert r_adj.status_code == 200, r_adj.text
        adj_tok = r_adj.json()["api_token"]

        # 2. Balanced blind assignment
        r_asgn = client.post("/api/admin/assign/balanced", headers=admin_h, json={"seed": 42})
        assert r_asgn.status_code == 200, r_asgn.text
        assert r_asgn.json()["assigned_slots"] == 12

        # 3. Reviewer fetches blind ticket — verify model prediction & GT strictly stripped
        nxt = client.get("/api/next?annotator_id=rev_en_1", headers={"X-Reviewer-Token": tokens["rev_en_1"]})
        assert nxt.status_code == 200
        sample = nxt.json()["sample"]
        assert sample is not None
        assert "nexus_slm_pred_category" not in sample
        assert "ground_truth_category" not in sample
        assert "annotator_b" not in sample
        sid_en = sample["sample_id"]
        slot_en = sample["assigned_slot"]

        # 4. Reviewer submits annotation
        sub1 = client.post(
            "/api/submit",
            headers={"X-Reviewer-Token": tokens["rev_en_1"]},
            json={
                "sample_id": sid_en,
                "annotator_id": "rev_en_1",
                "slot": slot_en,
                "category": "refund_request",
                "priority": "medium",
                "language": "english",
                "sentiment": "negative",
                "requires_human": False,
                "notes": "Customer email leak@example.com should be redacted.",
            },
        )
        assert sub1.status_code == 200, sub1.text
        assert sub1.json()["adjudication_status"] == "AWAITING_SECOND_ANNOTATOR"

        # 5. Duplicate submission rejected
        dup = client.post(
            "/api/submit",
            headers={"X-Reviewer-Token": tokens["rev_en_1"]},
            json={
                "sample_id": sid_en,
                "annotator_id": "rev_en_1",
                "slot": slot_en,
                "category": "billing",
                "priority": "high",
                "language": "english",
                "sentiment": "negative",
                "requires_human": True,
            },
        )
        assert dup.status_code == 400

        # 6. Second reviewer cannot see first reviewer's answer when fetching the same sample
        q2 = client.get("/api/queue?annotator_id=rev_en_2", headers={"X-Reviewer-Token": tokens["rev_en_2"]})
        assert q2.status_code == 200
        peer_item = next(x for x in q2.json()["queue"] if x["sample_id"] == sid_en)
        assert "refund_request" not in str(peer_item)
        assert "rev_en_1" not in str(peer_item)

        # Submit disagreeing annotation to trigger adjudication
        sub2 = client.post(
            "/api/submit",
            headers={"X-Reviewer-Token": tokens["rev_en_2"]},
            json={
                "sample_id": sid_en,
                "annotator_id": "rev_en_2",
                "slot": peer_item["assigned_slot"],
                "category": "billing",
                "priority": "high",
                "language": "english",
                "sentiment": "frustrated",
                "requires_human": True,
            },
        )
        assert sub2.status_code == 200
        assert sub2.json()["adjudication_status"] == "PENDING_ADJUDICATION"

        # 7. Completed pair eligible for IAA (evaluate with required_count=1 on isolated test CSV)
        iaa_res = evaluate_human_annotation_csv(csv_path, required_count=1, db_path=db_path)
        assert iaa_res["paired_independent_annotations"] == 1
        assert iaa_res["disagreement_count"] == 1
        assert iaa_res["pending_adjudication_count"] == 1

        # 8. Adjudication queue shows disagreement; primary reviewer forbidden
        unauth_adj = client.get(
            "/api/adjudication/queue?adjudicator_id=rev_en_1",
            headers={"X-Reviewer-Token": tokens["rev_en_1"]},
        )
        assert unauth_adj.status_code == 403

        adj_q = client.get(
            "/api/adjudication/queue?adjudicator_id=adj_lead_01",
            headers={"X-Reviewer-Token": adj_tok},
        )
        assert adj_q.status_code == 200
        assert len(adj_q.json()["queue"]) == 1
        assert "leak@example.com" not in str(adj_q.json()["queue"][0])

        # 9. Adjudication recorded immutably
        adj_sub = client.post(
            "/api/adjudication/submit",
            headers={"X-Reviewer-Token": adj_tok},
            json={
                "sample_id": sid_en,
                "adjudicator_id": "adj_lead_01",
                "category": "refund_request",
                "priority": "medium",
                "language": "english",
                "sentiment": "negative",
                "requires_human": False,
                "notes": "Rubric v2.2.0 classifies money-back requests as refund_request.",
            },
        )
        assert adj_sub.status_code == 200
        assert adj_sub.json()["adjudication_status"] == "ADJUDICATED"

        # Trigger blocks direct mutation of adjudication row
        conn = sqlite3.connect(db_path)
        try:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("UPDATE adjudications SET final_category='billing' WHERE sample_id=?", (sid_en,))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("DELETE FROM independent_annotations WHERE sample_id=?", (sid_en,))
        finally:
            conn.close()

        # 10. Verified export with SHA-256 checksum & audit-chain integrity check
        exp = client.get("/api/admin/export?fmt=json&include_integrity=true", headers=admin_h)
        assert exp.status_code == 200
        bundle = exp.json()
        assert bundle["integrity_verified"] is True
        assert bundle["audit_chain"]["valid"] is True
        actual_sha = hashlib.sha256(bundle["content"].encode("utf-8")).hexdigest()
        assert actual_sha == bundle["content_sha256"]
        assert exp.headers["X-Nexus-Export-SHA256"] == actual_sha
        assert exp.headers["X-Nexus-Audit-Chain-Valid"] == "true"


def test_concurrent_submissions_and_csv_sync_safety(tmp_path: Path) -> None:
    csv_path = tmp_path / "conc.csv"
    db_path = tmp_path / "conc.sqlite3"
    rows = _mini_rows()
    write_annotation_template_csv(csv_path, rows=rows)
    store = CanonicalAnnotationStore(csv_path=csv_path, db_path=db_path)

    # Launch 12 concurrent submissions across 6 samples (A + B each)
    tasks = []
    for idx in range(6):
        sid = f"t_{idx:03d}"
        tasks.append((sid, "ann_conc_a", "annotator_a"))
        tasks.append((sid, "ann_conc_b", "annotator_b"))

    def _submit(args: tuple[str, str, str]) -> str:
        sid, aid, slot = args
        res = store.submit_blind_annotation(
            sample_id=sid,
            annotator_id=aid,
            slot=slot,
            category="refund_request",
            priority="medium",
            language="english",
            sentiment="neutral",
            requires_human=False,
        )
        return res["annotation_id"]

    with ThreadPoolExecutor(max_workers=8) as ex:
        ids = list(ex.map(_submit, tasks))

    assert len(set(ids)) == 12
    assert store.verify_audit_chain()["valid"] is True
    assert not list(tmp_path.glob(".ann_sync_*.csv.tmp"))
    summary = evaluate_human_annotation_csv(csv_path, required_count=6, db_path=db_path)
    assert summary["paired_independent_annotations"] == 6
    assert summary["total_individual_submissions"] == 12


def test_auth_failures_malformed_labels_and_crash_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.utils.config import reload_config

    admin_key = "unit-test-gap02-sec-admin-key-min-32-chars"
    monkeypatch.setenv("NEXUS_ENV", "test")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", admin_key)
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    reload_config()

    csv_path = tmp_path / "sec.csv"
    db_path = tmp_path / "sec.sqlite3"
    write_annotation_template_csv(csv_path, rows=_mini_rows()[:2])
    store = CanonicalAnnotationStore(csv_path=csv_path, db_path=db_path)
    app = build_fastapi_app(csv_path=csv_path, db_path=db_path, require_auth=True, rate_limit_per_minute=200)
    admin_h = {"Authorization": f"Bearer {admin_key}"}

    with TestClient(app) as client:
        # Missing admin bearer
        assert client.get("/api/admin/progress").status_code == 401
        # Missing reviewer token
        assert client.get("/api/next?annotator_id=rev_en_1").status_code == 401
        # Invalid reviewer token
        assert client.get("/api/next?annotator_id=rev_en_1", headers={"X-Reviewer-Token": "bad"}).status_code == 403

        onb = client.post(
            "/api/admin/reviewers/onboard",
            headers=admin_h,
            json={"annotator_id": "rev_sec_1", "role": "annotator_a", "languages": ["english"], "consent_acknowledged": True},
        )
        tok = onb.json()["api_token"]

        # Mismatched annotator_id vs token
        mismatch = client.get("/api/next?annotator_id=other_user", headers={"X-Reviewer-Token": tok})
        assert mismatch.status_code == 403

        # Malformed label values rejected
        bad_cat = client.post(
            "/api/submit",
            headers={"X-Reviewer-Token": tok},
            json={
                "sample_id": "t_000",
                "annotator_id": "rev_sec_1",
                "slot": "annotator_a",
                "category": "invented_category",
                "priority": "medium",
                "language": "english",
                "sentiment": "neutral",
                "requires_human": False,
            },
        )
        assert bad_cat.status_code == 400

        bad_sent = client.post(
            "/api/submit",
            headers={"X-Reviewer-Token": tok},
            json={
                "sample_id": "t_000",
                "annotator_id": "rev_sec_1",
                "slot": "annotator_a",
                "category": "refund_request",
                "priority": "medium",
                "language": "english",
                "sentiment": "angry_invalid",
                "requires_human": False,
            },
        )
        assert bad_sent.status_code == 400

        # Revoked token immediately fails
        rev = client.post("/api/admin/reviewers/revoke", headers=admin_h, json={"annotator_id": "rev_sec_1"})
        assert rev.status_code == 200
        assert client.get("/api/next?annotator_id=rev_sec_1", headers={"X-Reviewer-Token": tok}).status_code == 403

    # Simulated mid-transaction crash rolls back cleanly
    def _boom(*_a, **_kw):
        raise RuntimeError("simulated disk crash")

    orig_audit = store._append_audit
    store._append_audit = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated disk crash"):
        store.submit_blind_annotation(
            sample_id="t_001",
            annotator_id="ann_crash_a",
            slot="annotator_a",
            category="billing",
            priority="high",
            language="hindi",
            sentiment="negative",
            requires_human=True,
        )
    store._append_audit = orig_audit  # type: ignore[method-assign]
    assert store.verify_audit_chain()["valid"] is True
    assert store.get_progress_summary()["total_individual_submissions"] == 0

    # Client-supplied timestamp rejected in portal mode
    with pytest.raises(ValueError, match="Client-supplied timestamps"):
        store.submit_blind_annotation(
            sample_id="t_001",
            annotator_id="ann_crash_a",
            slot="annotator_a",
            category="billing",
            priority="high",
            language="hindi",
            sentiment="negative",
            requires_human=True,
            submitted_at="2026-12-27T00:00:00+00:00",
            server_generated_timestamp_only=True,
        )


def test_iaa_bootstrap_ci_pabak_and_zero_record_null() -> None:
    empty = _compute_iaa_bundle([], [], 0)
    assert empty["cohen_kappa"] is None
    assert empty["paired_count"] == 0

    recs_a = [
        {"category": "billing", "priority": "high", "language": "english", "sentiment": "negative", "requires_human": True}
        for _ in range(8)
    ] + [
        {"category": "refund_request", "priority": "medium", "language": "hindi", "sentiment": "neutral", "requires_human": False}
        for _ in range(12)
    ]
    recs_b = list(recs_a)
    recs_b[0] = {"category": "payment_failure", "priority": "high", "language": "english", "sentiment": "negative", "requires_human": True}
    bundle = _compute_iaa_bundle(recs_a, recs_b, 1)
    ci = bundle["confidence_intervals_95"]["category_unweighted"]
    assert ci is not None
    assert 0.0 <= ci["ci_95_low"] <= ci["ci_95_high"] <= 1.0
    pabak_hum = bundle["prevalence_adjusted"]["requires_human"]
    assert pabak_hum["pabak"] == 1.0
    assert pabak_hum["prevalence_index"] == 0.2
    assert pabak_hum["bias_index"] == 0.0
    assert os.getenv("FAKE_HUMAN_CHECK") is None
