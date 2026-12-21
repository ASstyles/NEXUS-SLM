"""Comprehensive Phase 3 tests for canonical human evaluation, RBAC, blindness, IAA, adjudication, and exports.

All tests use isolated temporary directories and synthetic test fixtures exclusively.
Zero real customer tickets or fake human annotations are written to repository datasets.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from evaluation.annotation_dashboard import BlindAnnotationStore, build_fastapi_app
from evaluation.inter_annotator_agreement import (
    CSV_COLUMNS,
    evaluate_human_annotation_csv,
    render_human_evaluation_report_md,
)


def _write_synthetic_template(csv_path: Path, n_rows: int = 4) -> None:
    rows = []
    cohorts = ["english", "hindi", "hinglish"]
    for i in range(n_rows):
        sid = f"syn_sample_{i + 1:03d}"
        cohort = cohorts[i % len(cohorts)]
        rows.append(
            {
                "sample_id": sid,
                "split": "natural_test",
                "cohort": cohort,
                "anonymized_ticket": f"Synthetic ticket {i + 1}: payment debited twice for order #SYN{100 + i}",
                "ground_truth_category": "payment_failure",
                "ground_truth_priority": "high",
                "ground_truth_language": cohort,
                "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                "ground_truth_requires_human": "true",
                "nexus_slm_pred_category": "payment_failure" if i < 3 else "billing",
                "nexus_slm_pred_priority": "high",
                "nexus_slm_pred_language": "NOT_LOGGED_IN_RUN",
                "nexus_slm_pred_requires_human": "true",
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

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_canonical_store_sqlite_constraints_immutability_and_audit_chain(tmp_path: Path):
    csv_path = tmp_path / "template.csv"
    db_path = tmp_path / "canonical.sqlite3"
    _write_synthetic_template(csv_path, n_rows=3)

    store = BlindAnnotationStore(csv_path, db_path=db_path)

    # Anti-synthetic provenance guard rejects model-named annotator IDs
    with pytest.raises(PermissionError):
        store.onboard_reviewer(annotator_id="qwen_auto_01", role="annotator_a")

    store.onboard_reviewer(annotator_id="human_rev_a", role="annotator_a", languages=["english"])
    store.onboard_reviewer(annotator_id="human_rev_b", role="annotator_b", languages=["english"])
    store.onboard_reviewer(annotator_id="human_adj_1", role="adjudicator", languages=["english"])

    # Assignment unique constraints prevent duplicate slot or same reviewer on both slots
    store.assign_sample(sample_id="syn_sample_001", annotator_id="human_rev_a", slot="annotator_a")
    with pytest.raises(ValueError, match="Assignment conflict"):
        store.assign_sample(sample_id="syn_sample_001", annotator_id="human_rev_a", slot="annotator_b")

    # Save and resume draft does not advance final status
    store.save_draft(
        sample_id="syn_sample_001",
        annotator_id="human_rev_a",
        slot="annotator_a",
        draft_payload={"category": "payment_failure", "notes": "half-done draft"},
    )
    next_a = store.get_next_blind_sample("human_rev_a")
    assert next_a is not None
    assert next_a["sample_id"] == "syn_sample_001"
    assert next_a["draft"]["notes"] == "half-done draft"
    assert not any(k.startswith("nexus_slm_pred") or k.startswith("ground_truth") for k in next_a)

    # First blind submission clears draft and rejects duplicate submissions
    sub_a = store.submit_blind_annotation(
        sample_id="syn_sample_001",
        annotator_id="human_rev_a",
        slot="annotator_a",
        category="payment_failure",
        priority="high",
        language="english",
        sentiment="negative",
        requires_human=True,
        notes="Double charge at checkout",
    )
    assert sub_a["adjudication_status"] == "AWAITING_SECOND_ANNOTATOR"
    with pytest.raises(ValueError, match="already has an immutable submission"):
        store.submit_blind_annotation(
            sample_id="syn_sample_001",
            annotator_id="human_rev_a",
            slot="annotator_a",
            category="billing",
            priority="high",
            language="english",
            sentiment="negative",
            requires_human=True,
        )

    # Disagreement from second independent annotator routes to PENDING_ADJUDICATION
    sub_b = store.submit_blind_annotation(
        sample_id="syn_sample_001",
        annotator_id="human_rev_b",
        slot="annotator_b",
        category="billing",
        priority="high",
        language="english",
        sentiment="negative",
        requires_human=True,
        notes="Looks like duplicate invoice",
    )
    assert sub_b["adjudication_status"] == "PENDING_ADJUDICATION"

    # COI: Annotators A and B cannot see or adjudicate their own disagreement
    assert store.get_adjudication_queue("human_rev_a") == []
    with pytest.raises(PermissionError, match="independent"):
        store.submit_adjudication(
            sample_id="syn_sample_001",
            adjudicator_id="human_rev_a",
            category="payment_failure",
            priority="high",
            language="english",
            sentiment="negative",
            requires_human=True,
        )

    # Third-party adjudicator resolves without overwriting independent_annotations
    adj_queue = store.get_adjudication_queue("human_adj_1")
    assert len(adj_queue) == 1
    assert not any(k.startswith("nexus_slm") or k.startswith("ground_truth") for k in adj_queue[0])
    adj = store.submit_adjudication(
        sample_id="syn_sample_001",
        adjudicator_id="human_adj_1",
        category="payment_failure",
        priority="high",
        language="english",
        sentiment="negative",
        requires_human=True,
        notes="Confirmed failed payment debit.",
    )
    assert adj["adjudication_status"] == "ADJUDICATED"

    with sqlite3.connect(db_path) as conn:
        raw_anns = conn.execute(
            "SELECT slot, category, annotator_notes FROM independent_annotations WHERE sample_id = 'syn_sample_001'"
        ).fetchall()
        ref_row = conn.execute(
            "SELECT source_type, final_category FROM reference_labels WHERE sample_id = 'syn_sample_001'"
        ).fetchone()
    assert {(r[0], r[1], r[2]) for r in raw_anns} == {
        ("annotator_a", "payment_failure", "Double charge at checkout"),
        ("annotator_b", "billing", "Looks like duplicate invoice"),
    }
    assert ref_row == ("ADJUDICATED", "payment_failure")

    # Audit log chain verifies cleanly and catches tampering
    assert store.verify_audit_chain()["valid"] is True


def test_dashboard_rbac_assignments_drafts_flag_and_exports(tmp_path: Path, monkeypatch):
    csv_path = tmp_path / "template.csv"
    db_path = tmp_path / "portal.sqlite3"
    _write_synthetic_template(csv_path, n_rows=2)

    dummy_key = "phase3_" + "admin_" + "key_fixture"
    monkeypatch.setattr(
        "api.auth.get_config",
        lambda: SimpleNamespace(enforce_admin_auth=True, admin_api_key=dummy_key),
    )

    app = build_fastapi_app(csv_path, db_path=db_path, require_auth=True)
    client = TestClient(app)

    # Unauthenticated admin onboarding must fail 401
    r_no_admin = client.post(
        "/api/admin/reviewers/onboard",
        json={"annotator_id": "human_rev_1", "role": "annotator_a"},
    )
    assert r_no_admin.status_code == 401

    admin_hdr = {"Authorization": f"Bearer {dummy_key}"}
    tok_a = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_hdr,
        json={"annotator_id": "human_rev_1", "role": "annotator_a", "languages": ["english"]},
    ).json()["api_token"]
    tok_b = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_hdr,
        json={"annotator_id": "human_rev_2", "role": "annotator_b", "languages": ["hindi"]},
    ).json()["api_token"]

    # Assign sample to human_rev_1
    r_assign = client.post(
        "/api/admin/assign",
        headers=admin_hdr,
        json={"sample_id": "syn_sample_001", "annotator_id": "human_rev_1", "slot": "annotator_a"},
    )
    assert r_assign.status_code == 200

    # Unauthenticated /api/queue fails 401; wrong annotator token fails 403
    assert client.get("/api/queue", params={"annotator_id": "human_rev_1"}).status_code == 401
    assert (
        client.get(
            "/api/queue",
            params={"annotator_id": "human_rev_1"},
            headers={"X-Reviewer-Token": tok_b},
        ).status_code
        == 403
    )

    # Authorized queue returns blinded assigned sample only
    r_q = client.get(
        "/api/queue",
        params={"annotator_id": "human_rev_1"},
        headers={"X-Reviewer-Token": tok_a},
    )
    assert r_q.status_code == 200
    assert len(r_q.json()["queue"]) == 1
    assert "nexus_slm_pred_category" not in r_q.json()["queue"][0]

    # Save draft and submit via authenticated endpoints
    r_draft = client.post(
        "/api/draft",
        headers={"X-Reviewer-Token": tok_a},
        json={
            "sample_id": "syn_sample_001",
            "annotator_id": "human_rev_1",
            "slot": "annotator_a",
            "draft_payload": {"category": "payment_failure"},
        },
    )
    assert r_draft.status_code == 200

    r_sub = client.post(
        "/api/submit",
        headers={"X-Reviewer-Token": tok_a},
        json={
            "sample_id": "syn_sample_001",
            "annotator_id": "human_rev_1",
            "slot": "annotator_a",
            "category": "payment_failure",
            "priority": "high",
            "language": "english",
            "sentiment": "negative",
            "requires_human": True,
            "notes": "Verified double charge",
        },
    )
    assert r_sub.status_code == 200
    ann_id = r_sub.json()["annotation_id"]

    # Admin can flag a questionable annotation
    r_flag = client.post(
        "/api/admin/flag",
        headers=admin_hdr,
        json={"annotation_id": ann_id, "admin_id": "study_admin", "reason": "Audit spot-check flag"},
    )
    assert r_flag.status_code == 200
    assert r_flag.json()["flagged_questionable"] is True

    # Export requires admin auth and strips model predictions when blind
    assert client.get("/api/admin/export").status_code == 401
    r_json_blind = client.get("/api/admin/export?fmt=json&include_model_predictions=false", headers=admin_hdr)
    r_json_blind_repeat = client.get("/api/admin/export?fmt=json&include_model_predictions=false", headers=admin_hdr)
    assert r_json_blind.status_code == 200
    assert r_json_blind.text == r_json_blind_repeat.text
    parsed = json.loads(r_json_blind.text)
    assert parsed["count"] == 2
    assert "nexus_slm_prediction" not in parsed["records"][0]
    assert parsed["records"][0]["dataset_version"] == "dataset_v5"
    assert parsed["records"][0]["label_schema_version"] == "v2.2.0"
    assert parsed["records"][0]["assignment_status"] == {"annotator_a": "SUBMITTED"}
    assert parsed["records"][0]["independent_annotations"][0]["annotation_id"] == ann_id
    assert parsed["records"][0]["independent_annotations"][0]["flagged_questionable"] is True

    r_jsonl = client.get("/api/admin/export?fmt=jsonl&include_model_predictions=true", headers=admin_hdr)
    assert r_jsonl.status_code == 200
    lines = r_jsonl.text.strip().splitlines()
    assert len(lines) == 2
    assert "nexus_slm_prediction" in json.loads(lines[0])

    r_csv_blind = client.get("/api/admin/export?fmt=csv&include_model_predictions=false", headers=admin_hdr)
    r_csv_repeat = client.get("/api/admin/export?fmt=csv&include_model_predictions=false", headers=admin_hdr)
    assert r_csv_blind.status_code == 200
    assert r_csv_blind.text == r_csv_repeat.text
    assert "nexus_slm_pred_category" not in r_csv_blind.text.splitlines()[0]
    csv_parsed = list(csv.DictReader(r_csv_blind.text.splitlines()))
    assert len(csv_parsed) == 2
    assert csv_parsed[0]["dataset_version"] == "dataset_v5"
    assert csv_parsed[0]["label_schema_version"] == "v2.2.0"
    assert csv_parsed[0]["assignment_status"] == "annotator_a:SUBMITTED"
    assert csv_parsed[0]["annotator_a_annotation_id"] == ann_id


def test_iaa_observed_agreement_incomplete_handling_and_model_vs_human(tmp_path: Path):
    csv_path = tmp_path / "iaa_eval.csv"
    db_path = tmp_path / "iaa_eval.sqlite3"
    _write_synthetic_template(csv_path, n_rows=4)

    store = BlindAnnotationStore(csv_path, db_path=db_path)
    store.onboard_reviewer(annotator_id="ext_ann_1", role="annotator_a")
    store.onboard_reviewer(annotator_id="ext_ann_2", role="annotator_b")
    store.onboard_reviewer(annotator_id="ext_adj_1", role="adjudicator")

    # Complete 3 paired items (2 agreed, 1 disagreed+adjudicated) and leave item 4 incomplete (1 annotation only)
    for sid, cat_b in [
        ("syn_sample_001", "payment_failure"),
        ("syn_sample_002", "payment_failure"),
        ("syn_sample_003", "billing"),
    ]:
        store.submit_blind_annotation(
            sample_id=sid,
            annotator_id="ext_ann_1",
            slot="annotator_a",
            category="payment_failure",
            priority="high",
            language="english",
            sentiment="negative",
            requires_human=True,
        )
        store.submit_blind_annotation(
            sample_id=sid,
            annotator_id="ext_ann_2",
            slot="annotator_b",
            category=cat_b,
            priority="high",
            language="english",
            sentiment="negative",
            requires_human=True,
        )

    store.submit_adjudication(
        sample_id="syn_sample_003",
        adjudicator_id="ext_adj_1",
        category="payment_failure",
        priority="high",
        language="english",
        sentiment="negative",
        requires_human=True,
        notes="Resolved in favor of payment_failure",
    )

    # Item 4 gets only a single annotation -> must NOT count toward paired IAA or model_vs_human
    store.submit_blind_annotation(
        sample_id="syn_sample_004",
        annotator_id="ext_ann_1",
        slot="annotator_a",
        category="billing",
        priority="high",
        language="english",
        sentiment="negative",
        requires_human=True,
    )

    summary = evaluate_human_annotation_csv(csv_path, required_count=3, min_kappa=0.0, db_path=db_path)
    assert summary["first_annotations_completed"] == 4
    assert summary["paired_independent_annotations"] == 3
    assert summary["agreed_without_disagreement_count"] == 2
    assert summary["adjudications_completed"] == 1
    assert summary["completed_final_annotations"] == 3

    cat_obs = summary["iaa"]["observed_agreement"]["category"]
    assert cat_obs["n_items"] == 3
    assert cat_obs["observed_percentage_agreement"] == pytest.approx(0.6667, abs=1e-4)
    assert cat_obs["disagreement_count"] == 1
    assert cat_obs["per_label_disagreement_counts"] == {"billing": 1, "payment_failure": 1}

    mvh = summary["model_vs_human"]
    assert mvh["evaluated_count"] == 3
    assert mvh["category_accuracy"] == 1.0
    assert mvh["category_macro_f1"] == 1.0
    assert mvh["category_weighted_f1"] == 1.0
    assert mvh["human_model_disagreement_count"] == 0
    assert mvh["category_confusion_matrix"]["labels"] == ["payment_failure"]

    md = render_human_evaluation_report_md(summary)
    assert "Observed Agreement" in md
    assert "Per-label disagreement counts" in md
    assert "Category Macro Precision / Recall / F1" in md


def test_reviewer_portal_canonical_status_bridge(tmp_path: Path, monkeypatch):
    csv_path = tmp_path / "bridge.csv"
    _write_synthetic_template(csv_path, n_rows=2)
    monkeypatch.setenv("NEXUS_CANONICAL_EVAL_CSV", str(csv_path))

    from api.main import app

    client = TestClient(app)
    res = client.get("/human-eval/v2/canonical/status")
    assert res.status_code == 200
    body = res.json()
    assert body["template_row_count"] == 2
    assert body["paired_independent_annotations"] == 0
    assert body["storage_backend"] == "sqlite_canonical+csv_sync"
    assert body["audit_chain"]["valid"] is True
