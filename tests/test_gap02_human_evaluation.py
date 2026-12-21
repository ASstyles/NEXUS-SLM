"""GAP-02 targeted tests for frozen 300-sample cohort, balanced dual-blind assignment,
per-language IAA breakdowns, multi-model post-adjudication evaluation, and strict anti-fabrication gates.

All write/lifecycle tests run exclusively inside isolated `tmp_path` directories with synthetic fixtures.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from evaluation.annotation_dashboard import BlindAnnotationStore, build_fastapi_app
from evaluation.inter_annotator_agreement import (
    CSV_COLUMNS,
    evaluate_human_annotation_csv,
    render_human_evaluation_report_md,
)
from src.pilot.privacy_redactor import PrivacyRedactor


def _make_multicohort_synthetic_csv(csv_path: Path) -> None:
    cohorts = ["english", "hindi", "hinglish"]
    rows = []
    for i in range(6):
        c = cohorts[i % 3]
        rows.append(
            {
                "sample_id": f"gap02_syn_{i + 1:03d}",
                "split": "multilingual_test" if c != "english" else "natural_test",
                "cohort": c,
                "anonymized_ticket": f"Synthetic {c} ticket #{i + 1}: refund delayed after payment failed.",
                "ground_truth_category": "refund_request",
                "ground_truth_priority": "medium",
                "ground_truth_language": c,
                "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                "ground_truth_requires_human": "false",
                "nexus_slm_pred_category": "refund_request" if i < 5 else "payment_failure",
                "nexus_slm_pred_priority": "medium",
                "nexus_slm_pred_language": "NOT_LOGGED_IN_RUN",
                "nexus_slm_pred_requires_human": "false",
                "nexus_slm_confidence": "0.88",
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


def test_gap02_frozen_300_template_manifest_and_zero_residual_pii():
    csv_path = Path("evaluation/annotation_dataset_template.csv")
    manifest_path = Path("evidence/human_evaluation/gap02/sample_selection_manifest.json")
    frozen_preds_path = Path("evidence/human_evaluation/gap02/frozen_model_predictions.json")

    assert csv_path.exists()
    assert manifest_path.exists()
    assert frozen_preds_path.exists()

    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", newline="")))
    assert len(rows) == 300
    assert len({r["sample_id"] for r in rows}) == 300
    assert len({r["anonymized_ticket"].strip() for r in rows}) == 300

    cohort_counts = {"english": 0, "hindi": 0, "hinglish": 0}
    for r in rows:
        cohort = r["cohort"].strip().lower()
        assert cohort in cohort_counts
        assert r["ground_truth_language"].strip().lower() == cohort
        cohort_counts[cohort] += 1
        # Verify zero residual PrivacyRedactor hits remain in any ticket
        re_scrubbed, _ = PrivacyRedactor.redact_sensitive_data(r["anonymized_ticket"])
        assert re_scrubbed == r["anonymized_ticket"], f"Residual PII in {r['sample_id']}"
        # Strictly zero fabricated annotations in the repository template
        assert not (r["annotator_a_id"] or "").strip()
        assert not (r["annotator_b_id"] or "").strip()
        assert not (r["human_annotation_category"] or "").strip()

    assert cohort_counts == {"english": 100, "hindi": 100, "hinglish": 100}

    frozen = json.loads(frozen_preds_path.read_text(encoding="utf-8"))
    assert frozen["primary_model"] == "hing_roberta_cls"
    assert set(frozen["models"].keys()) == {
        "hing_roberta_cls",
        "muril_cls",
        "dual_stream_gated_muril",
        "dual_stream_concat_muril",
    }
    primary_preds = frozen["models"]["hing_roberta_cls"]["predictions_by_sample_id"]
    assert len(primary_preds) == 300
    for r in rows:
        p = primary_preds[r["sample_id"]]
        assert r["nexus_slm_pred_category"] == p["pred_cat"]
        assert r["nexus_slm_pred_priority"] == p["pred_prio"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["pii_rescrub_remediated_count"] == 3
    assert manifest["residual_pii_regex_hits_after_freeze"] == 0
    for train_split in ("natural/train.jsonl", "multilingual/train.jsonl"):
        audit = manifest["split_leakage_audit"][train_split]
        assert audit["id_overlap"] == 0
        assert audit["group_overlap"] == 0
        assert audit["text_overlap"] == 0

    summary = evaluate_human_annotation_csv(csv_path, required_count=300, min_kappa=0.80)
    assert summary["status"] == "PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED"
    assert summary["paired_independent_annotations"] == 0
    assert summary["pre_registered_primary_model"] == "hing_roberta_cls"


def test_gap02_balanced_cohort_assignment_acceptance_and_blind_isolation(tmp_path: Path, monkeypatch):
    csv_path = tmp_path / "gap02_syn.csv"
    db_path = tmp_path / "gap02_syn.sqlite3"
    _make_multicohort_synthetic_csv(csv_path)

    dummy_key = "gap02_" + "admin_" + "key_fixture"
    monkeypatch.setattr(
        "api.auth.get_config",
        lambda: SimpleNamespace(enforce_admin_auth=True, admin_api_key=dummy_key),
    )

    app = build_fastapi_app(csv_path, db_path=db_path, require_auth=True)
    client = TestClient(app)
    admin_hdr = {"Authorization": f"Bearer {dummy_key}"}

    reviewers = [
        ("rev_en_a", "annotator_a", ["english"]),
        ("rev_en_b", "annotator_b", ["english"]),
        ("rev_hi_a", "annotator_a", ["hindi"]),
        ("rev_hi_b", "annotator_b", ["hindi"]),
        ("rev_hg_a", "annotator_a", ["hinglish"]),
        ("rev_hg_b", "annotator_b", ["hinglish"]),
    ]
    tokens = {}
    for rid, role, langs in reviewers:
        res = client.post(
            "/api/admin/reviewers/onboard",
            headers=admin_hdr,
            json={"annotator_id": rid, "role": role, "languages": langs},
        )
        assert res.status_code == 200
        tokens[rid] = res.json()["api_token"]

    r_bal = client.post(
        "/api/admin/assign/balanced",
        headers=admin_hdr,
        json={"seed": 42},
    )
    assert r_bal.status_code == 200
    body = r_bal.json()
    assert body["assigned_slots"] == 12
    assert body["samples_touched"] == 6
    assert body["unassignable_slots"] == []

    # Verify idempotent re-run assigns 0 additional slots
    r_bal_2 = client.post("/api/admin/assign/balanced", headers=admin_hdr, json={"seed": 42})
    assert r_bal_2.status_code == 200
    assert r_bal_2.json()["assigned_slots"] == 0

    # Check queue strictly obeys cohort qualification and strips all hidden fields
    r_q_hi = client.get("/api/queue", params={"annotator_id": "rev_hi_a"}, headers={"X-Reviewer-Token": tokens["rev_hi_a"]})
    assert r_q_hi.status_code == 200
    q_hi = r_q_hi.json()["queue"]
    assert len(q_hi) == 2
    assert all(item["cohort"] == "hindi" for item in q_hi)
    for item in q_hi:
        assert not any(k.startswith("nexus_slm") or k.startswith("ground_truth") for k in item)

    # Reviewer accepts an assigned sample -> counters separate assignments_created vs assignments_accepted
    target_sid = q_hi[0]["sample_id"]
    r_acc = client.post(
        "/api/assignments/accept",
        headers={"X-Reviewer-Token": tokens["rev_hi_a"]},
        json={"sample_id": target_sid, "annotator_id": "rev_hi_a"},
    )
    assert r_acc.status_code == 200
    assert r_acc.json()["status"] == "ACCEPTED"

    status_body = client.get("/api/status").json()
    assert status_body["assignments_created"] == 12
    assert status_body["samples_assigned"] == 6
    assert status_body["assignments_accepted"] == 1
    assert status_body["paired_independent_annotations"] == 0


def test_gap02_per_cohort_iaa_and_multi_model_post_adjudication_eval(tmp_path: Path):
    csv_path = tmp_path / "gap02_iaa.csv"
    db_path = tmp_path / "gap02_iaa.sqlite3"
    frozen_path = tmp_path / "frozen.json"
    _make_multicohort_synthetic_csv(csv_path)

    frozen_payload = {
        "primary_model": "hing_roberta_cls",
        "models": {
            "hing_roberta_cls": {
                "predictions_by_sample_id": {
                    f"gap02_syn_{i + 1:03d}": {
                        "pred_cat": "refund_request" if i < 4 else "payment_failure",
                        "pred_prio": "medium",
                        "esc": False,
                        "conf": 0.9,
                    }
                    for i in range(6)
                }
            },
            "muril_cls": {
                "predictions_by_sample_id": {
                    f"gap02_syn_{i + 1:03d}": {
                        "pred_cat": "refund_request" if i < 3 else "billing",
                        "pred_prio": "medium",
                        "esc": False,
                        "conf": 0.8,
                    }
                    for i in range(6)
                }
            },
        },
    }
    frozen_path.write_text(json.dumps(frozen_payload), encoding="utf-8")

    store = BlindAnnotationStore(csv_path, db_path=db_path)
    store.onboard_reviewer(annotator_id="ext_en_1", role="annotator_a", languages=["english"])
    store.onboard_reviewer(annotator_id="ext_en_2", role="annotator_b", languages=["english"])
    store.onboard_reviewer(annotator_id="ext_hi_1", role="annotator_a", languages=["hindi"])
    store.onboard_reviewer(annotator_id="ext_hi_2", role="annotator_b", languages=["hindi"])
    store.onboard_reviewer(annotator_id="ext_adj_1", role="adjudicator", languages=["english", "hindi"])

    # 2 paired english samples (1 agreed, 1 disagreed + adjudicated)
    for sid, cat_b in [("gap02_syn_001", "refund_request"), ("gap02_syn_004", "billing")]:
        store.submit_blind_annotation(
            sample_id=sid, annotator_id="ext_en_1", slot="annotator_a",
            category="refund_request", priority="medium", language="english", sentiment="negative", requires_human=False,
        )
        store.submit_blind_annotation(
            sample_id=sid, annotator_id="ext_en_2", slot="annotator_b",
            category=cat_b, priority="medium", language="english", sentiment="negative", requires_human=False,
        )
    store.submit_adjudication(
        sample_id="gap02_syn_004", adjudicator_id="ext_adj_1",
        category="refund_request", priority="medium", language="english", sentiment="negative", requires_human=False,
        notes="Agreed on refund after invoice check.",
    )

    # 1 paired hindi sample + 1 incomplete hindi sample (single rater only)
    store.submit_blind_annotation(
        sample_id="gap02_syn_002", annotator_id="ext_hi_1", slot="annotator_a",
        category="refund_request", priority="medium", language="hindi", sentiment="negative", requires_human=False,
    )
    store.submit_blind_annotation(
        sample_id="gap02_syn_002", annotator_id="ext_hi_2", slot="annotator_b",
        category="refund_request", priority="medium", language="hindi", sentiment="negative", requires_human=False,
    )
    store.submit_blind_annotation(
        sample_id="gap02_syn_005", annotator_id="ext_hi_1", slot="annotator_a",
        category="refund_request", priority="medium", language="hindi", sentiment="negative", requires_human=False,
    )

    summary = evaluate_human_annotation_csv(
        csv_path, required_count=3, min_kappa=0.0, db_path=db_path, frozen_predictions_path=frozen_path
    )
    assert summary["first_annotations_completed"] == 4
    assert summary["paired_independent_annotations"] == 3
    assert summary["adjudications_completed"] == 1
    assert summary["completed_final_annotations"] == 3

    by_coh = summary["iaa"]["by_cohort"]
    assert by_coh["english"]["paired_count"] == 2
    assert by_coh["hindi"]["paired_count"] == 1
    assert by_coh["hinglish"]["paired_count"] == 0
    assert by_coh["hinglish"]["cohen_kappa"] is None
    assert "ci95_low" in by_coh["english"]["cohen_kappa"]["category_unweighted"]

    mvh = summary["model_vs_human"]
    assert mvh["primary_model"] == "hing_roberta_cls_s42"
    assert "english" in mvh["by_cohort"]
    assert set(mvh["frozen_models_comparison"].keys()) == {"hing_roberta_cls", "muril_cls"}
    assert mvh["frozen_models_comparison"]["hing_roberta_cls"]["evaluated_count"] == 3
    assert mvh["frozen_models_comparison"]["hing_roberta_cls"]["category_accuracy"] == 1.0

    md = render_human_evaluation_report_md(summary)
    assert "Per-Language / Per-Cohort IAA Breakdown" in md
    assert "Frozen Finalists Comparison (Post-Adjudication)" in md
