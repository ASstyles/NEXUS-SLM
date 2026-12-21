"""Tests for Phase 2 human evaluation package (IAA, blindness, provenance, status gates)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evaluation.annotation_dashboard import BlindAnnotationStore, build_fastapi_app
from evaluation.inter_annotator_agreement import (
    CSV_COLUMNS,
    compute_fleiss_kappa,
    compute_krippendorffs_alpha,
    evaluate_human_annotation_csv,
    load_annotation_csv,
    validate_annotator_provenance,
    write_annotation_template_csv,
)


def _make_sample_csv(path: Path, n_rows: int = 10) -> None:
    rows = []
    langs = ["english", "hindi", "hinglish"]
    for i in range(n_rows):
        rows.append(
            {
                "sample_id": f"eval_test_{i:03d}",
                "split": "natural_test",
                "cohort": langs[i % 3],
                "anonymized_ticket": f"Sample anonymized support ticket {i} regarding refund or payment.",
                "ground_truth_category": "refund_request",
                "ground_truth_priority": "medium",
                "ground_truth_language": langs[i % 3],
                "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                "ground_truth_requires_human": "false",
                "nexus_slm_pred_category": "refund_request",
                "nexus_slm_pred_priority": "medium",
                "nexus_slm_pred_language": langs[i % 3],
                "nexus_slm_pred_requires_human": "false",
                "nexus_slm_confidence": "0.94",
                "adjudication_status": "PENDING",
            }
        )
    write_annotation_template_csv(path, rows=rows)


def test_fleiss_kappa_and_krippendorff_alpha():
    ratings_perfect = [["billing", "billing"], ["refund_request", "refund_request"], ["fraud_report", "fraud_report"]]
    fk = compute_fleiss_kappa(ratings_perfect, ["billing", "refund_request", "fraud_report"])
    assert fk["kappa"] == 1.0
    assert fk["n_items"] == 3

    ka_nom = compute_krippendorffs_alpha(ratings_perfect, level="nominal")
    assert ka_nom["alpha"] == 1.0

    ka_ord = compute_krippendorffs_alpha(
        [["low", "low"], ["medium", "high"], ["high", "high"], ["critical", None]],
        level="ordinal",
        ordered_labels=["low", "medium", "high", "critical"],
    )
    assert ka_ord["n_items"] == 3
    assert ka_ord["alpha"] < 1.0


def test_provenance_validation_blocks_synthetic_raters():
    assert validate_annotator_provenance("human_rater_01")[0] is True
    for bad in ("", "qwen_25_rater", "gpt4_judge", "synthetic_ann", "llm_auto", "a"):
        ok, _ = validate_annotator_provenance(bad)
        assert ok is False


def test_blind_dashboard_masks_truth_and_enforces_separation(tmp_path: Path):
    csv_path = tmp_path / "ann.csv"
    _make_sample_csv(csv_path, n_rows=4)
    store = BlindAnnotationStore(csv_path)

    pkt_a = store.get_next_blind_sample("reviewer_alpha")
    assert pkt_a is not None
    # Strictly zero ground truth or prediction leakage
    for key in pkt_a:
        assert not key.startswith("ground_truth_")
        assert not key.startswith("nexus_slm_pred_")
        assert key != "nexus_slm_confidence"

    res_a = store.submit_blind_annotation(
        sample_id=pkt_a["sample_id"],
        annotator_id="reviewer_alpha",
        slot="annotator_a",
        category="refund_request",
        priority="high",
        language="english",
        sentiment="negative",
        requires_human=False,
    )
    assert res_a["adjudication_status"] == "AWAITING_SECOND_ANNOTATOR"

    with pytest.raises(PermissionError):
        store.submit_blind_annotation(
            sample_id=pkt_a["sample_id"],
            annotator_id="reviewer_alpha",
            slot="annotator_b",
            category="refund_request",
            priority="medium",
            language="english",
            sentiment="negative",
            requires_human=False,
        )

    res_b = store.submit_blind_annotation(
        sample_id=pkt_a["sample_id"],
        annotator_id="reviewer_beta",
        slot="annotator_b",
        category="refund_request",
        priority="medium",
        language="english",
        sentiment="negative",
        requires_human=False,
    )
    assert res_b["adjudication_status"] == "PENDING_ADJUDICATION"

    assert store.get_adjudication_queue("reviewer_alpha") == []
    q_gamma = store.get_adjudication_queue("adjudicator_gamma")
    assert len(q_gamma) == 1
    assert q_gamma[0]["sample_id"] == pkt_a["sample_id"]

    adj_res = store.submit_adjudication(
        sample_id=pkt_a["sample_id"],
        adjudicator_id="adjudicator_gamma",
        category="refund_request",
        priority="medium",
        language="english",
        sentiment="negative",
        requires_human=False,
        notes="Routine refund status inquiry matches medium priority rubric.",
    )
    assert adj_res["adjudication_status"] == "ADJUDICATED"


def test_dashboard_fastapi_and_pending_status_guard(tmp_path: Path):
    csv_path = tmp_path / "ann_web.csv"
    _make_sample_csv(csv_path, n_rows=2)
    app = build_fastapi_app(csv_path)
    client = TestClient(app)

    st = client.get("/api/status").json()
    assert st["status"] == "PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED"
    assert st["milestones"]["annotation_collection_completed"] is False

    nxt = client.get("/api/next", params={"annotator_id": "human_01"}).json()["sample"]
    assert nxt["sample_id"] == "eval_test_000"
    assert "ground_truth_category" not in nxt
    assert "nexus_slm_pred_category" not in nxt

    sub = client.post(
        "/api/submit",
        json={
            "sample_id": nxt["sample_id"],
            "annotator_id": "human_01",
            "slot": nxt["assigned_slot"],
            "category": "refund_request",
            "priority": "medium",
            "language": "english",
            "sentiment": "neutral",
            "requires_human": False,
        },
    )
    assert sub.status_code == 200


def test_repo_300_template_and_schema_integrity():
    csv_path = Path("evaluation/annotation_dataset_template.csv")
    schema_path = Path("evaluation/annotation_schema.json")
    assert csv_path.exists()
    assert schema_path.exists()

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert set(["sample_id", "anonymized_ticket", "ground_truth", "nexus_slm_prediction", "human_annotation", "annotator_id", "annotation_timestamp", "adjudication_status"]).issubset(
        set(schema["required"])
    )

    rows = load_annotation_csv(csv_path)
    assert len(rows) == 300
    assert list(rows[0].keys()) == CSV_COLUMNS
    cohorts = [r["cohort"] for r in rows]
    assert cohorts.count("english") == 100
    assert cohorts.count("hindi") == 100
    assert cohorts.count("hinglish") == 100
    assert all(r["human_annotation_category"] == "" for r in rows)
    assert all(r["adjudication_status"] == "PENDING" for r in rows)

    audit = evaluate_human_annotation_csv(csv_path)
    assert audit["paired_independent_annotations"] == 0
    assert audit["status"] == "PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED"
    assert audit["milestones"]["annotation_infrastructure_completed"] is True
    assert audit["milestones"]["annotation_collection_started"] is False
