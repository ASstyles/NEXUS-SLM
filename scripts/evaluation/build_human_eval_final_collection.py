#!/usr/bin/env python3
"""Verify human evaluation readiness and emit evaluation/human_evaluation/final_collection/ artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "evaluation" / "human_evaluation" / "final_collection"
TEMPLATE_CSV = PROJECT_ROOT / "evaluation" / "annotation_dataset_template.csv"
PILOT_CSV = PROJECT_ROOT / "evaluation" / "ai_judge" / "clean_full_v1" / "pilot_dataset.csv"
LICENCE_CSV = PROJECT_ROOT / "evaluation" / "ai_judge" / "clean_full_v1" / "sample_licence_matrix.csv"
SCHEMA_PATH = PROJECT_ROOT / "evaluation" / "annotation_schema.json"
PROTOCOL_PATH = PROJECT_ROOT / "evaluation" / "human_evaluation_protocol.md"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    import sys

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from evaluation.canonical_store import CanonicalAnnotationStore
    from src.pilot.privacy_redactor import PrivacyRedactor

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).isoformat()

    with TEMPLATE_CSV.open("r", encoding="utf-8") as fh:
        template_rows: List[Dict[str, str]] = list(csv.DictReader(fh))

    with PILOT_CSV.open("r", encoding="utf-8") as fh:
        pilot_rows: List[Dict[str, str]] = list(csv.DictReader(fh))

    licence_rows: List[Dict[str, str]] = []
    if LICENCE_CSV.exists():
        with LICENCE_CSV.open("r", encoding="utf-8") as fh:
            licence_rows = list(csv.DictReader(fh))

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    store = CanonicalAnnotationStore(TEMPLATE_CSV)
    progress = store.get_progress_summary(sync_csv=False)
    reviewers = store.list_reviewers()
    active_primary = sum(1 for r in reviewers if r["status"] == "ACTIVE" and r["role"] in {"annotator_a", "annotator_b"})
    active_adjudicators = sum(1 for r in reviewers if r["status"] == "ACTIVE" and r["role"] == "adjudicator")
    total_individual_subs = int(progress.get("total_individual_submissions", 0))

    # Verify PII across anonymized_ticket
    pii_triggers: Dict[str, int] = Counter()
    rows_with_pii: List[Dict[str, Any]] = []
    for row in template_rows:
        _, red_counts = PrivacyRedactor.redact_sensitive_data(row["anonymized_ticket"])
        nonzero = {k: v for k, v in red_counts.items() if v > 0}
        if nonzero:
            for k, v in nonzero.items():
                pii_triggers[k] += v
            rows_with_pii.append({"sample_id": row["sample_id"], "triggers": nonzero})

    template_ids = [r["sample_id"] for r in template_rows]
    pilot_ids = [r["sample_id"] for r in pilot_rows]
    cohort_counts = dict(Counter(r["cohort"] for r in template_rows))
    split_counts = dict(Counter(r["split"] for r in template_rows))
    licence_counts = dict(Counter(r.get("licence", "unknown") for r in licence_rows)) if licence_rows else {}
    provenance_counts = dict(Counter(r.get("source_type", "unknown") for r in licence_rows)) if licence_rows else {}

    dataset_verification = {
        "schema_version": "1.0.0",
        "generated_at_utc": now_utc,
        "protocol_path": "evaluation/human_evaluation_protocol.md",
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "annotation_schema_path": "evaluation/annotation_schema.json",
        "annotation_schema_version": schema.get("$defs", {}).get("label_schema_version", "v2.2.0"),
        "annotation_schema_sha256": _sha256(SCHEMA_PATH),
        "template_csv_path": "evaluation/annotation_dataset_template.csv",
        "template_csv_sha256": _sha256(TEMPLATE_CSV),
        "pilot_dataset_csv_path": "evaluation/ai_judge/clean_full_v1/pilot_dataset.csv",
        "pilot_dataset_csv_sha256": _sha256(PILOT_CSV),
        "sample_count": len(template_rows),
        "unique_sample_ids": len(set(template_ids)),
        "comparison_with_clean_full_v1_ai_dataset": {
            "exact_id_match": False,
            "shared_sample_ids": len(set(template_ids) & set(pilot_ids)),
            "only_in_human_template_count": len(set(template_ids) - set(pilot_ids)),
            "only_in_ai_clean_full_v1_count": len(set(pilot_ids) - set(template_ids)),
            "explanation": "AI track clean_full_v1 replaced 105 human-template rows (including third-party Flipkart/TWCS licence-restricted rows such as v5_ml_fk_hg_*) with licence-cleared Apache-2.0/CC-BY-4.0 rows before Kaggle transmission; original frozen human annotation_dataset_template.csv remains intact.",
        },
        "cohort_distribution": cohort_counts,
        "split_distribution": split_counts,
        "provenance_counts": provenance_counts,
        "licence_counts": licence_counts,
        "pii_scan": {
            "total_rows_scanned": len(template_rows),
            "rows_triggering_privacy_redactor": len(rows_with_pii),
            "trigger_counts_by_entity": dict(pii_triggers),
            "flagged_sample_ids": [r["sample_id"] for r in rows_with_pii],
            "note": "Deterministic regex scan via src.pilot.privacy_redactor.PrivacyRedactor; template rows use anonymized_ticket placeholders where applicable.",
        },
        "label_taxonomy": {
            "categories": schema["$defs"]["category"]["enum"],
            "priorities": schema["$defs"]["priority"]["enum"],
            "languages": schema["$defs"]["language"]["enum"],
            "sentiments": schema["$defs"]["sentiment"]["enum"],
            "requires_human": ["true", "false"],
        },
    }
    (OUT_DIR / "dataset_and_protocol_verification.json").write_text(json.dumps(dataset_verification, indent=2), encoding="utf-8")

    # Slot capacity & dual-annotator conflict-of-interest design report
    assignment_design = {
        "schema_version": "1.0.0",
        "generated_at_utc": now_utc,
        "target_protocol_requirements": {
            "unique_samples": 300,
            "independent_annotations_per_sample": 2,
            "total_required_blind_submissions": 600,
            "adjudication_policy": "Independent third adjudicator required whenever annotator_a and annotator_b disagree on category, priority, language, sentiment, or requires_human.",
            "conflict_of_interest_guards": [
                "SQLite CHECK constraint in canonical_store.py forbids annotator_a_id == annotator_b_id.",
                "Schema rejects LLM/synthetic/heuristic/model_* annotator IDs.",
                "Adjudicator cannot be either of the two primary annotators on the same sample.",
                "Blind payload API masks ground_truth_*, nexus_slm_pred_*, and co-annotator labels prior to completion.",
            ],
        },
        "recommended_annotator_rostering_scenarios": [
            {
                "scenario": "Minimal Cohort (4 Reviewers + 1 Independent Adjudicator)",
                "primary_reviewers": 4,
                "adjudicators": 1,
                "submissions_per_primary_reviewer": 150,
                "pairings": "Pair (R1,R2) on 150 samples, (R3,R4) on 150 samples — or balanced cyclic pairings across EN/HI/HG.",
                "estimated_minutes_per_sample": 2.5,
                "estimated_hours_per_reviewer": 6.25,
            },
            {
                "scenario": "Balanced Language-Matched Cohort (6 Reviewers + 1-2 Adjudicators)",
                "primary_reviewers": 6,
                "adjudicators": "1-2",
                "submissions_per_primary_reviewer": 100,
                "pairings": "2 English-qualified reviewers (100 EN), 2 Hindi-qualified reviewers (100 HI), 2 Hinglish-qualified reviewers (100 HG); zero self-pairing.",
                "estimated_minutes_per_sample": 2.5,
                "estimated_hours_per_reviewer": 4.17,
            },
        ],
        "current_live_database_state": {
            "assignments_created": progress["assignments_created"],
            "samples_assigned": progress["samples_assigned"],
            "assignments_accepted": progress["assignments_accepted"],
            "first_annotations_completed": progress["first_annotations_completed"],
            "total_individual_submissions": total_individual_subs,
            "paired_independent_annotations": progress["paired_independent_annotations"],
            "adjudications_completed": progress["adjudications_completed"],
            "onboarded_real_reviewers": active_primary,
            "onboarded_real_adjudicators": active_adjudicators,
            "audit_chain_valid": progress["audit_chain"]["valid"],
            "audit_chain_entries": progress["audit_chain"]["entries"],
        },
    }
    (OUT_DIR / "assignment_design_report.json").write_text(json.dumps(assignment_design, indent=2), encoding="utf-8")

    # Live honest status report
    lifecycle_status = progress.get("lifecycle_status", "INFRASTRUCTURE_READY")
    if progress["paired_independent_annotations"] == 0 and active_primary == 0:
        gap_status = "NOT_COMPLETED"
        infra_readiness = "INFRASTRUCTURE_READY"
        lifecycle_status = "BLOCKED_EXTERNAL_DEPENDENCY"
    elif lifecycle_status == "GAP02_COMPLETED_AND_GATE_PASSED":
        gap_status = "COMPLETED"
        infra_readiness = "COMPLETED"
    elif lifecycle_status == "GAP02_COMPLETED_BUT_GATE_FAILED":
        gap_status = "COMPLETED_GATE_FAILED"
        infra_readiness = "COMPLETED"
    else:
        gap_status = "IN_PROGRESS"
        infra_readiness = "ACTIVE_COLLECTION"

    status_report = {
        "schema_version": "1.1.0",
        "generated_at_utc": now_utc,
        "gap_id": "GAP-02",
        "gap_status": gap_status,
        "lifecycle_status": lifecycle_status,
        "infrastructure_readiness": infra_readiness,
        "required_external_paired_annotations": 300,
        "required_individual_submissions": 600,
        "completed_external_paired_annotations": progress["paired_independent_annotations"],
        "completed_individual_submissions": total_individual_subs,
        "first_annotations_completed": progress["first_annotations_completed"],
        "onboarded_human_reviewers": active_primary,
        "onboarded_human_adjudicators": active_adjudicators,
        "blocking_external_dependency": (
            "None"
            if gap_status in {"COMPLETED", "COMPLETED_GATE_FAILED"}
            else "Institutional ethics clearance, onboarding of 6 genuine independent external bilingual human annotators (2 EN / 2 HI / 2 HG) and 1-2 independent adjudicators, HTTPS production deployment, and 600 genuine human submissions."
        ),
        "progress_summary_snapshot": progress,
    }
    (OUT_DIR / "human_collection_status.json").write_text(json.dumps(status_report, indent=2), encoding="utf-8")

    print("Wrote JSON artifacts in", OUT_DIR)
    print("Shared IDs with clean_full_v1:", dataset_verification["comparison_with_clean_full_v1_ai_dataset"]["shared_sample_ids"], "PII rows:", len(rows_with_pii), "Cohorts:", cohort_counts)


if __name__ == "__main__":
    main()
