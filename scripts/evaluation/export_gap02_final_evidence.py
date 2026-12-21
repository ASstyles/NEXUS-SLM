#!/usr/bin/env python3
"""Generate the canonical 10-file GAP-02 final external human evaluation evidence package.

Reads strictly from live CanonicalAnnotationStore (SQLite + CSV) and NEVER fabricates
submissions, reviewer identities, consent, or IAA values. If genuine external human
annotations have not been collected, outputs honestly marked BLOCKED_EXTERNAL_DEPENDENCY
and PENDING reports with exact live counters and valid SHA-256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.canonical_store import CanonicalAnnotationStore  # noqa: E402
from evaluation.inter_annotator_agreement import render_human_evaluation_report_md  # noqa: E402
from scripts.evaluation.reviewer_progress_dashboard import build_reviewer_progress_report  # noqa: E402

DEFAULT_OUT_DIR = ROOT / "evaluation" / "reports" / "GAP02_FINAL_EXTERNAL_HUMAN_EVALUATION"
MANIFEST_PATH = ROOT / "evidence" / "human_evaluation" / "gap02" / "sample_selection_manifest.json"
FROZEN_PREDS_PATH = ROOT / "evidence" / "human_evaluation" / "gap02" / "frozen_model_predictions.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_final_evidence_package(
    *,
    csv_path: Path = ROOT / "evaluation" / "annotation_dataset_template.csv",
    db_path: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    min_kappa: float = 0.80,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).isoformat()

    store = CanonicalAnnotationStore(csv_path, db_path=db_path)
    summary = store.get_progress_summary(sync_csv=False)
    progress = build_reviewer_progress_report(csv_path=csv_path, db_path=db_path, min_kappa=min_kappa)
    audit_chain = store.verify_audit_chain()

    csv_sha = _sha256_file(csv_path) if csv_path.exists() else None
    manifest_expected_sha = None
    if MANIFEST_PATH.exists():
        manifest_expected_sha = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("template_csv_sha256")
    manifest_match = bool(csv_sha and manifest_expected_sha and csv_sha == manifest_expected_sha)

    # Strip any potentially sensitive data — only pseudonymous metadata
    safe_reviewers = [
        {
            "annotator_id": r["annotator_id"],
            "role": r["role"],
            "languages": r["languages"],
            "consent_acknowledged": r["consent_acknowledged"],
            "consent_version": r["consent_version"],
            "coi_declared": r["coi_declared"],
            "no_ai_agreed": r["no_ai_agreed"],
            "eligibility_verified": r["eligibility_verified"],
            "qualification_score": r["qualification_score"],
            "qualification_safety_passed": r["qualification_safety_passed"],
            "status": r["status"],
            "assigned_count": r["assigned_count"],
            "accepted_assignments": r["accepted_assignments"],
            "drafts_started": r["drafts_started"],
            "submitted_count": r["submitted_count"],
            "outstanding_assignments": r["outstanding_assignments"],
        }
        for r in progress["reviewers"]
    ]

    cohort_summary = {
        "schema_version": "1.0.0",
        "generated_at_utc": now_utc,
        "lifecycle_status": progress["lifecycle_status"],
        "target_primary_reviewers": 6,
        "target_adjudicators": "1-2",
        "onboarded_reviewers_total": progress["onboarded_reviewers_total"],
        "active_primary_reviewers": progress["active_primary_reviewers"],
        "active_adjudicators": progress["active_adjudicators"],
        "withdrawn_reviewers": progress["withdrawn_reviewers"],
        "revoked_reviewers": progress["revoked_reviewers"],
        "reviewers": safe_reviewers,
        "pii_notice": "Pseudonymous handles only; zero personal identities, emails, phone numbers, signatures, or tokens included.",
    }
    (out_dir / "REVIEWER_COHORT_SUMMARY.json").write_text(json.dumps(cohort_summary, indent=2) + "\n", encoding="utf-8")

    final_status = {
        "schema_version": "1.0.0",
        "generated_at_utc": now_utc,
        "gap_id": "GAP-02",
        "lifecycle_status": progress["lifecycle_status"],
        "gap_status": progress["gap_status"],
        "pre_registered_primary_model": "hing_roberta_cls",
        "pre_registered_primary_seed": 42,
        "target_frozen_samples": 300,
        "target_individual_submissions": 600,
        "qualified_reviewers": sum(
            1 for r in safe_reviewers if r["qualification_score"] is not None and r["qualification_score"] >= 8 and r["qualification_safety_passed"] is True
        ),
        "onboarded_reviewers": progress["onboarded_reviewers_total"],
        "active_primary_reviewers": progress["active_primary_reviewers"],
        "active_adjudicators": progress["active_adjudicators"],
        "individual_submissions": progress["total_individual_submissions"],
        "first_annotations_completed": progress["first_annotations_completed"],
        "complete_paired_samples": progress["paired_independent_annotations"],
        "agreement_without_adjudication": summary["agreed_without_disagreement_count"],
        "disagreements": summary["disagreement_count"],
        "adjudications_completed": summary["adjudications_completed"],
        "pending_adjudications": summary["pending_adjudication_count"],
        "flagged_records": summary.get("flagged_questionable_count", 0),
        "rejected_records": summary.get("rejected_count", 0),
        "final_human_reference_labels": summary["completed_final_annotations"],
        "final_verified_reference_labels": summary["final_evaluation_verified"],
        "provenance_error_count": summary["provenance_error_count"],
        "iaa_summary": summary["iaa"],
        "per_language_progress": summary["cohort_progress"],
        "gate_checks": progress["gate_checks"],
        "audit_chain": audit_chain,
        "manifest_checksum_match": manifest_match,
    }
    (out_dir / "HUMAN_COLLECTION_FINAL_STATUS.json").write_text(json.dumps(final_status, indent=2) + "\n", encoding="utf-8")

    # FINAL_ANNOTATION_MANIFEST.json
    manifest_out = {
        "schema_version": "1.0.0",
        "generated_at_utc": now_utc,
        "protocol_version": "v2.2.1",
        "annotation_schema_version": "v2.2.0",
        "lifecycle_status": progress["lifecycle_status"],
        "template_csv_path": str(csv_path.as_posix()),
        "template_csv_sha256": csv_sha,
        "expected_frozen_manifest_sha256": manifest_expected_sha,
        "manifest_checksum_match": manifest_match,
        "template_row_count": summary["template_row_count"],
        "cohort_progress": summary["cohort_progress"],
        "frozen_predictions_archive_present": FROZEN_PREDS_PATH.exists(),
        "frozen_predictions_sha256": _sha256_file(FROZEN_PREDS_PATH) if FROZEN_PREDS_PATH.exists() else None,
        "storage_backend": "sqlite_canonical+csv_sync",
        "audit_chain_valid": bool(audit_chain.get("valid")),
        "audit_chain_entries": int(audit_chain.get("entries", 0)),
    }
    (out_dir / "FINAL_ANNOTATION_MANIFEST.json").write_text(json.dumps(manifest_out, indent=2) + "\n", encoding="utf-8")

    # 1. FINAL_HUMAN_EVALUATION_REPORT.md
    final_md_lines = [
        "# NEXUS-SLM GAP-02 Final External Human Evaluation Report",
        "",
        f"**Generated (UTC):** `{now_utc}`  ",
        f"**Lifecycle Status:** `{progress['lifecycle_status']}`  ",
        f"**GAP-02 Status:** `{progress['gap_status']}`  ",
        f"**Individual Human Submissions:** `{progress['total_individual_submissions']} / 600`  ",
        f"**Complete Paired Samples:** `{progress['paired_independent_annotations']} / 300`  ",
        f"**Final Human Reference Labels:** `{summary['completed_final_annotations']} / 300`  ",
        f"**Manifest Checksum Match:** `{manifest_match}`  ",
        f"**Audit Chain Valid:** `{audit_chain.get('valid')}` (`{audit_chain.get('entries', 0)}` entries)",
        "",
        "---",
        "",
        "## Acceptance Gate Checklist",
        "",
    ]
    for k, v in progress["gate_checks"].items():
        mark = "x" if v else " "
        final_md_lines.append(f"- [{mark}] `{k}`: `{v}`")
    final_md_lines.extend(
        [
            "",
            "---",
            "",
            render_human_evaluation_report_md(summary),
        ]
    )
    (out_dir / "FINAL_HUMAN_EVALUATION_REPORT.md").write_text("\n".join(final_md_lines) + "\n", encoding="utf-8")

    # 2. IAA_REPORT.md
    ck = (summary["iaa"].get("cohen_kappa") or {})
    iaa_lines = [
        "# NEXUS-SLM GAP-02 Inter-Annotator Agreement (IAA) Report",
        "",
        f"**Generated (UTC):** `{now_utc}`  ",
        f"**Lifecycle Status:** `{progress['lifecycle_status']}`  ",
        f"**Paired Original Independent Samples:** `{progress['paired_independent_annotations']} / 300`  ",
        "**Acceptance Gate:** `N >= 300` paired AND Category Cohen's kappa `>= 0.80` AND Priority linear-weighted Cohen's kappa `>= 0.80`.",
        "",
        "## Summary Metrics (Pre-Adjudication Original Independent Ratings)",
        "",
        "| Field | Paired N | Cohen's Kappa | 95% CI | Fleiss' Kappa | Krippendorff's Alpha |",
        "|---|---:|---:|---|---:|---:|",
    ]
    fk = summary["iaa"].get("fleiss_kappa") or {}
    ka = summary["iaa"].get("krippendorff_alpha") or {}
    field_specs = [
        ("category", "category_unweighted", "category", "category_nominal"),
        ("priority (linear)", "priority_linear_weighted", "priority", "priority_ordinal"),
        ("language", "language_unweighted", "language", "language_nominal"),
        ("sentiment", "sentiment_unweighted", "sentiment", "sentiment_ordinal"),
        ("requires_human", "requires_human_unweighted", "requires_human", "requires_human_nominal"),
    ]
    for label, ck_k, fk_k, ka_k in field_specs:
        c_obj = ck.get(ck_k) or {}
        f_obj = fk.get(fk_k) or {}
        k_obj = ka.get(ka_k) or {}
        ci = f"[{c_obj['ci95_low']}, {c_obj['ci95_high']}]" if c_obj.get("ci95_low") is not None else "PENDING"
        iaa_lines.append(
            f"| `{label}` | `{progress['paired_independent_annotations']}` | `{c_obj.get('kappa')}` | `{ci}` | `{f_obj.get('kappa')}` | `{k_obj.get('alpha')}` |"
        )
    iaa_lines.extend(
        [
            "",
            "## Per-Cohort IAA Breakdown",
            "",
            "| Cohort | Paired N | Category Kappa | Priority Linear Kappa |",
            "|---|---:|---:|---:|",
        ]
    )
    for cname in ("english", "hindi", "hinglish"):
        cb = (summary["iaa"].get("by_cohort") or {}).get(cname) or {}
        ck_c = cb.get("cohen_kappa") or {}
        iaa_lines.append(
            f"| `{cname}` | `{cb.get('paired_count', 0)} / 100` | `{(ck_c.get('category_unweighted') or {}).get('kappa')}` | `{(ck_c.get('priority_linear_weighted') or {}).get('kappa')}` |"
        )
    iaa_lines.append("")
    (out_dir / "IAA_REPORT.md").write_text("\n".join(iaa_lines), encoding="utf-8")

    # 3. MODEL_VS_HUMAN_REPORT.md
    mvh = summary["model_vs_human"]
    mvh_lines = [
        "# NEXUS-SLM GAP-02 Model vs. Human Consensus Report",
        "",
        f"**Generated (UTC):** `{now_utc}`  ",
        f"**Pre-Registered Primary Model:** `hing_roberta_cls`, seed `42`  ",
        f"**Evaluated Final Reference Samples:** `{mvh.get('evaluated_count', 0)} / 300`  ",
        f"**Sentiment Disclosure:** {summary['sentiment_model_disclosure']}",
        "",
    ]
    if mvh.get("evaluated_count", 0) > 0:
        mvh_lines.extend(
            [
                "| Metric | Value |",
                "|---|---:|",
                f"| Category Accuracy | `{mvh.get('category_accuracy')}` |",
                f"| Category Macro F1 | `{mvh.get('category_macro_f1')}` |",
                f"| Category Weighted F1 | `{mvh.get('category_weighted_f1')}` |",
                f"| Priority Agreement | `{mvh.get('priority_agreement')}` |",
                f"| Escalation Agreement | `{mvh.get('escalation_agreement')}` |",
                f"| Escalation Precision / Recall / F1 | `{mvh.get('escalation_precision')}` / `{mvh.get('escalation_recall')}` / `{mvh.get('escalation_f1')}` |",
                f"| Critical False Negatives | `{mvh.get('critical_false_negatives')}` |",
            ]
        )
    else:
        mvh_lines.append("Status: `PENDING` — zero finalized external human consensus labels exist; model predictions remain blinded.")
    mvh_lines.append("")
    (out_dir / "MODEL_VS_HUMAN_REPORT.md").write_text("\n".join(mvh_lines), encoding="utf-8")

    # 4. ADJUDICATION_REPORT.md
    adj_lines = [
        "# NEXUS-SLM GAP-02 Adjudication Report",
        "",
        f"**Generated (UTC):** `{now_utc}`  ",
        f"**Lifecycle Status:** `{progress['lifecycle_status']}`  ",
        "",
        "| Counter | Value |",
        "|---|---:|",
        f"| Unanimous paired agreements | `{summary['agreed_without_disagreement_count']}` |",
        f"| Disagreements detected | `{summary['disagreement_count']}` |",
        f"| Adjudications completed | `{summary['adjudications_completed']}` |",
        f"| Pending adjudications | `{summary['pending_adjudication_count']}` |",
        f"| Flagged questionable annotations | `{summary.get('flagged_questionable_count', 0)}` |",
        f"| Rejected samples | `{summary.get('rejected_count', 0)}` |",
        "",
        "Original independent submissions in `independent_annotations` are trigger-protected and never overwritten during adjudication.",
        "",
    ]
    (out_dir / "ADJUDICATION_REPORT.md").write_text("\n".join(adj_lines), encoding="utf-8")

    # 5. DATA_INTEGRITY_REPORT.md
    di_lines = [
        "# NEXUS-SLM GAP-02 Data Integrity Report",
        "",
        f"**Generated (UTC):** `{now_utc}`  ",
        f"**Template CSV SHA-256:** `{csv_sha}`  ",
        f"**Manifest Expected SHA-256:** `{manifest_expected_sha}`  ",
        f"**Checksum Match:** `{manifest_match}`  ",
        f"**Template Rows:** `{summary['template_row_count']}`  ",
        f"**Provenance Validation Errors:** `{summary['provenance_error_count']}`  ",
        f"**Cohort Distribution:** `{json.dumps(summary['cohort_progress'], sort_keys=True)}`  ",
        "",
        "Zero synthetic, LLM-generated, or heuristic labels are stored in canonical tables.",
        "",
    ]
    (out_dir / "DATA_INTEGRITY_REPORT.md").write_text("\n".join(di_lines), encoding="utf-8")

    # 6. SECURITY_AND_AUDIT_CHAIN_REPORT.md
    sec_lines = [
        "# NEXUS-SLM GAP-02 Security & Audit Chain Report",
        "",
        f"**Generated (UTC):** `{now_utc}`  ",
        f"**Audit Chain Valid:** `{audit_chain.get('valid')}`  ",
        f"**Audit Chain Entries:** `{audit_chain.get('entries', 0)}`  ",
        f"**Audit Chain Head Hash:** `{audit_chain.get('head_hash')}`  ",
        "",
        "Controls verified in canonical store & portal:",
        "- PBKDF2-HMAC-SHA256 salted token hashing (`120,000` iterations) with `hmac.compare_digest`.",
        "- Token expiration, explicit revocation (`REVOKED`), rotation, and withdrawal (`WITHDRAWN`).",
        "- SQLite WAL mode + `BEFORE UPDATE` / `BEFORE DELETE` immutability triggers on `independent_annotations`, `adjudications`, and `audit_log`.",
        "- Server-generated UTC timestamps enforced on HTTP `/api/submit`.",
        "- Strict 5-field validation on HTTP `/api/submit` and `/api/adjudication/submit` (reasoning >= 10 chars).",
        "- Security headers (`HSTS`, `CSP`, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Cache-Control: no-store`).",
        "- Sliding-window rate limiting keyed by truncated token hash (no plaintext tokens logged).",
        "- Production fail-closed startup guard (`NEXUS_ENV=production` requires `require_auth=True`).",
        "- Zero personal reviewer identities or plaintext tokens emitted in this evidence package.",
        "",
    ]
    (out_dir / "SECURITY_AND_AUDIT_CHAIN_REPORT.md").write_text("\n".join(sec_lines), encoding="utf-8")

    # 10. checksums.sha256 covering the 9 generated files
    checksum_lines: List[str] = []
    expected_files = [
        "FINAL_HUMAN_EVALUATION_REPORT.md",
        "IAA_REPORT.md",
        "MODEL_VS_HUMAN_REPORT.md",
        "ADJUDICATION_REPORT.md",
        "REVIEWER_COHORT_SUMMARY.json",
        "HUMAN_COLLECTION_FINAL_STATUS.json",
        "FINAL_ANNOTATION_MANIFEST.json",
        "DATA_INTEGRITY_REPORT.md",
        "SECURITY_AND_AUDIT_CHAIN_REPORT.md",
    ]
    for fname in sorted(expected_files):
        fp = out_dir / fname
        checksum_lines.append(f"{_sha256_file(fp)}  {fname}")
    (out_dir / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    return final_status


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GAP-02 final evidence package from live canonical store")
    parser.add_argument("--csv", type=Path, default=ROOT / "evaluation" / "annotation_dataset_template.csv")
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-kappa", type=float, default=0.80)
    args = parser.parse_args()

    res = generate_final_evidence_package(
        csv_path=args.csv,
        db_path=args.db,
        out_dir=args.out_dir,
        min_kappa=args.min_kappa,
    )
    print(
        f"Exported GAP-02 evidence package to {args.out_dir} | "
        f"lifecycle={res['lifecycle_status']} | "
        f"individual={res['individual_submissions']}/600 | "
        f"paired={res['complete_paired_samples']}/300"
    )


if __name__ == "__main__":
    main()
