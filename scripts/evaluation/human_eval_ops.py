#!/usr/bin/env python3
"""Human Evaluation Administrative Operations & Readiness CLI (GAP-02 + V6).

Integrates existing evaluation components without duplicating them:
  - evaluation.canonical_store.CanonicalAnnotationStore
  - scripts.evaluation.reviewer_progress_dashboard.build_reviewer_progress_report
  - evidence/research/locked_eval_protocol_v6.json
  - reports/human_evaluation/RECRUITMENT_TRACKER.csv

Subcommands:
  - status: unified live readout of GAP-02, V6, and institutional/vendor recruitment tracker.
  - draft-reminders: emit polite reminder drafts strictly by pseudonymous ID for ACTIVE
    reviewers with outstanding assignments (excludes WITHDRAWN/REVOKED; never sends mail).
  - screen-applicants: batch-screen off-repo applicant records (pseudonymous only, PII
    stripped/rejected, anti-synthetic handle check, dedup, quiz scoring via
    score_reviewer_qualification, language matching, deficit report & dry-run pairing).
  - render-outreach: emit institution-specific and provider-specific draft emails/RFPs
    strictly flagged send_authorized=false / sent=false.
  - v6-status-report: verify all V6 blind evaluation gates and refuse to write a final
    V6 report unless custodian, >=2,400 rows, >=4,800 double annotations, kappa >= 0.80,
    and one-use blind receipt all pass.
  - validate-readiness: anti-fabrication validator for reports/human_evaluation/human_evaluation_readiness.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.inter_annotator_agreement import DISALLOWED_SYNTHETIC_ANNOTATOR_TOKENS  # noqa: E402
from scripts.evaluation.reviewer_progress_dashboard import build_reviewer_progress_report  # noqa: E402
from scripts.evaluation.score_reviewer_qualification import score_qualification_responses  # noqa: E402
from scripts.evaluation.v6_blind_custodian import REQUIRED_SLICES  # noqa: E402

PSEUDONYMOUS_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")
FORBIDDEN_PII_FIELDS: Set[str] = {
    "email",
    "phone",
    "mobile",
    "full_name",
    "name",
    "address",
    "aadhaar",
    "pan",
    "upi",
    "bank_account",
    "ssn",
}
PRIMARY_LANGUAGES = ("english", "hindi", "hinglish")

DEFAULT_CSV = ROOT / "evaluation" / "annotation_dataset_template.csv"
DEFAULT_TRACKER = ROOT / "reports" / "human_evaluation" / "RECRUITMENT_TRACKER.csv"
DEFAULT_V6 = ROOT / "evidence" / "research" / "locked_eval_protocol_v6.json"
DEFAULT_READINESS = ROOT / "reports" / "human_evaluation" / "human_evaluation_readiness.json"

ALLOWED_STATUSES = {
    "COMPLETE_VERIFIED",
    "IN_PROGRESS",
    "BLOCKED_EXTERNAL",
    "FAILED",
    "NOT_STARTED",
}


def summarize_recruitment_tracker(tracker_path: Path) -> Dict[str, Any]:
    if not tracker_path.is_file():
        return {
            "tracker_exists": False,
            "prospects_total": 0,
            "outreach_sent": 0,
            "responses_received": 0,
            "accepted": 0,
            "declined": 0,
        }
    with tracker_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    sent = sum(1 for r in rows if (r.get("outreach_status") or "").strip().upper() in {"SENT", "DELIVERED", "REPLIED"})
    replied = sum(1 for r in rows if (r.get("response_status") or "").strip().upper() not in {"", "NOT_CONTACTED", "PENDING", "NONE"})
    accepted = sum(1 for r in rows if (r.get("response_status") or "").strip().upper() == "ACCEPTED")
    declined = sum(1 for r in rows if (r.get("response_status") or "").strip().upper() == "DECLINED")
    by_type = Counter((r.get("channel_type") or "academic_govt").strip().lower() for r in rows)
    return {
        "tracker_exists": True,
        "prospects_total": len(rows),
        "academic_govt_prospects": int(by_type.get("academic_govt", 0)),
        "professional_vendor_prospects": int(by_type.get("professional_vendor", 0)),
        "outreach_sent": sent,
        "responses_received": replied,
        "accepted": accepted,
        "declined": declined,
    }


def build_combined_status(
    *,
    csv_path: Path = DEFAULT_CSV,
    db_path: Optional[Path] = None,
    tracker_path: Path = DEFAULT_TRACKER,
    v6_path: Path = DEFAULT_V6,
) -> Dict[str, Any]:
    gap02 = build_reviewer_progress_report(csv_path=csv_path, db_path=db_path)
    recruitment = summarize_recruitment_tracker(tracker_path)
    v6: Dict[str, Any] = {}
    if v6_path.is_file():
        v6 = json.loads(v6_path.read_text(encoding="utf-8"))
    return {
        "gap02_primary": {
            "lifecycle_status": gap02["lifecycle_status"],
            "active_primary_reviewers": gap02["active_primary_reviewers"],
            "active_adjudicators": gap02["active_adjudicators"],
            "withdrawn_reviewers": gap02["withdrawn_reviewers"],
            "revoked_reviewers": gap02["revoked_reviewers"],
            "individual_submissions": gap02["total_individual_submissions"],
            "required_individual_submissions": gap02["required_individual_submissions"],
            "paired_annotations": gap02["paired_independent_annotations"],
            "required_paired_annotations": gap02["total_samples"],
            "pending_adjudications": gap02["pending_adjudication_count"],
            "category_kappa": gap02["category_kappa"],
            "priority_linear_kappa": gap02["priority_linear_kappa"],
            "audit_chain_valid": bool(gap02["audit_chain"].get("valid")),
        },
        "v6_blind": {
            "status": v6.get("status", "UNKNOWN"),
            "custodian_role": v6.get("custodian_role", "INDEPENDENT_EVALUATION_CUSTODIAN_TBD"),
            "collected_blind_rows": int(v6.get("collected_blind_rows", 0) or 0),
            "minimum_target_rows": int(v6.get("minimum_target_rows", 2400) or 2400),
            "required_double_annotations": int(v6.get("minimum_target_rows", 2400) or 2400) * 2,
        },
        "recruitment": recruitment,
        "external_send_performed": False,
    }


def generate_reminder_drafts(
    *,
    csv_path: Path = DEFAULT_CSV,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Build polite, non-deceptive reminder drafts ONLY for ACTIVE reviewers with outstanding work."""
    rep = build_reviewer_progress_report(csv_path=csv_path, db_path=db_path)
    drafts: List[Dict[str, Any]] = []
    for r in rep.get("reviewers", []):
        if r.get("status") != "ACTIVE":
            continue
        outstanding = int(r.get("outstanding_assignments", 0) or 0)
        if outstanding <= 0:
            continue
        aid = r["annotator_id"]
        drafts.append({
            "annotator_id": aid,
            "role": r["role"],
            "languages": r["languages"],
            "outstanding_assignments": outstanding,
            "send_authorized": False,
            "subject": f"NEXUS-SLM Study Reminder: {outstanding} pending ticket(s) for {aid}",
            "body": (
                f"Hello {aid},\n\n"
                f"This is a gentle reminder that you currently have {outstanding} unassigned/unsubmitted ticket(s) "
                "in your blind NEXUS-SLM evaluation queue. Please complete them at your own pace with no AI tools.\n"
                "If your availability has changed or you wish to withdraw at any time, simply reply to the study "
                "coordinator and completed work will be handled per the approved policy.\n\n"
                "Thank you for your contribution."
            ),
        })
    return drafts


def screen_applicant_batch(
    applications: Sequence[Dict[str, Any]],
    *,
    required_per_language: int = 2,
    required_adjudicators: int = 1,
) -> Dict[str, Any]:
    """Screen pseudonymous reviewer applications, match languages, and preview blind pairs.

    Enforces:
      - Zero raw PII fields (email, phone, name, Aadhaar, PAN, UPI, etc.)
      - Valid pseudonymous handle + anti-synthetic token blocking
      - Duplicate handle rejection
      - Consent, COI, no-AI, and eligibility attestations
      - Existing score_qualification_responses() rubric (>=8/10 + 100% safety items)
    """
    seen_handles: Set[str] = set()
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    pools: Dict[str, List[str]] = {lang: [] for lang in PRIMARY_LANGUAGES}
    adjudicator_pool: List[str] = []

    for idx, app in enumerate(applications):
        raw_keys = {str(k).strip().lower() for k in app.keys()}
        pii_keys = sorted(raw_keys & FORBIDDEN_PII_FIELDS)
        aid = str(app.get("annotator_id", "")).strip()
        reasons: List[str] = []

        if pii_keys:
            reasons.append(f"Forbidden raw PII field(s) present (keep identity offline): {', '.join(pii_keys)}")
        if not PSEUDONYMOUS_ID_RE.match(aid):
            reasons.append(f"Invalid pseudonymous annotator_id '{aid}'")
        aid_low = aid.lower()
        if any(tok in aid_low for tok in DISALLOWED_SYNTHETIC_ANNOTATOR_TOKENS):
            reasons.append(f"Disallowed synthetic/model identifier in annotator_id '{aid}'")
        if aid and aid in seen_handles:
            reasons.append(f"Duplicate annotator_id '{aid}'")
        if aid:
            seen_handles.add(aid)

        role = str(app.get("role", "annotator_a")).strip().lower()
        if role not in {"annotator_a", "annotator_b", "adjudicator"}:
            reasons.append(f"Invalid role '{role}'")

        langs = sorted({str(x).strip().lower() for x in (app.get("languages") or []) if str(x).strip().lower() in PRIMARY_LANGUAGES})
        if not langs:
            reasons.append("No eligible language cohort declared (need english/hindi/hinglish)")

        for flag in ("consent_acknowledged", "coi_declared", "no_ai_agreed", "eligibility_verified"):
            if not bool(app.get(flag, False)):
                reasons.append(f"Missing required attestation: {flag}=true")

        quiz_resp = app.get("quiz_responses")
        quiz_res: Optional[Dict[str, Any]] = None
        if not isinstance(quiz_resp, dict):
            reasons.append("Missing quiz_responses dict (qual_01..qual_10)")
        else:
            quiz_res = score_qualification_responses(quiz_resp)
            if not quiz_res["passed"]:
                reasons.extend(quiz_res["reasons"])

        if reasons:
            rejected.append({
                "index": idx,
                "annotator_id": aid if not pii_keys else "<REDACTED_ROW_WITH_PII>",
                "decision": "REJECT_OR_DEFER",
                "reasons": reasons,
            })
            continue

        entry = {
            "annotator_id": aid,
            "role": role,
            "languages": langs,
            "qualification_score": quiz_res["category_correct"] if quiz_res else 0,
            "qualification_safety_passed": bool(
                quiz_res and quiz_res["safety_requires_human_correct"] == quiz_res["safety_requires_human_total"]
            ),
            "decision": "QUALIFIED_FOR_ONBOARDING",
        }
        accepted.append(entry)
        if role == "adjudicator":
            adjudicator_pool.append(aid)
        else:
            for lang in langs:
                pools[lang].append(aid)

    # Dry-run balanced language pairing (disjoint reviewer_a != reviewer_b per cohort)
    pairing_plan: Dict[str, Any] = {}
    deficits: Dict[str, int] = {}
    used_counts: Counter[str] = Counter()
    for lang in PRIMARY_LANGUAGES:
        pool = sorted(pools[lang], key=lambda x: (used_counts[x], x))
        if len(pool) >= required_per_language:
            pair = pool[:required_per_language]
            for p in pair:
                used_counts[p] += 1
            pairing_plan[lang] = {"ready": True, "assigned_reviewers": pair, "tickets_each": 100}
            deficits[lang] = 0
        else:
            pairing_plan[lang] = {"ready": False, "assigned_reviewers": pool, "tickets_each": 0}
            deficits[lang] = required_per_language - len(pool)

    adj_deficit = max(0, required_adjudicators - len(adjudicator_pool))
    ready_for_gap02 = all(v == 0 for v in deficits.values()) and adj_deficit == 0

    return {
        "schema_version": "applicant_screening_v1",
        "total_applications": len(applications),
        "qualified_count": len(accepted),
        "rejected_or_deferred_count": len(rejected),
        "qualified_applicants": accepted,
        "rejected_or_deferred": rejected,
        "adjudicator_pool": sorted(adjudicator_pool),
        "language_pairing_plan": pairing_plan,
        "staffing_deficits": {**deficits, "adjudicator": adj_deficit},
        "gap02_roster_ready": ready_for_gap02,
        "db_modified": False,
    }


def render_outreach_packets(tracker_path: Path = DEFAULT_TRACKER) -> List[Dict[str, Any]]:
    """Build institution-specific and provider-specific draft invitations/RFPs (NEVER sends)."""
    if not tracker_path.is_file():
        return []
    with tracker_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    missing_prereqs = [
        "IRB_OR_IEC_REFERENCE_LETTER",
        "APPROVED_COMPENSATION_BUDGET_AND_RATE",
        "OFF_REPO_ENCRYPTED_APPLICATION_FORM_URL",
        "PRODUCTION_TLS13_PORTAL_URL",
        "AUTHORIZED_PI_NAME_AND_INSTITUTIONAL_EMAIL",
    ]
    packets: List[Dict[str, Any]] = []
    for r in rows:
        pid = (r.get("prospect_id") or "").strip()
        org = (r.get("organization") or "").strip()
        dept = (r.get("department_or_group") or "").strip()
        contact = (r.get("official_public_contact") or "").strip()
        langs = (r.get("language_expertise") or "").strip()
        ctype = (r.get("channel_type") or "academic_govt").strip().lower()
        v6_role = (r.get("v6_custodian_candidate") or "no").strip().lower() == "yes"
        pricing = (r.get("public_pricing_or_terms") or "Custom quote / not publicly listed").strip()

        if ctype == "professional_vendor":
            subject = "RFP Inquiry: Independent EN/HI/Hinglish Human Evaluation (GAP-02: 600 annotations; optional V6: 4,800) — NEXUS-SLM"
            body = (
                f"Dear {org} Team ({dept}),\n\n"
                "We are scoping an independent, double-blind multilingual customer-support ticket evaluation "
                "for the open-source NEXUS-SLM research benchmark and would like to request a quote / feasibility check.\n\n"
                f"Target Capabilities ({langs}):\n"
                "- Primary Study (GAP-02): 300 PII-redacted tickets (100 EN, 100 Devanagari HI, 100 Romanized Hinglish), "
                "2 independent human annotators per ticket = 600 submissions (~25-30 total reviewer hours incl. calibration), "
                "plus 1-2 senior adjudicators for disagreements.\n"
                "- Optional Independent Benchmark (V6): >=2,400 separate rights-cleared tickets x 2 independent human ratings "
                "= >=4,800 annotations (~180-240 total hours) with Cohen's kappa >= 0.80.\n"
                "- Strict Rules: Zero AI/LLM/MT assistance permitted; named pseudonymous accounts; NDAs + no-copy terms; "
                "self-paced HTTPS portal (our TLS 1.3 portal) or compatible isolated workspace.\n\n"
                f"Public Terms / Pricing Context Noted: {pricing}\n"
                "Please share: (1) minimum project fee/order size, (2) per-hour or per-annotation indicative rate in INR/USD "
                "for EN/HI/Hinglish & senior QA adjudication, (3) ISO 27001 / SOC 2 / DPDP NDA posture, and (4) turnaround timeline.\n\n"
                "Prerequisites Pending Prior to PO: [TBD: IRB Reference | Approved Budget | Authorized Signatory]\n"
                "Protocol: https://github.com/ASstyles/NEXUS-SLM/blob/main/evaluation/human_evaluation_protocol.md\n"
                "Thank you,\n[PI / Coordinator Name, Role, Official Email]"
            )
        else:
            v6_para = (
                "\nWe are also exploring whether an independent research unit could serve as an arm's-length "
                "evaluation custodian for our locked V6 blind holdout (>=2,400 rows, separate from GAP-02). "
                "No developer would access blind labels.\n"
                if v6_role
                else ""
            )
            subject = f"Request to Circulate Multilingual Human-Evaluation Study Call — {org} ({dept})"
            body = (
                f"Dear {dept}, {org},\n\n"
                "We are conducting an independent human-validation study for NEXUS-SLM, an open-source research "
                "project evaluating customer-support ticket triage and safety escalation across English, Devanagari Hindi, "
                "and Romanized Hinglish.\n\n"
                f"Given {org}'s work relevant to {langs}, we respectfully ask whether you could circulate the "
                "attached study call (no institutional endorsement implied) to eligible postgraduate students, linguists, "
                "or research assistants who have no conflict of interest with NEXUS-SLM:\n"
                "- 6 primary reviewers (2 EN, 2 Devanagari HI, 2 Romanized Hinglish): 100 PII-redacted tickets each "
                "(~2.5-4 hrs self-paced + ~45 min calibration quiz, >=8/10 & 100% safety items).\n"
                "- 1-2 senior adjudicators (disagreements only; never rate same item as A/B).\n"
                "- Strict no-AI / no-translation-tool policy; TLS 1.3 blind portal; voluntary participation & withdrawal.\n"
                "- Compensation / Honorarium: [TBD — approved rate & IEC/IRB reference attached before sending].\n"
                f"{v6_para}\n"
                "Ethics / IRB Reference: [TBD — attach approval or formal exemption letter]\n"
                "Protocol & Onboarding: https://github.com/ASstyles/NEXUS-SLM/blob/main/docs/human_evaluation/RECRUITMENT_PROTOCOL.md\n"
                "Off-Repo Application Form: [TBD — encrypted institutional form URL]\n\n"
                "Thank you for considering this request.\n"
                "[PI Name, Affiliation, Official Contact Email]"
            )

        packets.append({
            "prospect_id": pid,
            "channel_type": ctype,
            "organization": org,
            "department_or_group": dept,
            "official_public_contact": contact,
            "language_expertise": langs,
            "v6_custodian_candidate": v6_role,
            "send_authorized": False,
            "sent": False,
            "missing_prerequisites": missing_prereqs,
            "subject": subject,
            "body": body,
        })
    return packets


def evaluate_v6_completion(
    *,
    v6_path: Path = DEFAULT_V6,
    cohort_validation_path: Optional[Path] = None,
    iaa_path: Optional[Path] = None,
    lock_file: Optional[Path] = None,
    min_kappa: float = 0.80,
) -> Dict[str, Any]:
    """Audit all locked V6 evaluation gates and refuse premature final report generation."""
    v6 = json.loads(v6_path.read_text(encoding="utf-8")) if v6_path.is_file() else {}
    custodian = str(v6.get("custodian_role", "INDEPENDENT_EVALUATION_CUSTODIAN_TBD")).strip()
    custodian_appointed = bool(custodian) and "TBD" not in custodian.upper()
    target_rows = int(v6.get("minimum_target_rows", sum(REQUIRED_SLICES.values())) or sum(REQUIRED_SLICES.values()))

    c_val = json.loads(cohort_validation_path.read_text(encoding="utf-8")) if (cohort_validation_path and cohort_validation_path.is_file()) else None
    iaa = json.loads(iaa_path.read_text(encoding="utf-8")) if (iaa_path and iaa_path.is_file()) else None
    lock_history = json.loads(lock_file.read_text(encoding="utf-8")) if (lock_file and lock_file.is_file()) else []

    row_count = int((c_val or {}).get("row_count", v6.get("collected_blind_rows", 0)) or 0)
    slice_counts = (c_val or {}).get("slice_counts") or {}
    slices_ok = bool(c_val and c_val.get("valid") and all(int(slice_counts.get(k, 0)) >= v for k, v in REQUIRED_SLICES.items()))
    pairs = int((iaa or {}).get("completed_pairs", 0) or 0)
    k_cat = (iaa or {}).get("kappa_category")
    k_prio = (iaa or {}).get("kappa_priority_linear")
    k_esc = (iaa or {}).get("kappa_requires_human")
    iaa_ok = bool(
        iaa
        and pairs >= target_rows
        and k_cat is not None and k_cat >= min_kappa
        and k_prio is not None and k_prio >= min_kappa
        and k_esc is not None and k_esc >= min_kappa
        and bool(iaa.get("passes_iaa_gate"))
    )
    single_use_ok = any(h.get("exposure_status") == "BLIND_LOCKED_SINGLE_USE" for h in lock_history if isinstance(h, dict))

    gates = {
        "custodian_appointed": custodian_appointed,
        "cohort_validated_ge_2400_all_slices": bool(row_count >= target_rows and slices_ok),
        "double_annotations_ge_4800": pairs >= target_rows,
        "iaa_kappa_ge_080_all_three": iaa_ok,
        "one_use_blind_receipt_present": single_use_ok,
    }
    all_passed = all(gates.values())
    return {
        "schema_version": "v6_completion_audit_v1",
        "protocol_status": v6.get("status", "UNKNOWN"),
        "custodian_role": custodian,
        "row_count": row_count,
        "required_rows": target_rows,
        "completed_double_annotated_pairs": pairs,
        "required_double_annotated_pairs": target_rows,
        "individual_annotations_recorded": pairs * 2,
        "required_individual_annotations": target_rows * 2,
        "kappa_category": k_cat,
        "kappa_priority_linear": k_prio,
        "kappa_requires_human": k_esc,
        "one_use_receipts": len(lock_history),
        "gates": gates,
        "all_gates_passed": all_passed,
        "status": "COMPLETE_VERIFIED" if all_passed else "BLOCKED_EXTERNAL",
    }


def render_v6_final_report_md(audit: Dict[str, Any]) -> str:
    if not audit.get("all_gates_passed"):
        raise ValueError("REFUSED: Cannot emit BLIND_EVALUATION_V6_FINAL_REPORT.md while V6 gates remain unmet.")
    lines = [
        "# Independent Blind Evaluation (`V6`) Final Report",
        "",
        f"**Status:** `{audit['status']}`  ",
        f"**Custodian:** `{audit['custodian_role']}`  ",
        f"**Verified Blind Rows:** `{audit['row_count']} / {audit['required_rows']}`  ",
        f"**Verified Double-Annotated Pairs:** `{audit['completed_double_annotated_pairs']} / {audit['required_double_annotated_pairs']}` (`{audit['individual_annotations_recorded']}` individual human annotations)  ",
        f"**Cohen's κ (category):** `{audit['kappa_category']}`  ",
        f"**Cohen's κ (priority, linear):** `{audit['kappa_priority_linear']}`  ",
        f"**Cohen's κ (`requires_human`):** `{audit['kappa_requires_human']}`  ",
        f"**One-Use Blind Receipts:** `{audit['one_use_receipts']}`",
        "",
        "All locked V6 gates verified without AI/synthetic labels or exposed V5/GAP-02 rows.",
    ]
    return "\n".join(lines) + "\n"


def validate_human_eval_readiness(
    readiness_path: Path = DEFAULT_READINESS,
    *,
    csv_path: Path = DEFAULT_CSV,
    db_path: Optional[Path] = None,
    v6_path: Path = DEFAULT_V6,
    strict: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = []
    if not readiness_path.is_file():
        return {"valid": False, "release_ready": False, "errors": [f"Missing readiness file: {readiness_path}"]}

    data = json.loads(readiness_path.read_text(encoding="utf-8"))
    gates = data.get("gates")
    if not isinstance(gates, dict):
        return {"valid": False, "release_ready": False, "errors": ["Missing 'gates' mapping"]}

    gap02 = build_reviewer_progress_report(csv_path=csv_path, db_path=db_path)
    v6 = json.loads(v6_path.read_text(encoding="utf-8")) if v6_path.is_file() else {}
    v6_rows = int(v6.get("collected_blind_rows", 0) or 0)
    v6_target = int(v6.get("minimum_target_rows", 2400) or 2400)

    incomplete: List[str] = []
    for gname, g in gates.items():
        st = str(g.get("status", ""))
        if st not in ALLOWED_STATUSES:
            errors.append(f"{gname}: invalid status '{st}'")
        elif st != "COMPLETE_VERIFIED":
            incomplete.append(gname)
        ev = str(g.get("evidence_path", "")).strip()
        if not ev or not (ROOT / ev).is_file():
            errors.append(f"{gname}: missing evidence_path '{ev}'")

    # Anti-fabrication enforcement against live canonical store & V6 protocol
    p_gate = gates.get("primary_human_evaluation", {})
    if p_gate.get("status") == "COMPLETE_VERIFIED":
        if gap02["total_individual_submissions"] < 600 or gap02["paired_independent_annotations"] < 300:
            errors.append(
                f"primary_human_evaluation: CANNOT be COMPLETE_VERIFIED with "
                f"{gap02['total_individual_submissions']}/600 individual and "
                f"{gap02['paired_independent_annotations']}/300 paired"
            )
        if not gap02["gate_checks"]["kappa_ge_080"]:
            errors.append("primary_human_evaluation: CANNOT be COMPLETE_VERIFIED with kappa < 0.80 or null")
        if not gap02["gate_checks"]["roster_6_primary_1_adjudicator"]:
            errors.append("primary_human_evaluation: CANNOT be COMPLETE_VERIFIED without 6 primary + >=1 adjudicator")

    v_gate = gates.get("v6_blind_evaluation", {})
    if v_gate.get("status") == "COMPLETE_VERIFIED":
        if v6_rows < v6_target:
            errors.append(f"v6_blind_evaluation: CANNOT be COMPLETE_VERIFIED with {v6_rows}/{v6_target} blind rows")
        if "TBD" in str(v6.get("custodian_role", "TBD")).upper():
            errors.append("v6_blind_evaluation: CANNOT be COMPLETE_VERIFIED with unappointed custodian")

    e_gate = gates.get("ethics_and_governance", {})
    if e_gate.get("status") == "COMPLETE_VERIFIED" and not bool(e_gate.get("irb_determination_recorded", False)):
        errors.append("ethics_and_governance: CANNOT be COMPLETE_VERIFIED without irb_determination_recorded=true")

    r_gate = gates.get("reviewer_recruitment", {})
    if r_gate.get("status") == "COMPLETE_VERIFIED" and (
        gap02["active_primary_reviewers"] < 6 or gap02["active_adjudicators"] < 1
    ):
        errors.append("reviewer_recruitment: CANNOT be COMPLETE_VERIFIED without 6 active primary + >=1 adjudicator")

    release_ready = (len(errors) == 0) and (len(incomplete) == 0)
    if strict and incomplete:
        for gn in incomplete:
            errors.append(f"STRICT BLOCK: '{gn}' status='{gates[gn].get('status')}' != COMPLETE_VERIFIED")

    return {
        "valid": len(errors) == 0,
        "release_ready": release_ready,
        "total_gates": len(gates),
        "complete_gates": len(gates) - len(incomplete),
        "incomplete_gates": incomplete,
        "errors": errors,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Human Evaluation Ops & Governance CLI (GAP-02 + V6)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status")
    p_st.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p_st.add_argument("--db", type=Path, default=None)
    p_st.add_argument("--tracker", type=Path, default=DEFAULT_TRACKER)
    p_st.add_argument("--v6", type=Path, default=DEFAULT_V6)

    p_rem = sub.add_parser("draft-reminders")
    p_rem.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p_rem.add_argument("--db", type=Path, default=None)

    p_scr = sub.add_parser("screen-applicants")
    p_scr.add_argument("--applications-json", type=Path, required=True)
    p_scr.add_argument("--output-json", type=Path, default=None)

    p_out = sub.add_parser("render-outreach")
    p_out.add_argument("--tracker", type=Path, default=DEFAULT_TRACKER)
    p_out.add_argument("--output-json", type=Path, default=None)
    p_out.add_argument("--output-md", type=Path, default=None)

    p_v6 = sub.add_parser("v6-status-report")
    p_v6.add_argument("--v6", type=Path, default=DEFAULT_V6)
    p_v6.add_argument("--cohort-validation-json", type=Path, default=None)
    p_v6.add_argument("--iaa-json", type=Path, default=None)
    p_v6.add_argument("--lock-file", type=Path, default=None)
    p_v6.add_argument("--write-final-md", type=Path, default=None)

    p_val = sub.add_parser("validate-readiness")
    p_val.add_argument("--path", type=Path, default=DEFAULT_READINESS)
    p_val.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p_val.add_argument("--db", type=Path, default=None)
    p_val.add_argument("--v6", type=Path, default=DEFAULT_V6)
    p_val.add_argument("--strict", action="store_true")

    args = ap.parse_args()
    if args.cmd == "status":
        print(json.dumps(build_combined_status(csv_path=args.csv, db_path=args.db, tracker_path=args.tracker, v6_path=args.v6), indent=2))
        return 0
    if args.cmd == "draft-reminders":
        print(json.dumps({"send_authorized": False, "drafts": generate_reminder_drafts(csv_path=args.csv, db_path=args.db)}, indent=2))
        return 0
    if args.cmd == "screen-applicants":
        apps = json.loads(args.applications_json.read_text(encoding="utf-8"))
        res = screen_applicant_batch(apps)
        txt = json.dumps(res, indent=2) + "\n"
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(txt, encoding="utf-8")
        print(txt)
        return 0 if res["gap02_roster_ready"] else 1
    if args.cmd == "render-outreach":
        packets = render_outreach_packets(tracker_path=args.tracker)
        payload = {"send_authorized": False, "external_send_performed": False, "count": len(packets), "packets": packets}
        txt = json.dumps(payload, indent=2) + "\n"
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(txt, encoding="utf-8")
        if args.output_md:
            md_lines = [
                "# Tailored Outreach & RFP Packets (`NOT SENT — AWAITING APPROVAL`)",
                "",
                "**Generated from:** `reports/human_evaluation/RECRUITMENT_TRACKER.csv`  ",
                "**Send Status:** **`0 / " + str(len(packets)) + " SENT`** (`send_authorized: false`)  ",
                "**Do NOT send** until IRB/IEC determination, approved compensation budget, off-repo form URL, TLS 1.3 portal URL, and authorized PI email are inserted.",
                "",
            ]
            for p in packets:
                md_lines.extend([
                    f"## {p['prospect_id']} — {p['organization']} ({p['department_or_group']})",
                    f"- **Type:** `{p['channel_type']}` | **Languages:** {p['language_expertise']} | **V6 Custodian Candidate:** `{p['v6_custodian_candidate']}`",
                    f"- **Verified Official Contact:** `{p['official_public_contact']}`",
                    f"- **Subject:** `{p['subject']}`",
                    "",
                    "```text",
                    p["body"],
                    "```",
                    "",
                ])
            args.output_md.parent.mkdir(parents=True, exist_ok=True)
            args.output_md.write_text("\n".join(md_lines), encoding="utf-8")
        print(txt if not args.output_md else json.dumps({"count": len(packets), "output_md": str(args.output_md), "external_send_performed": False}, indent=2))
        return 0
    if args.cmd == "v6-status-report":
        audit = evaluate_v6_completion(
            v6_path=args.v6,
            cohort_validation_path=args.cohort_validation_json,
            iaa_path=args.iaa_json,
            lock_file=args.lock_file,
        )
        print(json.dumps(audit, indent=2))
        if args.write_final_md:
            if not audit["all_gates_passed"]:
                return 1
            args.write_final_md.parent.mkdir(parents=True, exist_ok=True)
            args.write_final_md.write_text(render_v6_final_report_md(audit), encoding="utf-8")
        return 0 if audit["all_gates_passed"] else 1
    if args.cmd == "validate-readiness":
        res = validate_human_eval_readiness(args.path, csv_path=args.csv, db_path=args.db, v6_path=args.v6, strict=args.strict)
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
