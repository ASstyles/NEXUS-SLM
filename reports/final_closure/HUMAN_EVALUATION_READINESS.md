# Human Evaluation (`GAP-02`) Readiness Report

**Generated (UTC):** `2026-12-27`  
**Gate Status:** **`BLOCKED_EXTERNAL`** (`BLOCKED_EXTERNAL_RECRUITMENT`)  
**Authoritative Evidence:** [`evaluation/iaa_summary.json`](../../evaluation/iaa_summary.json), [`evidence/readiness/external_readiness.json`](../../evidence/readiness/external_readiness.json), [`docs/human_evaluation/RECRUITMENT_PROTOCOL.md`](../../docs/human_evaluation/RECRUITMENT_PROTOCOL.md)

---

## 1. Live Quantitative Counters

| Metric | Current Verified Value | Required Target | Source |
|---|---:|---:|---|
| People invited (confirmed) | `0` | `>= 6` primary + `1–2` adjudicators | `external_readiness.json` |
| People accepted | `0` | `>= 6` primary + `1–2` adjudicators | `external_readiness.json` |
| Verified / qualified reviewers | `0` | `6` (`2` EN, `2` HI Devanagari, `2` Hinglish) | `external_readiness.json` |
| Active reviewers | `0` | `6` | `external_readiness.json` |
| Assignments created | `0` | `600` (`300` paired items) | `evaluation/iaa_summary.json` |
| Completed individual submissions | **`0`** | **`600`** | `evaluation/iaa_summary.json` |
| Completed paired annotations | **`0`** | **`300`** (`100` EN / `100` HI / `100` HG) | `evaluation/iaa_summary.json` |
| Adjudicated disagreements | `0` | `100%` of disagreements (`0` pending) | `evaluation/iaa_summary.json` |
| Invalid / rejected submissions | `0` | `0` provenance errors | `evaluation/iaa_summary.json` |
| Eligible final records | **`0`** | **`300`** | `evaluation/iaa_summary.json` |
| Cohen's `κ` (category, unweighted) | `null` | `>= 0.80` | `evaluation/iaa_summary.json` |
| Cohen's `κ` (priority, linear weighted) | `null` | `>= 0.80` | `evaluation/iaa_summary.json` |

*Synthetic test fixtures and `GAP-02A` AI-judge runs (`900/900` surrogate slots) are strictly excluded from every counter above.*

## 2. Engineering & Operational Infrastructure (Completed)

- **Hardened blind annotation portal (`api/reviewer_portal.py`):** RBAC authentication, blind language-matched assignment, reviewer separation (no access to peer answers before submission), duplicate-submission protection, `BEGIN IMMEDIATE` hash-chained audit trail, PII redaction on notes/reasoning, immutable submitted records, flagged-annotation IAA exclusion, export integrity, WAL backup/restore.
- **Deployment stack:** TLS 1.3 deployment manifest in [`deploy/annotation_portal/`](../../deploy/annotation_portal/).
- **Frozen cohort & protocol:** `v2.2.1` protocol with `300`-row PII-clean cohort (`evaluation/annotation_dataset_template.csv`: `100` English, `100` Devanagari Hindi, `100` Romanized Hinglish).
- **Recruitment & governance toolkit (`docs/human_evaluation/`):** invitation template, eligibility & proficiency criteria, training protocol, annotation handbook, consent materials, COI declaration, compensation terms, adjudication workflow, onboarding guide, and verified official contact routes (IIIT-H LTRC, IIT-B CFILT, AI4Bharat IIT-M, UoH CALTS, JNU CALTS/Linguistics, IIIT-D NLP) + Outreach Drafts A & B (`0` messages sent).
- **Automated validation:** `tests/test_gap02_*.py` and `tests/test_human_eval_v2*.py` cover lifecycle, negative paths, portal hardening, and resilience using isolated temporary fixtures.

## 3. Ethics, Privacy & Governance Prerequisites

No IRB/ethics approval or exemption is claimed. Before onboarding real participants or opening the live portal:
1. Submit study purpose, eligibility, consent form, PII minimization, retention/withdrawal procedure, compensation terms, and self-harm content escalation/support guidance to the applicable Institutional Ethics Committee / IRB.
2. Provision TLS 1.3 hosting domain, managed secrets, and reviewer compensation budget.
3. Obtain signed consent + COI declarations from 6 primary reviewers + 1–2 adjudicators.

## 4. Acceptance Criteria & Final Report Rule

- `reports/final_closure/HUMAN_EVALUATION_FINAL_REPORT.md` is **deliberately NOT created** because `0/600` genuine human annotations exist.
- Gate remains **`BLOCKED_EXTERNAL`** until genuine qualified participants complete all `600` submissions / `300` pairs, `0` disagreements remain unadjudicated, `0` provenance errors exist, and both category & priority `κ >= 0.80` are verified from real audit records.
