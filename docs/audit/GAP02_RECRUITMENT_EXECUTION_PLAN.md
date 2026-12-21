# NEXUS-SLM GAP-02 Recruitment Execution Plan

**Date (UTC):** `2026-12-21`  
**Status:** `RECRUITMENT_PACKAGE_READY — NOT PUBLISHED (PENDING ETHICS CLEARANCE & OWNER APPROVAL)`

---

## 1. Staffing Target

| Role | Target Count | Qualified Cohort | Workload |
|---|---:|---|---|
| Primary Annotator (`annotator_a` / `annotator_b`) | `2` | `english` (`100` samples) | `100` tickets (~4.2 hrs each) |
| Primary Annotator (`annotator_a` / `annotator_b`) | `2` | `hindi` (`100` samples) | `100` tickets (~4.2 hrs each) |
| Primary Annotator (`annotator_a` / `annotator_b`) | `2` | `hinglish` (`100` samples) | `100` tickets (~4.2 hrs each) |
| Independent Adjudicator (`adjudicator`) | `1–2` | Proficient in EN/HI/HG (or matched cohorts) | Disagreements only |

## 2. Candidate Qualification Gate (Unchanged)

Every candidate must satisfy ALL of:
1. No prior involvement with NEXUS-SLM code, heuristics, or Dataset V5 reference labels.
2. Verified language proficiency for their assigned cohort (`english`, `hindi`, `hinglish`).
3. Score `>= 8/10` overall category accuracy on `qualification_assessment.json`.
4. Score `3/3` (`100%`) on mandatory safety/fraud escalation items (`qual_03`, `qual_06`, `qual_09`).
5. Completed consent, COI declaration, confidentiality agreement, and no-AI agreement.

## 3. Recommended Channels (Requires Owner Approval Before Posting)

- University linguistics, Hindi/South-Asian studies, and CS/AI student mailing lists.
- Independent NLP/ML research communities.
- Hindi & translation practitioner groups.
- Customer-support / fintech trust-and-safety professional networks.

## 4. Operational Recruitment Assets

| Asset | Path | Purpose |
|---|---|---|
| Formal announcement | `evaluation/human_evaluation/recruitment_package/01_FORMAL_RECRUITMENT_ANNOUNCEMENT.md` | Full call for reviewers |
| Short post | `evaluation/human_evaluation/recruitment_package/02_COMMUNITY_SHORT_INVITATION.md` | Social / Discord / Slack invite |
| Application form | `evaluation/human_evaluation/recruitment_package/03_REVIEWER_APPLICATION_FORM.md` | Candidate intake & declarations |
| Onboarding checklist | `evaluation/human_evaluation/recruitment_package/04_ONBOARDING_CHECKLIST.md` | Step-by-step vetting & withdrawal |
| Reviewer FAQ | `evaluation/human_evaluation/recruitment_package/05_REVIEWER_FAQ.md` | Disambiguation & no-AI rules |
| Calibration guide | `evaluation/human_evaluation/recruitment_package/06_ANNOTATION_INSTRUCTIONS_AND_CALIBRATION.md` | 6 synthetic worked examples |
| Participant tracker | `evaluation/human_evaluation/recruitment_package/07_PARTICIPANT_TRACKING_TEMPLATE.csv` | Pseudonymous funnel tracker |
| Communication templates | `evaluation/human_evaluation/recruitment_package/08_COMMUNICATION_TEMPLATES.md` | Accept/reject/onboard/remind/adjudicate |
| Google Form setup guide | `evaluation/human_evaluation/recruitment_package/09_GOOGLE_FORM_SETUP_GUIDE.md` | Manual form creation steps |
| Quiz key (synthetic) | `evaluation/human_evaluation/recruitment_package/qualification_assessment.json` | 10-item synthetic assessment |
| Quiz scorer CLI | `scripts/evaluation/score_reviewer_qualification.py` | Objective pass/fail decision |
| Ethics & consent kit | `evaluation/human_evaluation/ethics_and_consent/README_ETHICS_AND_CONSENT_PACKAGE.md` | IRB/consent/privacy templates |

## 5. Step-by-Step Execution Workflow (Owner-Controlled)

1. Obtain institutional ethics approval or exemption determination; insert reference into consent package.
2. Fill compensation/credit disclosure and study lead contact placeholders.
3. Publish Google Form manually using `09_GOOGLE_FORM_SETUP_GUIDE.md` (no external form was auto-published).
4. Post approved announcements to selected channels (no messages were sent automatically).
5. Score each candidate off-repo via `scripts/evaluation/score_reviewer_qualification.py`.
6. Record pseudonymous progress in `07_PARTICIPANT_TRACKING_TEMPLATE.csv` (store real identities **strictly off-repo**).
7. Onboard approved participants via `POST /api/admin/reviewers/onboard` with `token_ttl_hours=336` and record `consent_version`, `coi_declared`, `no_ai_agreed`, `eligibility_verified`, `qualification_score`, `qualification_safety_passed`.
8. Execute `POST /api/admin/assign/balanced` (`seed: 42`) to create exactly `600` balanced slots (`100 EN × 2`, `100 HI × 2`, `100 HG × 2`).
