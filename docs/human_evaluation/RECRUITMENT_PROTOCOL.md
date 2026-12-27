# GAP-02 Independent Human Evaluation — Recruitment Protocol

**Protocol Version:** `v2.2.1` | **Status:** `READY_FOR_EXECUTION — 0 / 6 PRIMARY REVIEWERS RECRUITED`  
**Related Assets:** [`docs/human_eval/INVITATION_KIT.md`](../human_eval/INVITATION_KIT.md), [`evaluation/human_evaluation/recruitment_package/`](../../evaluation/human_evaluation/recruitment_package/)

> **Integrity Notice:** No participant names, institutions, IRB approvals, or completed annotations are recorded or invented here. All placeholder fields marked `[TBD]` must be filled only by authorized study coordinators.

---

## 1. Study Staffing Targets

| Role | Target Count | Cohort Scope | Assignment Volume |
|---|---:|---|---:|
| Primary Reviewer — English | **2** (`ann_en_01`, `ann_en_02`) | `english` (`100` tickets) | `100` independent ratings each (`200` submissions) |
| Primary Reviewer — Devanagari Hindi | **2** (`ann_hi_01`, `ann_hi_02`) | `hindi` (`100` tickets) | `100` independent ratings each (`200` submissions) |
| Primary Reviewer — Romanized Hinglish | **2** (`ann_hg_01`, `ann_hg_02`) | `hinglish` (`100` tickets) | `100` independent ratings each (`200` submissions) |
| Independent Adjudicator(s) | **1–2** (`adj_lead_01`, optional `adj_lead_02`) | All 3 cohorts (disagreements only) | Disagreed pairs only; never rated same item as A/B |
| **Total Study Target** | **7–8 humans** | **300 frozen V5 tickets** | **600 primary individual submissions / 300 pairs** |

## 2. Recruitment Channels & Outreach Workflow

1. **Pre-launch gate:** Confirm written ethics/IRB determination (see [`CONSENT_AND_ETHICS_CHECKLIST.md`](CONSENT_AND_ETHICS_CHECKLIST.md)), hosting domain & TLS 1.3 certificate (`deploy/annotation_portal/`), and budget/compensation approval (`[TBD — Study Sponsor]`).
2. **Candidate sourcing:** Distribute [`ANNOTATOR_INVITATION.md`](ANNOTATOR_INVITATION.md) via approved university linguistics/NLP groups, vetted customer-support QA networks, or independent contractor boards. **Exclude** project authors and anyone who built the Dataset V5 rules or models.
3. **Application & screening:** Collect language self-attestation, support-triage background, conflict-of-interest (COI) declaration, no-AI pledge, and availability via `evaluation/human_evaluation/recruitment_package/03_REVIEWER_APPLICATION_FORM.md`.
4. **Calibration quiz:** Require `>= 8 / 10` score and **100% pass on safety-critical items** (`qualification_safety_passed=true`).
5. **Provisioning:** Onboard qualified participants with `enforce_qualification=True` in `evaluation/canonical_store.py` (pseudonymous IDs only; zero plaintext PII in Git or exports).
6. **Balanced blind assignment:** Run `POST /api/admin/assign/balanced` (`seed=42`) so each cohort receives two independent reviewers in randomized ticket order.
7. **Target completion criteria:** `600 / 600` individual submissions, `300 / 300` paired examples, `0` pending adjudications, `0` provenance errors, valid audit hash chain, and Cohen's κ ≥ 0.80 (`category` unweighted and `priority` linear weighted).

## 3. Compensation & Equity Considerations

- Estimated effort per primary reviewer: `2.5–4.0` hours for `100` tickets + `45–60` min training/calibration (`[TBD — fair local market hourly or per-completed-batch rate; avoid per-minute rushing incentives]`).
- Estimated effort per adjudicator: `1.5–3.0` hours depending on disagreement rate (`[TBD — senior QA rate]`).
- Payment must **not** depend on agreeing with any peer or model prediction.
- Partial completion/withdrawal compensation policy: pro-rated for genuinely completed work prior to withdrawal (`evaluation/human_evaluation/study_package/04_COMPENSATION_WITHDRAWAL_AND_RETENTION_POLICY.md`).

## 4. Conflicts of Interest, Privacy & No-AI Safeguards

- **COI exclusion:** Anyone who contributed to NEXUS-SLM code, prompts, labels, Dataset V5 construction, or model evaluation is ineligible as a primary blind reviewer or adjudicator.
- **Privacy:** Only pseudonymous IDs (`rev_*`, `ann_*`, `adj_*`) are stored in the annotation DB. Contact details and consent signatures remain offline in encrypted coordinator storage — **never** committed to Git.
- **No-AI rule:** Reviewers must not paste tickets into ChatGPT, Gemini, Claude, Google Translate, or browser AI plugins. Violations trigger `flag_annotation()` and exclusion from IAA.
