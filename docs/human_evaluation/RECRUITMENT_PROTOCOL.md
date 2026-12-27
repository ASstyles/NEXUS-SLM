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

---

## 5. Verified Candidate Organizations & Official Contact Routes (NOT Contacted)

> **Authorization Notice:** None of the organizations below have been contacted, and no endorsement or partnership exists. Only publicly listed official institutional contact channels are recorded (zero scraped personal emails). Obtain explicit authorization and finalized ethics determination before sending outreach.

| Organization / Group | Relevance | Public Official Contact Channel | Target Cohort |
|---|---|---|---|
| **IIIT Hyderabad — LTRC (Language Technologies Research Centre)** | Indian NLP, computational linguistics, Hindi/code-switched research | `https://www.iiit.ac.in/contact/` · `ltrc.office1@iiit.ac.in` · `+91-40-6653 1581` | Devanagari HI / Hinglish / Adjudicator |
| **IIT Bombay — CFILT (Centre for Indian Language Technology)** | Multilinguality, semantics, Indian-language lexical annotation | `https://www.cfilt.iitb.ac.in/` | Devanagari HI / Hinglish / Adjudicator |
| **AI4Bharat (IIT Madras, Wadhwani School of Data Science & AI)** | Open-source Indic NLP datasets & annotation benchmarks | `https://ai4bharat.com/contact/` · `info@ai4bharat.com` · `office@dsai.iitm.ac.in` | Devanagari HI / Hinglish |
| **University of Hyderabad — CALTS (School of Humanities)** | Applied linguistics & translation studies graduate researchers | `https://www.uohyd.ac.in` · `deansh@uohyd.ac.in` · `+91-40-23133650` | Devanagari HI / EN / Adjudicator |
| **JNU — Centre for Linguistics (SLL&CS)** | Syntax, morphology & Hindi-English code-switching linguists | `https://www.jnu.ac.in` · `chair_linguistics@jnu.ac.in` · `+91-11-26704226` | Devanagari HI / Hinglish |
| **IIIT Delhi — NLP / Computational Linguistics Groups** | Bilingual EN/HI/Hinglish NLP student & research community | `https://iiitd.ac.in` · `+91-11-26907400` | EN / Hinglish |

## 6. Ready-to-Send Outreach Drafts (DO NOT SEND WITHOUT AUTHORIZATION)

### Draft A — University Department / Research Centre Coordinator
```text
Subject: Request to Circulate Paid/Voluntary Multilingual Annotation Study Call (NEXUS-SLM, EN/HI/Hinglish)

Dear [Coordinator / Office],

We are conducting an independent human-validation study for NEXUS-SLM, an open-source research system for customer-support ticket triage and safety escalation across English, Devanagari Hindi, and Romanized Hinglish.

We are seeking 6 independent native/fluent reviewers (2 English, 2 Devanagari Hindi, 2 Romanized Hinglish) plus 1-2 senior adjudicators. Each primary reviewer independently annotates 100 PII-redacted support tickets (~2.5-4 hours self-paced + ~45 min calibration quiz) on a blind TLS-secured web portal. No AI tools are permitted, and participants receive [TBD: compensation / honorarium / certificate per approved IRB protocol].

Ethics / IRB Reference: [TBD — attach approval/exemption letter prior to sending]
Study Details & Protocol: https://github.com/ASstyles/NEXUS-SLM/blob/main/docs/human_evaluation/RECRUITMENT_PROTOCOL.md

If appropriate, could you please share the attached invitation (ANNOTATOR_INVITATION.md) with eligible postgraduate students, linguists, or research assistants? No institutional endorsement is implied.

Thank you for your time.
[Principal Investigator Name, Institution, Official Contact Email]
```

### Draft B — Linguistics / NLP Professional Community Board
```text
Seeking 6 bilingual annotators (EN / Devanagari HI / Romanized Hinglish) + 1-2 adjudicators for an independent NLP customer-support triage evaluation (NEXUS-SLM GAP-02).

- Scope: 100 PII-redacted tickets per reviewer, blind double-annotation (strict no-AI policy)
- Time: ~3-4 hrs self-paced after short calibration quiz (>=8/10, 100% safety items)
- Ethics ref: [TBD before posting] | Compensation: [TBD before posting]
- Details & COI criteria: https://github.com/ASstyles/NEXUS-SLM/blob/main/docs/human_evaluation/ANNOTATOR_INVITATION.md
- Apply via: [TBD off-repo encrypted application form URL]
```
