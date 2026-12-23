# Participant Information Sheet & Informed Consent Form — NEXUS-SLM GAP-02

**Document Status:** `[TEMPLATE — PENDING IRB/OWNER FILL-IN]`  
**Consent Version:** `v2.2.0` | **Protocol Version:** `v2.2.1`  
**Ethics / IRB Approval Reference:** `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Reference Number]`

> **Storage Warning:** Completed and signed copies contain personal identity data and **must be stored strictly outside the Git repository** in encrypted storage controlled by the Principal Investigator. Never upload signed forms, names, emails, or authentication tokens to GitHub or public folders.

---

## Part A — Participant Information Sheet

1. **Study Title:** Independent Multilingual Human Evaluation of Customer-Support Ticket Triage (`NEXUS-SLM GAP-02`).
2. **Who Is Conducting This Study?**
   - Principal Investigator / Study Lead: `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Name, Title, Department, Institution]`
   - Study Contact Email: `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Email]`
   - Funding / Sponsorship: `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Self-funded / Grant / Institutional]`
3. **Why Are You Being Invited?**
   You are invited because you have demonstrated fluency in English, Hindi (Devanagari), and/or Romanized Hinglish, and have no prior involvement with NEXUS-SLM code, heuristics, or Dataset V5 labels.
4. **What Will Participation Involve?**
   - Complete an application, conflict-of-interest check, and a 10-item synthetic calibration quiz (pass threshold: `>= 8/10` overall and `3/3` on safety/fraud items).
   - Access a password/token-protected HTTPS annotation portal using a **pseudonymous ID** (e.g., `ann_en_01`).
   - Annotate assigned anonymized support tickets (`~100` tickets for primary annotators, ~2.5 min/ticket, ~4.2 hours self-paced with Save Draft; or disagreement queue only for adjudicators).
   - Label 5 fields per ticket: `category`, `priority`, `language`, `sentiment`, `requires_human` (plus optional notes).
   - You will **never** see AI predictions, confidence scores, ground-truth labels, or other reviewers' answers.
5. **Prohibited Tools & Independence:**
   You must **not** paste tickets into external LLMs (ChatGPT, Gemini, Claude, etc.), translation APIs, or automated scripts, and must **not** discuss or coordinate labels with other participants.
6. **Potential Risks & Benefits:**
   - **Risks:** Minimal. Some anonymized tickets express customer frustration or describe billing errors, scams, or harassment. If you notice any unexpected personal data, enter `FLAG_QUESTIONABLE:` in Notes.
   - **Benefits:** Contributing to rigorous multilingual NLP evaluation standards. Direct compensation/credit details are specified in Section 7.
7. **Compensation / Academic Credit:**
   `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Volunteer/Uncompensated OR Stipend amount, currency, payment trigger, partial-completion proration, or course credit rules — see 04_COMPENSATION_WITHDRAWAL_AND_RETENTION_POLICY.md]`
8. **Voluntary Participation & Withdrawal:**
   Participation is **100% voluntary**. You may stop, pause, skip a ticket for later, or withdraw at any time without penalty or loss of accrued compensation/credit for completed work (per policy). To withdraw, email `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Study Lead Email]`. Your portal token is immediately revoked and unsubmitted drafts/assignments are deleted.
9. **Confidentiality & Privacy:**
   Only your pseudonymous handle, role, qualified languages, consent version, qualification score, and server UTC timestamps are stored in the annotation database. Your real name/email mapping is stored strictly off-repo in encrypted storage and scheduled for deletion once study administration/payment concludes (`[TEMPLATE — PENDING IRB/OWNER FILL-IN: exact retention window, default target 90 days post-close]`).
10. **Independent Grievance / Ethics Contact:**
    If you have concerns about your rights, coercion, privacy, or data handling, contact `[TEMPLATE — PENDING IRB/OWNER FILL-IN: IRB / Ethics Office Name, Email, Phone]`.

---

## Part B — Written Informed Consent Form (Keep Signed Copy OFF-REPO ONLY)

```text
Study Title: NEXUS-SLM GAP-02 Independent Multilingual Human Evaluation
Consent Version: v2.2.0 | Protocol Version: v2.2.1
Ethics / IRB Reference: [TEMPLATE — PENDING IRB/OWNER FILL-IN]

Please initial or check each statement if you agree:

[ ] 1. I confirm I am at least 18 years old and have read and understood the
       Participant Information Sheet above, and had the opportunity to ask questions.
[ ] 2. I understand participation is strictly voluntary and that I may withdraw at
       any time without giving a reason and without penalty.
[ ] 3. I agree to keep all ticket texts strictly confidential and NOT to copy,
       screenshot, scrape, share, or redistribute portal content.
[ ] 4. I agree NOT to use ChatGPT, Gemini, Claude, translation APIs, or any
       automated tool to label or translate tickets.
[ ] 5. I confirm I have NO conflict of interest: I did not author NEXUS-SLM code,
       heuristics, prompts, or Dataset V5 labels, and I will not inspect repository
       ground_truth_* or nexus_slm_pred_* files during the study.
[ ] 6. I understand my submitted annotations will be stored pseudonymously and
       immutably with server-generated UTC timestamps for scientific evaluation
       and reproducibility (and may be included in aggregate/pseudonymous releases).
[ ] 7. I understand my real-identity mapping is kept encrypted off-repo solely for
       administration/compensation and deleted after the stated retention window.

Assigned Pseudonymous Handle: _______________________________
Role:  [ ] Primary Annotator (EN/HI/HG: _________)   [ ] Independent Adjudicator
Participant Full Name (OFF-REPO ONLY): _______________________
Participant Signature (OFF-REPO ONLY): _______________________
Date (UTC): YYYY-MM-DD

PI / Witness Name (OFF-REPO ONLY): ___________________________
PI / Witness Signature (OFF-REPO ONLY): ______________________
Date (UTC): YYYY-MM-DD
```
