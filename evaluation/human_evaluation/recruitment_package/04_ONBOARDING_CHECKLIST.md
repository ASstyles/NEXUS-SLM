# Reviewer Onboarding, Acceptance/Rejection & Withdrawal Checklist

## Part A — Admin Pre-Onboarding Verification

1. [ ] Verify candidate submitted `03_REVIEWER_APPLICATION_FORM.md` with all COI and Confidentiality/No-AI boxes checked.
2. [ ] Verify pseudonymous `annotator_id` passes `validate_annotator_provenance()` (no forbidden LLM/synthetic substrings).
3. [ ] Administer the 10-item synthetic qualification quiz (`qualification_assessment.json`).
4. [ ] **Accept / Reject Decision Rubric:**
   - **ACCEPT** if score `>= 8/10` (`80%`) **AND** `3/3` (`100%`) on safety/fraud escalation items (`qual_03`, `qual_06`, `qual_09`), **AND** language cohort fluency matches target assignment (`english`, `hindi`, `hinglish`).
   - **DEFER / REJECT** if score `< 8/10`, any safety/fraud FN occurs, COI check fails, or consent is withheld. Record decision reason in admin log (never store PII in git).
5. [ ] Issue unique bearer token via `CanonicalAnnotationStore.onboard_reviewer(..., consent_acknowledged=True, token_ttl_hours=336)` (14-day scoped TTL). Deliver token out-of-band over encrypted channel; never log plaintext tokens.

## Part B — Reviewer Onboarding Steps

1. [ ] Read `06_ANNOTATION_INSTRUCTIONS_AND_CALIBRATION.md`.
2. [ ] Verify HTTPS portal login using `annotator_id` and `X-Reviewer-Token`.
3. [ ] Accept initial assigned blind batch (`POST /api/assignments/accept`).
4. [ ] Complete `5` warm-up tickets using Save Draft before final Submit to confirm comfort with the UI.

## Part C — Balanced Assignment & Withdrawal Procedures

- **Assignment:** Admin executes `store.assign_balanced_cohort(seed=42)` after all primary reviewers are onboarded, verifying `0` self-pairings (`annotator_a != annotator_b`), balanced `100 EN / 100 HI / 100 HG` coverage, and randomized per-reviewer display order.
- **Reviewer Withdrawal:**
  1. Reviewer notifies Study Lead (`withdraw_reviewer`).
  2. Admin calls `store.withdraw_reviewer(annotator_id=..., reason=...)`, which immediately revokes the reviewer's authentication token (`status='WITHDRAWN'`), deletes unsubmitted `assignments` and `annotation_drafts`, and preserves already-submitted `independent_annotations` immutably.
  3. Admin runs `store.assign_balanced_cohort(seed=...)` to reassign freed slots to remaining active qualified reviewers (still enforcing `annotator_a != annotator_b`).
