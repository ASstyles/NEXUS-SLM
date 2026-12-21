# NEXUS-SLM GAP-02 External Annotator Onboarding & Assignment Report

**Assignment Infrastructure Status:** `IMPLEMENTED_AND_TESTED`  
**External Reviewer Onboarding Status:** `BLOCKED_EXTERNAL_ANNOTATORS` (`0` real reviewers onboarded)  
**Onboarding Checklist Artifact:** [`evidence/human_evaluation/gap02/annotator_onboarding_checklist.json`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evidence/human_evaluation/gap02/annotator_onboarding_checklist.json)

---

## 1. Current External Reviewer Roster & Lifecycle Counts

| Metric | Count | Notes |
|---|---|---|
| Onboarded external `annotator_a` / `annotator_b` reviewers | `0` | Minimum required: `2` qualified reviewers per language (`english`, `hindi`, `hinglish`) |
| Onboarded independent third-party adjudicators | `0` | Minimum required: `1` multilingual adjudicator distinct from annotators |
| Assignment slots created (`assignments_created`) | `0` | Target: `600` (`300` samples × `2` blind slots) |
| Distinct samples assigned (`samples_assigned`) | `0 / 300` | Target: `300` |
| Assignments accepted (`assignments_accepted`) | `0` | Transition tracked via `POST /api/assignments/accept` |

A gitignored local SQLite store (`evaluation/annotation_dataset_template.sqlite3`) is hydrated with the `300` frozen samples (`0` reviewers, `0` assignments, `0` annotations, `0` adjudications, `1` `HYDRATE_SAMPLES` audit entry); no annotator credentials or mock reviewer entries exist in repository state.

---

## 2. Implemented Assignment Controls (`CanonicalAnnotationStore` & Portal)

1. **Cohort-Qualified Balanced Randomized Assignment (`assign_balanced_cohort`):**
   - Implemented in [`evaluation/canonical_store.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evaluation/canonical_store.py) and exposed to authenticated admins at `POST /api/admin/assign/balanced`.
   - Shuffles sample order deterministically (`seed=42`), pairs only reviewers qualified for the item's `cohort` (`english`, `hindi`, `hinglish`), prevents self-pairing (`annotator_a != annotator_b`), and balances load evenly across qualified reviewers.
   - Re-running after partial onboarding assigns only unassigned slots idempotently.
2. **Explicit Assignment Acceptance (`accept_assignment`):**
   - Reviewers acknowledge assigned blind items (`POST /api/assignments/accept`), moving SQLite `assignments.status` from `ASSIGNED` to `ACCEPTED` with an immutable `audit_log` hash-chain entry.
3. **RBAC, Provenance & Consent Enforcement:**
   - Onboarding requires explicit `consent_acknowledged=true`, pseudonymous reviewer ID validation (blocking `qwen`, `smollm`, `gpt`, `llm`, `synthetic`, `heuristic`, `model_`, `claude`, `gemini`), and issues salted PBKDF2-HMAC-SHA256 `X-Reviewer-Token` credentials.
   - All `/api/queue`, `/api/next`, `/api/draft`, `/api/submit`, and `/api/adjudication/queue` endpoints strip `nexus_slm_pred_*`, `ground_truth_*`, and peer submissions.
4. **Verification Evidence:**
   - Verified end-to-end with isolated `tmp_path` synthetic bilingual reviewers (`rev_en_*`, `rev_hi_*`, `rev_hg_*`) in [`tests/test_gap02_human_evaluation.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/tests/test_gap02_human_evaluation.py).
