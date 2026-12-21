# NEXUS-SLM GAP-02 Adjudication & Quality Control Report

**Adjudication Collection Status:** `PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED`  
**Completed Disagreement Adjudications:** `0` (`0` detected pairwise disagreements, `0` pending adjudication)

---

## 1. Disagreement & Adjudication Ledger

| Counter | Current Value |
|---|---|
| Unanimous paired agreements (`agreed_without_disagreement_count`) | `0` |
| Pairwise disagreements detected (`disagreement_count`) | `0` |
| Resolved third-party adjudications (`adjudications_completed`) | `0` |
| Pending adjudication cases (`pending_adjudication_count`) | `0` |
| Questionable submissions flagged (`flagged_questionable_count`) | `0` |

---

## 2. Verified Integrity & Non-Destructive Governance Controls

1. **Immutability of Independent Submissions:**
   - SQLite `UNIQUE(sample_id, slot)` and `UNIQUE(sample_id, annotator_pseudonymous_id)` constraints in [`evaluation/canonical_store.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evaluation/canonical_store.py) lock both independent rater judgments inside `independent_annotations`.
   - Third-party adjudication writes separately to `adjudications` and `reference_labels` (`source_type = 'ADJUDICATED'`) while preserving both original submissions intact.
2. **Conflict-of-Interest (COI) Isolation:**
   - `get_adjudication_queue()` and `submit_adjudication()` reject any adjudicator whose pseudonymous ID matches `annotator_a` or `annotator_b` on that sample (`HTTP 403` / `PermissionError`).
   - Model predictions (`nexus_slm_pred_*`) remain hidden during adjudication (`test_canonical_store_sqlite_constraints_immutability_and_audit_chain` in `tests/test_phase3_human_eval.py`).
3. **Audit Chain & Flagging:**
   - Administrative quality-control flags (`FLAG_QUESTIONABLE_ANNOTATION`) and adjudication approvals append SHA-256 hash-chained events to `audit_log`.
