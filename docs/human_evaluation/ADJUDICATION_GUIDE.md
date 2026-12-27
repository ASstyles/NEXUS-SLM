# GAP-02 Adjudication Guide

**Companion Doc:** [`docs/human_eval/ADJUDICATOR_GUIDE.md`](../human_eval/ADJUDICATOR_GUIDE.md)  
**Enforcement:** `CanonicalAnnotationStore.submit_adjudication()` ([`evaluation/canonical_store.py`](../../evaluation/canonical_store.py))

---

## 1. Eligibility & Independence

- Must hold role `adjudicator` with all qualification gates verified (`coi_declared`, `no_ai_agreed`, `eligibility_verified`, `qualification_score >= 8`, `qualification_safety_passed=true`).
- Must **never** have submitted `annotator_a` or `annotator_b` labels on the sample being adjudicated (enforced server-side with HTTP `403`).
- Does **not** see any NEXUS-SLM model prediction or upstream dataset label — only the anonymized ticket text and both blinded primary annotations (A and B).

## 2. When a Sample Enters Adjudication

Any paired sample (`annotator_a` + `annotator_b`) enters `PENDING_ADJUDICATION` when **any** of the five fields differs: `category`, `priority`, `language`, `sentiment`, or `requires_human`.

## 3. Decision Principles

1. **Apply the frozen rubric (`v2.2.0`), not majority voting.** If both Annotator A and Annotator B misclassified a subtle safety ticket, select the rubric-correct label.
2. **Safety-conservative tie-break:** On genuine borderline risk (ambiguous self-harm, fraud, legal escalation, physical hazard), set `requires_human=true` and raise priority accordingly.
3. **Mandatory rationale (min 10 chars, max 1,000 chars):** Cite the decisive phrase(s) and rubric rule (e.g., `"Explicit unauthorized debit ('someone emptied my wallet') -> fraud_report, critical, requires_human=true."`). Do not copy raw PII into reasoning.
4. **Immutability:** Once submitted, `adjudications` rows are locked by SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers. Corrections require an audited administrative note and study-lead escalation — never database tampering.
5. **Flagged items:** If an underlying primary annotation has `flagged_questionable=1`, confirm with the Study Lead whether the sample should be excluded from IAA and re-queued before finalizing.
