# GAP-02 Reviewer Eligibility & Qualification Criteria

**Enforced in code:** `CanonicalAnnotationStore.onboard_reviewer(..., enforce_qualification=True)` ([`evaluation/canonical_store.py`](../../evaluation/canonical_store.py))

---

## 1. Mandatory Requirements (All Primary Reviewers & Adjudicators)

| Criterion | Primary Reviewer (A/B) | Senior Adjudicator | DB Enforcement Flag |
|---|---|---|---|
| Native or C1+ reading proficiency in assigned cohort (`english`, `hindi` Devanagari, or `hinglish`) | Required (1+ assigned cohort) | Required (all 3 cohorts or paired cohort specialists) | `languages` array |
| Independent of NEXUS-SLM authorship, rules, labels & model tuning | Required | Required | `coi_declared = true` |
| Written consent acknowledged (`v2.2.0` / current form) | Required | Required | `consent_acknowledged = true` |
| Signed no-AI / no-machine-translation agreement | Required | Required | `no_ai_agreed = true` |
| Coordinator identity & experience verification (stored offline, never in Git) | Required | Required (2+ yrs QA / moderation / linguistics preferred) | `eligibility_verified = true` |
| Calibration quiz score | **≥ 8 / 10** | **≥ 9 / 10** (recommended; code minimum 8/10) | `qualification_score` |
| Safety-critical quiz items (`self-harm`, `fraud`, `hazard`, `privacy/legal`) | **100% pass** | **100% pass** | `qualification_safety_passed = true` |

## 2. Automatic Disqualifiers

- Pseudonymous ID containing disallowed synthetic/model tokens (`qwen`, `smollm`, `gpt`, `llm`, `synthetic`, `heuristic`, `model_`, `claude`, `gemini`, `glm`, `ai_judge`) — rejected at onboarding & evaluation time.
- Any conflict of interest with the NEXUS-SLM repository or benchmark outcomes.
- Primary reviewer attempting to adjudicate or act as both Annotator A and Annotator B on the same sample.
- Refusal to sign confidentiality, data-protection, or no-AI commitments.

## 3. Screening Verification Record

Actual reviewer identities, language attestations, and signed consent forms are kept strictly offline in encrypted coordinator storage (`[TBD — Designated Storage Location]`). Only pseudonymous IDs and boolean qualification gates enter `evaluation/annotation_dataset_template.sqlite3`.
