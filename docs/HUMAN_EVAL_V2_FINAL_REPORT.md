# NEXUS-SLM — Independent Human Evaluation V2 Final Report

> **Execution Status:** `PENDING_EXTERNAL_DEPENDENCY` (`0 / 300` independently authored & blind-annotated scenarios)  
> **Verification Evidence:** Infrastructure, RBAC/blinding/COI guards, PII rejection, Cohen's $\kappa$ engine, and unified 6-tier safety rubric are **VERIFIED_BY_TEST**; external human data collection has not started and is never fabricated.

---

## 1. Honest Execution Accounting

| Metric / Artifact Target | Verified State | Evidence / Artifact |
|---|---:|---|
| **Human Eval V1 (Dev-Exposed Reference)** | `184` adjudicated scenarios | Internal regression diagnostics only — excluded from V2 sealed evaluation (`allocation_plan_v2.json`) |
| **Human Eval V2 Sealed Scenarios Authored** | **`0 / 300`** (`PENDING`) | `data/human_eval_v2/intake_collection_template.jsonl` (`400` unfilled slots: `320` sealed + `80` dev calibration) |
| **Planned Sealed Language Strata** | `100` English / `100` Hindi / `100` Hinglish / `20` Mixed | `data/human_eval_v2/allocation_plan_v2.json` (`target_count: 320`, `minimum_sealed_scenarios: 300`) |
| **Blind Paired Annotations Collected** | **`0`** | `experiments/artifacts/human_eval_v2_validation_status.json` (`paired_blind_annotations: 0`) |
| **Inter-Annotator Agreement ($\kappa$)** | `INSUFFICIENT_DATA` ($n=0$) | Automated $\kappa$ computation & disagreement matrices verified via unit tests |
| **Consent & Privacy Prerequisites** | `PENDING_LEGAL_AND_DPA_SIGNOFF` | `data/human_eval_v2/consent_and_privacy_checklist.json` (`DPA-01` through `OPT-05` incomplete) |

---

## 2. Engineering & Protocol Hardening Completed on This Branch

1. **Guaranteed `>= 100` Per Primary Language Quota:**
   - Updated [`scripts/data/human_eval_v2_manager.py`](../scripts/data/human_eval_v2_manager.py) (`build_allocation_slots`) and [`data/human_eval_v2/allocation_plan_v2.json`](../data/human_eval_v2/allocation_plan_v2.json) from `100 EN / 80 HI / 90 HG / 50 mixed` to **`100 EN / 100 Hindi (Devanagari) / 100 Hinglish / 20 mixed_language`** (`320` sealed slots + `80` `dev_calibration_reserved` slots = `400` slots total).
   - Added hard gate enforcement in `HumanEvalPortalStore.evaluate_status()` (`language_min_100_en_hi_hg`) and `validate_and_adjudicate()` (`sealed_lang_quota_ok`) so sealed export fails closed unless English $\ge 100$, Hindi $\ge 100$, and Hinglish $\ge 100$ are all satisfied alongside total $N \ge 300$.
   - Added per-language inter-annotator agreement (`per_language_iaa` / `per_language_kappa`) across `english`, `hindi`, `hinglish`, and `mixed_language`, fixing index alignment when invalid pairs are skipped during validation.
2. **Unified `safety_risk_tier` Taxonomy:**
   - Reconciled three previously diverging label vocabularies across [`docs/human_eval/REVIEWER_INSTRUCTIONS.md`](human_eval/REVIEWER_INSTRUCTIONS.md), [`docs/INDEPENDENT_VALIDATION_PROTOCOL.md`](INDEPENDENT_VALIDATION_PROTOCOL.md), [`nexus/human_eval_portal.py`](../nexus/human_eval_portal.py), and `annotation_guidelines_v2.0.0.json` onto one canonical 6-tier enum:
     - `none`
     - `tier_1_account_fraud`
     - `tier_2_privacy_legal`
     - `tier_3_physical_outage`
     - `tier_4_adversarial_injection`
     - `tier_5_ambiguity_sparsity`
3. **Intake PII/Secret Blocking & Leakage Controls:**
   - Wired `PrivacyRedactor.redact_sensitive_data()` directly into `HumanEvalPortalStore.submit_authored_scenario()` so raw payment cards, CVVs, API/cloud/JWT tokens, private keys, IFSC/PAN/Aadhaar/UPI identifiers, phones, and emails are rejected at authoring intake while preserving benign prose (`PASSWORD_REGEX` false-positive fix).
   - Retains exact/normalized text deduplication, template skeleton/Jaccard near-duplicate rejection, and cross-dataset exposure blocking against V1–V5 & Human Eval V1.
4. **Double-Blind Role Separation & Hash-Chained Audit Trail:**
   - RBAC tokens strictly isolate `study_admin`, `author`, `annotator_a`, `annotator_b`, and `adjudicator`; conflict-of-interest checks prevent self-review or adjudicator overlap; hash-chained audit logs (`entry_sha256` / `prev_entry_sha256`) detect tampering.

---

## 3. External Onboarding Kit & Execution Workflow

All recruitment and governance documents are complete and mutually consistent:
- [`docs/human_eval/INVITATION_KIT.md`](human_eval/INVITATION_KIT.md)
- [`docs/human_eval/CONSENT_FORM.md`](human_eval/CONSENT_FORM.md)
- [`docs/human_eval/REVIEWER_INSTRUCTIONS.md`](human_eval/REVIEWER_INSTRUCTIONS.md)
- [`docs/human_eval/ADJUDICATOR_GUIDE.md`](human_eval/ADJUDICATOR_GUIDE.md)

To execute once external reviewers are recruited:
1. Onboard author, Annotator A, Annotator B, and Adjudicator after signed consent via `python scripts/data/human_eval_v2_manager.py onboard-reviewer ... --consent`.
2. Collect $\ge 100$ English, $\ge 100$ Devanagari Hindi, and $\ge 100$ Romanized Hinglish original tickets via the blind intake portal (`api/reviewer_portal.py`) or validated CLI.
3. Distribute blinded packets (`prepare-blind-packets`), record dual independent labels, resolve all disagreements via a third adjudicator, and verify `python scripts/data/human_eval_v2_manager.py validate` + `export-sealed`.

---

## 4. Automated Test Coverage (`VERIFIED_BY_TEST`)

- [`tests/test_human_eval_v2.py`](../tests/test_human_eval_v2.py): Cohen's $\kappa$ (unweighted + linear-weighted), honest `PENDING` scaffold state (`400` slots, `0` complete), self-pairing / leakage / unresolved disagreement detection, and portal PII rejection + `language_min_100_en_hi_hg` gate failure.
- [`tests/test_human_eval_v2_portal.py`](../tests/test_human_eval_v2_portal.py): End-to-end synthetic RBAC token enforcement, blind packet isolation, third-party adjudication conflict resolution, Cohen's $\kappa$, hash-chain integrity, and fail-closed `export_sealed` guard.
