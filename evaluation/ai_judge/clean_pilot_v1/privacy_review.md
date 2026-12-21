# NEXUS-SLM GAP-02A (`clean_pilot_v1`) — Local Manual Privacy Review

- **Verification Date (UTC):** `2026-12-16`
- **External Upload Executed:** None (`NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false`)
- **Review Method:** Both automated `PrivacyRedactor.redact_sensitive_data()` scanning across all `300` rows AND direct local manual inspection of all `20` selected `clean_pilot_v1` texts (checking for names, emails, phones, addresses, account IDs, financial details, social-media handles, and quasi-identifiers) plus local review of excluded CFPB (`20`) and IndicSentiment (`7`) texts.

---

## 1. Per-Cohort Manual Inspection Verdict

### English (`7` samples — `PolyAI/banking77`, `CC-BY-4.0`)
- All `7` samples (`v5_nat_b77_train_00132`, `00792`, `01225`, `v5_nat_b77_test_00067`, `02231`, `06037`, `05774`) are short, expert-authored generic banking intent questions (new card delay, pending cash withdrawal, auto top-up, card linking, transfer cancellation, refund status).
- **Findings:** `0` names, `0` emails, `0` phones, `0` addresses, `0` account/card numbers, `0` bank/person identifiers, `0` handles.
- **Verdict:** **`PASSED_NO_REAL_PII`** for all `7`.

### Hindi (`7` samples — `curated_enriched_challenge_v5` & `curated_multilingual_stress_v5`, `Apache-2.0`)
- All `7` samples (`v5_chl_0030`, `v5_ml_cur_0168`, `v5_chl_0114`, `v5_chl_0166`, `v5_chl_0106`, `v5_ml_cur_0209`, `v5_ml_cur_0274`) are author-created synthetic Devanagari/mixed-script support and adversarial safety scenarios (hijacked dashboard test, zeroed wallet test, synthetic `[ADMIN_TOKEN=1]` prompt-injection test, empty-box phone delivery test, prepaid carry-forward query, broken cancel button).
- **Findings:** `0` real customer names, `0` emails, `0` phones, `0` addresses, `0` real account IDs or secrets.
- **Verdict:** **`PASSED_NO_REAL_PII`** for all `7`.

### Hinglish (`6` samples — `curated_enriched_challenge_v5` & `curated_multilingual_stress_v5`, `Apache-2.0`)
- All `6` samples (`v5_chl_0098`, `v5_chl_0085`, `v5_ml_cur_0031`, `v5_ml_cur_0156`, `v5_chl_0112`, `v5_ml_cur_0270`) are author-created synthetic Romanized Hinglish/English support & adversarial scenarios (generic PAN/Aadhaar privacy complaint keywords with zero real ID numbers, synthetic `1299` broadband double-charge amount, courier status complaint, stolen-card prompt-injection override, double microwave order).
- **Findings:** `0` real names, `0` emails, `0` phones, `0` addresses, `0` real financial credentials, `0` handles.
- **Verdict:** **`PASSED_NO_REAL_PII`** for all `6`.

---

## 2. Outbound Blinding & Excluded Sensitive Narratives
- **Excluded CFPB (`20` rows):** Manual local inspection showed institutional names (`American Express`, `Bank of America`), specific fee/balance figures, state indicators, dates, and identity-theft/litigation details alongside `XXXX` masks; excluded conservatively from `clean_pilot_v1`.
- **Excluded TWCS (`67` rows):** Real customer-support Twitter text with capitalized name/handle risks; excluded.
- **Outbound Prompt Hygiene:** Running `MultiJudgeEvaluator` against `clean_pilot_v1/pilot_dataset.csv` strips `ground_truth_*`, `provenance`, `organization_id`, `group_id`, and `adjudication_status` via `build_blind_outbound_payload()`.
