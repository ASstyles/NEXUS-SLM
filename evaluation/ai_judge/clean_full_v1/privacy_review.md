# NEXUS-SLM GAP-02A (`clean_full_v1`) — Privacy Review

- **Verification Date (UTC):** `2026-12-16`
- **External Upload Executed:** None (`NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false`)
- **Dataset Path:** `evaluation/ai_judge/clean_full_v1/pilot_dataset.csv` (`300` rows; SHA-256 `6400676f019f200fdbd16204520e1d7776fe4d7241e35d5ac5b4ec41b3528385`)
- **Original Frozen Dataset Preserved:** `evaluation/annotation_dataset_template.csv` (SHA-256 `7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc`, unmodified)

---

## 1. Review Methodology

1. **Automated PII Scanning (`PrivacyRedactor.redact_sensitive_data()`):** Scanned all `195` retained samples and all `105` replacement candidates across all regex detectors (credit cards, CVV, email, phone numbers, API keys, private keys, passwords, PAN, IFSC, Aadhaar, UPI VPAs, OTPs, URLs, bearer tokens, account IDs, addresses, and personal names).
2. **Additional High-Recall Pattern Scan:** Checked for `@` handles, `>= 6`-digit sequences, URLs, explicit redaction masks (`XXXX`), and personal email domains across the selected `105` replacements.
3. **Manual Textual Inspection:** Inspected all `195` retained and all `105` selected replacement texts locally for personal identifiers, quasi-identifiers, account numbers, financial institution names tied to real consumers, or free-text identity disclosures, while omitting raw ticket text from this published report.

---

## 2. Per-Cohort Inspection Results

- **English (`100` rows = `37` retained + `63` held-out replacements):**
  - `98` rows from `PolyAI/banking77` (`CC-BY-4.0`) and `2` curated rows from `curated_enriched_challenge_v5` (`Apache-2.0`).
  - Generic, non-personal banking intent queries (e.g., card delivery timing, PIN changes, transfer limits, top-up behavior, unrecognized payment alerts) and repository-authored challenge prompts.
  - **Findings:** `0` regex triggers, `0` names, `0` emails, `0` phones, `0` addresses, `0` real account/card IDs, `0` social handles.
  - **Verdict:** `PASSED_NO_REAL_PII` (`100/100`).

- **Hindi (`100` rows = `80` retained + `20` held-out replacements):**
  - `100` repository-authored Devanagari/mixed-script rows (`46` `curated_multilingual_stress_v5`, `54` `curated_enriched_challenge_v5`, all `Apache-2.0`).
  - Contains synthetic support and adversarial safety scenarios (generic amounts, synthetic placeholders where used, no real customer identities).
  - **Findings:** `0` regex triggers, `0` real customer names, `0` emails, `0` phones, `0` addresses, `0` real financial credentials.
  - **Verdict:** `PASSED_NO_REAL_PII` (`100/100`).

- **Hinglish (`100` rows = `78` retained + `22` held-out replacements):**
  - `100` repository-authored Romanized Hinglish rows (`45` `curated_multilingual_stress_v5`, `55` `curated_enriched_challenge_v5`, all `Apache-2.0`).
  - Generic customer support & adversarial edge scenarios written within the repository without real user accounts or personal data.
  - **Findings:** `0` regex triggers, `0` real names, `0` emails, `0` phones, `0` addresses, `0` real financial credentials, `0` social handles.
  - **Verdict:** `PASSED_NO_REAL_PII` (`100/100`).

---

## 3. Excluded Original Rows (`105` Removed Before Publication)

- **TWCS (`67` rows, `CC-BY-NC-SA-4.0`):** Excluded due to personality-right / Twitter privacy & ShareAlike/external-cloud uncertainties.
- **CFPB (`20` rows):** Excluded due to real complaint narratives containing bank names, state/date/balance details alongside `XXXX` masks.
- **Flipkart (`11` rows):** Excluded due to no declared upstream repository license.
- **IndicSentiment (`7` rows):** Excluded due to missing Hugging Face repository license tag/file.

---

## 4. Outbound Blinding & Logging Hygiene

- `build_blind_outbound_payload()` forwards ONLY `sample_id`, `cohort`, `anonymized_ticket` (passed through `PrivacyRedactor`), rubric category definitions, and rubric priority rules.
- Ground-truth labels, `nexus_slm_pred_*` predictions, human annotations, `organization_id`, and `group_id` are stripped before model tokenization.
- Prepared Kaggle batch execution scripts keep `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false` fail-closed and avoid printing raw ticket payloads to notebook stdout logs.
