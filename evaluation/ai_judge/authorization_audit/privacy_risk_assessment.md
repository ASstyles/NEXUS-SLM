# NEXUS-SLM GAP-02A — Personal Data & Privacy Risk Assessment

- **Verification Date (UTC):** `2026-12-16`
- **External Processing Gate:** `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false` (unchanged)
- **Raw Ticket Text Included in Audit:** None (`0` sample texts printed or copied)

---

## 1. Controls Inspected & Verified
1. **Fail-Closed Gate ([adapters.py](file:///c:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/adapters.py)):** Blocks all real-ticket evaluations (`sample_id` not starting with `syn_` or `is_test_fixture=False`) unless `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=true`.
2. **Blind Payload Isolation (`build_blind_outbound_payload()`):** Strips `ground_truth_*`, `nexus_slm_pred_*`, reviewer IDs, `organization_id`, `group_id`, `provenance`, and `source_dataset`; enforces `FORBIDDEN_LEAK_KEYS` check before prompt dispatch.
3. **Regex PII Redactor ([privacy_redactor.py](file:///c:/Users/avira/Desktop/NEXUS-SLM/src/pilot/privacy_redactor.py)):**
   - Redacts: `credit_card`, `cvv`, `email`, `phone`, `api_key`, `bearer_token`, `private_key`, `password`, `otp`, `pan`, `ifsc`, `aadhaar`, `upi_vpa`, `url`, prefixed `account_id`, explicit street `address`, and explicit prefixed `name` (`name:`, `Mr./Mrs./Ms./Dr.`).
   - Synthetic test verified `0` leaked structured tokens (`email`, `phone`, `credit_card`, `aadhaar`, `pan`, `ifsc`, `upi_vpa`).
4. **Known Redaction Bounds ([ANNOTATION_SECURITY.md](file:///c:/Users/avira/Desktop/NEXUS-SLM/evaluation/ANNOTATION_SECURITY.md), [limitations.md](file:///c:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/limitations.md)):**
   - Regex redaction does **not** guarantee 100% recall on unprefixed free-text personal names, conversational sign-offs/signatures, usernames without `@`, city names, or indirect context identifiers.

---

## 2. Non-Text Privacy Audit of the Frozen 20-Sample Pilot

Running `PrivacyRedactor.redact_sensitive_data()` locally in memory across all 20 pilot rows (recording structural indicators only):
- **New `PrivacyRedactor` regex triggers:** `0` across all 20 rows (structured patterns were already scrubbed when Dataset V5 was constructed).
- **Pre-existing redactions:**
  - `v5_nat_cfpb_3305971` (`real_public_cfpb_complaints`): contains `10` official CFPB `XXXX` redactions + `1` V5 `[REDACTED]` marker.
  - `v5_nat_twcs_643347` (`real_public_support_tweets`): contains `1` V5 `[REDACTED]` marker.
- **Unstructured Entity Risk Flags Requiring Review:**
  - `v5_nat_twcs_643347`: `3` mid-sentence capitalized tokens (word indices `[7, 17, 22]` of `24`) and non-ASCII characters in a Twitter-sourced customer-support message -> **`REQUIRES_MANUAL_REVIEW`**.
  - `v5_nat_twcs_272275`: `3` mid-sentence capitalized tokens (word indices `[2, 15, 20]` of `22`), `1` non-common proper token, and non-ASCII characters in a Twitter-sourced message -> **`REQUIRES_MANUAL_REVIEW`**.
  - `v5_nat_twcs_145182`, `v5_nat_twcs_767672`, `v5_nat_twcs_457520`: real Twitter customer-support messages; `0` trailing capitalized triggers, but Twitter-origin privacy/personality rights (`CC-BY-NC-SA-4.0` Section 2(b)(1)) require human clearance before external cloud upload -> **`REQUIRES_MANUAL_REVIEW`**.
  - `v5_ml_fk_hg_03720` (`ml-hub/flipkart-reviews`): real e-commerce review (`0` regex hits, ASCII-only), already blocked at source-licence check (**`BLOCKED_LICENSE`**).
  - `12` repo-curated fixtures (`v5_chl_*`, `v5_ml_cur_*`): synthetic stress scenarios (`v5_ml_cur_0031` has a 4-digit synthetic number; `v5_chl_0112` has `1` synthetic capitalized token); `0` real customer PII.
  - `v5_nat_b77_train_00132` (`PolyAI/banking77`): expert-authored generic query; `0` PII.

---

## 3. Downstream Output Retention Risk
- **`disagreements.csv` & `runtime_gpu_report.json`:** Contain strictly sample IDs, discrete labels, and GPU telemetry (**zero ticket text**).
- **`judge_predictions.jsonl`:** Stores LLM-generated `evidence_justification` (`<= 400` chars), which can paraphrase or quote fragments of submitted tickets, and `INVALID_SCHEMA` `error_reason` (`<= 300` chars). Any redacted or manually reviewed text transmitted to Kaggle can therefore be reflected inside `/kaggle/working/judge_predictions.jsonl`.
