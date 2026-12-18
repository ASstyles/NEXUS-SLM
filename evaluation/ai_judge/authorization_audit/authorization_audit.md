# NEXUS-SLM GAP-02A — External Data Authorization & Privacy Clearance Audit

- **Verification Date (UTC):** `2026-12-16`
- **Audit Outcome:** **`Outcome C — BLOCKED`** (Original 20-sample real-data pilot **cannot** proceed automatically)
- **Authorization Variable:** `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false` (kept disabled)
- **Model Attribution:** **Built with glm-4** (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license`)
- **Governance State:** `GAP-02 = NOT_COMPLETED` | `GAP-02A = IMPLEMENTATION_COMPLETE` | `hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED` | Gates `G1–G8` unchanged | Preserved Kaggle versions `3`, `4`, `5` untouched.

---

## 1. Executive Summary of Findings

Out of the `20` frozen pilot samples (`7` English, `7` Hindi, `6` Hinglish; dataset SHA-256 `7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc`):
- **`14` samples (`12` repo-curated `Apache-2.0` + `1` `PolyAI/banking77` `CC-BY-4.0` + `1` `hpe-ai/customer-complaints` `Apache-2.0`/CFPB Public Domain):** Technically and legally compatible for academic evaluation with attribution, currently **`BLOCKED_EXTERNAL_PROCESSING`** because `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false` and explicit researcher external-cloud sign-off is pending (with a sanity confirmation recommended on `v5_nat_cfpb_3305971`).
- **`5` samples (`v5_nat_twcs_145182`, `767672`, `643347`, `457520`, `272275` from `MohammadOthman/mo-customer-support-tweets-945k`):** **`REQUIRES_MANUAL_REVIEW`**. While `CC-BY-NC-SA-4.0` permits non-commercial academic use and ShareAlike (Section 3(b)) triggers only when Adapted Material is externally shared, Section 2(b)(1) expressly excludes **publicity, privacy, and personality rights**, upstream Twitter/X redistribution authority is unverified, and `643347` / `272275` contain mid-sentence/trailing capitalized tokens and non-ASCII text where regex redaction cannot guarantee absence of unprefixed names/handles.
- **`1` sample (`v5_ml_fk_hg_03720` from `ml-hub/flipkart-reviews`):** **`BLOCKED_LICENSE`**. Direct inspection of Hugging Face commit `2b7bf77a94b39334fc2fffab7491a3c18ebbf903` shows **zero license tag and no `LICENSE` file**, leaving external cloud copying/processing legally uncleared.

Per Phase 5 and Phase 7 rules, even if `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED` were enabled today, **only `14/20` samples would have clean license clearance** (`v5_ml_fk_hg_03720` is `BLOCKED_LICENSE`, and the `5` TWCS samples remain `REQUIRES_MANUAL_REVIEW`). Therefore, the original 20-sample pilot cannot all be cleared on external Kaggle cloud without resolving those 6 rows or switching to an explicitly approved alternative.

---

## 2. Phase-by-Phase Synthesis

1. **Source Data & Licences (`source_licence_inventory.json`, `sample_permission_matrix.csv`):** Full dataset (`300` rows) and pilot (`20` rows) cross-referenced to V5 manifests and upstream HF/CC legal texts. `Apache-2.0`, `CC-BY-4.0`, and US CFPB Public Domain cover `14` rows; `CC-BY-NC-SA-4.0` (`5` TWCS rows) carries Section 2(b)(1) personality/privacy caveats; `ml-hub/flipkart-reviews` (`1` row) declares **no license**.
2. **Model Licences (`model_licence_compliance.md`):** `Qwen/Qwen2.5-7B-Instruct` (`Apache-2.0`), `arcee-ai/AFM-4.5B` (`Apache-2.0`), and `zai-org/glm-4-9b-chat-hf` (`glm-4-9b-license`, free for academic research; `Built with glm-4` required) are all compatible with non-commercial research.
3. **Kaggle External Processing (`kaggle_external_processing_assessment.md`):** Target kernel is `is_private: true`, uses local container open-weight GPU inference (zero commercial APIs), and isolates prompt text from `disagreements.csv`/`runtime_gpu_report.json`. However, uploaded inputs, logs, `__results__.html`, and `judge_predictions.jsonl` (including up to 400-char LLM `evidence_justification` text) persist on Kaggle/Google LLC infrastructure, which is not a regulated private enclave.
4. **Privacy Audit (`privacy_risk_assessment.md`):** `PrivacyRedactor` and `build_blind_outbound_payload()` strip all `FORBIDDEN_LEAK_KEYS` and structured PII (`0` new triggers across all `20` pilot rows), but regex patterns cannot guarantee 100% recall on unprefixed names/signatures (`v5_nat_twcs_643347`, `v5_nat_twcs_272275`).

---

## 3. Safe Alternatives Evaluated (Phase 6 — Not Executed Automatically)

| Option | Description | Impact on Original 20-Sample Experimental Design |
|---|---|---|
| **A. Obtain Required Permission & Complete Manual PII Review** | Perform local human review of the `5` TWCS + `1` CFPB narratives, resolve/obtain permission for `ml-hub/flipkart-reviews` (`v5_ml_fk_hg_03720`), then explicitly authorize `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=true` for private Kaggle run. | Preserves the exact frozen 20-sample cohort and `evaluation/annotation_dataset_template.csv` SHA-256 unchanged, but requires external permission/human PII sign-off first. |
| **B. Separate Clean-Licensed Stratified Pilot Manifest** | Construct a separately versioned pilot dataset strictly from permissively licensed, PII-free sources (`curated_*` `Apache-2.0`, `PolyAI/banking77` `CC-BY-4.0`, verified `Apache-2.0`/CFPB rows — plus optionally manually scrubbed TWCS only if rightsholder/privacy comfort is confirmed), with its own CSV, manifest, and SHA-256 (never mutating V5's frozen `300`-row CSV). | Preserves clean licensing and Kaggle GPU feasibility (`~25` min), **but alters sample composition** (e.g., excludes `ml-hub/flipkart-reviews` Hinglish natural review, leaving natural Hinglish coverage thinner unless another permissively licensed Hinglish source is added cleanly). |
| **C. Local Permitted Execution (Zero Cloud Transfer)** | Execute 4-bit / quantized open-weight judges on authorized local/institutional GPU hardware owned/controlled by the researcher (never uploading V5 records to third-party cloud platforms like Kaggle). | Eliminates third-party cloud transfer and Kaggle retention risk entirely, **requires access to a CUDA GPU with `>= 8 GB`–`16 GB` VRAM** (the current Windows workstation is CPU-only). |
| **D. Retain Synthetic Qualification Only** | Keep `SYNTHETIC_KAGGLE_QUALIFICATION = COMPLETED` (`v5`, `27/27`) as the verified technical baseline while `GAP-02A` real-data execution waits until permissions/compute are settled. | Zero privacy or licensing exposure; delays real-data AI judge benchmarking until Option A, B, or C is chosen. |
