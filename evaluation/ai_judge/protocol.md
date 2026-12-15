# NEXUS-SLM GAP-02A: Multi-Judge AI Evaluation Protocol

**Track ID:** `GAP-02A — AUTOMATED MULTI-JUDGE AI EVALUATION`  
**Framework Status:** `BLOCKED_EXTERNAL_AUTHORIZATION` / `BLOCKED_PROVIDER_CONFIGURATION` (`IMPLEMENTATION_COMPLETE`; `0` live API requests executed)  
**Separate Human Evaluation Track:** `GAP-02: NOT_COMPLETED (0 / 300 paired external human annotations)`  
**Primary Candidate Governance State:** `hing_roberta_cls` remains **`EXPERIMENTAL_NOT_PROMOTED`**

---

## 1. Strict Track Separation & Scientific Honesty Policy

`GAP-02A` is an automated AI-evaluator benchmark track strictly separated from `GAP-02` (independent external human evaluation).
- AI evaluator decisions are **never** renamed as human annotations.
- Agreement among AI judges is **never** reported as human inter-annotator agreement (`GAP-02` stays `0 / 300`).
- Surrogate model comparison against three-judge consensus is explicitly labeled `MODEL_VS_LLM_JUDGE_AGREEMENT` (`surrogate_macro_f1`), never human ground-truth accuracy.
- Passing AI-only evaluation does **not** promote `hing_roberta_cls` or bypass unmet human-evaluation (`G5`) or multilingual F1 (`G2: 0.7347 < 0.85`) gates.

---

## 2. Three-Judge Blind Architecture

Configured evaluators (`judge_config.example.yaml`) target distinct model families and providers:
- **Judge A (`openai` / `openai_gpt`):** `gpt-4o-mini`
- **Judge B (`anthropic` / `anthropic_claude`):** `claude-3-5-haiku-latest`
- **Judge C (`gemini` / `google_gemini`):** `gemini-2.0-flash`

All judges evaluate identical blind prompts ([`rubric.yaml`](rubric.yaml), `v1.0.0`, `prompt_version=gap02a_blind_v1`) stripped of:
1. `nexus_slm_pred_*` predictions and model confidence scores.
2. `ground_truth_*` / V5 source metadata fields.
3. Peer judges' decisions and justifications.

Each evaluator emits strict schema-validated JSON (`JudgeStructuredResponse`, `extra="forbid"`) covering `sample_id`, `predicted_category` (`14` taxonomy labels), `predicted_priority` (`4` ordinal labels), `requires_human` (`bool`), optional finite `confidence`, concise evidence-based `evidence_justification` (`<= 400` chars; no private chain-of-thought), and `abstained`.

---

## 3. Security, Privacy & Execution Controls

1. **Fail-Closed External Processing Guard:** External HTTP calls are prohibited unless `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=true` AND valid provider credentials exist (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`).
2. **Pre-Transmission PII Redaction:** Every ticket passes `PrivacyRedactor.redact_sensitive_data()` before outbound prompt assembly.
3. **Budget & Checkpointing:** Sequential execution with JSONL per-request checkpointing (`judge_predictions.jsonl`), resume deduplication by `(sample_id, judge_id)`, pilot gate (`20` samples × `3` = `60` requests), hard request/USD ceilings, and `max_retries=2` without inventing fallback labels on invalid output.

---

## 4. Consensus, Reference & Statistical Methodology

- **Three-Judge Voting (`metrics.py`):** Computed per task (`category`, `priority`, `requires_human`) and per language cohort (`english`, `hindi`, `hinglish`):
  - `UNANIMOUS_3OF3`, `MAJORITY_2OF3`, `THREE_WAY_DISAGREEMENT_UNRESOLVED` (never forced to a pseudo-consensus), `INVALID_SCHEMA`, and `ABSTAINED`.
  - Pairwise Cohen's $\kappa$ (unweighted nominal, linear-weighted ordinal `priority`) with `500`–`1,000`-resample deterministic bootstrap 95% CIs (`seed=42`), plus complete-triple Fleiss' $\kappa$.
- **Reference vs. Surrogate Comparison:** Verified external gold reference evaluation stays `BLOCKED_REFERENCE_LABEL_PROVENANCE` until `GAP-02` human labels exist. Finalist comparison (`hing_roberta_cls`, `muril_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril`) reports prediction coverage, cohort breakdowns, and paired bootstrap CIs cleanly.
