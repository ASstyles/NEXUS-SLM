# NEXUS-SLM GAP-02A Multi-Judge AI Evaluation Results

**Track Status:** `BLOCKED_EXTERNAL_AUTHORIZATION` / `BLOCKED_PROVIDER_CONFIGURATION` (`IMPLEMENTATION_COMPLETE`; dry-run verified)  
**Live Samples Evaluated by AI Judges:** `0 / 300` (`0` pilot, `0` full)  
**Actual External API Requests Made:** `0` (`$0.00` spent)  
**Original Human Evaluation Track (`GAP-02`):** `NOT_COMPLETED (0 / 300)`  
**Primary Candidate (`hing_roberta_cls`):** **`EXPERIMENTAL_NOT_PROMOTED`**

---

## 1. Execution & Blocker Summary

In this environment:
- `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED` is unset (`false`).
- External provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) are unset (`false`).
- Verified external human reference labels for the 300-sample cohort equal `0 / 300` ([`provenance_audit.md`](provenance_audit.md)).

Per fail-closed research integrity rules, zero external API calls were attempted and zero synthetic judge predictions were inserted into [`judge_predictions.jsonl`](judge_predictions.jsonl). Executing [`cli.py`](cli.py) `--dry-run` verified rubric taxonomy alignment (`14` categories, `4` priorities), pre-flight PII redaction (`0` remaining triggers across `300` frozen rows), blind prompt hashing, manifest generation (`run_manifest.json`), and SHA-256 checksums (`checksums.sha256`).

---

## 2. AI Judge Agreement & Reference Comparison Metrics

| Metric Category | Current Count | State | Source Artifact |
|---|---:|---|---|
| Judge A / B / C valid evaluations | `0` / `0` / `0` | `PENDING` (auth + provider keys missing) | [`judge_predictions.jsonl`](judge_predictions.jsonl) |
| Invalid or API error responses | `0` | `N/A` (`0` live requests) | [`run_manifest.json`](run_manifest.json) |
| Pairwise Cohen's $\kappa$ / Fleiss' $\kappa$ | `null` | `NO_JUDGE_EVALUATIONS_RECORDED` | [`agreement_report.json`](agreement_report.json) |
| `vs_verified_original_reference` (4 finalists) | `0 / 300` | `BLOCKED_REFERENCE_LABEL_PROVENANCE` | [`model_comparison.json`](model_comparison.json) |
| `MODEL_VS_LLM_JUDGE_AGREEMENT` (4 finalists) | `0 / 300` | `PENDING_LIVE_AI_JUDGE_EXECUTION` | [`model_comparison.json`](model_comparison.json) |

All four transformer finalists (`hing_roberta_cls`, `muril_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril`) show `300 / 300` (`0` missing) frozen seed=42 prediction coverage ready for automated scoring once external authorization and provider keys permit execution.

---

## 3. Cohort Breakdown Readiness (`100` EN / `100` HI / `100` HG)

Per-language agreement and model comparison slices (`english`, `hindi`, `hinglish`, including bootstrap 95% CIs and small-subgroup uncertainty notes) are implemented and verified against deterministic `TEST_FIXTURE` synthetic harnesses in [`tests/test_gap02a_ai_judge.py`](../../tests/test_gap02a_ai_judge.py). Live empirical metrics remain empty until an authorized pilot (`20` samples = `60` requests) and full run (`300` samples = `900` requests) are executed externally.
