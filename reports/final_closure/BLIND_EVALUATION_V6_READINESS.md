# Independent Blind Evaluation (`V6`) Readiness Report

**Generated (UTC):** `2026-12-27`  
**Gate Status:** **`BLOCKED_EXTERNAL`** (`PROTOCOL_DEFINED_AWAITING_GENUINE_DATA`)  
**Authoritative Evidence:** [`docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md`](../../docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md), [`evidence/research/locked_eval_protocol_v6.json`](../../evidence/research/locked_eval_protocol_v6.json), [`scripts/evaluation/v6_blind_custodian.py`](../../scripts/evaluation/v6_blind_custodian.py)

---

## 1. Current Cohort Status

| Slice | Minimum Required | Current Collected | Key Constraint |
|---|---:|---:|---|
| `v6_blind_natural_en` | `500` | **`0`** | Authentic first-party or permissive real public only |
| `v6_blind_natural_hi` | `500` | **`0`** | Authentic Devanagari Hindi; no NC-SA/unverified |
| `v6_blind_natural_hg` | `500` | **`0`** | Authentic Romanized Hinglish; MUST cover `account_access` & tail classes |
| `v6_blind_unseen_org` | `300` | **`0`** | `0` `org_id` overlap with training corpus |
| `v6_blind_future_time` | `300` | **`0`** | Strictly post-training cutoff timestamps |
| `v6_blind_safety_redteam` | `300` | **`0`** | Authored by independent red-team reviewers (EN/HI/HG) |
| **Total** | **`2,400`** | **`0`** | Double-blind human annotations (`2`/row), `κ >= 0.80` |

*Dataset V5 (`v5_multilingual_test`, `N=190`) is explicitly classified **`BENCHMARK_REPORTED_NOT_BLIND`** and CANNOT be reused as V6 blind data.*

## 2. Custodian Tooling Implemented (`2026-12-27`)

New executable CLI: [`scripts/evaluation/v6_blind_custodian.py`](../../scripts/evaluation/v6_blind_custodian.py) (verified via isolated synthetic-fixture unit tests in [`tests/test_v6_blind_custodian.py`](../../tests/test_v6_blind_custodian.py)):

1. **`validate-cohort`:** Enforces schema (`id`, `text`, `language`, `slice`, `origin`, `license`), origin allowlist (`authentic_first_party`, `real_public_permissive`; rejects synthetic/LLM/AI-judge/curated-stress), license allowlist (rejects `CC-BY-NC-SA-4.0`, `LICENSE_UNVERIFIED`, unknown), PII regex redaction gate (email, Indian phone, Aadhaar-like, card-like, UPI VPA), exact + normalized + TF-IDF char-ngram (`>= 0.85` cosine) leakage check against training files, `unseen_org` overlap check, slice minimums (`>= 2,400`), and LF/raw SHA-256 manifest hashes.
2. **`assign-blind`:** Generates language-matched double-blind annotation bundles with `reviewer_a != reviewer_b`, **strictly stripping all labels, model predictions, and rationales**.
3. **`check-iaa`:** Computes unweighted Cohen's `κ` (category), linear weighted Cohen's `κ` (priority), and binary Cohen's `κ` (`requires_human`); excludes flagged/AI/synthetic records; lists disagreement IDs for adjudication; fails closed if any `κ < 0.80`.
4. **`invoke-blind-eval`:** Cryptographic **one-use invocation lock** recording `cohort_sha256_lf`, `predictions_sha256_lf`, and UTC timestamp. Blocks any second blind run on the same `study_freeze_id` unless `--allow-exposed-rerun` is explicitly passed (permanently stamping status `EXPOSED_BENCHMARK_NOT_BLIND`).

## 3. Protocol Isolation Guarantees

- Independent Evaluation Custodian role (`INDEPENDENT_EVALUATION_CUSTODIAN_TBD`) holds raw cohort labels outside the model-training workspace.
- Developer label access: `PROHIBITED`.
- Synthetic rows, AI-judge labels, and exposed V5 test rows: `PROHIBITED` in primary blind evaluation.

## 4. Remaining External Actions

1. Appoint an independent custodian (uninvolved in NEXUS-SLM training/tuning).
2. Acquire `>= 2,400` genuinely licensed or consented real EN/HI/HG rows (explicitly closing the Hinglish `account_access` gap identified in [`v5_data_quality_and_leakage_audit.json`](../../evidence/research/v5_data_quality_and_leakage_audit.json)) and `300` independent red-team safety prompts.
3. Run `assign-blind` -> double-blind human annotation -> adjudication -> `check-iaa` (`κ >= 0.80` on all 3 targets) -> single-use `invoke-blind-eval` against a frozen model candidate.
