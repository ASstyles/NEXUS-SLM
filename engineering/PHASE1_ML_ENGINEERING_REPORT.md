# NEXUS-SLM Phase 1: ML Engineering, Evaluation & Baseline Report

**Report Date (UTC):** `2026-12-14`

---

## 1. Resolution of `tests/test_mlops_and_regression.py` (`TD-01`)

### Root Cause Investigation
`tests/test_mlops_and_regression.py` (added in the pre-Phase-0 working tree) asserted:
- `dual_stream_gated_muril` `category_macro_f1 >= 0.85` on `v5_natural_test`, and
- `dual_stream_gated_muril` `category_macro_f1 >= 0.85` on `v5_multilingual_test`.

However, the genuine Kaggle `NvidiaTeslaT4` results in `experiments/artifacts/research_v5/multiseed_runs.json` are:
- `v5_natural_test`: `0.8438` (seed 42), `0.8384` (seed 1337), `0.8214` (seed 2026) — **3-seed mean `0.8345 ± 0.0117`**
- `v5_multilingual_test`: `0.7162` (seed 42), `0.7482` (seed 1337), `0.6916` (seed 2026) — **3-seed mean `0.7187 ± 0.0284`**

### Separation of Regression Floors vs. Formal Promotion Gates
Rather than weakening formal acceptance criteria or fabricating `>= 0.85` thresholds:
1. **`test_verified_model_regression_floors`:** Now guards artifact/SHA-256 integrity and catches code regressions below the genuinely measured Kaggle T4 floor (`>= 0.81` Natural Macro-F1, `>= 0.68` Multilingual Macro-F1, `>= 0.80` escalation recall).
2. **`test_formal_promotion_gate_status_disclosure`:** Explicitly encodes the formal `docs/MODEL_PROMOTION_POLICY.md` acceptance checks (`G2` unseen-org non-inferiority `>= Calibrated Linear SVM - 0.015`, `G7` 5-seed completion) and asserts that `dual_stream_gated_muril` currently **fails** `G2` (`0.7390` vs `0.7977` SVM) and `G7` (`3/5` seeds) — ensuring it remains honestly classified as `EXPERIMENTAL_NOT_PROMOTED`.

---

## 2. Resolution of Audit Prose Fabrication / Mismatch (`TD-02`)

`scripts/evaluation/run_phase5_model_audit.py` previously hardcoded stale prose numbers (`0.9037`, `0.9351`, `0.6594`, `0.5944`) that contradicted its own computed table (`0.8438`, `0.7162`, `0.2943`, `0.3704`).  
We rewrote `compile_phase5_audit()` to compute every strength, weakness, and comparison metric dynamically from the measured JSON artifacts and regenerated `evidence/experiments/phase5_model_audit.json` and `docs/PHASE5_MODEL_AND_DATA_AUDIT.md`.

---

## 3. Baseline Methodology & Parity Audit

All 5 classical/heuristic models (`classical_baselines.json`), all 12 neural ladder candidates (`model_ladder_neural.json`), and `qwen25_05b_hybrid_v2` (`qwen_hybrid_v5.json`) were verified to run on **identical V5 splits** (`v5_natural_test=750`, `v5_unseen_org=270`, `v5_future_time=197`, `v5_multilingual_test=190`, `v4_test=144`, `v5_challenge=204`, `hr70_challenge=70`) with identical `evaluate_full_prediction_bundle` metric definitions.

### Remaining Baseline Comparison Caveats (Explicitly Disclosed)
1. **`qwen25_05b_hybrid_v2` Training Provenance:** Trained on historical V2/V4 data and evaluated on V5 without V5 fine-tuning (`0.4298` Nat Macro-F1); must be labeled as a historical generative baseline rather than a V5-retrained Qwen model.
2. **`dual_stream_frozen_muril` Challenge Gap:** Extracted from `ablations_and_curves.json`, which did not evaluate `v5_challenge` (`N/A` in audit table).
3. **Model-Quality Limitations Remaining:**
   - `dual_stream_gated_muril` does **not** outperform single-stream `muril_cls` overall (`0.8438` vs `0.8443` Nat `seed=42`; 3-seed `0.8345` vs `0.8407`) or `hing_roberta_cls` (`0.8680` Nat, `0.8397` Unseen-Org `seed=42`).
   - `dual_stream_gated_muril` trails `calibrated_linear_svm` on `v5_unseen_org` (`0.7401` vs `0.7977` `seed=42`) and CPU latency (`132.84 ms` vs `12.14 ms` P50).
   - Temporal shift (`v5_future_time`, `n=197`) degrades all models (`0.29–0.44` Macro-F1).
   - No sentiment head is implemented.
