# Experimental & Statistical Evaluation Protocol — NEXUS-SLM

**Canonical Evaluation Engines:** [`nexus/evaluate.py`](../nexus/evaluate.py), [`nexus/statistical_validation.py`](../nexus/statistical_validation.py), [`nexus/research_runner.py`](../nexus/research_runner.py)  
**Machine-Readable Truth Check:** `python -m nexus validate-results`

---

## 1. Strict Split Hygiene

1. **Training:** Strictly restricted to `train` splits (`v3/train`, `v4/train`, `v5/natural/train` + `v5/multilingual/train`).
2. **Model Selection & Stopping:** Strictly on `val` splits; hyperparameter tuning and early stopping checkpoints never inspect `cal`, `test`, `unseen_org`, or `future_time`.
3. **Post-Hoc Calibration:** Temperature scaling and threshold tuning fit **strictly** on held-out `cal` splits (with fallback disclosure if `cal` lacks class support on tail labels).
4. **One-Shot Final Evaluation:** Locked `test`, `test_unseen_org`, `test_future_time`, `ml/test`, and `challenge` suites are evaluated only after selection and calibration are frozen.

---

## 2. Raw Model vs. Deterministic Policy Separation

Every evaluation separates:
- **Raw Model Predictions** (`category`, `priority`, calibrated probability) — measures true learned statistical generalization.
- **Policy-Adjusted Outputs** (`policy_category`, `policy_priority`, `requires_human`, `safety_risk_tier`) — measures production system safety under `HumanEscalationPolicy V3.1`.

Canonical evaluation JSON artifacts (`nexus/evaluate.py`) expose both raw `category_metrics` / `priority_metrics` AND `policy_adjusted_metrics`, ensuring deterministic keyword safety gates never disguise weak underlying classifier performance.

---

## 3. Required Statistical Reporting Standard

All comparative tables and promotion decisions must include:
1. **Multi-Seed Variance:** Mean $\pm$ Std across `[42, 1337, 2026, 7, 99]` (`5` independently executed seeds) in V5 research protocol (`[42, 1337, 2026]` in historical V3/V4 baselines), matching [`configs/training/research_v5_remote_gpu.yaml`](../configs/training/research_v5_remote_gpu.yaml). Any single-seed run (`seed=42`) must be explicitly labeled single-seed, and deterministic linear solvers (`LogisticRegression`, `LinearSVC`) must be explicitly disclosed as deterministic fits rather than misrepresented as stochastic seed robustness.
2. **Uncertainty Quantification:**
   - Overall metrics: 1,000–2,000-resample **group-aware cluster bootstrap 95% CIs**.
   - Subgroup / safety / sparse recall rates: **exact Wilson score 95% CIs** alongside raw `numerator / denominator` counts.
   - Multilingual provenance separation: mandatory disaggregated reporting of `real_public_only` vs. `curated_stress` slices and per-script (`latin`, `devanagari`, `romanized_hinglish`, `mixed_script`) breakdowns.
3. **Paired Significance Testing:** Two-sided **exact McNemar test** (`exact_mcnemar`) with **Holm-Bonferroni** family-wise error correction (`holm_bonferroni`) and **Cohen's $h$** effect sizes (`cohens_h`) computed on paired test predictions.
4. **Calibration & Selective Prediction:** 15-bin **ECE**, **MCE**, **Brier score**, and **AURC** (`compute_calibration_and_abstention`), measured post-calibration on test splits alongside uncalibrated vs. calibrated validation diagnostics and `cal` tail-class sparsity disclosures.
5. **Run Provenance & Latency Accounting:** Every experimental artifact must record `run_metadata` (`git_commit_sha`, `dataset_manifest_sha256`, `config_sha256`, resolved Hugging Face revision SHA, Python/PyTorch/Transformers/Scikit-Learn versions, hardware/GPU info) and separate cached-embedding amortized timing (`measurement_mode = "cached_embedding_head_amortized"`) from end-to-end live CPU wall-clock P50/P95/P99 (`ms`), serialized model artifact disk size (`MB`), peak GPU VRAM (`MB`), and isolated delta RSS (`MB`).

---

## 4. Model Promotion Criteria

No model may be promoted to production status without passing **all** of:
1. Statistically non-inferior or superior Macro-F1 vs. `Calibrated Linear SVM` (Holm-Bonferroni adjusted $p < 0.05$ for promotion over simpler baseline).
2. Equal or better calibration (`ECE`) and selective abstention (`AURC`) on natural + multilingual + OOD splits.
3. Verified `0` Critical FN safety record paired with `HumanEscalationPolicy`.
4. Passing independent `Human Eval V2` ($N \ge 300$) and prospective shadow pilot gates — until external gates clear, models remain either validated CPU baseline (`Linear SVM` + `Heuristic V3.1`) or `EXPERIMENTAL_NOT_PROMOTED` / `NOT_RUN`.
