# NEXUS-SLM Pre-Registered Research Protocol (Frozen Baseline Specification)

- **Protocol Status:** `FROZEN_PRE_EVALUATION`
- **Freeze Timestamp (UTC):** `2026-12-03T16:38:00Z`
- **Repository Baseline Commit:** `463c304cf6c1b96d9872a34621c91869418aa778` (Branch: `sprint/flagship-ml-research-transformation`)
- **Governance Rule:** Written and frozen *prior* to constructing, inspecting, or running final models on the locked Dataset V5 final holdout partitions (`data/v5/natural/test*.jsonl`, `data/v5/multilingual/test.jsonl`, `data/v5/challenge/enriched_safety_challenge_v5.jsonl`). Acceptance criteria MUST NOT be altered after inspecting test scores.

---

## 1. Central Research Question

Under realistic consumer/edge compute constraints (4 GB VRAM fine-tuning budget; CPU inference deployment target) and strict train/validation/calibration/test isolation across organizations, time, and template skeletons:

> **Can a Script-Aware Multilingual Dual-Stream neural architecture — combining multilingual contextual representations with parallel character/subword morphological encoding and Unicode script/code-switching features — deliver statistically defensible improvements in 14-class intent Macro-F1, 4-level priority Macro-F1, cross-script robustness, calibration (ECE/Brier), and safety escalation over both strong tuned classical baselines (Calibrated Word+Char Linear SVM) and standard fine-tuned multilingual Transformers (`mBERT`, `Distil-mBERT`, `XLM-RoBERTa`, `MuRIL`, `IndicBERTv2`, `HingRoBERTa`, `Qwen2.5-0.5B`) across English, Devanagari Hindi, Romanized Hinglish, and mixed-script customer-support tickets?**

---

## 2. Explicit Falsifiable Hypotheses

1. **H1 (Contextual Multilingual Encoders vs. Strong Classical Lexical Baselines):**
   Multi-script pre-trained encoders (`XLM-R`, `MuRIL`, `IndicBERTv2`, `mBERT`) and Hinglish-adapted encoders (`HingRoBERTa`) will outperform tuned Word+Char TF-IDF Calibrated Linear SVM by $\ge +2.0$ Macro-F1 percentage points on unseen-template/multilingual/code-mixed test splits, particularly on semantically paraphrased queries and Hinglish spelling variants.
2. **H2 (Dual-Stream Character+Script Fusion Gain):**
   Adding a parallel character-trigram/4-gram CNN morphological stream and explicit Unicode script-ratio / token-switch / exclamation-urgency scalar features to the contextual Transformer backbone yields superior Macro-F1 and noisy/typo robustness compared to contextual CLS/mean-pooling alone ($p < 0.05$ after Holm-Bonferroni correction across the planned primary comparisons).
3. **H3 (Out-of-Domain Generalization across Unseen Organizations & Future Time):**
   On Dataset V5 natural distribution holdouts segmented by unseen organization (`test_unseen_org`) and future complaint intake window (`test_future_time`), neural and dual-stream architectures suffer smaller relative degradation than lexical n-gram SVMs.
4. **H4 (Calibration & Selective Abstention / Escalation):**
   Temperature scaling (and isotonic calibration where supported) calibrated strictly on `cal` yields lower Expected Calibration Error ($\text{ECE} \le 0.05$) and improved selective risk-coverage AURC compared to uncalibrated neural softmax and Platt-scaled SVMs.
5. **H5 (Compute & Latency Realism / Honest Trade-off Null Check):**
   CPU inference latency and peak RSS of neural models will substantially exceed Calibrated Linear SVM (`~17 ms` P95 in baseline V3 audits); compact encoders (`Distil-mBERT` / `HingRoBERTa` / `MuRIL` at tuned sequence lengths) must justify their compute overhead through statistically verified gains. If neural architectures fail to surpass strong Word+Char Linear SVM on natural-distribution benchmarks, that negative/null result will be reported prominently without metric cherry-picking.

---

## 3. Experimental Methodology & Leakage Prevention

### 3.1 Immutable Splits & Zero-Leakage Protocol
1. **Strict Partition Isolation:**
   - `train`: parameter learning (supervised training & optional Domain-Adaptive Pre-Training MLM corpus without labels).
   - `val`: hyperparameter tuning (learning rate, rank, dropout, fusion variant, sequence length, class-balance weighting), early stopping, and architecture selection.
   - `cal`: post-hoc probability calibration (temperature scaling, Platt/isotonic probability mapping, confidence abstention threshold selection).
   - `test` (`V4`, `V5-Natural`, `V5-Unseen-Org`, `V5-Future-Time`, `V5-Multilingual`): locked final evaluation ONLY. Zero training, zero DAPT, zero threshold tuning.
   - `challenge` (`High-Risk Challenge Set` V1 $N=70$, `V5-Challenge` $N \ge 180$): isolated targeted safety/adversarial evaluation NEVER blended into natural prevalence metrics.
2. **Duplicate & Overlap Controls:**
   Zero exact matches, zero canonical normalized matches (`normalize_text_for_dedup`), zero high-similarity near-duplicates (`>= 0.85` character/Jaccard similarity), and strict group/organization/timestamp isolation across partitions.

### 3.2 Complete Model Ladder (Pre-Specified)
1. **Heuristic Baseline:** `Production Heuristic V3.1` (deterministic rule engine in `src/inference/rules.py`).
2. **Classical Linear Baselines:**
   - `TF-IDF Word + Logistic Regression`
   - `TF-IDF Char (3-5 n-gram) + Logistic Regression`
   - `TF-IDF Word + Char (1-2w + 3-5c) + Logistic Regression`
   - `Calibrated Linear SVM` (word + char tuned strictly on `val`)
3. **Standard Pre-Trained Multilingual Neural Encoders (Single-Stream Fine-Tuned):**
   - `google-bert/bert-base-multilingual-cased` (`mBERT`, Apache-2.0) — Devlin et al., NAACL 2019
   - `distilbert/distilbert-base-multilingual-cased` (`Distil-mBERT`, Apache-2.0) — Sanh et al., EMC2 @ NeurIPS 2019
   - `FacebookAI/xlm-roberta-base` (`XLM-RoBERTa`, MIT) — Conneau et al., ACL 2020
   - `google/muril-base-cased` (`MuRIL`, Apache-2.0) — Khanuja et al., arXiv:2103.10730 (explicitly classified as preprint/technical report)
   - `ai4bharat/IndicBERTv2-MLM-only` (`IndicBERTv2`, MIT) — Doddapaneni et al., ACL 2023
   - `l3cube-pune/hing-roberta` (`HingRoBERTa`, CC-BY-4.0) — Nayak & Joshi, LREC 2022 WILDRE-6
   - `Qwen/Qwen2.5-0.5B-Instruct` LoRA & Hybrid (existing repository baseline, arXiv:2412.15115)
4. **Proposed Architecture:**
   - **Script-Aware Multilingual Dual-Stream Classifier (`ScriptAwareDualStreamClassifier`):** Joint multi-task category (14-class) + ordinal/classification priority (4-level) + optional safety-risk head fusing:
     - *Stream 1:* Pre-trained contextual Transformer encoder (selected via `val`),
     - *Stream 2:* Parallel byte/character-ID multi-kernel CNN + BiGRU morphological encoder + compact hashed char/word TF-IDF projection (capturing Romanized Hinglish transliteration spelling noise, typos, and subword stems without tokenizer fragmentation),
     - *Stream 3:* Explicit linguistic/script metadata vector (Latin vs. Devanagari vs. digit/punctuation ratios, script-switch frequency per token boundary, token length statistics, negation/urgency/safety cue counts, OOV subword fragmentation indicator).

### 3.3 Controlled Ablations (Selected on `val`, Verified on Held-Out Test)
1. **Fusion Mechanism:** Concatenate-MLP vs. Gated Sigmoid Fusion vs. Cross-Attention Fusion vs. Residual Highway Fusion.
2. **Adaptation Regime:** Frozen Backbone + Head vs. LoRA (`r=8/16`) vs. Full End-to-End Fine-Tuning vs. Domain-Adaptive Masked LM Pre-Training (`DAPT`, Gururangan et al. ACL 2020, trained strictly on `train` texts without labels) vs. Class-Balanced Loss vs. Hard-Negative Oversampling.
3. **Component Removal:** Full Dual-Stream vs. Encoder+Char vs. Encoder+Script vs. Encoder-Only vs. Char+Script-Only.
4. **Tokenizer & Context Length Study:** Direct measurement of token fertility (subwords per whitespace word), truncation rate, latency, peak RAM, and F1 across max sequence lengths `[64, 128, 256, 512]` and languages (English, Devanagari Hindi, Romanized Hinglish, Mixed-Script).
5. **Sample Efficiency Curves:** Learning curves at `10%`, `25%`, `50%`, `75%`, and `100%` of `train` split.

### 3.4 Multi-Seed & Compute Measurement Protocol
- Primary finalist comparison across **5 fixed seeds**: `[42, 1337, 2026, 7, 99]`. Report mean $\pm$ sample std, min–max range, and best/median seed.
- End-to-end **CPU inference latency** (mean, P50, P95, P99, single-request and batch) + **peak RSS memory (MB)** measured cleanly across the FULL inference pipeline (preprocessing + script feature extraction + tokenization + forward pass + head decoding + policy evaluation) without GPU acceleration on warm/cold starts.

---

## 4. Statistical Evaluation & Acceptance Criteria (Frozen)

### 4.1 Metrics & Hypothesis Tests
- **Primary Classification Outcomes:** Category Macro-F1 (macro-averaged over all 14 classes regardless of prevalence; weighted accuracy MUST NOT hide minority failure), Priority Macro-F1, Priority Ordinal MAE.
- **Safety & Calibration Outcomes:** High-Risk (`high`/`critical`) Recall, Category ECE (15 bins), Brier Score, Selective Risk-Coverage AURC (abstention curve).
- **Confidence Intervals:** Group-aware paired bootstrap 95% CIs ($B = 2{,}000$ resamples, resampling organization/source groups or stratified clusters where applicable) plus Wilson 95% intervals for exact rates.
- **Significance Testing:** Exact two-sided McNemar test between primary model pairs with **Holm-Bonferroni family-wise error correction** ($\alpha = 0.05$) across the family of planned pairwise comparisons, plus Cohen's $h$ effect sizes.

### 4.2 Decision Rules (Pre-Committed)
1. **Deployment Superiority Threshold over Classical Baseline:** A neural candidate will be recommended for primary CPU production deployment ONLY IF it demonstrates **both**:
   - statistically significant improvement ($\text{adjusted } p < 0.05$) and $\ge +2.0$ Macro-F1 points over the best tuned Word+Char Linear SVM on multi-script/natural benchmarks, **OR** decisive advantage on code-mixed/unseen-org/future-time splits, **AND**
   - acceptable operational latency & calibration ($\text{ECE} \le 0.06$, zero safety regression on High-Risk Recall).
2. **Honesty Clause:** If Linear SVM matches or exceeds neural models within confidence bounds on natural distribution data, or if neural latency violates practical budgets without proportional Macro-F1 gain, this project will explicitly recommend tiered routing (Linear SVM fast-path + targeted Neural escalation / fallback) rather than overclaiming neural superiority.

---

## 5. Frozen Literature References Verified Prior to Execution

### Peer-Reviewed Venues
- Devlin et al. (NAACL-HLT 2019, `10.18653/v1/N19-1423`): BERT (mBERT base).
- Sanh et al. (EMC2 Workshop @ NeurIPS 2019): DistilBERT / Distil-mBERT.
- Conneau et al. (ACL 2020, `10.18653/v1/2020.acl-main.747`): XLM-RoBERTa.
- Gururangan et al. (ACL 2020, `10.18653/v1/2020.acl-main.740`): Domain-Adaptive Pretraining (DAPT).
- Casanueva et al. (NLP4ConvAI @ ACL 2020, `10.18653/v1/2020.nlp4convai-1.5`): Banking77 intent benchmark.
- Khanuja et al. (ACL 2020): GLUECoS code-switched benchmark.
- Aguilar, Kar & Solorio (LREC 2020): LinCE code-switching benchmark.
- Kakwani et al. (Findings of EMNLP 2020): IndicNLPSuite.
- Nayak & Joshi (WILDRE-6 @ LREC 2022, `2022.wildre-1.2`): L3Cube-HingCorpus, HingBERT, HingRoBERTa.
- Doddapaneni et al. (ACL 2023): IndicBERTv2 (`ai4bharat/IndicBERTv2-MLM-only`).
- Arora, Merugu & Sembium (Findings of ACL 2023): CoMix (POS & phonetic signals for code-mixing).
- Hu et al. (ICLR 2022): LoRA Low-Rank Adaptation.
- Guo et al. (ICML 2017): On Calibration of Modern Neural Networks (Temperature Scaling & ECE).

### Preprints / Technical Reports (Explicitly Labeled)
- Khanuja et al. (2021, `arXiv:2103.10730`): MuRIL — Multilingual Representations for Indian Languages.
- He, Gao & Chen (ICLR 2023 / `arXiv:2111.09543`): DeBERTaV3 / mDeBERTa.
- Qwen Team (2024, `arXiv:2412.15115`): Qwen2.5 Technical Report.
