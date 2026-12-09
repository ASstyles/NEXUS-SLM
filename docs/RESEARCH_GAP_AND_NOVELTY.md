# Literature Review, Research Gap & Novelty Justification — NEXUS-SLM

**Canonical Architecture:** [`src/models/multilingual_dual_stream.py`](../src/models/multilingual_dual_stream.py)  
**Research Runner & Protocol:** [`nexus/research_runner.py`](../nexus/research_runner.py), [`docs/EXPERIMENTAL_PROTOCOL.md`](EXPERIMENTAL_PROTOCOL.md)

---

## 1. Research Question

> *"Can script-aware character morphology + code-mixing feature fusion improve multilingual (English, Devanagari Hindi, and Romanized Hinglish) support-ticket classification, calibration (`ECE`), and selective abstention (`AURC`) under bounded CPU inference budgets — beyond strong TF-IDF + SVM baselines and parameter-efficient transformer adaptation alone?"*

---

## 2. Verified Related Work & Literature Positioning

1. **Multilingual & Cross-Lingual Encoders:**
   - **XLM-RoBERTa:** Conneau et al. (*Unsupervised Cross-lingual Representation Learning at Scale*, ACL 2020; `10.18653/v1/2020.acl-main.747`, [ACL Anthology](https://aclanthology.org/2020.acl-main.747/)) scales 100-language MLM with SentencePiece, yet shared vocabularies under-allocate subwords to code-mixed Romanized Indic text.
   - **MuRIL:** Khanuja et al. (*MuRIL: Multilingual Representations for Indian Languages*, arXiv preprint, March 2021) specifically balances 17 Indian languages + English using translated and transliterated pairs, addressing script mismatch between Devanagari and Romanized Indic inputs.
   - **IndicBERTv2 / IndicXTREME:** Doddapaneni et al. (*Towards Leaving No Indic Language Behind: Building Monolingual Corpora, Benchmark and Models for Indic Languages*, ACL 2023; `10.18653/v1/2023.acl-long.693`) expands Indic pretraining corpora and benchmarks, while remaining subword-sensitive to casual phonetic spelling drift in live support chats.
   - **HingRoBERTa:** Nayak & Joshi (*L3Cube-HingCorpus and HingBERT: A Code Mixed Hindi-English Dataset and BERT Language Models*, LREC WILDRE-6 Workshop 2022; `arXiv:2204.08398`) pretrain encoders specifically on real Romanized Hindi-English code-mixed text (`L3Cube-HingCorpus`), exposing strong single-stream domain sensitivity on informal Hinglish.
2. **Domain Intent Benchmarks & Subword Character Morphology:**
   - **BANKING77:** Casanueva et al. (*Efficient Intent Detection with Dual Sentence Encoders*, ACL 2020 NLP4ConvAI; `10.18653/v1/2020.nlp4convai-1.5`) establishes fine-grained customer financial support intent classification — directly motivating NEXUS-SLM's 14-class V5 natural corpus alongside multilingual code-mixed stress splits.
   - **Character CNNs:** Zhang, Zhao, and LeCun (*Character-level Convolutional Networks for Text Classification*, NeurIPS 2015, Advances in Neural Information Processing Systems 28, pp. 649–657) demonstrate typo/orthography invariance directly from character signals without fixed word vocabularies.
3. **Adaptation, Fusion, Calibration & Selective Safety:**
   - **Parameter-Efficient Adaptation (`LoRA`) & DAPT:** Hu et al. (*LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022) constrain fine-tuning memory via low-rank weight updates, while Gururangan et al. (*Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*, ACL 2020) motivate Domain-Adaptive Pretraining (`DAPT`) on domain support text before task classification.
   - **Gated Multimodal Fusion:** Arevalo et al. (*Gated Multimodal Units for Information Fusion*, 2017) motivate learned multiplicative gating across heterogeneous streams (`contextual encoder`, `character/byte morphology`, `script-linguistic priors`).
   - **Post-Hoc Calibration & Selective Abstention:** Guo et al. (*On Calibration of Modern Neural Networks*, ICML 2017, PMLR Vol. 70 pp. 1321–1330, [PMLR](https://proceedings.mlr.press/v70/guo17a.html)) show temperature scaling restores probability reliability (`ECE`) on held-out calibration splits, and Geifman & El-Yaniv (*Selective Classification for Deep Neural Networks*, NeurIPS 2017) formalize coverage-risk (`AURC`) abstention thresholds critical for human-in-the-loop escalation.

---

## 3. Specific Gaps Identified in Prior Systems & Baseline NEXUS-SLM

| Gap | Empirical Evidence in NEXUS-SLM | Architectural / Protocol Response |
|---|---|---|
| **Generative SLM Overhead vs. Linear Baselines** | Standalone Qwen2.5-0.5B LoRA scores `53.89%` (`1,385 ms` P95) vs `Calibrated Linear SVM` (`86.67%` on `v3/test`, `7.98 ms` P95; `0.8332` Macro-F1 on `v5_natural_test`, `10.10 ms` P95) | Reject autoregressive SLM decoding; establish Linear SVM + Heuristic V3.1 as strict Pareto baselines any dual-stream encoder must beat statistically (`McNemar + Holm-Bonferroni`) |
| **Devanagari Subword Fragmentation & UTF-8 Byte Truncation** | Standard UTF-8 `max_bytes=256` truncates 3-byte Devanagari at `~85` characters vs `256` Latin characters; regex heuristics collapse from `0.9414` (`v3`) to `0.4010` (`v5_natural_test`) | Added Unicode codepoint slot encoder (`encode_unicode_chars_batch`, collision-free `[128..255]` Devanagari + `[1..127]` ASCII, `max_chars=256`) + `512`-byte UTF-8 stream |
| **Raw Safety-Risk vs. Blanket Policy Confounding** | Previously evaluation forced `enforce_devanagari_fallback=True` on all models, masking native Devanagari risk modeling performance | Decoupled `risk_head` auxiliary supervision (`loss_r`) and set `enforce_devanagari_fallback=False` in comparative model scoring (`nexus/research_runner.py`) |

---

## 4. Honest Experiment & External Dependency Status

- **Completed on Kaggle Remote T4 GPU (`experiments/artifacts/research_v5/`, `NvidiaTeslaT4`, `Transformers 4.57.6`):**
  - `tokenizer_study.json` (Kaggle `v6`): `7/7` tokenizers audited (`Qwen2.5-0.5B` reaches `4.51` subwords/word on Devanagari and `3.912` on mixed-script vs. `IndicBERTv2` `1.084` / `1.377` and `MuRIL` `1.116` / `1.437`).
  - `classical_baselines.json` (Kaggle `v8`): All 5 classical baselines completed on all V5 splits (`calibrated_linear_svm`: `0.8332` Nat / `0.7619` genuine public multilingual F1 at `14.68 ms` CPU P95; `tfidf_word_char_lr`: `0.8413` Nat F1 at `9.13 ms` P95 vs. `production_heuristic_v3_1` `0.4010` Nat / `0.2121` `real_public`).
  - `model_ladder_neural.json` (Kaggle `v8`, `12/12` `COMPLETED` at `seed=42`, `12` `.pt` checkpoints saved): All `7` single-stream backbones (`char_cnn_script_only`, `distil_mbert_cls`, `mbert_cls`, `hing_roberta_cls`, `muril_cls`, `indicbert_v2_cls`, `xlmr_cls`) + all `5` proposed dual-stream variants (`dual_stream_gated_{indicbert_v2,xlmr,muril,hing_roberta}` + `dual_stream_concat_muril`). `hing_roberta_cls` leads `v5_natural_test` (`0.8680` F1) and `v5_unseen_org` (`0.8397` F1), while `dual_stream_gated_indicbert_v2` achieves the highest overall `v5_multilingual_test` (`0.7386` F1) and `critical_tier_recall` (`87.50%`), and `dual_stream_gated_muril` yields `+0.5894` to `+0.6093` Macro-F1 on Devanagari over TF-IDF/SVM ($p_{\text{adj}} \le 0.0387$).
  - `ablations_and_curves.json` (Kaggle `v9`, `25` `.pt` checkpoints saved): Complete `fusion` (`concat`, `gated`, `attention`, `residual`), `component` (`full`, `encoder_only`, `encoder_char`, `encoder_script`, `char_only`, `script_only`, `char_script_only`), `adaptation` (`frozen`, `lora_r8`, `lora_r16`, `class_balanced`, `hard_neg`, `dapt_lora`, `distil_full_ft_fp32`), `risk_head` (`with_risk_head` vs `without_risk_head`), `seq_len` (`64`, `128`, `256`, `512`), and `learning_curve` (`10pct` dynamic 2-fold CV through `100pct`).
  - `multiseed_runs.json` (`PARTIAL`, Kaggle `v8` + `v11`): **`3/5` seeds (`[42, 1337, 2026]`) completed on GPU** across all 6 finalists (`calibrated_linear_svm`, `char_cnn_script_only`, `muril_cls`, `hing_roberta_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril`).
  - `statistical_validation_report.json`: Generated over Stages 1–4 and `3/5` seeds (`McNemar`, `Holm-Bonferroni`, cluster bootstrap, error analysis, Q1–Q8) — explicitly showing **negative/nuanced evidence** where dual-stream fusion on MuRIL did not significantly beat `muril_cls` overall despite Devanagari gains. See [`REMOTE_GPU_MODEL_LADDER_FINAL_REPORT.md`](REMOTE_GPU_MODEL_LADDER_FINAL_REPORT.md) and [`FIVE_SEED_STATISTICAL_VALIDATION_REPORT.md`](FIVE_SEED_STATISTICAL_VALIDATION_REPORT.md).
- **Remaining Work (`PENDING` Kaggle GPU Quota Reset `2026-12-12T00:00:00Z` + External Dependencies):**
  - **Multi-seed Batch 2 (Seeds `[7, 99]`):** Kaggle free weekly GPU quota reached `22,737.18s / 21,600s` (`0s` remaining until `2026-12-12T00:00:00Z`). Once quota resets, resume and synthesize cleanly without overwriting `[42, 1337, 2026]`:
    ```bash
    python scripts/training/submit_kaggle_research_v5.py --stage multiseed --seed-subset 7,99 --resume-artifacts-dir experiments/artifacts/research_v5
    python -m nexus.statistical_postprocess --research-dir experiments/artifacts/research_v5
    python -m nexus generate-reports
    python -m nexus validate-results
    ```
  - **Model Promotion & External Evaluation:** Defined in [`docs/MODEL_PROMOTION_POLICY.md`](MODEL_PROMOTION_POLICY.md) (`policy_version = "v5.0.0"`). Completion of `5/5` seeds (`[7, 99]`) and independent human validation (`Human Eval V2`, currently `0/300`) remain strictly **`PENDING`** before production promotion or `docs/RESEARCH_PAPER.md` publication.
