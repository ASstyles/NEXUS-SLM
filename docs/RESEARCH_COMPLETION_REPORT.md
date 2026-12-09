# NEXUS-SLM — Research Completion Report

> **[HISTORICAL / SUPERSEDED — PRE-GPU RECOVERY]** Superseded by completed Kaggle T4 Stages 1–4 and partial multi-seed execution (`3/5` seeds). Preserved strictly for historical lineage. For authoritative research results and ablations, see [`RESEARCH_CONTRIBUTION_AND_ABLATION_FINAL_REPORT.md`](RESEARCH_CONTRIBUTION_AND_ABLATION_FINAL_REPORT.md) and [`REMOTE_GPU_MODEL_LADDER_FINAL_REPORT.md`](REMOTE_GPU_MODEL_LADDER_FINAL_REPORT.md).

> **Research Status:** **`PARTIAL / REMOTE_GPU_QUEUED_PRESERVED`** (`9` completed models in canonical repo artifacts + full remote pipeline fixed & submitted; full 4-backbone Dual-Stream ladder, ablations, and 5-seed `[42, 1337, 2026, 7, 99]` suite remain **`QUEUED` / preserved untouched on Kaggle**).  
> **Strict Honesty Policy:** Zero uncompleted GPU runs are fabricated or extrapolated. Partial diagnostics from crashed `2026-12-05` Kaggle logs are kept strictly outside canonical repo artifacts and cited solely as engineering root-cause evidence.

---

## 1. Central Research Question

> *"Can script-aware character morphology and script-feature fusion improve multilingual customer-support ticket classification, calibration, and selective escalation over strong classical and pretrained multilingual baselines?"*

### Current Empirical Answer (On Verified Canonical Disk Artifacts)
- **Hypotheses Currently Proven (`VERIFIED_BY_ARTIFACT`):**
  1. **Character morphology helps significantly even in linear baselines:** Adding character n-grams (`tfidf_word_char_lr`: `0.8413` Nat F1, `0.6310` ML F1, `real_public = 0.7353`) over word-only TF-IDF (`tfidf_word_lr`: `0.8126` Nat F1, `0.5524` ML F1, `real_public = 0.6099`) improves both natural (`+0.0287` Macro-F1, exact McNemar $p = 0.0045$, Holm-Bonferroni significant) and multilingual performance (`tfidf_char_lr`: `+0.0898` ML Macro-F1).
  2. **Public V5 out-of-distribution generalization exposes heuristic & template-trained LLM collapse:** `Production Heuristic V3.1` drops from `94.67%` on `v3/test` to `0.4010` Macro-F1 on `v5_natural_test` and `0.2121` on genuine `real_public` multilingual rows. Likewise, `qwen25_05b_hybrid_v2` scores `0.7397` on curated stress rows yet collapses to **`0.2926`** on `real_public` multilingual rows and **`0.4298`** on `v5_natural_test` (`ECE = 0.3437`).
  3. **Simple single-stream `mbert_cls` (`seed=42`) improves calibration, NOT category F1 over calibrated linear baselines:** On `v5_natural_test` (`N=750`), `mbert_cls` (`0.8486` F1, `521.87 ms` CPU P95) does **not** achieve statistically significant improvement over `calibrated_linear_svm` (`0.8332` F1, `10.10 ms` P95, $p = 0.3620$) or `tfidf_word_char_lr` (`0.8413` F1, `7.79 ms` P95, $p = 0.7376$), and trails `tfidf_char_lr` on `v5_multilingual_test` (`0.5495` vs `0.6423`, `real_public`: `0.5339` vs `0.7042`). However, `mbert_cls` cuts calibration error by `5x` (`ECE = 0.0278` vs `0.1423`, `AURC = 0.0358` vs `0.0425`).
- **Hypotheses Remaining Open / Blocked on Remote GPU Queue (`NOT_RUN` / `BLOCKED`):**
  - Whether Indic-pretrained encoders (`IndicBERTv2`, `HingRoBERTa`, fixed-tokenizer `MuRIL`, `XLM-R`) and `ScriptAwareDualStreamClassifier` (comparing `concat` vs `gated` vs `attention` vs `residual` plus `char_only`, `script_only`, `char_script_only`, `encoder_char`, `encoder_script`) deliver statistically significant 5-seed gains over `tfidf_char_lr` / `calibrated_linear_svm` on genuine public multilingual and adversarial cross-script data.

---

## 2. Canonical Model Ladder Coverage Inventory (`experiments/artifacts/research_v5/`)

| Group | Model ID | Execution State | Key Verified Nat / ML (Real73 / Curated117) F1 |
|---|---|---|---|
| **Classical / Heuristic** | `production_heuristic_v3_1` | `COMPLETED` | `0.4010` / `0.4554` (`0.2121` / `0.5039`) |
| **Classical** | `tfidf_word_lr` | `COMPLETED` | `0.8126` / `0.5524` (`0.6099` / `0.4729`) |
| **Classical** | `tfidf_char_lr` | `COMPLETED` | `0.8243` / `0.6423` (`0.7042` / `0.5639`) |
| **Classical** | `tfidf_word_char_lr` | `COMPLETED` | `0.8413` / `0.6310` (`0.7353` / `0.5762`) |
| **Classical** | `calibrated_linear_svm` | `COMPLETED` | `0.8332` / `0.6023` (`0.7619` / `0.5266`) |
| **Legacy LLM Hybrid** | `qwen25_05b_hybrid_v2` | `COMPLETED` | `0.4298` / `0.6024` (`0.2926` / `0.7397`) |
| **Neural (CPU `seed=42`)** | `char_cnn_script_only` | `COMPLETED` (1 seed) | `0.6912` / `0.4329` (`0.5626` / `0.3364`) |
| **Neural (CPU `seed=42`)** | `distil_mbert_cls` | `COMPLETED` (1 seed) | `0.8133` / `0.4934` (`0.4694` / `0.4584`) |
| **Neural (CPU `seed=42`)** | `mbert_cls` | `COMPLETED` (1 seed) | `0.8486` / `0.5495` (`0.5339` / `0.4991`) |
| **Neural GPU Baselines** | `xlmr_cls`, `muril_cls`, `indicbert_v2_cls`, `hing_roberta_cls` | `QUEUED / PRESERVED` (Kaggle) | — |
| **Proposed Dual-Stream** | `ScriptAwareDualStreamClassifier` (`gated`, `concat`, 4 backbones) | `QUEUED / PRESERVED` (Kaggle) | — |
| **Ablations & 5-Seed** | Fusion / Component (`full`..`script_only`) / 5-Seed `[42,1337,2026,7,99]` | `QUEUED / PRESERVED` (Kaggle) | — |

---

## 3. Research Pipeline Engineering Fixes Implemented & Tested

While investigating the pre-existing `KernelWorkerStatus.ERROR` Kaggle runs (`2026-12-05`) and running a `muril_probe` (`2026-12-07`), we identified and fixed four major experimental bugs in [`nexus/research_runner.py`](../nexus/research_runner.py), [`src/models/multilingual_dual_stream.py`](../src/models/multilingual_dual_stream.py), and [`scripts/training/submit_kaggle_research_v5.py`](../scripts/training/submit_kaggle_research_v5.py):

1. **Kaggle `transformers==5.20.2` MuRIL Tokenizer Collapse (`vocab_size=5`):**
   - Inspecting remote `tokenizer_study.json` and `muril_probe` revealed `AutoTokenizer.from_pretrained("google/muril-base-cased")` on `transformers==5.20.2` returned `vocab_size = 5` (mapping every word in every language to `[UNK]`, freezing loss at `3.566` and `val_cat = 0.0210` in both FP16 and FP32).
   - Verified locally (`transformers==4.57.6`) that MuRIL returns `vocab_size = 197,285`. Added `_load_validated_tokenizer()` (auto slow fallback + `vocab_size < 1000` runtime failure guard) and pre-flight container downgrade to `transformers==4.57.6` in `submit_kaggle_research_v5.py` (tested via `test_validated_tokenizer_guards_against_degenerate_vocab`).
2. **Stage 4 10% Learning-Curve Crash (`CalibratedClassifierCV`):**
   - Both prior Kaggle runs crashed at `frac = 0.10` with `ValueError: Requesting 3-fold cross-validation but provided less than 3 examples for at least one class`.
   - Fixed via dynamic `cv = min(3, min_class_count)` with `LogisticRegression` fallback when `min_class_count < 2` (tested via `test_calibrated_linear_svm_small_class_fallback`).
3. **Emulated BF16 on Turing `Tesla T4` (`sm_75`):**
   - Gated `use_bf16` strictly to Ampere+ (`compute capability >= 8.0`), routing Tesla T4 (`sm_75`) to native Tensor Core `fp16_gradscaler` with automatic epoch-1 non-finite/overflow `fp32` retry and per-epoch loss/F1 telemetry.
4. **Full Ablation & Fair 5-Seed Harness Completion:**
   - Added isolated **`char_only`** (morphology stream without script features) and **`script_only`** (16 script features without char/encoder) modes to `ScriptAwareDualStreamClassifier` (`test_dual_stream_all_fusions_and_ablations_forward`).
   - Increased `--max-dual-backbones` default from `3` to `4` (guaranteeing `hing_roberta`), added equal-budget 6-epoch `dual_stream_concat_{best}` alongside `dual_stream_gated_{best}`, and configured 5-seed `[42, 1337, 2026, 7, 99]` over `calibrated_linear_svm`, `char_cnn_script_only`, `{best}_cls`, runner-up encoder (`hing_roberta_cls`), `dual_stream_gated_{best}`, and `dual_stream_concat_{best}`.

---

## 4. Remote GPU Blocker Disclosure & Recovery Action

- **Submitted Jobs Preserved in Queue on Kaggle (`aviralsangal12` — Never Cancelled):**
  - `aviralsangal12/nexus-slm-research-v5-remote-gpu` (v4, `NvidiaTeslaT4`, `--stage all --max-dual-backbones 4`): `KernelWorkerStatus.QUEUED` (`> 10` hours elapsed without container allocation; preserved active).
  - `aviralsangal12/nexus-slm-v5-gpu-p100` (v2, `--machine-shape none` auto GPU, `--stage all --max-dual-backbones 4`): `KernelWorkerStatus.QUEUED` (preserved active).
- Once either Kaggle job transitions to `COMPLETE`, execute:
  ```bash
  python scripts/training/submit_kaggle_research_v5.py --kernel-slug <completed-slug> --retrieve-only
  python -m nexus.statistical_postprocess --research-dir experiments/artifacts/research_v5
  python -m nexus generate-reports
  python -m nexus validate-results
  ```
