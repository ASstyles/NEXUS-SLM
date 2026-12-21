# NEXUS-SLM Phase 1: Model Architecture Audit Report

**Audit Date (UTC):** `2026-12-14`  
**Scope:** Static code & configuration inspection of `src/models/`, `src/inference/`, `src/training/`, and `nexus/research_runner.py` (no local training or large weight downloads).

---

## 1. Architecture Overview

NEXUS-SLM contains two distinct neural model families alongside deterministic rules and calibrated classical baselines:

1. **Primary Research Architecture (`ScriptAwareDualStreamClassifier` — `src/models/multilingual_dual_stream.py`):**
   - **Stream 1 (Contextual Encoder):** Pretrained multilingual encoder (`MuRIL`, `HingRoBERTa`, `IndicBERTv2`, `XLM-R`, `mBERT`, or `Distil-mBERT`) with attention-masked mean pooling projected to `proj_dim=256` via `ctx_proj` (`Linear -> LayerNorm -> GELU -> Dropout(0.2)`). Fine-tuned via LoRA (`r=16`/`r=8`) on attention/dense projections (`_attach_fp32_lora`) or full FT / frozen / DAPT+LoRA.
   - **Stream 2 (Morphological Character/Byte CNN+BiGRU):** Dual `CharMorphologyEncoder` instances (`char_stream` over UTF-8 bytes `vocab_size=258`, `max_bytes=512`; `unicode_char_stream` over Unicode codepoints `vocab_size=512`, `max_chars=256` with collision-free `[128..255]` Devanagari slots), using multi-scale 1D convolutions (`k in {3,4,5}`) + bidirectional GRU (`hidden=64`, `out=128`), masked max+mean pooling (`has_valid` zero-masking), and `LayerNorm -> GELU -> Dropout` projection to `proj_dim=256`.
   - **Stream 3 (Script & Triage Indicator Vector):** Fixed 16-dimensional lexical/script vector (`SCRIPT_FEATURE_NAMES`: Latin/Devanagari/other ratios, digit/punct/uppercase ratios, script-switch rate, Hinglish/negation/urgency/financial/abbrev densities, log lengths, multi-intent conjunction score) projected via `script_proj` (`16 -> 64 -> 256`).
   - **Fusion & Multi-Task Heads:** Selectable `concat`, `gated` (3-way softmax gate + `dominant` concat), `attention` (`MultiheadAttention`, 4 heads), or `residual` fusion feeding `cat_head` (`14` classes), `prio_head` (`4` classes), and `risk_head` (`1` binary logit), plus post-hoc temperature buffers (`temperature_cat`, `temperature_prio`) fitted via L-BFGS NLL minimization on `cal`.
2. **Legacy Generative SLM Pipeline (`src/models/loader.py`, `src/inference/engine.py::InferenceEngine`, `src/training/trainer.py::NexusTrainer`):**
   - Causal LM (`SmolLM-135M-Instruct` / `Qwen2.5-0.5B-Instruct`) with ChatML prompting (`PromptFormatter`) and strict JSON output validation (`OutputParser`). Superseded on V5 due to Devanagari subword fracturing and lower Macro-F1 (`0.4298` on V5 Natural).

---

## 2. Verified Code-Level Findings & Fixes Applied

| ID | File | Finding | Resolution Status |
|---|---|---|---|
| `ARCH-01` | `src/inference/engine.py` | **Training/Inference Sequence Window Mismatch:** `MultilingualTicketDataset` (`nexus/research_runner.py` & `configs/training/research_v5_remote_gpu.yaml`) trains/evaluates with `max_len=128, max_bytes=512, max_chars=256`. `ClassifierInferenceEngine.predict` previously hardcoded `max_bytes=max(64, max_len*2)` (`256`) and `max_chars=max_len` (`128`), silently halving morphological context at serving time. | **FIXED & TESTED** (`ClassifierInferenceEngine` now stores `max_bytes` / `max_chars` defaulting to `max(512, max_len*4)` / `max(256, max_len*2)` and loads them from `classifier_config.json`; `research_runner.py` saves `max_bytes=512`, `max_chars=256` into `.pt` checkpoints). |
| `ARCH-02` | `src/models/calibration.py` | **Non-Finite Guard & ECE Denominator Bug:** `calibrate_probability` propagated `NaN`/`Inf` into `math.log`, and `CalibrationEvaluator.compute_ece` divided `ece`/`brier` by `len(confidences)` even when `None` entries were skipped. | **FIXED & TESTED** (Added `math.isfinite` + `None` filtering and denominator over valid finite samples). |
| `ARCH-03` | `src/models/loader.py` | **OS-Specific Local Path Check & Missing `trust_remote_code`:** `load_tokenizer` checked `"\\" in str(model_name_or_path)`, failing to reject missing forward-slash local paths (`./models/missing`, `experiments/missing`) before querying HF Hub; `ORTModelForCausalLM.from_pretrained` omitted `trust_remote_code`. | **FIXED & TESTED** (POSIX/Windows-safe local path detection + `trust_remote_code` propagation). |
| `ARCH-04` | `src/training/trainer.py` | **Hardcoded Legacy V1 Dataset Paths & Unused Config Fields:** `NexusTrainer.train` hardcoded `data/train/train.jsonl` and `data/validation/validation.jsonl`, ignored `dataloader_num_workers`, and hardcoded `bnb_4bit_compute_dtype=torch.float16` even on BF16 GPUs. | **FIXED & TESTED** (Config-driven `dataset.train_path`/`val_path` with backward-compatible defaults, `dataloader_num_workers`, and BF16 parity). |

---

## 3. Verified Non-Defects & Documented Architectural Limitations

- **Empty-Mask Handling (`CharMorphologyEncoder`):** Verified `has_valid` clamping avoids `-1e4` `LayerNorm` NaN spikes and preserves finite gradients (`test_char_morphology_encoder_empty_mask_zeroes_cleanly`).
- **Devanagari Matra & Unicode Encoding (`encode_unicode_chars_batch`):** Dedicated `[128..255]` slots prevent 3-byte UTF-8 collision/truncation asymmetry; `cp=0` maps to `256` (safe from `PAD=0`).
- **Unsupported Capabilities (Explicit Scope):** NEXUS-SLM models do **not** have a trained **sentiment** head or generative **response drafting** head (`category`, `priority`, `risk`/`requires_human` only; `language` uses deterministic `detect_language` rules).
- **Remaining Architectural Limitation:** `ClassifierInferenceEngine.from_checkpoint` expects exported `classifier_config.json` + `classifier_checkpoint.pt` (`model_state_dict`), whereas `nexus/research_runner.py` saves compact `trainable_state_dict` `.pt` artifacts (requiring an explicit export/merge step for direct API serving of LoRA checkpoints).
- **Deferred Causal Trainer Prompt-Masking (`NexusTrainer`):** `NexusTrainer` uses `DataCollatorForLanguageModeling(mlm=False)` without assistant-only `-100` prompt masking; because generative QLoRA is legacy/superseded (`0.4298` Nat F1 vs `0.8680` encoder LoRA), it was left untouched beyond config path fixes.
