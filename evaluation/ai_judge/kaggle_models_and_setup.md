# NEXUS-SLM GAP-02A: Kaggle Open-Weight Model Selection, Licenses & Setup Guide

**Track ID:** `GAP-02A — AUTOMATED MULTI-JUDGE AI EVALUATION (KAGGLE OPEN-WEIGHT BACKEND)`  
**Human Evaluation Track (`GAP-02`):** `NOT_COMPLETED (0 / 300)` — AI judges never replace human reviewers.  
**Primary Candidate Governance State:** `hing_roberta_cls` remains **`EXPERIMENTAL_NOT_PROMOTED`** (original promotion gates `G1–G8` unchanged).  
**Attribution Notice:** **Built with glm-4** (Judge C uses `zai-org/glm-4-9b-chat-hf` under `glm-4-9b-license`).

---

## 1. Approved Three Open-Weight Evaluator Models (Distinct Families)

All three models are official Hugging Face repositories verified ungated (`gated: false`), pinned to exact verified commit SHAs, natively supported in `transformers==4.57.6` with `trust_remote_code=false` (`auto_map: False`), and configured for sequential 4-bit NF4 (`bitsandbytes`) inference with `torch.float16` compute dtype on Kaggle Tesla T4 / T4x2 (`sm_75`).

| Judge ID | Hugging Face Model ID | Pinned Revision SHA | Model Family | Native `transformers==4.57.6` Classes | License | Gated? | Multilingual & Hindi/Hinglish |
|---|---|---|---|---|---|---|---|
| `judge_a` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `qwen25` | `Qwen2Config` / `Qwen2ForCausalLM` / `Qwen2TokenizerFast` | **Apache-2.0** | No | 29+ languages explicitly including **Hindi** (`arXiv:2412.15115`); verified 9/9 valid JSON on Kaggle T4 v3 & v4. |
| `judge_b` | `arcee-ai/AFM-4.5B` | `e84d19711eca5817c1608cb344d931bf05c966dd` | `arcee` | `ArceeConfig` / `ArceeForCausalLM` / `PreTrainedTokenizerFast` | **Apache-2.0** | No | SFT + RL instruct model trained by Arcee.ai across 8T tokens with explicitly documented **Hindi** (`hi`) & **English** (`en`); empirical Hinglish & T4 FP16 test in v5. |
| `judge_c` | `zai-org/glm-4-9b-chat-hf` | `8599336fc6c125203efb2360bfaf4c80eef1d1bf` | `glm` | `GlmConfig` / `GlmForCausalLM` / `PreTrainedTokenizerFast` | **`glm-4-9b-license`** | No | 26 languages with documented Hindi evaluation (`XStoryCloze`); verified 9/9 valid JSON on Kaggle T4 v3 & v4. |

### Previously Audited & Replaced Candidates
- `tiiuae/Falcon-H1-7B-Instruct` (`41e72f27effbab80cd45b6e884688452253a3686`): Failed live Kaggle T4 v4 qualification (`0/9` completed): without CUDA `mamba_ssm`/`causal_conv1d` wheels on Kaggle, naive PyTorch Mamba-2 `torch_forward` hit `CUDA out of memory` (`11.03 GiB` allocated / `12.77 GiB` reserved + `3.00 GiB` requested on `14.56 GiB` T4).
- `swiss-ai/Apertus-8B-Instruct-2509` (`b946d40447b2b597999b9c86d44bee0b452c919f`): Failed live Kaggle T4 v3 qualification (`0/9` valid JSON) because `XIELUActivation` (`hidden_act: "xielu"`) overflowed to `NaN` under T4 `float16` compute and `"use_cache": false` caused `~72.8s/sample` latency.
- `meta-llama/Llama-3.1-8B-Instruct` (`0e9e39f249a16976918f6564b8830bc894c89659`): Gated repository (`401 GatedRepoError` on HF Hub; Kaggle Meta license consent / `HF_TOKEN` not available in authenticated CLI runtime).
- `CohereLabs/aya-expanse-8b` (`5062468bf9bc0c6035fd64e06274333ec127d980`): Gated (`401`/`403`) and custom `CC-BY-NC-4.0` non-commercial license.
- `mistralai/Mistral-Nemo-Instruct-2407` (`04d8a90549d23fc6bd7f642064003592df51e9b3`): `Apache-2.0` and ungated, but published language list (`en, fr, de, es, it, pt, ru, zh, ja`) does not establish Hindi suitability.
- `microsoft/Phi-4-mini-instruct`: Excluded because Hindi is absent from its 23 officially listed languages AND its 4-key `rope_scaling` fails `Phi3Config._rope_scaling_validation()` in `transformers==4.57.6` when `trust_remote_code=false`.
- `zai-org/GLM-4-9B-0414`: Excluded because its official metadata specifies `zh`/`en` only, lacking documented Hindi coverage.
- `eulogik/Bharat-Tiny-LLM`: Derived from `Qwen2.5`, violating the distinct-family independence constraint alongside Judge A.

---

## 2. License Compliance & Attribution Requirements

1. **`Qwen/Qwen2.5-7B-Instruct` (`Apache-2.0`):** Permissive open-source license allowing academic research, modification, and commercial use with standard Apache-2.0 copyright/license notice retention.
2. **`arcee-ai/AFM-4.5B` (`Apache-2.0`):** Permissive open-source license allowing academic research, modification, and commercial use with standard Apache-2.0 notice retention.
3. **`zai-org/glm-4-9b-chat-hf` (`glm-4-9b-license`):**
   - **Academic Research:** Free to use for academic and non-commercial research.
   - **Commercial Use Restriction:** Commercial deployment is free only after completing Zhipu AI's commercial registration form and adhering to license rules.
   - **Required Attribution:** Any distributed materials, UI, documentation, or reports using this model must prominently display **`Built with glm-4`**.
   - **Derivative Model Naming:** Any derivative AI model trained/fine-tuned from GLM-4 materials must prefix its name with **`glm-4`** (not applicable here since NEXUS-SLM only runs zero-shot inference).
   - **Prohibited Uses:** Strictly prohibited for military, illegal, or national-security/public-interest-harming uses.

---

## 3. Kaggle Hardware & Precision Policy

- **Target Accelerator:** Kaggle **GPU T4 x2** (`2 × 16 GB VRAM`, `sm_75`) or single **T4** (`16 GB VRAM`).
- **Precision Policy:** Tesla T4 (`sm_75`) lacks native `bfloat16` tensor cores (`sm_80+`). All three judges are explicitly configured with `torch_dtype: float16` and `quantization: 4bit_nf4` (`bnb_4bit_compute_dtype=torch.float16`).
- **Sequential Model Loading & Telemetry:** Exactly **one** judge model is loaded onto GPU at a time (`open_session()` -> evaluate -> `close_session()` + `gc.collect()` + `torch.cuda.empty_cache()`), recording per-GPU VRAM (`cuda:0`, `cuda:1`), `hf_device_map`, load time, inference latency, and post-unload memory release.
- **Note on Local Verification:** Empirical Kaggle GPU measurements (peak VRAM, load time, inference latency, and live synthetic JSON accuracy) cannot be measured on a CPU-only local host and must be captured by running `--synthetic-qualification` on Kaggle T4/T4x2 before the 20-sample pilot.

---

## 4. Synthetic Qualification & Two-Stage Pilot Plan

### Step 0 — Kaggle Synthetic Multilingual Qualification (Run First on Kaggle T4/T4x2)
Run only the 9 synthetic EN/HI/HG fixtures (never accesses `evaluation/annotation_dataset_template.csv`):
```bash
python evaluation/ai_judge/cli.py \
  --config evaluation/ai_judge/judge_config.kaggle.yaml \
  --output-dir /kaggle/working/gap02a_synthetic_qual \
  --synthetic-qualification
```

### Stage 1 — 20-Sample Stratified Pilot (Only After Qualification & External Processing Sign-Off)
```bash
export NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=true
python evaluation/ai_judge/cli.py \
  --config evaluation/ai_judge/judge_config.kaggle.yaml \
  --output-dir /kaggle/working/gap02a_pilot_out \
  --expected-dataset-sha256 7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc \
  --pilot
```

### Stage 2 — Full 300-Sample Run (Only After Pilot Quality, Agreement & VRAM Review)
Unlock explicitly with `--allow-full` (resumable via `judge_predictions.jsonl` checkpoints).
