# Model Artifact Reproducibility & Real Neural Verification

**Verification Date:** 2026-11-25  
**Canonical Tool:** `python -m nexus fetch-models` ([`nexus/models_fetch.py`](../nexus/models_fetch.py))  
**Artifact Manifest:** [`models/artifact_manifest.json`](../models/artifact_manifest.json)

---

## 1. Repository Weight Audit (Why Raw Weights Are Not In Git)

Git object inspection confirmed that `0` large weight binaries (`.gguf`, `.onnx`, `.safetensors`, `.bin`, `.pt`) are committed into git history. Storing `~2.5 GB` of binary model checkpoints directly in Git destroys clone performance and mixes source versioning with model distribution.

### Clean Separation of Responsibilities
- **Tracked in Git:** Compact model manifests (`models/artifact_manifest.json`), registry metadata (`models/registry.json`), clean JSON configs (`adapter_config.json`, `config.json`), and a **single** canonical copy of the Qwen2.5-0.5B tokenizer (`models/qwen25_05b_lora_seed42/{tokenizer.json, vocab.json, merges.txt, tokenizer_config.json}`).
- **Excluded from Git (`.gitignore`):** Large checkpoints (`*.gguf`, `*.onnx`, `*.safetensors`, `*.bin`, `*.pt`, `*.zip`, `experiments/artifacts/training_runs/`, `experiments/artifacts/v2_models/`).
- **Removed Duplicate Tokenizers:** Removed `9` redundant copies of `tokenizer.json` (`11.42 MB` each), `vocab.json`, and `merges.txt` from `models/qwen25_05b_lora_seed42_{gguf_q4_k_m,gguf_q8_0,int8}/`; `src/models/loader.py` and `api/main.py` fall back cleanly to canonical `models/qwen25_05b_lora_seed42/` (or the cached Hugging Face `Qwen/Qwen2.5-0.5B-Instruct` snapshot).

---

## 2. Checksum-Verified Artifact Inventory (`python -m nexus fetch-models`)

All 8 local weight artifacts and the public Hugging Face base snapshot verified identically on 2026-11-25:

| Artifact Key | Path | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| `hf_base_snapshot` (`Qwen/Qwen2.5-0.5B-Instruct`) | Local HF Hub cache (`model.safetensors`) | — | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| `qwen25_05b_lora_seed42` | `models/qwen25_05b_lora_seed42/adapter_model.safetensors` | 35,237,104 | `8a30ceafc32c2180d7414a7bdaa5199162921f4960ecd7eef34eed3a49f91a0a` |
| `qwen25_05b_clean_v2_lora` | `experiments/artifacts/training_runs/qwen25_05b_clean_v2_lora_run_20261030_190017/adapter/adapter_model.safetensors` | 35,237,104 | `9b677b8d488ccd402505ccd7293074aa16104236eecf8b370e5fde15ac4161d2` |
| `qwen25_05b_seed42_f16_gguf` | `models/qwen25_05b_lora_seed42_gguf/qwen25_05b_lora_seed42_f16.gguf` | 994,156,448 | `03babe1c2645dc13faa7c8a1db97853d41b435274edcc678bbc70054a3499caf` |
| `qwen25_05b_seed42_q8_0_gguf` | `models/qwen25_05b_lora_seed42_gguf_q8_0/qwen25_05b_lora_seed42_q8_0.gguf` | 531,067,808 | `b0c891dca80498f95e97d37ace60b574860fbfc3100574aeb76bae524e79f6d8` |
| `qwen25_05b_seed42_q4_k_m_gguf` | `models/qwen25_05b_lora_seed42_gguf_q4_k_m/qwen25_05b_lora_seed42_q4_k_m.gguf` | 397,807,520 | `69a7c3d640566738cbeaafa2400ebc5d9e19d5d3034e045369bb018e86a0a22d` |
| `qwen25_05b_seed42_onnx_int8` | `models/qwen25_05b_lora_seed42_int8/model_quantized.onnx` | 496,023,750 | `d38a4d687101c2529da7ad38a00d9fdfc69d113902ec6609e92877cfef61080f` |
| `nexus_v2_hybrid_multitask_head` | `experiments/artifacts/v2_models/nexus_v2_hybrid_multitask_head.pt` | 5,601,365 | `29156d3904293c0fa60819144cd4fa87b8bed4093135fd24cea989772ba680b6` |
| `nexus_v2_lexical_featurizer` | `experiments/artifacts/v2_models/nexus_v2_lexical_featurizer.joblib` | 62,095,489 | `4f1531e10c13cd8e2c28b88260b694648c4d6e26a33c3a220eebb2d3ad5bdbde` |

*Remote distribution note:* External Release / Hugging Face Hub mirror URLs for Clean V2 LoRA and Hybrid V2 weights are recorded in `models/artifact_manifest.json` (`PENDING_EXTERNAL_UPLOAD`); automatic local verification + corrupted-download atomic rejection (`download_and_verify_url`) is implemented and tested in `tests/`.

---

## 3. Real Non-Fallback Neural Smoke Inference Execution (`python -m nexus fetch-models`)

Sample prompt: `"Mera payment kat gaya but order confirm nahi hua."`

1. **Qwen2.5-0.5B-Instruct (Clean Hugging Face Base) + Clean V2 LoRA Adapter (No Mocks, No Fallback):**
   - **Status:** `PASS`
   - **Predicted Output:** `category=payment_failure`, `priority=high`, `language=hinglish`, `is_valid_json=true`, `latency_ms=3661.87`
2. **Hybrid Neural V2 Head + Frozen Qwen2.5-0.5B Backbone + Lexical Featurizer:**
   - **Status:** `PASS`
   - **Predicted Output:** `category=payment_failure`, `priority=critical`, `language=hinglish`

*CI Note:* In headless CI runners without multi-hundred-MB weight caches, tests still execute genuine tiny PyTorch neural network forward passes via `NexusMultitaskNeuralHead` and test corrupted-checksum download rejection explicitly without falling back silently to `heuristic_fallback`.
