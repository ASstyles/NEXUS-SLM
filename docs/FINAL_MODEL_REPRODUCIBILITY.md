# Final Model Artifact Reproducibility Report (Workstream 9)

> **Status:** Complete | **Manifest:** [`models/artifact_manifest.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/models/artifact_manifest.json) | **Verification CLI:** `python -m nexus fetch-models` (`nexus/models_fetch.py`)

---

## 1. Cryptographic Inventory & Verification Output

Running `.venv\Scripts\python.exe -m nexus fetch-models` verified all `8` heavyweight neural and lexical artifacts locally (`all_present_verified: true`, `missing_artifacts: []`, `corrupted_artifacts: []`) plus the cached Hugging Face foundation model (`Qwen/Qwen2.5-0.5B-Instruct`, `hf_base_cached: true`, `hf_base_verified: true`):

| Manifest Key | Artifact Path | Exact Size (Bytes) | Verified SHA-256 Digest |
|---|---|---:|---|
| `qwen25_05b_lora_seed42` | `models/qwen25_05b_lora_seed42/adapter_model.safetensors` | 35,237,104 | `8a30ceafc32c2180d7414a7bdaa5199162921f4960ecd7eef34eed3a49f91a0a` |
| `qwen25_05b_clean_v2_lora` | `experiments/artifacts/training_runs/qwen25_05b_clean_v2_lora_run_20261030_190017/adapter/adapter_model.safetensors` | 35,237,104 | `9b677b8d488ccd402505ccd7293074aa16104236eecf8b370e5fde15ac4161d2` |
| `qwen25_05b_seed42_f16_gguf` | `models/qwen25_05b_lora_seed42_gguf/qwen25_05b_lora_seed42_f16.gguf` | 994,156,448 | `03babe1c2645dc13faa7c8a1db97853d41b435274edcc678bbc70054a3499caf` |
| `qwen25_05b_seed42_q8_0_gguf` | `models/qwen25_05b_lora_seed42_gguf_q8_0/qwen25_05b_lora_seed42_q8_0.gguf` | 531,067,808 | `b0c891dca80498f95e97d37ace60b574860fbfc3100574aeb76bae524e79f6d8` |
| `qwen25_05b_seed42_q4_k_m_gguf` | `models/qwen25_05b_lora_seed42_gguf_q4_k_m/qwen25_05b_lora_seed42_q4_k_m.gguf` | 397,807,520 | `69a7c3d640566738cbeaafa2400ebc5d9e19d5d3034e045369bb018e86a0a22d` |
| `qwen25_05b_seed42_onnx_int8` | `models/qwen25_05b_lora_seed42_int8/model_quantized.onnx` | 496,023,750 | `d38a4d687101c2529da7ad38a00d9fdfc69d113902ec6609e92877cfef61080f` |
| `nexus_v2_hybrid_multitask_head` | `experiments/artifacts/v2_models/nexus_v2_hybrid_multitask_head.pt` | 5,601,365 | `29156d3904293c0fa60819144cd4fa87b8bed4093135fd24cea989772ba680b6` |
| `nexus_v2_lexical_featurizer` | `experiments/artifacts/v2_models/nexus_v2_lexical_featurizer.joblib` | 62,095,489 | `4f1531e10c13cd8e2c28b88260b694648c4d6e26a33c3a220eebb2d3ad5bdbde` |

---

## 2. Live Real Neural Inference Smoke Verification

Executed directly via `python -m nexus fetch-models` (`run_real_neural_smoke_test`) on `"Mera payment kat gaya but order confirm nahi hua."`:
- **Qwen2.5-0.5B + Clean V2 LoRA (CPU real forward pass):** `status=PASS`, `category="payment_failure"`, `priority="high"`, `language="hinglish"`, `is_valid_json=true`, `latency_ms=3778.98 ms`.
- **Hybrid V2 Multitask Head + Frozen Qwen (real encoder + MLP + ordinal head):** `status=PASS`, `category="payment_failure"`, `priority="critical"`, `language="hinglish"`.

---

## 3. Elimination of Silent Mock Fallbacks in Model Tests

Previously, tests in [`tests/test_qwen_gguf_candidate.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/tests/test_qwen_gguf_candidate.py) and [`tests/test_qwen_quantized_candidate.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/tests/test_qwen_quantized_candidate.py) fell back silently to `MockLlamaModel` and `MockORTModel` whenever real `.gguf` / `.onnx` artifacts were absent on CI runners. Under Workstream 9 remediation:
- **Real Weight Loading Tests:** Now call `pytest.skip(...)` explicitly if heavy `.gguf` (`379.4 MB` Q4_K_M / `506.5 MB` Q8_0) or `.onnx` (`473.0 MB` INT8) binaries are omitted in CI environments — **never substituting fake mocked predictions for model-quality assertions**.
- **Contract-Only Plumbing Tests:** Explicitly named `*_plumbing_contract_mock_only` so mocked prompt/schema interface checks can never be mistaken for real inference benchmarks.
- **Registry Manifest Sync:** Updated `models/artifact_manifest.json` runtime metadata note to `heuristic_fallback_v3 (hardened_policy_v3_1)` and removed stray test entry `test-nexus-v0.9` from [`models/registry.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/models/registry.json).
