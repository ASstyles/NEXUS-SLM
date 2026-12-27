# Inference Performance & G6 Optimization

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `python scripts/benchmark/run_ultimate_cpu_onnx_benchmark.py`
- **Primary Evidence:** `evidence/ultimate_completion/inference_benchmark_n200.json`

---

- **Fallback `HumanEscalationPolicy V3.1` (`n=1000`):** P50 `0.286` ms, **P95 `0.896` ms**, P99 `1.359` ms, throughput `2746.32` req/s.
- **`dual_stream_gated_muril` PyTorch fixed 512/256 (`n=50`):** P95 `131.88` ms.
- **`dual_stream_gated_muril` PyTorch dynamic-pack fix (`n=200`):** P95 `135.738` ms (parity max abs diff `0.000214`).
- **`muril` `encoder_only` ONNX FP32 (`n=200`):** P50 `25.827` ms, **P95 `69.979` ms**, P99 `91.4` ms, argmax agreement `1.0`, G6 pass=`True`.
