# GAP-01 Reproducibility & Provenance Audit Report

**Audit Status:** **`20 / 20` Target Transformer Experiments Verified**  
**Consolidated Manifests:** [`experiments/experiment_matrix.json`](../experiments/experiment_matrix.json), [`experiments/seed_manifest.json`](../experiments/seed_manifest.json), [`experiments/experiment_index.json`](../experiments/experiment_index.json)

---

## 1. Shared Cryptographic & Methodological Invariants

- **Dataset V5 Lock:** [`data/v5/dataset_v5_manifest.json`](../data/v5/dataset_v5_manifest.json) (`SHA-256: 955436759b2b570689d0b2bb862c57210dbae53448fc9df9083ee8fe795d5d5c`, `11` verified splits, `leakage_free = true`, zero test overlap across seeds).
- **Training Configuration Lock:** [`configs/training/research_v5_remote_gpu.yaml`](../configs/training/research_v5_remote_gpu.yaml) (`SHA-256: 1e7ed678ae5ce6b6a440dd223fcc257df16c45dbeda0a2be8a543d3aa9dac5cc`, `max_len=128`, `max_bytes=512`, `max_chars=256`, `epochs=6`, `batch_size=16`, `lora_r=16`, `risk_loss_weight=0.20`).
- **Deterministic Seeding ([`src/utils/seeding.py`](../src/utils/seeding.py)):** Controls Python `random`, NumPy, PyTorch CPU & CUDA RNGs, `PYTHONHASHSEED`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.backends.cudnn.deterministic = True`, and `torch.use_deterministic_algorithms(True, warn_only=True)` for all seeds `[7, 42, 99, 1337, 2026]`.
- **Precision Parity:** All `20 / 20` transformer runs executed on Kaggle `Tesla T4` (`cuda:0`, `sm_75`) under `fp16_gradscaler` AMP without relaxing precision or hyperparameter schedules.

---

## 2. Complete `4 x 5` Checkpoint SHA-256 Registry (`experiments/artifacts/research_v5/checkpoints/`)

| Model Key | Seed 7 (`v12`–`v15`) | Seed 42 (`v8`) | Seed 99 (`v16`–`v19`) | Seed 1337 (`v11`) | Seed 2026 (`v11`) |
|---|---|---|---|---|---|
| `muril_cls` | `2930a501...60763f` | `ba01a483...0061f6` | `c3059063...c7a239` | `a5f63ad7...fb598` | `207f7aa2...d6df39` |
| `hing_roberta_cls` | `a879a803...9daeba` | `3b594a0a...22f4c1` | `9972a120...9aac5` | `2c06427d...ebf6fa` | `e82d06a9...60246b` |
| `dual_stream_gated_muril` | `9bef47f0...a015e1` | `40b5888c...0663fc` | `2acaf1b1...19017b` | `26d7cb44...752c4` | `bf17b6a0...e9f8` |
| `dual_stream_concat_muril` | `a6c22cd7...2b3e0b` | `d865638f...6b3ac` | `cfbaaec2...b4ff48` | `18af11a3...bfd29` | `2496ba3a...e04b` |

All `20` binary checkpoints on disk match their recorded SHA-256 digests in [`experiments/seed_manifest.json`](../experiments/seed_manifest.json) (`0` mismatches, `0` missing logs, `0` incomplete evaluation cohorts).

---

## 3. Scope Boundaries & Honest Statistical Interpretation

1. **Seed Variance vs. Test Sample Variance:** Student-$t$ intervals (`df = 4`, $n=5$ seeds) measure training-randomness variability across fixed V5 held-out splits, not five independent test sets; bootstrap/McNemar intervals on individual cohorts are preserved separately in [`experiments/artifacts/research_v5/statistical_validation_report.json`](../experiments/artifacts/research_v5/statistical_validation_report.json).
2. **Non-Finalist References:** `calibrated_linear_svm` (`n=4` deterministic runs `[7, 42, 1337, 2026]`, `std=0.0`) and `char_cnn_script_only` (`n=4` runs `[7, 42, 1337, 2026]`) are reported strictly outside the `20`-run transformer matrix.
3. **CPU Latency Measurements on `v12`–`v19` vs. `GAP-03`:** Each new Kaggle T4 job (`v12`–`v19`) recorded remote Kaggle CPU latency (with `P95 = 108.84–133.13 ms` for single-stream models and `157.61–173.91 ms` for PyTorch dual-stream models), while standardized production CPU remediation (`P95 = 92.794 ms` ONNX FP32 on `n=1,000` local tickets) is independently audited in `GAP-03`.
