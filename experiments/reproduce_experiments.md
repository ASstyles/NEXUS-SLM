# NEXUS-SLM Five-Seed Experiment Reproduction Guide

This guide documents how to independently verify the completed V5 experiments (`[42, 1337, 2026]`) locally on CPU and how to execute each missing cloud GPU experiment (`[7, 99]`) sequentially, one `(model, seed)` job at a time.

---

## 1. Local Verification of Existing Evidence (No Training / CPU-Safe)

```bash
# 1. Verify V5 dataset SHA-256 locks and remote config plan
python scripts/training/run_remote_research_v5.py --validate-only

# 2. Recompile 5-seed results, matrix, manifest, CSV, and markdown report from saved artifacts
python scripts/experiments/compile_five_seed_report.py

# 3. Verify classical baselines deterministically from scratch (EXACT_MATCH)
python -m nexus reproduce --suite v5 --model calibrated_linear_svm --verify
python -m nexus reproduce --suite v5 --model tfidf_word_char_lr --verify
```

---

## 2. Sequential Cloud GPU Execution Queue (Seeds `7` and `99`)

**Strict Rules:**
- **Never train transformers on the local laptop.**
- **Run strictly ONE `(model_key, seed)` job at a time.**
- **Target hardware:** `>= 15 GB VRAM` CUDA GPU (e.g., Kaggle `NvidiaTeslaT4` `sm_75`, Google Colab T4/L4/A100, or Hugging Face Jobs).
- **Precision policy (`--precision-mode auto`):** Automatically selects `bf16` only on Ampere+ (`compute_major >= 8` with `torch.cuda.is_bf16_supported()`), `fp16_gradscaler` on Turing/Volta (`sm_75` T4), and `fp32` fallback if overflow or CPU. Never assume T4 supports native `bf16`.

### Sequential Queue (8 Remaining Transformer Runs)

| Order | `model_key` | `seed` | Status | Command / Notebook Parameters |
|---:|---|---:|---|---|
| 1 | `muril_cls` | `7` | `BLOCKED_EXTERNAL_COMPUTE` | `--stage multiseed --best-backbone muril --model-subset muril_cls --seed-subset 7 --precision-mode auto` |
| 2 | `hing_roberta_cls` | `7` | `BLOCKED_EXTERNAL_COMPUTE` | `--stage multiseed --best-backbone muril --model-subset hing_roberta_cls --seed-subset 7 --precision-mode auto` |
| 3 | `dual_stream_gated_muril` | `7` | `BLOCKED_EXTERNAL_COMPUTE` | `--stage multiseed --best-backbone muril --model-subset dual_stream_gated_muril --seed-subset 7 --precision-mode auto` |
| 4 | `dual_stream_concat_muril` | `7` | `BLOCKED_EXTERNAL_COMPUTE` | `--stage multiseed --best-backbone muril --model-subset dual_stream_concat_muril --seed-subset 7 --precision-mode auto` |
| 5 | `muril_cls` | `99` | `BLOCKED_EXTERNAL_COMPUTE` | `--stage multiseed --best-backbone muril --model-subset muril_cls --seed-subset 99 --precision-mode auto` |
| 6 | `hing_roberta_cls` | `99` | `BLOCKED_EXTERNAL_COMPUTE` | `--stage multiseed --best-backbone muril --model-subset hing_roberta_cls --seed-subset 99 --precision-mode auto` |
| 7 | `dual_stream_gated_muril` | `99` | `BLOCKED_EXTERNAL_COMPUTE` | `--stage multiseed --best-backbone muril --model-subset dual_stream_gated_muril --seed-subset 99 --precision-mode auto` |
| 8 | `dual_stream_concat_muril` | `99` | `BLOCKED_EXTERNAL_COMPUTE` | `--stage multiseed --best-backbone muril --model-subset dual_stream_concat_muril --seed-subset 99 --precision-mode auto` |

---

## 3. Option A — Kaggle CLI Submission (Single `(model, seed)` Job)

```bash
# Dry-run bundle verification locally (no credentials or GPU required):
python scripts/training/submit_kaggle_research_v5.py --prepare-only --stage multiseed --best-backbone muril --model-subset muril_cls --seed-subset 7

# Submit single remote Kaggle T4 job (requires ~/.kaggle/access_token and available GPU quota):
python scripts/training/submit_kaggle_research_v5.py --stage multiseed --best-backbone muril --model-subset muril_cls --seed-subset 7 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800

# Retrieve and atomically merge outputs without overwriting [42, 1337, 2026]:
python scripts/training/submit_kaggle_research_v5.py --retrieve-only
```

## 4. Option B — Google Colab / Remote Linux GPU Notebook

Open [`notebooks/phase2_single_seed_cloud_gpu.ipynb`](../notebooks/phase2_single_seed_cloud_gpu.ipynb), set `MODEL_KEY` and `SEED` to the next pending pair, execute all cells, download the resulting `nexus_v5_<model>_s<seed>_bundle.tar.gz`, copy the checkpoint/log into `experiments/artifacts/research_v5/`, and merge `multiseed_runs.json` via `_merge_multiseed_payload`.

---

## 5. Post-Run Validation & Report Regeneration

After each retrieved cloud run is merged:

```bash
python scripts/experiments/compile_five_seed_report.py
python -m nexus.statistical_postprocess --research-dir experiments/artifacts/research_v5
```
