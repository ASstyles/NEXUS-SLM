# NEXUS-SLM Experiment Tracking & Multi-Seed Provenance Guide

**Source Modules:** `nexus/mlops.py`, `nexus/research_runner.py`, `scripts/experiments/compile_five_seed_report.py`, `scripts/training/run_remote_research_v5.py`  
**Normalized Index Output:** `experiments/experiment_index.json`

---

## 1. Required Normalized Schema (`experiments/experiment_index.json`)

Every tracked run record in `experiments/experiment_index.json` conforms to a single normalized schema regardless of which cloud session executed it:

- `experiment_id`, `model_name`, `model_version`, `seed`
- `dataset_version`, `dataset_hash` (`SHA-256` of `data/v5/dataset_v5_manifest.json`)
- `config_hash` (`SHA-256` of `configs/training/research_v5_remote_gpu.yaml`)
- `training_environment` (`kaggle_cloud_gpu`, `pending_cloud_gpu`, etc.), `hardware_information` (`device_used`, `gpu_name`, `peak_vram_mb`, `peak_rss_mb`)
- `precision_mode` (`fp16_gradscaler`, etc.), `started_at_utc`, `completed_at_utc`, `duration_seconds`
- `checkpoint_path`, `evaluation_report` (`v5_natural_macro_f1`, `v5_multilingual_macro_f1`, `eval_report_path`), `status`, `artifact_checksums` (`checkpoint_sha256`)

---

## 2. Reproducible Session Commands

### Build / Validate Normalized Experiment Index
```bash
python -m nexus.mlops verify-experiments
```

### Submit / Execute One Pending Cloud `(model, seed)` Run Resumably
Never execute all seeds locally or launch parallel training jobs:
```bash
# Step 1: Validate V5 SHA-256 splits on the remote GPU runtime
python scripts/training/run_remote_research_v5.py --validate-only

# Step 2: Execute a single pending finalist + seed (example: muril_cls, seed 7)
python scripts/training/run_remote_research_v5.py \
  --stage multiseed \
  --model-subset muril_cls \
  --seed-subset 7 \
  --resume
```
Resumed sessions preserve prior completed records atomically via temp-file swap (`os.replace`) inside `multiseed_runs.json`.

### Recompile Aggregate Statistics & Index After Retrieval
```bash
python scripts/experiments/compile_five_seed_report.py
python -m nexus.mlops verify-all --generate-evidence
```

---

## 3. Current Tracked State (20-Cell Target Matrix)

- **Target Transformer Finalists:** `muril_cls`, `hing_roberta_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril`
- **Canonical Seed Set:** `[7, 42, 99, 1337, 2026]` (`20` target cells)
- **Verified (`cuda:0`, Kaggle T4 `fp16_gradscaler`):** `12 / 20` (`[42, 1337, 2026]` across all 4 finalists)
- **Pending Cloud GPU (`BLOCKED_CLOUD_COMPUTE`):** `8 / 20` (`[7, 99]` across all 4 finalists)
