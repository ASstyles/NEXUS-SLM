# Kaggle Remote GPU Recovery & Execution Report — NEXUS-SLM

**Canonical Kaggle Kernel:** `aviralsangal12/nexus-slm-research-v5-remote-gpu` (Kernel ID: `149817585`)  
**Legacy Preserved Kernel:** `aviralsangal12/nexus-slm-v5-gpu-p100` (Kernel ID: `149830382`, preserved untouched)  
**Target Recovery Branch:** `feat/nexus-slm-complete-gpu-research`  
**Final Campaign Classification:** **`RESEARCH CAMPAIGN PARTIALLY COMPLETE`** (Stages 1–4 + `3/5` multi-seed `[42, 1337, 2026]` genuinely executed on Kaggle `NvidiaTeslaT4` GPUs; remaining seeds `[7, 99]` explicitly **`PENDING`** Kaggle weekly free GPU quota reset at `2026-12-12T00:00:00.000Z`)

---

## 1. Root-Cause Diagnosis of Prior Historical Failures (Versions 1–5)

| Version / Source | Root Cause Diagnosed | Engineering Fix Applied |
|---|---|---|
| **v1 (`nexus-slm-research-v5-remote-gpu`)** | Kaggle container `torchao==0.10.0` vs. `transformers==5.20.2` conflict (`only torchao > 0.16.0 supported`) plus Transformers v5 MuRIL fast tokenizer corruption (`vocab_size=5`, `muril_cls` collapse to `0.0645` val F1) | Cell 1 preflight explicitly uninstalls unneeded container `torchao`, pins `transformers==4.57.6`, validates fresh-subprocess imports, runs `cuda:0` AMP + `GradScaler` FP16 probe, and enforces `vocab >= 100,000` on `google/muril-base-cased` (`vocab=197285` verified). |
| **v2 (`nexus-slm-research-v5-remote-gpu`) & P100 v1** | `ValueError: Requesting 3-fold cross-validation but provided less than 3 examples for at least one class` on the 10% (`N=190`) learning-curve split (`refund_request` has 2 samples) | Implemented dynamic `resolve_cv_folds_for_subset()` (`3 -> 2 -> skip with reason`) in [`nexus/research_runner.py`](../nexus/research_runner.py); `10pct` completed cleanly with `cv_folds_cat=2`, `cv_folds_prio=3`. |
| **v3 / v4 (`nexus-slm-research-v5-remote-gpu`) & v5** | Legacy CLI `--accelerator` handling + passing `-t 32400` (`9h`) exceeding the account's `21,600s` weekly GPU quota caused immediate/unlogged `CANCEL_ACKNOWLEDGED` terminations; monitor script previously polled unversioned status | Installed isolated `kaggle==2.2.5` (`uv tool`) with documented `--accelerator NvidiaTeslaT4`, made `--timeout-sec` optional and strictly bounded under remaining quota, switched to version-pinned polling (`kernel_id/version`), banned `cancel`/`delete` in automation, and added `tar.xz` stage-scoped bundling (`<1 MB` SaveKernel cap). |

---

## 2. Verified Hardware, Environment & Permanent No-Cancellation Compliance

- **Kaggle Hardware Allocated (`NvidiaTeslaT4`):** `2x Tesla T4` (`sm_75`, `14.56 GB` VRAM each; `cuda:0` FP16 Tensor Core execution; `native_bf16=false`), `4` CPU cores, `Linux-6.18.55+-x86_64-with-glibc2.39`.
- **Verified Software Stack (Fresh Subprocess Telemetry in v6, v8, v9, v11):**
  - Python `3.13.16`, PyTorch `2.11.0+cu130`, CUDA `13.0`, `transformers==4.57.6`, `tokenizers==0.22.2`, `peft==0.21.2`, `accelerate==1.15.0`, `sentencepiece==0.2.2`, `scikit-learn==1.6.1`, `numpy==2.1.3`, `scipy==1.16.3`.
- **Precision Stability:** Every GPU run passed AMP + `GradScaler(init_scale=2**13)` FP16 initialization (`skips <= 2`, zero `nonfinite_losses` across all 12 neural ladder runs and all 25 ablation runs).
- **Zero Cancellations Executed:** Historical `nexus-slm-research-v5-remote-gpu` versions `1–5` and `nexus-slm-v5-gpu-p100` versions `1–2` were preserved untouched. Monitoring strictly polled versioned targets without ever invoking cancellation endpoints.

---

## 3. Version-by-Version Remote Execution Ledger (`aviralsangal12/nexus-slm-research-v5-remote-gpu`)

| Kaggle Version | Stage / Scope | Outcome | Measured Runtime / Wall Time | Artifacts & Checkpoints Retrieved |
|---|---|---|---:|---|
| **v5** | Monolithic `--stage all -t 32400` | `CANCEL_ACKNOWLEDGED` (0 logs) | ~54m quota delta | None saved (prompted switch to sequential resumable stages + bounded timeout) |
| **v6** | `--stage tokenizer` (`--timeout-sec 1200`) | **`COMPLETE`** | `2.5m` (`+138s` quota) | `tokenizer_study.json`, `research_index.json`, `kaggle_execution.log` |
| **v7** | `--stage classical_neural` (`--timeout-sec 3000`) | `ERROR` at `101s` | `2.5m` (`+108s` quota) | `kaggle_execution.log` (`valid_stages` guard missing `classical_neural`; fixed in `5c4081d`) |
| **v8** | `--stage classical_neural` (`--timeout-sec 3000`) | **`COMPLETE`** | `21.1m` (`+1,233s` quota) | `classical_baselines.json`, `model_ladder_neural.json`, **`12` `.pt` checkpoints**, logs |
| **v9** | `--stage ablations` (`--timeout-sec 2700`) | **`COMPLETE`** | `27.9m` (`+1,635s` quota) | `ablations_and_curves.json`, **`25` `.pt` checkpoints** (`fusion`/`component`/`adaptation`/`risk_head`/`seq_len`/`lc`), logs |
| **v10** | `--stage multiseed` (all 5 seeds, `--timeout-sec 2400`) | `CANCEL_ACKNOWLEDGED` by Kaggle after 3h42m queue | Queued ~222m (`+356s` quota on worker fault) | None saved (prompted `--seed-subset` two-batch split for resilience) |
| **v11** | `--stage multiseed --seed-subset 42,1337,2026` (`--timeout-sec 1500`) | `ERROR` on post-run check (`char_cnn` `seed=42` resume strip) **after training completed** | `15.3m` | `multiseed_runs.json` (`100%` of `[1337, 2026]` runs + `muril_cls`, `hing_roberta_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril` at `seed=42`), **`10` `.pt` checkpoints**, logs |

- **Speed & Efficiency Fixes Verified:** Vectorizing confusion-matrix macro-F1 bootstrap (`0.505s` vs `4.4s`), caching deterministic UTF-8/Unicode/script streams + tokenizer IDs across splits, bumping eval batches to `128`, eliminating 1 GB redundant disk dumps via streaming SHA-256, and doubling DAPT MLM batch size (`16`) cut `mbert_cls` total wall time by **`2.5x`** (`195s -> 78s`), `dual_stream_gated_xlmr` by **`2.27x`** (`213s -> 94s`), and DAPT MLM by **`>4x`** (`390s -> 97s`).

---

## 4. GPU Quota Accounting & Exact Remaining Work (`PENDING`)

- **Weekly Account Quota Status (Queried Post-v11 via `ApiGetAcceleratorQuotaStatisticsRequest`):**
  - `gpuQuota.timeUsed`: **`22,737.179s`**
  - `gpuQuota.totalTimeAllowed`: **`21,600s`** (6h weekly allowance)
  - `gpuQuota.timeReserved`: `0s`
  - **Remaining Free GPU Quota:** **`0.0s` (Exhausted)**
  - **Next Quota Refresh (`quotaRefreshTime`):** **`2026-12-12T00:00:00.000Z`**
- **Fixes Applied for Batch-2 Resumption:**
  - Updated [`_compact_resume_json_bytes`](../scripts/training/submit_kaggle_research_v5.py) to include `char_cnn_script_only` in `keep_full` and guarded [`nexus/research_runner.py`](../nexus/research_runner.py) seed-42 reuse (`seed == 42 and "splits" in entry`).
  - Added [`_merge_multiseed_payload`](../scripts/training/submit_kaggle_research_v5.py) inside `retrieve_v5_outputs()` (`tests/test_kaggle_merge_and_stats.py`) so retrieving seeds `[7, 99]` preserves full split `"predictions"` arrays for existing `[42, 1337, 2026]` runs in canonical `multiseed_runs.json` while archiving the unmodified remote file under `versions/v<n>/`.
- **Remaining Work (`~13–14 minutes` single T4 job once quota resets `2026-12-12`):**
  1. Execute seeds `[7, 99]` across `calibrated_linear_svm`, `char_cnn_script_only`, `muril_cls`, `hing_roberta_cls`, `dual_stream_gated_muril`, and `dual_stream_concat_muril`:
     ```bash
     python scripts/training/submit_kaggle_research_v5.py --stage multiseed --seed-subset 7,99 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800
     ```
  2. Retrieve and merge with [`experiments/artifacts/research_v5/multiseed_runs.json`](../experiments/artifacts/research_v5/multiseed_runs.json), then run:
     ```bash
     python -m nexus.statistical_postprocess --research-dir experiments/artifacts/research_v5
     python -m nexus generate-reports
     python -m nexus validate-results
     ```
