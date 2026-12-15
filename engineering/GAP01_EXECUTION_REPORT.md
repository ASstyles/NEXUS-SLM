# GAP-01 Execution Report: Complete Five-Seed Transformer Validation (`20 / 20`)

**Execution Date (UTC):** `2026-12-15`  
**Status:** **`VERIFIED` (`20 / 20` Target Transformer Finalist Runs Complete; `0` Failed / `0` Pending)**  
**Canonical Seeds:** `[7, 42, 99, 1337, 2026]`  
**Four Transformer Finalists:** `muril_cls`, `hing_roberta_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril`  
**Remote Compute Environment:** Kaggle `NvidiaTeslaT4` (`Tesla T4`, `cuda:0`, `torch.float16` `GradScaler`, sequential single-`(model, seed)` runs `v12`–`v19`)

---

## 1. Initial Matrix Verification (`12 / 20` -> `20 / 20`)

- Audited all `12` prior finalist experiments (`4` finalists × `[42, 1337, 2026]`) before submitting cloud work: **`12 / 12` VERIFIED** with `.pt` checkpoints, matching SHA-256 digests, execution logs (`v8`, `v11`), unified V5 splits (`dataset_manifest_sha256: 955436759b2b570689d0b2bb862c57210dbae53448fc9df9083ee8fe795d5d5c`), and unified config hash (`1e7ed678ae5ce6b6a440dd223fcc257df16c45dbeda0a2be8a543d3aa9dac5cc`).
- Non-finalist references (`calibrated_linear_svm` and `char_cnn_script_only`, `[7, 42, 1337, 2026]`) remained excluded from the `20`-cell transformer matrix count.

---

## 2. Sequential Cloud GPU Execution Record (`8 / 8` Missing Runs Completed)

Every job ran sequentially (`max 1` remote GPU run active at a time), persisted raw `.pt` weights + per-run `.log` + full `versions/v{N}/` archive + `artifact_checksums.json`, and merged atomically into `experiments/artifacts/research_v5/multiseed_runs.json` after guarding partial-retrieval summary preservation in [`scripts/training/submit_kaggle_research_v5.py`](../scripts/training/submit_kaggle_research_v5.py).

| Order | Model Key | Seed | Kaggle Run | GPU / Precision | Train Time | Peak VRAM | Best Ep | Val Score | Natural F1 | Multilingual F1 | Checkpoint SHA-256 Prefix | Status |
|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `muril_cls` | `7` | `v12` (`4.1m`) | `Tesla T4` (`fp16_gradscaler`) | `96.39 s` | `1622.0 MB` | `6/6` | `0.7428` | `0.8525` | `0.7398` | `2930a501fce5...` | `VERIFIED` |
| 2 | `hing_roberta_cls` | `7` | `v13` (`4.9m`) | `Tesla T4` (`fp16_gradscaler`) | `98.90 s` | `1702.5 MB` | `6/6` | `0.7508` | `0.8722` | `0.7517` | `a879a80352e4...` | `VERIFIED` |
| 3 | `dual_stream_gated_muril` | `7` | `v14` (`4.9m`) | `Tesla T4` (`fp16_gradscaler`) | `119.35 s` | `1626.9 MB` | `4/6` | `0.7194` | `0.8268` | `0.7097` | `9bef47f01f20...` | `VERIFIED` |
| 4 | `dual_stream_concat_muril` | `7` | `v15` (`4.9m`) | `Tesla T4` (`fp16_gradscaler`) | `116.34 s` | `1627.7 MB` | `4/6` | `0.7433` | `0.8490` | `0.7529` | `a6c22cd7a94f...` | `VERIFIED` |
| 5 | `muril_cls` | `99` | `v16` (`4.1m`) | `Tesla T4` (`fp16_gradscaler`) | `93.61 s` | `1616.5 MB` | `6/6` | `0.7517` | `0.8408` | `0.7447` | `c30590634ecf...` | `VERIFIED` |
| 6 | `hing_roberta_cls` | `99` | `v17` (`5.7m`) | `Tesla T4` (`fp16_gradscaler`) | `95.99 s` | `1698.5 MB` | `5/6` | `0.7475` | `0.8657` | `0.7521` | `9972a1207027...` | `VERIFIED` |
| 7 | `dual_stream_gated_muril` | `99` | `v18` (`5.8m`) | `Tesla T4` (`fp16_gradscaler`) | `121.25 s` | `1620.9 MB` | `5/6` | `0.7309` | `0.8438` | `0.7144` | `2acaf1b13023...` | `VERIFIED` |
| 8 | `dual_stream_concat_muril` | `99` | `v19` (`4.9m`) | `Tesla T4` (`fp16_gradscaler`) | `117.41 s` | `1621.7 MB` | `5/6` | `0.7368` | `0.8246` | `0.6640` | `cfbaaec2c0c9...` | `VERIFIED` |

---

## 3. Infrastructure Fixes Applied During GAP-01

1. **[`scripts/training/submit_kaggle_research_v5.py`](../scripts/training/submit_kaggle_research_v5.py):** Guarded `retrieve_v5_outputs()` so partial single-seed downloads atomically merge `multiseed_runs.json` and save raw snapshots in `versions/vN/` without overwriting existing full summary JSONs (`model_ladder_neural.json`, `tokenizer_study.json`, `research_index.json`).
2. **[`nexus/mlops.py`](../nexus/mlops.py):** Fixed `pending_seeds` truthiness bug (`list(seed_man["pending_seeds"])` vs `or [7, 99]`) so `0` remaining seeds populates `"pending_seeds": []` accurately in `experiments/experiment_index.json`.
3. **[`scripts/experiments/compile_five_seed_report.py`](../scripts/experiments/compile_five_seed_report.py):** Replaced stale 3-seed hardcoded strings in `_render_five_seed_markdown()` with dynamic fields from `aggregated_summary` and `target_matrix_verified`.

---

## 4. Machine-Readable & Documentation Evidence

- [`evidence/experiments/gap01/gap01_verification_audit.json`](../evidence/experiments/gap01/gap01_verification_audit.json)
- [`experiments/experiment_matrix.json`](../experiments/experiment_matrix.json) (`20 / 20` `VERIFIED`)
- [`experiments/seed_manifest.json`](../experiments/seed_manifest.json) (`pending_seeds: []`)
- [`experiments/experiment_index.json`](../experiments/experiment_index.json) (`28` indexed records, `20 / 20` `VERIFIED`)
- [`experiments/five_seed_results.json`](../experiments/five_seed_results.json) & [`experiments/five_seed_report.md`](../experiments/five_seed_report.md)
- [`experiments/artifacts/research_v5/statistical_validation_report.json`](../experiments/artifacts/research_v5/statistical_validation_report.json)
