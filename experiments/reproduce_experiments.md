# NEXUS-SLM Five-Seed Experiment Reproduction Guide

This guide documents how to independently verify all `20 / 20` completed V5 transformer finalist experiments (`[7, 42, 99, 1337, 2026]` × `4` finalists) locally on CPU and how each remote Kaggle T4 job (`v8`, `v11`, and sequential `v12`–`v19`) was executed.

---

## 1. Local Verification of Completed 20/20 Evidence (No Training / CPU-Safe)

```bash
# 1. Verify V5 dataset SHA-256 locks and remote config plan
python scripts/training/run_remote_research_v5.py --validate-only

# 2. Verify all 20/20 transformer checkpoints, SHA-256 hashes, and 7-split evaluations
python scripts/experiments/compile_five_seed_report.py
python -m nexus.mlops verify-experiments
python -m nexus.statistical_postprocess --research-dir experiments/artifacts/research_v5

# 3. Verify classical baselines deterministically from scratch (EXACT_MATCH)
python -m nexus reproduce --suite v5 --model calibrated_linear_svm --verify
python -m nexus reproduce --suite v5 --model tfidf_word_char_lr --verify
```

---

## 2. Sequential Cloud GPU Execution Ledger (Seeds `7` and `99` — `8 / 8` Verified)

**Executed Hardware:** Kaggle `NvidiaTeslaT4` (`Tesla T4`, `cuda:0`, `torch.float16` `GradScaler`, `precision_mode=auto`)  
**Methodological Invariants:** Exact Dataset V5 splits (`dataset_manifest_sha256: 955436759b2b570689d0b2bb862c57210dbae53448fc9df9083ee8fe795d5d5c`), `configs/training/research_v5_remote_gpu.yaml` (`training_config_sha256: 1e7ed678ae5ce6b6a440dd223fcc257df16c45dbeda0a2be8a543d3aa9dac5cc`), `LoRA r=16`, `max_len=128`, `epochs=6`, `batch_size=16`, `rw=0.20`.

| Order | `model_key` | `seed` | Kaggle Version | Status | Exact Command Used |
|---:|---|---:|---|---|---|
| 1 | `muril_cls` | `7` | `v12` | `VERIFIED` | `python scripts/training/submit_kaggle_research_v5.py --stage multiseed --best-backbone muril --model-subset muril_cls --seed-subset 7 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800` |
| 2 | `hing_roberta_cls` | `7` | `v13` | `VERIFIED` | `python scripts/training/submit_kaggle_research_v5.py --stage multiseed --best-backbone muril --model-subset hing_roberta_cls --seed-subset 7 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800` |
| 3 | `dual_stream_gated_muril` | `7` | `v14` | `VERIFIED` | `python scripts/training/submit_kaggle_research_v5.py --stage multiseed --best-backbone muril --model-subset dual_stream_gated_muril --seed-subset 7 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800` |
| 4 | `dual_stream_concat_muril` | `7` | `v15` | `VERIFIED` | `python scripts/training/submit_kaggle_research_v5.py --stage multiseed --best-backbone muril --model-subset dual_stream_concat_muril --seed-subset 7 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800` |
| 5 | `muril_cls` | `99` | `v16` | `VERIFIED` | `python scripts/training/submit_kaggle_research_v5.py --stage multiseed --best-backbone muril --model-subset muril_cls --seed-subset 99 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800` |
| 6 | `hing_roberta_cls` | `99` | `v17` | `VERIFIED` | `python scripts/training/submit_kaggle_research_v5.py --stage multiseed --best-backbone muril --model-subset hing_roberta_cls --seed-subset 99 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800` |
| 7 | `dual_stream_gated_muril` | `99` | `v18` | `VERIFIED` | `python scripts/training/submit_kaggle_research_v5.py --stage multiseed --best-backbone muril --model-subset dual_stream_gated_muril --seed-subset 99 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800` |
| 8 | `dual_stream_concat_muril` | `99` | `v19` | `VERIFIED` | `python scripts/training/submit_kaggle_research_v5.py --stage multiseed --best-backbone muril --model-subset dual_stream_concat_muril --seed-subset 99 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800` |

## 3. Standalone Cloud Notebook Reference

[`notebooks/phase2_single_seed_cloud_gpu.ipynb`](../notebooks/phase2_single_seed_cloud_gpu.ipynb) supports re-executing any single `(MODEL_KEY, SEED)` cell on Google Colab or remote Linux CUDA runtimes with identical parameters and atomic `_merge_multiseed_payload` consolidation.
