# NEXUS-SLM — Independent Reproduction Guide

> **Verification Status:** `INDEPENDENTLY_REPRODUCED` (all `5` lightweight V5 models — `production_heuristic_v3_1`, `tfidf_word_lr`, `tfidf_char_lr`, `tfidf_word_char_lr`, `calibrated_linear_svm` — executed cleanly on CPU and matched canonical metrics via `predictions.jsonl` traceability); `char_cnn_script_only` smoke path verified in [`tests/test_reproduce_cli.py`](../tests/test_reproduce_cli.py); Transformer full runs require CUDA GPU (e.g., Kaggle T4) or explicit `--allow-cpu`.

---

## 1. Clean-Environment Quick Start

### Python Environment & Dependencies

```bash
git clone https://github.com/ASstyles/NEXUS-SLM.git
cd NEXUS-SLM
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-runtime.txt
# Optional for neural models (`char_cnn_script_only` and Transformer encoders):
pip install -e ".[neural,api,dev]"
```

Verify data manifests and code integrity before running benchmarks:

```bash
python -m nexus validate-results
python scripts/ci/check_dependency_sync.py
```

---

## 2. Exact Reproduction Commands (`python -m nexus reproduce`)

List all supported models, compute tiers, and pinned HuggingFace commit revisions:

```bash
python -m nexus reproduce --list-models
```

### A. Lightweight Classical & Heuristic Benchmarks (CPU, `5–18 s` each)

```bash
python -m nexus reproduce --suite v5 --model tfidf_word_char_lr --verify
python -m nexus reproduce --suite v5 --model calibrated_linear_svm --verify
python -m nexus reproduce --suite v5 --model tfidf_word_lr --verify
python -m nexus reproduce --suite v5 --model tfidf_char_lr --verify
python -m nexus reproduce --suite v5 --model production_heuristic_v3_1 --verify
```

### B. Compact Scratch Neural Model (CPU or GPU, `12` epochs)

```bash
python -m nexus reproduce --suite v5 --model char_cnn_script_only --seed 42 --verify
```

### C. Transformer-Backed Fine-Tuned Models (CUDA GPU Required by Default)

```bash
python -m nexus reproduce --suite v5 --model hing_roberta_cls --seed 42 --allow-hf-download --verify
python -m nexus reproduce --suite v5 --model muril_cls --seed 42 --allow-hf-download --verify
python -m nexus reproduce --suite v5 --model dual_stream_gated_muril --seed 42 --allow-hf-download --verify
```

*(Note: Running Transformer models on a CPU-only laptop is blocked unless `--allow-cpu` is explicitly passed so users do not accidentally hang CPU hosts. To run the complete remote GPU suite cleanly, use `python scripts/training/run_remote_research_v5.py --validate-only` -> `--stage ...`.)*

---

## 3. Locally Executed Reproduction Results (`2026-12-09`)

Each invocation below executed end-to-end on clean local Python `3.10.11` (Windows `10`), wrote `predictions.jsonl` (`1,825` predictions across all `7` V5/V4/challenge splits), and passed `python -m nexus reproduce-verify <bundle_dir>`:

| Model | Natural Test F1 | Unseen-Org F1 | ML Test F1 | Future-Time F1 | Canonical Comparison | Recompute Verified (`predictions.jsonl`) |
|---|---:|---:|---:|---:|---|---|
| **`tfidf_word_char_lr`** | `0.8413` | `0.7543` | `0.6310` | `0.2833` | **`EXACT_MATCH`** (`max_abs_diff = 0.0`) | `verified: true` (`0` mismatches) |
| **`calibrated_linear_svm`** | `0.8332` | `0.7977` | `0.6023` | `0.2943` | **`EXACT_MATCH`** (`max_abs_diff = 0.0`) | `verified: true` (`0` mismatches) |
| **`tfidf_word_lr`** | `0.8126` | `0.8124` | `0.5524` | `0.2847` | **`EXACT_MATCH`** (`max_abs_diff = 0.0`) | `verified: true` (`0` mismatches) |
| **`tfidf_char_lr`** | `0.8243` | `0.7052` | `0.6423` | `0.4079` | **`EXACT_MATCH`** (`max_abs_diff = 0.0`) | `verified: true` (`0` mismatches) |
| **`production_heuristic_v3_1`** | `0.4010` | `0.4646` | `0.4554` | `0.2058` | `CLOSE_MATCH` (`+0.0081` F1 / `+0.0098` Acc on `v5_challenge` from policy security fixes) | `verified: true` (`0` mismatches) |

---

## 4. Expected Bundle Structure & Audit Traceability

Every run creates an immutable, timestamped verification directory under `experiments/reproduced/v5_<model>_seed<seed>/` (gitignored by default; override via `--output-dir`):

| File | Purpose & Audit Contents |
|---|---|
| `reproduction_manifest.json` | Python version, OS, `requirements-lock.txt`/`requirements-runtime.txt`/`pyproject.toml`/`research_v5_remote_gpu.yaml` SHA-256 hashes, `torch`/`transformers`/`peft`/`scikit-learn`/`numpy`/`fastapi` versions, CUDA/GPU inventory, pinned + resolved HuggingFace commit SHA, dataset manifest + per-split SHA-256 & ordered record-ID hashes, preprocessing & tokenizer config, random seed, and canonical comparison |
| `predictions.jsonl` | Per-example machine-readable predictions (`1,825` rows across `7` splits) containing `split`, `id`, `text_sha256`, `language`, `script`, `source_origin`, `true_category`, `pred_category`, `true_priority`, `pred_priority`, `confidence`, `calibrated_confidence`, and `requires_human` |
| `metrics_summary.json` | Category, priority, safety-recall, calibration ECE/AURC, and subgroup metrics computed directly from predictions |
| `checkpoints/<experiment_id>.pt` | Saved PyTorch trainable state & temperature buffers (for neural models; SHA-256 recorded in `reproduction_manifest.json`) |
| `artifact_checksums.json` | Cryptographic SHA-256 digests for `predictions.jsonl`, `metrics_summary.json`, `reproduction_manifest.json`, and checkpoints |

### Independent Bundle Audit Check

To recompute published Accuracy and Macro-F1 scores directly from raw `predictions.jsonl` and verify every checksum:

```bash
python -m nexus reproduce-verify experiments/reproduced/v5_tfidf_word_char_lr_seed42
```

---

## 5. Pinned HuggingFace Model Revisions & External Dependencies

| Model Key(s) | HuggingFace Repository | Pinned Commit SHA | External Network / Cache Note |
|---|---|---|---|
| `muril_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril` | `google/muril-base-cased` | `afd9f36c7923d54e97903922ff1b260d091d202f` | Cached locally in HF hub or fetched via `--allow-hf-download` |
| `hing_roberta_cls`, `dual_stream_gated_hing_roberta` | `l3cube-pune/hing-roberta` | `f714c4bdce6b008a2fbb84193eee99e651c59e15` | Same as above |
| `indicbert_v2_cls`, `dual_stream_gated_indicbert_v2` | `ai4bharat/IndicBERTv2-MLM-only` | `8598f13fe52443bc3fc054fcd665944560145b5c` | Same as above |
| `xlmr_cls`, `dual_stream_gated_xlmr` | `FacebookAI/xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` | Same as above |
| `mbert_cls` | `google-bert/bert-base-multilingual-cased` | `3f076fdb1ab68d5b2880cb87a0886f315b8146f8` | Same as above |
| `distil_mbert_cls` | `distilbert/distilbert-base-multilingual-cased` | `45c032ab32cc946ad88a166f7cb282f58c753c2e` | Same as above |

### External Dependency Disclosures
- **Transformer Seed Training (`[7, 99]`):** Full fine-tuning of Transformer backbones on V5 requires CUDA acceleration (Kaggle Tesla T4 quota resets `2026-12-12T00:00:00.000Z`).
- **Dataset Licensing:** Committed V5 JSONL files stay under `data/v5/` (`CC-BY-NC-SA-4.0` upstream restriction applies to Twitter-derived rows for commercial redistribution; non-commercial academic reproduction is permitted with attribution). Private company CRM tickets and unredacted PII are never included.

---

## 6. Independent Verification Checklist

- [ ] `python -m nexus validate-results` exits `0` (`PASS`).
- [ ] `python -m nexus audit-data` exits `0` (`datasets_audited: 39`).
- [ ] `python -m nexus reproduce --suite v5 --model tfidf_word_char_lr --verify` exits `0` with `canonical_comparison.status == "EXACT_MATCH"` and `verification.verified == true`.
- [ ] `python -m nexus reproduce --suite v5 --model calibrated_linear_svm --verify` exits `0` with `canonical_comparison.status == "EXACT_MATCH"` and `verification.verified == true`.
- [ ] `pytest tests/test_reproduce_cli.py -q` passes cleanly (`tamper` detection + schema check included).
