# NEXUS-SLM Reproducibility Guide

**Branch:** `feat/nexus-slm-comprehensive-closure`  
**Base HEAD:** `f8ec485`  
**Runtime Audited:** Windows AMD64, `.venv` Python `3.10.11`  
**Canonical Five Seeds:** `[7, 42, 99, 1337, 2026]` (execution order in `configs/training/research_v5_remote_gpu.yaml`: `[42, 1337, 2026, 7, 99]`)

---

## 1. Environment & Dependency Verification

The core hashed lockfile `requirements-lock.txt` contains **43 exact-pinned packages** with **1,127 SHA-256 hashes** (`0` unpinned, `0` missing hashes, `0` invalid hashes). Its recorded `Source-Manifest` SHA-256 matches `pyproject.toml` (`bd805c1bbab201476a62e31bcc33f3b909fcec593dc438f0d7aba391d33c5101`).

> **Known Lockfile Gap (`QA-REPRO-003`):** `requirements-lock.txt` was generated on `Python 3.14.3 / Windows AMD64`. Three packages carry environment markers (`filelock==4.7.0 ; python_version >= "3.11"`, `opentelemetry-api==1.46.2 ; python_version >= "3.11"`, `torch==2.15.0+cpu ; python_version >= "3.13"`), leaving Python `3.10.x` environments without pinned versions for those three packages in `requirements-lock.txt`. Generate a companion Python 3.10 lockfile (`pip-compile --generate-hashes`) or upgrade the runtime to Python 3.11+/3.13+ for strict hash-verified installs.

```powershell
# Install core runtime dependencies with hash verification (Python 3.13+/3.14 target)
pip install --require-hashes -r requirements-lock.txt

# Or inspect local editable venv
.venv\Scripts\python.exe --version
```

---

## 2. Dataset, Manifest & Artifact Integrity Checks

- **Dataset V5 (`data/v5/dataset_v5_manifest.json`)**: All split SHA-256 hashes verified exact on disk. Note that `data/v5/dataset_v5_manifest.json` (CRLF) and `evidence/reproducibility/dataset_v5_manifest.json` (LF) are JSON-identical with matching LF-normalized SHA-256 `0f7848b76522249c981b79d07d17ab033d310332286f6bafa4174e4ba9447120`.
- **Commercial Subset (`data/v5_commercial_subset/manifest.json`)**: All `11` split source and commercial-subset SHA-256 hashes verified exact on disk (`manifest.json` SHA-256 `68eb3a621c3eb5ef41907c1b99915cc82fdcd79d6909253eeccc135a7bb5d68c`).
- **Historical & Multi-Version Manifests**: `34 / 36` manifest hash checks match exact raw bytes on disk (`0` missing files).
  - **Known Stale Manifest Gap (`QA-REPRO-002`):** `data/dataset_manifest.json` records pre-`cd1f024` SHA-256 hashes for:
    - `data/human_eval_v2/allocation_plan_v2.json` (manifest `40751158...` vs disk `b0326d14...`)
    - `data/human_eval_v2/intake_collection_template.jsonl` (manifest `73526aa7...` vs disk `d01e16bd...`)
- **Local Weight Artifacts (`evidence/reproducibility/artifact_manifest.json`)**: `8 / 8` listed gitignored artifacts exist on disk with exact matching byte sizes. Clean clones without binary weights run deterministic `Heuristic Fallback V3.1` out of the box.

```powershell
# Verify dataset V5, commercial subset, and model revision pinning contracts
.venv\Scripts\python.exe -m pytest tests/test_closure_qa_gaps.py tests/test_dataset_licensing_isolation.py tests/test_phase2_reproducibility.py -v
```

---

## 3. Model & Dataset Revision Pinning

`src/models/loader.py` pins **7 HuggingFace models** and **5 HuggingFace datasets** to immutable 40-character commit SHAs:
- Models: `Qwen/Qwen2.5-0.5B-Instruct`, `google/muril-base-cased`, `l3cube-pune/hing-roberta`, `ai4bharat/IndicBERTv2-MLM-only`, `distilbert/distilbert-base-multilingual-cased`, `google-bert/bert-base-multilingual-cased`, `FacebookAI/xlm-roberta-base`.
- Datasets: `PolyAI/banking77`, `hpe-ai/customer-complaints`, `MohammadOthman/mo-customer-support-tweets-945k`, `ml-hub/flipkart-reviews`, `ai4bharat/IndicSentiment`.
- `nexus/reproduce.py` mirrors the V5 model commit SHAs in `PINNED_MODEL_REVISIONS`.

> **Known Pinning Gap (`QA-REPRO-001`):** `ModelLoader.load_tokenizer()` and `ModelLoader.load_model()` still default `model_name_or_path` to `"Qwen/Qwen2.5-1.5B-Instruct"`, which is absent from `KNOWN_PINNED_HF_REVISIONS`.

---

## 4. Full Test Suite & Quality Gates

```powershell
# Full local pytest suite (excludes live Redis integration marker when no local Redis server is running)
.venv\Scripts\python.exe -m pytest -q --tb=short -m "not redis"

# Targeted QA gap tests + linter + type checker
.venv\Scripts\python.exe -m pytest tests/test_closure_qa_gaps.py -v --tb=short
.venv\Scripts\ruff.exe check tests/test_closure_qa_gaps.py
.venv\Scripts\mypy.exe tests/test_closure_qa_gaps.py

# Deterministic local CI master validation suite
.venv\Scripts\python.exe scripts/ci/run_master_validation.py --output docs/audit/final_master_closure/master_validation_local.json

# Licensing & commercial-isolation audit
.venv\Scripts\python.exe scripts/data/audit_dataset_licensing.py

# Static test-quality audit & Bandit scripts triage
.venv\Scripts\python.exe scripts/audit/audit_tests_and_dead_code.py
.venv\Scripts\python.exe scripts/security/triage_bandit_scripts.py --check
```

### Live Redis Integration Tests
Tests marked `@pytest.mark.redis` are excluded with `-m "not redis"` when running offline without a local Redis server. To run them against a live Redis 7.4 instance:

```powershell
$env:REDIS_URL = "redis://127.0.0.1:6379/0"
.venv\Scripts\python.exe -m pytest -v -m redis
```

---

## 5. Preserved Negative Results & Experiment Archives

Historical V1/V2 baselines and underperforming ablations are preserved untouched for auditability:
- `experiments/results/archive_v1/ARCHIVE_MANIFEST.json` (SHA-256 `46e9f16e4543194e825818e9182e7675d5822da941360b2e96d64decf1b51f09`)
- `evidence/experiments/five_seed_results.json` & `five_seed_report.md` (documents `char_cnn_script_only`, `dual_stream_gated_muril`, `dual_stream_concat_muril` trailing `hing_roberta_cls` on `v5_natural_test`)
- `evidence/experiments/seed_manifest.json` (SHA-256 `9ab7382ea44c4a8dfcaf26e5d6c82b1ada54335460b37f20486f13d271509f7c`)
- `evidence/multilingual_closure/hrc056_and_preprocessing_ablation.json` (SHA-256 `0c29d35d03eddc60f0e150bbb84468b545020013581c55ea1f3c07ee42572833`)

---

## 6. Machine-Readable QA & Reproducibility Evidence

- `evidence/qa/test_quality_audit.json` — Fresh AST static test-quality audit, edge-case coverage matrix, conditional skip inventory, and production findings (`QA-BUG-001`, `QA-BUG-002`).
- `evidence/qa/reproducibility_audit.json` — Lockfile hash check, model/dataset revision verification, manifest SHA-256 checks, weight artifact verification, and documented reproducibility gaps (`QA-REPRO-001`..`003`).
- `docs/audit/final_master_closure/FINAL_TEST_RESULTS.json` — Exact pytest counts, duration, exit code, excluded markers, and new test suite results.
