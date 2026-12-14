# GAP-07 Security Remediation Report

**Repository:** `ASstyles/NEXUS-SLM`  
**Date (UTC):** `2026-12-14`  
**Outcome:** All `19` core `MEDIUM` Bandit findings (`src/`, `api/`, `nexus/`, `evaluation/`) and all `HIGH` + non-legacy `MEDIUM` findings in `scripts/` eliminated without blind `# nosec` suppressions.

---

## 1. Remediations Implemented

### 1.1 Hugging Face Model & Dataset Revision Pinning (`B615`)

- **`src/models/loader.py`**:
  - Added `KNOWN_PINNED_HF_DATASET_REVISIONS` mapping all five V5 source datasets to verified 40-character hexadecimal commit SHAs confirmed from local Hugging Face Hub snapshot caches:
    - `PolyAI/banking77`: `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`
    - `hpe-ai/customer-complaints`: `e5fec64e1f0688e47699b9cf8c26fe4ed350123a`
    - `MohammadOthman/mo-customer-support-tweets-945k`: `edd299bba12cb076030822ea97b4329d6041f218`
    - `ml-hub/flipkart-reviews`: `2b7bf77a94b39334fc2fffab7491a3c18ebbf903`
    - `ai4bharat/IndicSentiment`: `dc8f3f66886531c6897fedffca1e938a68fc5013`
  - Extended `resolve_hf_revision(model_name_or_path, explicit_revision=None, *, repo_type="model")` to resolve immutable SHAs for both `"model"` and `"dataset"` repositories while returning `None` for verified local filesystem directories.
- **Core Runtime & Pipeline Call Sites Pinned (`trust_remote_code=False`)**:
  - `src/inference/engine.py`: pinned `AutoTokenizer`, `AutoConfig`, and `AutoModel` calls using `resolve_hf_revision(..., explicit_revision=cfg.get("hf_resolved_revision"))`.
  - `src/training/trainer.py`: pinned `AutoTokenizer` and `AutoModelForCausalLM` calls via `resolve_hf_revision`.
  - `nexus/evaluate.py`: pinned generative evaluation `AutoTokenizer` and `AutoModelForCausalLM` calls (`trust_remote_code=False`).
  - `nexus/models_fetch.py`: pinned `snapshot_download` and verification smoke-inference loaders (`trust_remote_code=False`).
  - `nexus/v5_builder.py`: pinned all five `hf_hub_download(..., revision=resolve_hf_revision(..., repo_type="dataset"))` dataset fetches.
  - `scripts/evaluation/run_phase6_benchmarks.py`: pinned `google/muril-base-cased` via `resolve_hf_revision`.

### 1.2 Safe Network Binding (`B104`)

- **`src/utils/config.py`**: Changed `AppConfig.host` default fallback from `"0.0.0.0"` to `"127.0.0.1"`, resolving precedence cleanly as `NEXUS_HOST -> API_HOST -> HOST -> "127.0.0.1"`.
- **`api/main.py`**: Updated `start()` to bind `uvicorn.run(app, host=cfg.host, port=cfg.port, ...)`.
- **Container & Deployment Compatibility**:
  - `Dockerfile` sets `ENV HOST=0.0.0.0` explicitly, so `docker-compose.yml` (`nexus-api: 8000:8000`) continues binding all container interfaces transparently inside isolated containers, while local development invocations bind strictly to `127.0.0.1` unless overridden.
  - Exposed endpoints enforce `verify_admin_access` on `/metrics`, `/shadow/metrics`, `/shadow/status`, `/models/*`, and review workflows, alongside payload size, concurrency, and rate-limiting middleware.

### 1.3 Safe Deserialization, Hashing & HTTP Requests (`B324`, `B614`, `B310`)

- **`scripts/data/audit_contamination_detailed.py`**: Marked deterministic template bucketing MD5 digest with `usedforsecurity=False` (`B324` `HIGH` -> `0`).
- **`scripts/experiments/compile_five_seed_report.py`**: Enforced `weights_only=True` on checkpoint inspection `torch.load` (`B614` `MEDIUM` -> `0`).
- **`scripts/deployment/{check_github_ci.py,fetch_ci_logs.py,verify_dashboard_e2e.py}` & `scripts/training/submit_kaggle_gpu_job.py`**: Replaced `urllib.request.urlopen` with scheme-safe `requests.get`/`requests.post` (`B310` `MEDIUM` `8` -> `0`).

---

## 2. Automated Enforcement & CI Integration

- Added [`scripts/ci/run_security_and_typing_checks.py`](../scripts/ci/run_security_and_typing_checks.py) executing Bandit (`-ll` and `-l`), repository-wide Mypy, Ruff, secret hygiene scan, and `AppConfig().host == "127.0.0.1"` check in a single repeatable pass.
- Updated [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) so Bandit fails on any `MEDIUM` or `HIGH` finding across `src/`, `api/`, `nexus/`, and `evaluation/` (`--exit-zero` removed).
- Added GAP-07 regression tests in [`tests/test_gap07_security_and_typing.py`](../tests/test_gap07_security_and_typing.py).

---

## 3. Evidence Artifacts

- [`security/GAP07_BANDIT_RESULTS.json`](GAP07_BANDIT_RESULTS.json)
- [`evidence/security/gap07/bandit_core_baseline.json`](../evidence/security/gap07/bandit_core_baseline.json)
- [`evidence/security/gap07/bandit_core_all_post.json`](../evidence/security/gap07/bandit_core_all_post.json)
- [`evidence/security/gap07/bandit_scripts_baseline.json`](../evidence/security/gap07/bandit_scripts_baseline.json)
- [`evidence/security/gap07/bandit_scripts_post.json`](../evidence/security/gap07/bandit_scripts_post.json)
- [`evidence/security/gap07/security_typing_summary.json`](../evidence/security/gap07/security_typing_summary.json)
