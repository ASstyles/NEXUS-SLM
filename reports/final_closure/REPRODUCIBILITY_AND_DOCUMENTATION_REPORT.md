# Reproducibility & Documentation Closure Report

**Generated (UTC):** `2026-12-27`  
**Verdict:** **`PARTIALLY_COMPLETE` (`IMPLEMENTED_NOT_EXTERNALLY_VALIDATED` — offline sandbox cannot run fresh remote PyPI clone install; verified in GitHub Actions `lockfile-verification`)**

---

## 1. Clean-Clone & Reproducibility Verification

- **Committed weights:** **`0`** model weight files in Git (`models/artifact_manifest.json` lists `8` lightweight manifest entries, `0` SHA-256 mismatches).
- **Fallback behavior when weights are absent:** Explicitly reports `model_loaded=false`, `model_version="heuristic-policy-v3.1"`, `inference_mode="heuristic_fallback"`, `inference_backend="deterministic_heuristic_fallback"`, `is_trained_model=false`, `confidence=null`, `confidence_status="unavailable"`.
- **Single-source dependency sync:** `scripts/ci/check_dependency_sync.py` confirms `19/19` specs synchronized across `pyproject.toml`, `requirements-runtime.txt`, and delegation files.
- **Hashed lockfile & Dependabot:** `requirements-lock.txt` is rebuilt fresh and `pip-audit`ed weekly in CI (`lockfile-verification`). PR #72 (`c2a0726`) excluded only `requirements-lock.txt` in `.github/dependabot.yml`, resolving `hashin.PackageError: No data found for version 2.16.0+cpu` while keeping `pyproject.toml`, `requirements-*.txt`, and `torch` monitored (`5/5` Dependabot ecosystems green on `c2a0726`).
- **Dataset V5 integrity:** `data/v5/dataset_v5_manifest.json` LF SHA-256 = `0f7848b76522249c981b79d07d17ab033d310332286f6bafa4174e4ba9447120`; raw Windows CRLF SHA-256 = `955436759b2b570689d0b2bb862c57210dbae53448fc9df9083ee8fe795d5d5c`.

## 2. Documentation Alignment Audit

- `README.md`: Plain-English summary, honest fallback explanation, live 5-seed metrics, licensing scope (`Apache-2.0` code only), quick-start for Bash & PowerShell.
- `RESULTS.md`: Reconciled 5-seed matrix, calibrated ensemble results, ONNX FP32/INT8 latency tables, **corrected `pf_bn_en_01` description** (battery *"died"*, not *"playlist is fire"*) and updated `v3` safety probe table (`FP=0`).
- `docs/MODEL_PROMOTION_POLICY.md`, `data/NOTICE.md`, `docs/data/DATASET_LICENSE_REGISTER.md`, `docs/legal/`, `docs/human_evaluation/`, `docs/shadow/`, `docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md`: Verified links and alignment; zero claims that unexecuted external studies completed.
- `reports/final_closure/`: All 13 applicable closure reports + machine-readable `final_readiness.json` (`HUMAN_EVALUATION_FINAL_REPORT.md` intentionally omitted until real `600/600` completion).
- Readiness validators: Both [`scripts/audit/validate_external_readiness.py --strict`](../../scripts/audit/validate_external_readiness.py) (8-area CI gate) and [`scripts/validate_final_readiness.py`](../../scripts/validate_final_readiness.py) (9-gate release validator) enforce anti-fabrication invariants.
- **Note on local `pip` install:** Reproducibility from PyPI is verified by GitHub Actions `lockfile-verification` (Python 3.11 clean venv `--require-hashes`); offline local sandbox verification covers checkout tests, fallback probe, and manifest SHA-256 integrity.
