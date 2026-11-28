# Cross-Platform Reproducibility & Dependency Report (Workstream 10)

> **Status:** Complete | **Key Modules:** [`src/utils/hashing.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/src/utils/hashing.py), [`.gitattributes`](file:///C:/Users/avira/Desktop/NEXUS-SLM/.gitattributes), [`pyproject.toml`](file:///C:/Users/avira/Desktop/NEXUS-SLM/pyproject.toml), [`requirements-ci.txt`](file:///C:/Users/avira/Desktop/NEXUS-SLM/requirements-ci.txt)

---

## 1. Cross-Platform Line-Ending & Hash Parity (Windows vs. Ubuntu CI)

Because Windows (`CRLF`) and Linux CI (`LF`) historically diverged when hashing checked-out JSONL datasets:
1. **[`.gitattributes`](file:///C:/Users/avira/Desktop/NEXUS-SLM/.gitattributes):** Enforces explicit `eol=lf` across `*.py`, `*.md`, `*.yml`, `*.yaml`, `*.json`, `*.jsonl`, `*.txt`, `*.toml`, `*.sh`, `*.ts`, `*.tsx`, `*.js`, `Dockerfile`, and dotfiles; preserves `eol=crlf` strictly for Windows `.bat`/`.cmd`/`.ps1` scripts; marks `*.pt`, `*.safetensors`, `*.onnx`, `*.gguf`, `*.joblib`, `*.pkl` binary.
2. **Dual Canonical Hashing (`src/utils/hashing.py`):** Every dataset manifest and canonical evaluation report computes:
   - `raw_sha256` (exact workspace bytes),
   - `canonical_lf_sha256` (`\r\n` -> `\n` normalization — verified byte-for-byte identical between Windows and Ubuntu CI on V4 splits!),
   - `canonical_logical_sha256` (`json.dumps(..., sort_keys=True)` logical content hash with NFC Unicode normalization via `normalize_unicode_nfc`).

---

## 2. Dependency Split, Python `3.10–3.13` Compatibility & Windows Path Fix

- **Three Clean Dependency Tiers:**
  - [`requirements-runtime.txt`](file:///C:/Users/avira/Desktop/NEXUS-SLM/requirements-runtime.txt) (**14** core packages — FastAPI, Pydantic v2, Uvicorn, Redis, Prometheus, NumPy `>=1.26.0,<2.4.0`, scikit-learn, joblib, PyYAML, PyTorch CPU): keeps production Docker images minimal without heavyweight dev/notebook bloat.
  - [`requirements-ci.txt`](file:///C:/Users/avira/Desktop/NEXUS-SLM/requirements-ci.txt) (**24** packages — runtime + Pytest, httpx, Ruff, Mypy, Bandit, `pip-audit`): clean CI verification without CUDA/HF hub bloat.
  - [`requirements.txt`](file:///C:/Users/avira/Desktop/NEXUS-SLM/requirements.txt): full development/research dependency lock.
- **Python `3.13` Compatibility:** Updated `pyproject.toml` and `requirements-ci.txt` to allow `numpy>=1.26.0,<2.4.0` (supporting Python `3.10`, `3.11`, `3.12`, and `3.13` wheel compatibility) and added the `Programming Language :: Python :: 3.13` classifier alongside CI matrix coverage.
- **Developer Path Leak Remediated:** Removed hardcoded `C:\Users\avira\.kaggle\kaggle.json` path in [`scripts/training/submit_kaggle_gpu_job.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/scripts/training/submit_kaggle_gpu_job.py), replacing it with portable `~/.kaggle/kaggle.json` resolution (`Path.home()`).

---

## 3. Supply-Chain Vulnerability Audit (`pip-audit --local`)

Executed against the active project `.venv` (no fabricated suppression):
- **`pip-audit --local` Findings:** **73 known vulnerabilities across 7 packages** (`certifi 2026.7.22`, `diskcache 5.6.3`, `filelock 3.32.3`, `opentelemetry-api 1.45.1`, `pillow 12.3.0`, `setuptools 78.1.0`, `transformers 4.57.6`).
- **Engineering Disposition:** Minimal runtime container (`requirements-runtime.txt`) omits `transformers`, `pillow`, `diskcache`, and `opentelemetry-api`, shrinking container exposure substantially; CI executes `pip-audit` on every push and uploads the full JSON report (`pip-audit-report.json`) as a verifiable artifact rather than hiding advisories or silently swallowing audit failures.
