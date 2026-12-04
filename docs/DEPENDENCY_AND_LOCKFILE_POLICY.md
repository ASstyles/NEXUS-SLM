# Dependency Architecture & Lockfile Policy — NEXUS-SLM

**Authoritative Manifest:** [`pyproject.toml`](../pyproject.toml)  
**Sync Validator:** `python scripts/ci/check_dependency_sync.py`  
**Lockfile Generator:** `python scripts/ci/generate_lockfile.py` (`pip-compile` from `pip-tools`)

---

## 1. Root Cause of `resolution-too-deep` in Prior CI (PR #23)

GitHub Actions runs `47290641564` and `47290742709` passed on **Python 3.10** while terminating with `error: resolution-too-deep` on **Python 3.11, 3.12, and 3.13**:

1. **`transformers 5.x` vs `optimum-onnx` Hard Conflict on Python >=3.11:**  
   `transformers>=5.0` requires `Python >=3.11` and `huggingface-hub<3.0,>=2.4.0`. On Python 3.10, `pip` immediately skipped `transformers 5.x` and resolved `transformers==4.57.6`. On Python 3.11–3.13, `pip` attempted `transformers 5.26.0` (`peft 0.22.0`, `accelerate 1.16.0`) alongside `optimum[onnxruntime]>=1.20.0`, whose `optimum-onnx==0.1.0` transitive requires **`transformers<4.58.0,>=4.36`** (`huggingface-hub<1.0`).
2. **Global Dual-Index & Heavy Optional Fan-Out:**  
   Installing `requirements-ci.txt` alongside `llama-cpp-python` (sdist build on Linux PyPI), `matplotlib`/`pillow`, `ruff`, `mypy`, `pytest-cov`, `bandit`, and `pip-audit` while passing global `--extra-index-url https://download.pytorch.org/whl/cpu` exponentially multiplied backtracking candidates until `pip` aborted.

---

## 2. Clean Six-Group Dependency Architecture (`pyproject.toml`)

| Extra / Group | Purpose | Key Constraints & Compatibility Boundary |
|---|---|---|
| **Core (`[project].dependencies`)** | FastAPI API, safety guardrails, classical ML (SVM/TF-IDF), PyTorch heads, statistical suite | Supports **Python 3.10–3.13** (`torch>=2.2.0,<2.16.0` for `<3.13`; `>=2.5.0` for `>=3.13`; `httpx<0.29.0`; zero `transformers`, `optimum`, `llama-cpp-python`, or `matplotlib`) |
| **`test` / `dev`** | `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff`, `mypy`, `bandit`, `pip-audit`, `pip-tools` | Used in CI Core Quality Matrix (`Python 3.10–3.13`) after installing CPU PyTorch cleanly from `https://download.pytorch.org/whl/cpu` |
| **`neural`** | `transformers`, `huggingface-hub`, `peft`, `accelerate` | Uses `transformers<5.0` on **Python 3.10** and `transformers>=5.20.2,<6.0` (CVE-remediated) on **Python >=3.11** |
| **`onnx`** | Isolated `optimum[onnxruntime]` ONNX inference | Explicitly sets `transformers>=4.44.0,<4.58.0` and `huggingface-hub>=0.34.0,<1.0` matching `optimum-onnx 0.1.0`; do NOT install in the same virtualenv as `[neural]` on Python >=3.11 |
| **`llamacpp`** | Isolated `llama-cpp-python` GGUF inference | Installed via prebuilt CPU wheels (`--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --prefer-binary`) in an isolated environment |
| **`training`** | `datasets`, `trl`, `mlflow`, `pandas`, `matplotlib`, `seaborn`, `bitsandbytes` (`!= win32`) | Remote GPU/training only (`pip install -e ".[neural,training]"`) |

---

## 3. Reproducible Lockfile Generation & Verification

Never hand-edit package hashes or versions in [`requirements-lock.txt`](../requirements-lock.txt). Regenerate and verify on target **Linux `x86_64` / Python 3.11** (matching [`Dockerfile`](../Dockerfile) `python:3.11.11-slim-bookworm`):

```bash
python -m pip install --upgrade pip "pip-tools>=7.4.0"
python scripts/ci/generate_lockfile.py --output requirements-lock.txt

# Verify clean installation with strict cryptographic hashes
python -m venv /tmp/venv-lock
/tmp/venv-lock/bin/python -m pip install --require-hashes -r requirements-lock.txt
/tmp/venv-lock/bin/python -m pip check
```

All generated lockfiles embed:
- Exact `pip-compile` (`pip-tools`) version
- Target Python version & Linux architecture
- Authoritative `pyproject.toml` SHA-256 digest
- Full transitive dependency tree with SHA-256 hashes (`--generate-hashes`)
