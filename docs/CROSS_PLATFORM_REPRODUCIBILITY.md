# Cross-Platform Reproducibility Report

**Audit Date:** 2026-11-25  
**Core Utilities:** [`src/utils/hashing.py`](../src/utils/hashing.py), [`.gitattributes`](../.gitattributes)

---

## 1. Line-Ending & Unicode Normalization Guarantees

1. **Git Checkout Determinism ([`.gitattributes`](../.gitattributes)):**
   - All `.py`, `.md`, `.yml`, `.json`, `.jsonl`, `.txt`, `.toml`, `.sh`, `.js`, `.ts`, `.tsx`, `Dockerfile` assets enforce `text eol=lf` across Linux, macOS, and Windows Git clones.
   - Windows helper batch/PowerShell extensions (`*.bat`, `*.cmd`, `*.ps1`) preserve `eol=crlf`.
   - Binary model weights, images, and archives (`*.pt`, `*.safetensors`, `*.onnx`, `*.gguf`, `*.joblib`, `*.png`, `*.zip`) are marked `binary`.
2. **Canonical Content Hashing (`src/utils/hashing.py`):**
   - `raw_sha256`: Byte-exact SHA-256 of the local file on disk.
   - `canonical_lf_sha256`: Replaces `\r\n` -> `\n` prior to hashing (invariant to Windows CRLF checkouts).
   - `canonical_logical_sha256`: For `.jsonl` / `.json`, parses each record, applies Unicode `NFC` normalization recursively to all strings, sorts dictionary keys, serializes compact UTF-8 with `ensure_ascii=False`, and joins with `\n`. For UTF-8 text files, normalizes NFC + LF; for binary files (`.pt`, `.gguf`, `.onnx`, etc.), returns `raw_sha256` without UTF-8 decode failures.

---

## 2. Verified Cross-Platform Test Evidence

Tested explicitly in [`tests/test_recovery_verification.py`](../tests/test_recovery_verification.py):
- JSONL records with CRLF line endings + NFD decomposed Hindi/accented strings (`e\u0301`, `\u0915\u093c`) + shuffled JSON key ordering yield **identical `canonical_logical_sha256`** against Linux LF + NFC + canonical key-order files.
- Canonical locked dataset validator ([`nexus/validate.py`](../nexus/validate.py)) verifies `canonical_lf_sha256` and `canonical_logical_sha256` cleanly across V2 Clean, Human Eval V1, Dataset V3, and Archive V1.
- Path handling across `src/`, `api/`, and `nexus/` uses `pathlib.Path` with `.as_posix()` serialization in manifests so JSON reports never leak Windows backslashes into Linux CI.
