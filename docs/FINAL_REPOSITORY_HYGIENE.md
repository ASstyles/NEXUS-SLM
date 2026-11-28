# Final Repository Hygiene & Consistency Report (Workstream 14)

> **Status:** Complete | **Key Targets:** [`docs/archive/`](file:///C:/Users/avira/Desktop/NEXUS-SLM/docs/archive/), [`LICENSE`](file:///C:/Users/avira/Desktop/NEXUS-SLM/LICENSE), [`CITATION.cff`](file:///C:/Users/avira/Desktop/NEXUS-SLM/CITATION.cff), [`pyproject.toml`](file:///C:/Users/avira/Desktop/NEXUS-SLM/pyproject.toml), [`models/registry.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/models/registry.json)

---

## 1. Documentation Deduplication & Archival

Previously, `docs/` accumulated dozens of overlapping sprint summaries, interim evaluations, and recovery notes containing outdated numbers (`Heuristic V2`, pre-V3 metrics, or obsolete test counts). Under Workstream 14:
- **Moved 73 Archived / Superseded Markdown Files into [`docs/archive/`](file:///C:/Users/avira/Desktop/NEXUS-SLM/docs/archive/)** (preserving historical auditability in git while removing stale clutter from the primary `docs/` root).
- **Retained Only Authoritative Active Docs + the 16 Final Deliverable Reports** indexed centrally in [`docs/README.md`](file:///C:/Users/avira/Desktop/NEXUS-SLM/docs/README.md), [`README.md`](file:///C:/Users/avira/Desktop/NEXUS-SLM/README.md), and auto-synced cards (`docs/RESULTS.md`, `docs/dataset_card.md`, `docs/model_card.md`).

---

## 2. Metadata, License & Registry Consistency Fixes

| Item | Previous Defect | Remediation Applied |
|---|---|---|
| License consistency (`README.md`, `CITATION.cff`, `pyproject.toml`, `LICENSE`) | `README.md` and `CITATION.cff` claimed `MIT`, contradicting root `LICENSE` (`Apache-2.0`) and `pyproject.toml` (`Apache-2.0`) | Standardized all files to **`Apache-2.0`** |
| Python version badge (`README.md`, `pyproject.toml`) | Badge listed only `3.10+` while CI now verifies up to `3.13` | Updated badge and classifiers to **`3.10 \| 3.11 \| 3.12 \| 3.13`** |
| Model registry hygiene (`models/registry.json`) | Stray `test-nexus-v0.9` test record (`2026-11-25`) committed in `models/registry.json` | Removed stray `test-nexus-v0.9` entry while preserving rollback-tested `nexus-qlora-v1` and `baseline-smollm-135m` |
| Hardcoded local workstation path (`scripts/training/submit_kaggle_gpu_job.py`) | Referenced Windows-specific developer home path `C:\Users\avira\.kaggle\kaggle.json` | Replaced with cross-platform `~/.kaggle/kaggle.json` |
| Credential & binary hygiene | Verified 0 hardcoded secrets (`run_security_audit.py` PASS, `0` findings); heavy checkpoints/GGUF/ONNX binaries excluded from git tracking | Clean `git status` with no secret leaks or multi-GB weight commits |
