# Reproducibility & Environment Verification Report — NEXUS-SLM

**Canonical Check CLI:** `python -m nexus validate-results` & `python -m nexus generate-reports`  
**Artifact Manifests:** [`models/artifact_manifest.json`](../models/artifact_manifest.json), [`data/v3/dataset_v3_manifest.json`](../data/v3/dataset_v3_manifest.json), [`data/v4/dataset_v4_manifest.json`](../data/v4/dataset_v4_manifest.json), [`data/v5/dataset_v5_manifest.json`](../data/v5/dataset_v5_manifest.json)

---

## 1. Cryptographic Integrity & Doc-Sync Guarantees

1. **Dataset Provenance & SHA-256 Locking:** `nexus validate-results` verifies line-normalized (`sha256_canonical_lf`) and logical checksums for every split in `V3`, `V4`, and `V5`, plus zero cross-split overlap and immutable `experiments/results/archive_v1/ARCHIVE_MANIFEST.json`.
2. **Dependency Synchronization & Lockfiles:** `pyproject.toml` is the single authoritative dependency specification across Core, `[dev]`, `[neural]`, `[onnx]`, `[llamacpp]`, and `[training]`; verified by `python scripts/ci/check_dependency_sync.py` and generated lockfiles (`scripts/ci/generate_lockfile.py`; see [`docs/DEPENDENCY_AND_LOCKFILE_POLICY.md`](DEPENDENCY_AND_LOCKFILE_POLICY.md)).
3. **Single-Source Documentation Sync:** [`nexus/reports.py`](../nexus/reports.py) generates canonical Markdown sections directly from JSON artifacts across `7` repository files (`README.md`, `docs/RESULTS.md`, `docs/dataset_card.md`, `docs/model_card.md`, `docs/BASELINE_MODEL_COMPARISON.md`, `docs/DATASET_V3_RESULTS.md`, `docs/PRIORITY_MODEL_RESEARCH.md`). Any manual drift fails CI (`git diff --exit-code`).
4. **Deterministic Seeds:**
   - Classical V3/V4 baseline ladder: `[42, 1337, 2026]`
   - V5 classical & remote neural research protocol: `[42, 123, 456, 789, 2026]`

---

## 2. Environment Separation (Local Windows Safety vs. Linux CI vs. Remote GPU)

| Environment | Hardware / OS | What Runs Here | What Is Prohibited / Deferred |
|---|---|---|---|
| **Local Dev Laptop** | Windows, 16 GB RAM, i5-12th Gen | Static checks (`ruff`, `mypy`, `bandit`), `nexus validate-results`, targeted unit/API tests, classical TF-IDF/SVM & statistical post-processing | Local transformer fine-tuning, heavy checkpoint downloads, stress tests, full Docker builds |
| **GitHub Actions CI** | Ubuntu (`ubuntu-latest`), Python 3.10–3.13 + Redis 7.4 service | Core quality matrix (`3.10–3.13` with `-e ".[dev]"` + `pip check`), isolated `[neural]` (`3.10–3.11`), isolated `[onnx]` & `[llamacpp]` (`3.11`), hashed `pip-compile` lockfile verification, `pip-audit`, Docker build + Trivy `0.58.2` scan | Multi-seed transformer GPU training |
| **Remote GPU Runner** | Kaggle / Colab / Dedicated Linux CUDA (`>= 16 GB VRAM`) | [`scripts/training/run_remote_research_v5.py`](../scripts/training/run_remote_research_v5.py) driven by [`configs/training/research_v5_remote_gpu.yaml`](../configs/training/research_v5_remote_gpu.yaml) (`XLM-R`, `MuRIL`, `IndicBERTv2`, `HingRoBERTa`, `ScriptAwareDualStreamClassifier` fusions, ablations, 5-seed validation) | Status tracked explicitly as `NOT_RUN` until executed remotely and committed with checksums |
