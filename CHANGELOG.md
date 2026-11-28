# Changelog

All notable changes to NEXUS-SLM are documented in this file.

## [2.1.0-recovery] - 2026-11-25 (Branch: `sprint/data-integrity-recovery`)

### Added
- Canonical unified CLI package `nexus/` (`python -m nexus audit-data`, `evaluate`, `build-v3`, `train-baselines`, `fetch-models`, `generate-reports`, `validate-results`).
- Cross-platform LF + Unicode NFC canonical JSON/JSONL hashing (`src/utils/hashing.py`) and `.gitattributes`.
- Deduplicated, group-isolated, zero-conflict **Dataset V3** (`data/v3/{train,val,cal,test}.jsonl`, `conflict_adjudication_log.jsonl`, `dataset_v3_manifest.json`).
- Three-seed 7-model **Baseline Ladder** and Priority Formulation research (`nexus/baselines.py`).
- Separation of 5-tier Safety Risk (`tier_1_account_fraud`..`tier_5_ambiguity_sparsity`) from Operational Urgency (`HumanEscalationPolicy.assess_safety_risk`).
- Structured JSON logging (`src/utils/logger.py`), expanded Prometheus metrics (`/metrics?format=prometheus`), Redis service in `docker-compose.yml`, multi-stage production `Dockerfile`, CodeQL, and Dependabot.
- Governance & documentation files (`CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`, `docs/CLAUDE_AUDIT_REPRODUCTION.md`, `docs/FINAL_ENGINEERING_RECOVERY_REPORT.md`).

### Changed
- Synchronized `README.md`, `docs/RESULTS.md`, `docs/dataset_card.md`, and `docs/model_card.md` exclusively from canonical evaluation artifacts.
- Removed redundant duplicate `tokenizer.json`, `vocab.json`, and `merges.txt` copies from derived quantized candidate directories, resolving them from canonical `models/qwen25_05b_lora_seed42/` via `ModelLoader.load_tokenizer`.
- Fixed `tests/test_extended.py` to write test outputs to temporary pytest directories instead of dirtying tracked repository artifacts.
- Archived legacy `nexus-v1.0` telemetry rows cleanly under `monitoring/archive/`.

### Security
- Quoted `"llama-cpp-python>=0.2.80"` in `Dockerfile` (fixing shell redirection bug in multi-dependency `pip install`).
- Hardened non-root runtime user and minimal `.dockerignore` context across Python and Next.js containers.
