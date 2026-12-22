# Architecture Simplification Report

See canonical documents under [`docs/architecture/`](../../architecture/):
- [`SYSTEM_ARCHITECTURE.md`](../../architecture/SYSTEM_ARCHITECTURE.md)
- [`COMPONENT_JUSTIFICATION.md`](../../architecture/COMPONENT_JUSTIFICATION.md)
- [`ARCHITECTURAL_DECISION_RECORDS.md`](../../architecture/ARCHITECTURAL_DECISION_RECORDS.md)
- [`FAILURE_MODES.md`](../../architecture/FAILURE_MODES.md)

## Summary of Decisions & Changes

- **Zero new runtime frameworks or dependencies added.**
- **Accurately documented real stack:** FastAPI + Bearer `NEXUS_ADMIN_KEY` + PBKDF2-HMAC-SHA256 reviewer tokens + SQLite WAL + Redis Lua rate limiter + Next.js `16.5.1` (explicitly noting non-use of JWT, Argon2id, SQLAlchemy, Alembic).
- **Fixed stale script trace:** Updated `"SmolLM Tokenizer (ChatML template applied)"` in `scripts/deployment/run_final_e2e_validation.py`.
- **Preserved immutable historical evidence:** Kept `data/v2*`, `data/v3*`, `data/v4/`, `data/v5/`, `experiments/`, and `docs/archive/` untouched.
- **No dead-code deletions performed without proof**; legacy scripts explicitly classified in `COMPONENT_JUSTIFICATION.md`.
