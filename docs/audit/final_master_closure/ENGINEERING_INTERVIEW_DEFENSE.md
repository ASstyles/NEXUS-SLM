# NEXUS-SLM — Engineering Interview Defense

**Verified Against Repository HEAD:** `f8ec485`  
**Rule:** Every technology, number, and trade-off below is verified against actual repository code — zero aspirational buzzwords.

---

## 1. Core Architectural Thesis (30-Second Pitch)

> *"NEXUS-SLM solves multilingual (English, Devanagari Hindi, Romanized Hinglish) support ticket triage under hard safety and CPU-latency constraints. Instead of promoting an under-gated neural model, the system runs a deterministic safety-gated fallback (`HumanEscalationPolicy V3.1`, `1.628 ms` CPU P95 local benchmark, `confidence=null`) in production mode, wraps opt-in neural encoders (`MuRIL`/`HingRoBERTa`/dual-stream) with strict `G1–G8` promotion gates, and keeps operational complexity minimal: FastAPI, stdlib `sqlite3` WAL with hash-chained audit logs, Redis Lua rate limiting, PBKDF2-HMAC-SHA256 reviewer tokens, and a Next.js 16 dashboard."*

---

## 2. Technology-by-Technology Defense

| Decision | Why Chosen / Problem Solved | Operational Cost | Alternatives Considered | Failure Mode & Mitigation | Honest Trade-Off |
|---|---|---|---|---|---|
| **Deterministic Fallback (`HumanEscalationPolicy V3.1`) as Default** | Best 5-seed neural model (`v1_arm4`) reached `0.7804` ML Macro-F1 (gap `-0.0696` vs `0.85` `G2`) and regressed on Devanagari `hrc_056` (`G5` fail in 4/5 seeds). | Lower Natural Macro-F1 (`0.4010` vs `0.8657` `hing_roberta_cls`) and higher escalation volume. | Auto-promoting `hing_roberta_cls` (violates `G2`/`G5` governance). | Ambiguous tickets over-escalate (`confidence=null`, `requires_human=true`). | Trades automation rate for zero unauthorized promotion and deterministic safety recall. |
| **FastAPI + Pydantic v2 (`api/`)** | Strict request/response contracts (`1–4000` chars, closed 14-class taxonomy), automatic OpenAPI docs, async middleware stack across `45` routes. | ASGI worker tuning; in-process middleware overhead. | Flask/Django (weaker native typed schemas or heavier batteries). | Oversized/malformed inputs rejected with sanitized JSON (`422`) and `sanitize_pii()`. | Slight boilerplate for sync PyTorch inference wrapped via executor/concurrency guard. |
| **No JWT / OAuth2 — Constant-Time Bearer `NEXUS_ADMIN_KEY`** | Admin routes (`/model/rollback`, `/shadow/*`, `/human-eval*`) serve a single control plane. `hmac.compare_digest` avoids timing leaks; startup fails closed if missing/placeholder/`<32` chars in prod. | Operator must distribute/rotate one shared secret via Vault/env (no per-admin audit identity). | JWT / OAuth2 / SAML (adds IdP ops + revocation denylist overhead for one service). | Missing/bad key -> immediate `401`/`403`; prod startup crashes on placeholder keys. | Simplicity & instant revocation beat federated SSO at single-service pilot scale. |
| **PBKDF2-HMAC-SHA256 (`120,000` iter) Reviewer Tokens** | Pseudonymous blind reviewers need scoped, expiring, immediately revocable tokens without extra C/native dependencies. | CPU cost per auth check (~tens of ms); weaker ASIC/GPU resistance than Argon2id if low-entropy passwords were used. | Argon2id / bcrypt (better for human-chosen passwords; unnecessary here for `secrets.token_urlsafe(24)` high-entropy tokens). | Expired, revoked, or COI-conflicting tokens return `401`/`403`; DB immutable triggers block edits. | High-entropy random API tokens eliminate offline brute-force risk, making stdlib PBKDF2 completely sound with zero native build friction. |
| **Stdlib `sqlite3` WAL + Hash-Chained Audit Logs (No SQLAlchemy / Alembic / Postgres)** | Single-node shadow pilot and GAP-02 blind portal need ACID persistence, zero external DB service, online backups, and tamper-evident immutability (`BEFORE UPDATE`/`DELETE` triggers + SHA-256 chain). | **Hard single-writer limit.** Preflight blocks `NEXUS_REPLICA_COUNT > 1` on `sqlite_wal`. Manual inline DDL migrations. | PostgreSQL + SQLAlchemy + Alembic (essential for horizontal multi-writer scale; overkill for single-node pilot). | Corruption/crash mitigated by WAL, `busy_timeout=15000`, hash-chain verifier, and verified online `backup_database()`. | Fastest reproducible local/pilot footprint; **first thing I'd migrate to Postgres** for HA multi-replica writes. |
| **Redis Atomic Lua Rate Limiter (`api/middleware.py`)** | Shared atomic sliding-window rate limiting across workers when `REDIS_URL` is configured. | Extra container (`redis:7.4-alpine`, `256M` limit) in Compose/staging. | In-memory only (fails across multi-worker processes). | Explicit `degraded_local` in-memory fallback (dev) or `strict_reject` fail-closed mode (staging/prod). | Keeps local tests runnable offline while enforcing distributed limits in staging/CI. |
| **Linear-Time `PrivacyRedactor` (`src/pilot/privacy_redactor.py`)** | Strips cards, emails, phone, OTP, PAN, Aadhaar, UPI, API keys, and bearer tokens before storage/logging; avoids ReDoS via non-backtracking linear scanners. | Heuristic regex cannot guarantee 100% recall on unstructured names/addresses. | Cloud DLP SaaS (egresses raw PII to third party, adds latency/cost). | Bounded `MAX_REDACTION_INPUT_CHARS = 100_000` fail-closed cap prevents memory DoS. | Zero external data egress beats marginal recall gains from third-party APIs for privacy-sensitive tickets. |
| **Next.js 16 (Pages Router) + Runtime Proxy (`dashboard/`)** | Interactive UI for triage testing, benchmarks, registry, and monitoring with **runtime** `API_BACKEND_URL` proxy (`/api/backend/[[...path]].ts`) so one image works across envs without build-time URL lock-in. | Small Node container (`4` runtime deps) alongside Python API. | Static HTML (poorer interactive UX); Next App Router (unnecessary RSC complexity for single-page ops UI). | Proxy rejects path traversal (`..`, encoded slashes, cross-origin) and returns `502`/`504` cleanly when API is down. | Clean runtime decoupling and `12/12` route parity with `6/6` passing tests. |
| **PyTorch Opt-In Serving (`weights_only=True`) + HF SHA Pinning** | Mitigates pickle RCE and upstream model mutation (`KNOWN_PINNED_HF_REVISIONS`). | `dual_stream_gated_muril` CPU P95 is `155.644 ms` (`+734.52 MB` RSS) — **fails `150 ms` `G6` gate**. | ONNX Runtime / `llama.cpp` GGUF (supported optionally in `loader.py`/`engine.py`; ONNX requires `transformers<4.58.0` isolation). | Non-finite (`NaN`/`Inf`) logits or missing weights fail closed to `requires_human=true` (or `503` in strict mode). | Preserves research parity & supply-chain security; honest disclosure that dual-stream needs optimization or GPU/ONNX export for SLA. |

---

## 3. Sharp Self-Critique: What I Would Fix First

1. **Break two runtime-to-research import inversions** found by AST audit:
   - Move `detect_underspecified_context()` out of `nexus/v4_builder.py` (called at `api/main.py:591`).
   - Move `_attach_fp32_lora()` out of `nexus/research_runner.py` (called at `src/inference/engine.py:407`).
2. **Eliminate dead/duplicate code:** Archive `src/evaluation/temperature_scaling.py` (duplicates `src/models/calibration.py`) and `src/quantization/quantizer.py` (static config stub). Consolidate the legacy JSONL portal (`api/reviewer_portal.py`) onto the SQLite WAL GAP-02 portal (`evaluation/annotation_dashboard.py`) once external evaluation completes.
3. **At horizontal multi-writer scale:** Migrate `shadow_pipeline.py` and `canonical_store.py` from SQLite WAL to PostgreSQL with managed migrations, and replace the shared `NEXUS_ADMIN_KEY` with per-operator SSO/OIDC for attributed audit logs.
4. **Refresh stale V1 docs (`docs/architecture.md`, `docs/deployment.md`, `docs/inference.md`, `docs/monitoring.md`, `docs/security.md`)** so no reader confuses archived `SmolLM-135M` snapshots with the active V5 fallback-gated system.

---

## 4. Claims I Explicitly Refuse to Make

- *"We use JWT / Argon2 / SQLAlchemy / Alembic / PostgreSQL / Kubernetes."* → **False (`0` AST imports).**
- *"Dual-stream beat single-stream encoders."* → **False.** `hing_roberta_cls` beat dual-stream on V5 CPU latency and matched/exceeded F1; dual-stream is preserved as an honest negative result.
- *"AI Judge V4 replaces human evaluation."* → **False.** `GAP-02A` (`900/900` LLM judge slots) is a surrogate signal; `GAP-02` human evaluation remains `0 / 600` (`0 / 300` paired).
- *"Shadow pilot is live in production."* → **False.** `0 / 5,000` authorized production tickets; only `7` `LOCAL_SIMULATION_UNLABELLED` rows exist locally.
