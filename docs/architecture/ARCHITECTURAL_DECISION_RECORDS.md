# Architectural Decision Records (ADRs)

## ADR-001: Retain Deterministic Fallback (`HumanEscalationPolicy V3.1`) as Default Runtime
- **Status:** Accepted (Active)
- **Context:** Best multilingual neural model (`v1_arm4_ml5x_full_ft_ep8`) achieves `0.7804` Macro-F1 (below `0.85` `G2` target) and fails `G5` (`hrc_056` FN in 4/5 seeds).
- **Decision:** Keep `HumanEscalationPolicy V3.1` + `rules.py` as default production tier (`confidence=null`, `confidence_status="unavailable"`). Keep all neural models `EXPERIMENTAL_NOT_PROMOTED`.
- **Consequences:** Zero unauthorized neural promotion; fast CPU latency (`1.628 ms` P95 local benchmark); deterministic escalation preserved.

## ADR-002: SQLite WAL + Hash-Chained Audit Logs Instead of PostgreSQL/SQLAlchemy
- **Status:** Accepted (Single-Node Pilot Scope)
- **Context:** Pilot shadow storage and GAP-02 blind annotation portal must run reproducibly with minimal operational footprint and immutable auditability.
- **Decision:** Use Python stdlib `sqlite3` in `WAL` mode (`busy_timeout=15000`), `BEFORE UPDATE`/`BEFORE DELETE` immutability triggers, and SHA-256 hash chains. Enforce a preflight hard guard blocking `NEXUS_REPLICA_COUNT > 1` on `sqlite_wal`.
- **Consequences:** Simple deployment, verified online backup/restore, zero ORM magic. Horizontal multi-writer scaling requires migrating to PostgreSQL in a future ADR.

## ADR-003: Bearer `NEXUS_ADMIN_KEY` & PBKDF2-HMAC-SHA256 Reviewer Tokens (No JWT)
- **Status:** Accepted
- **Context:** Admin operations serve a single control plane; blind reviewers need revocable, cohort-scoped, TTL-limited credentials.
- **Decision:** Use constant-time `hmac.compare_digest` Bearer key for admin routes and salted PBKDF2-HMAC-SHA256 (`120,000` iter) stored hashes for reviewer tokens with immediate revocation/rotation.
- **Consequences:** Immediate revocation works without token denylists or external IdPs.

## ADR-004: Strict Fail-Closed Authorization on Non-Local Shadow Ingestion
- **Status:** Accepted (Implemented in `feat/nexus-slm-comprehensive-closure`)
- **Context:** Audit revealed `ShadowPipeline.ingest_ticket()` checked persistent HMAC salt length on staging/prod init, but did **not** reject ingestion when `authorization_granted=False`.
- **Decision:** Reject ingestion with `("AUTHORIZATION_REQUIRED", False)` in `ShadowPipeline.ingest_ticket()` and HTTP `403 Forbidden` in `api/shadow.py` whenever `environment_mode` is `AUTHORIZED_STAGING` or `AUTHORIZED_PRODUCTION_SHADOW` and `authorization_granted` is `False`.
- **Consequences:** Eliminates accidental unauthorized staging/production ingestion; `LOCAL_SIMULATION` remains isolated for local software tests.

## ADR-005: Separate `CC-BY-NC-SA-4.0` and `LICENSE_UNVERIFIED` Data Into Isolated Subset
- **Status:** Accepted (Implemented in `feat/nexus-slm-comprehensive-closure`)
- **Context:** `1,476` V5 records derive from `CC-BY-NC-SA-4.0` tweets and `285` lack archived commercial licenses locally (`ml-hub/flipkart-reviews`, `ai4bharat/IndicSentiment`).
- **Decision:** Keep frozen `data/v5/` untouched for research reproducibility, and materialize `data/v5_commercial_subset/` excluding all `1,476` NC-SA + `285` `LICENSE_UNVERIFIED` rows, accompanied by a machine-readable manifest and classical benchmark.
- **Consequences:** Honest commercial-use boundary; discloses that real public Hindi/Hinglish coverage is zero until upstream licenses are legally verified or permissively licensed replacements are acquired.
