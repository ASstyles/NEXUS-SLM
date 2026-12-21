# NEXUS-SLM Shadow Pilot Readiness Checklist

**Current Readiness Gate Status:** `READY FOR AUTHORIZED DEPLOYMENT — NOT YET RUNNING IN PRODUCTION`  
**Live Production Tickets Processed:** `0` | **Authorized Staging Tickets:** `0` | **Local Synthetic Simulation Tickets:** `10`

---

## 1. Security, Infrastructure & Operations Checklist

| Check ID | Domain | Control / Deliverable | Implementation & Evidence | Status | Owner / Remaining Dependency |
|---|---|---|---|---|---|
| `SEC-01` | Security | Admin authentication & authorization on `/shadow/{status,metrics,ingest,review,purge}` (`TD-06`) | `api/shadow.py` + `api/auth.py` (`Depends(verify_admin_access)`); minimal non-sensitive `GET /shadow/health` | `VERIFIED` (`tests/test_phase4_shadow_security.py`) | Production secret `NEXUS_ADMIN_KEY` provisioned via KMS (`EXT-03`) |
| `SEC-02` | Security | Persistent `>= 32`-char HMAC secret + fail-closed staging/prod validation (`TD-07`) | `src/utils/config.py::validate_hmac_secret` + `ShadowPipeline.__init__` | `VERIFIED` (`tests/test_phase4_shadow_security.py`) | Inject `NEXUS_PILOT_HMAC_SALT` from Vault/KMS before activating staging/prod (`EXT-03`) |
| `SEC-03` | Security | Constant-time webhook signature verification & controlled key rotation | `ShadowPipeline.verify_payload_signature`, `verify_ticket_pseudonym`, `NEXUS_PILOT_HMAC_KEY_VERSION`, `NEXUS_PILOT_HMAC_SALT_PREVIOUS` | `VERIFIED` | Configure partner webhook signer with shared `NEXUS_PILOT_HMAC_SALT` if `NEXUS_PILOT_REQUIRE_SIGNATURE=true` |
| `SEC-04` | Security | PII & credential redaction (names, addresses, account IDs, cards, emails, phones, OTP/keys) + log isolation | `src/pilot/privacy_redactor.py` + `sanitize_metadata()` + scrubbed error/review persistence | `VERIFIED` (`evidence/shadow_pilot/local_simulation_results.json`, pytest) | Automated regex limits documented (`pilot/SECURITY_AND_PRIVACY.md`) |
| `SEC-05` | Security | Secure logging & zero secret leakage in error/status/metrics payloads | Verified non-leakage in `tests/test_phase4_shadow_security.py` | `VERIFIED` | Host log shipper access restricted to SRE/SecOps |
| `SEC-06` | Security | Data protection & encryption in transit / at rest + retention purge | `POST /shadow/purge` (JSONL + SQLite atomic pruning) | `IMPLEMENTED` / `TESTED` | TLS 1.3 ingress proxy & AES-256 disk/KMS volume (`EXT-02`, `EXT-03`) |
| `INF-01` | Infrastructure | Deployment configuration validation (`AppConfig.validate`) & Docker non-root packaging | `src/utils/config.py`, `Dockerfile`, `.env.example` | `VERIFIED` | Deploy container with staging/prod env secrets (`EXT-02`, `EXT-03`) |
| `INF-02` | Infrastructure | Transactional database persistence & idempotency (`UNIQUE(environment_mode, idempotency_key)`) | `shadow_store.sqlite3` (`shadow_predictions`, `shadow_escalations`, `shadow_reviews`, hash-chained `shadow_events`) | `VERIFIED` (`tests/test_phase4_shadow_security.py`) | Persistent PVC/volume backup schedule configured (`pilot/OPERATIONAL_RUNBOOK.md`) |
| `INF-03` | Infrastructure | Restart recovery & environment counter isolation | `_hydrate_state_from_db()` strictly scoped by `environment_mode` | `VERIFIED` | Single-node SQLite WAL verified; multi-replica deployment requires external DB or single-writer shard |
| `INF-04` | Infrastructure | Observability (ingestion, latency P50/P95/P99, PSI drift, unsupported inputs, backlog, CPU/RSS, resource failures) | `ShadowPipeline.get_operational_metrics()`, `GET /shadow/metrics` | `VERIFIED` | Hook Grafana/Prometheus/PagerDuty alerts to staging cluster (`EXT-02`) |
| `INF-05` | Infrastructure | Failure & timeout isolation, bounded retries, rate limiting, and payload caps | `asyncio.wait_for`, `max_inference_retries`, `MaxRequestBodySizeMiddleware`, `RateLimitingMiddleware` | `VERIFIED` | Distributed Redis `rediss://` provisioned for multi-replica prod rate limiting |
| `OPS-01` | Operations | Authorized read-only ticket integration + DPA sign-off | Structural block `execute_customer_action` raises `PermissionError`; `X-Nexus-Ticket-Mutated: false` | `BLOCKED_EXTERNAL_AUTHORIZATION` | Written partner authorization & DPA (`EXT-01`) |
| `OPS-02` | Operations | Reviewer availability & review SLA workflow | `POST /shadow/review`, `pilot/REVIEWER_GUIDELINES.md`, `pending_review_backlog` tracking | `BLOCKED_EXTERNAL_INFRASTRUCTURE` | Partner QA reviewer roster & on-call assignment (`EXT-04`) |
| `OPS-03` | Operations | Incident handling, rollback, and approved retention procedures | `pilot/OPERATIONAL_RUNBOOK.md`, `/model/rollback`, `/shadow/purge` | `VERIFIED` | Partner ops team walkthrough during staging sign-off (`EXT-05`) |

---

## 2. Go / No-Go Activation Rule

Production status (`LIVE_PRODUCTION_SHADOW_PILOT` / `RUNNING IN AUTHORIZED PRODUCTION SHADOW MODE`) may **only** be enabled after all external gates (`EXT-01` through `EXT-05`: written authorization/DPA, TLS/storage infra, Vault/KMS secret injection, QA reviewer roster, and verified `AUTHORIZED_STAGING` replay with `failed_inference_rate < 0.01` and `latency_ms.p95 <= 500ms`) have signed evidence.
