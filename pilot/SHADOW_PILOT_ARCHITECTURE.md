# NEXUS-SLM Shadow Pilot Architecture

**Deployment Status:** `READY FOR AUTHORIZED DEPLOYMENT — NOT YET RUNNING IN PRODUCTION`  
**Permitted Operating Modes:** `LOCAL_SIMULATION` (active local verification) | `AUTHORIZED_STAGING` | `AUTHORIZED_PRODUCTION_SHADOW`  
**Customer Impact Guarantee:** Zero automated ticket replies, closures, priority overrides, or customer-facing actions.

---

## 1. End-to-End Hardened Shadow Architecture & Trust Boundaries

```
[Authorized Helpdesk Webhook / Replay Stream]
        │  TLS 1.2+/1.3 ingress -> Bearer Auth (`api.auth.verify_admin_access`)
        │  Optional Webhook Signature (`X-Nexus-Signature` + `X-Nexus-Timestamp`)
        ▼
[1. Secure Ticket Ingestion & Request Validation]
        │  `api/shadow.py` -> `POST /shadow/ingest` (Pydantic null-byte/blank/bounds, `MaxRequestBodySizeMiddleware` <= 64 KB)
        ▼
[2. Rate Limiting, Environment Isolation & Idempotent Dedup]
        │  `RateLimitingMiddleware` + `ShadowPipeline` `idempotency_key` (`_dedup_cache` + SQLite `UNIQUE(environment_mode, idempotency_key)`)
        ▼
[3. PII Detection, Metadata Scrubbing & Persistent HMAC Pseudonymization]
        │  `PrivacyRedactor.redact_sensitive_data()` + `sanitize_metadata()` + salted HMAC-SHA256 (`anon_*`, versioned key)
        ▼
[4. Bounded Async Queue & Backpressure]
        │  `asyncio.Queue(maxsize=500)`; full queue drops with `BACKPRESSURE_DROPPED` (never blocks upstream helpdesk)
        ▼
[5. Timeout- & Retry-Isolated Model Inference]
        │  `asyncio.wait_for(asyncio.to_thread(...), timeout=3.0s)` + bounded transient retries (`max_inference_retries`)
        │  Output schema & NaN/OOB validation -> malformed outputs flagged `output_validity=false` & `requires_human=true`
        ▼
[6. Policy & Confidence / Uncertainty Evaluation]
        │  `HumanEscalationPolicy.evaluate_escalation()` + `assess_safety_risk()`
        ▼
[7. Transactional SQLite WAL Storage + Hash-Chained Audit + Segregated JSONL Logs]
        │  `shadow_store.sqlite3` (`shadow_predictions`, `shadow_escalations`, `shadow_reviews`, hash-chained `shadow_events`)
        │  Synced with bounded JSONL logs (`shadow_predictions.jsonl`, `shadow_escalations.jsonl`, `shadow_reviews.jsonl`)
        │  Restart hydration restores counters & dedup keys strictly filtered by `environment_mode`
        ▼
[8. Admin-Protected Observability & Minimal Public Health Probe]
        │  Public non-sensitive `GET /shadow/health`
        │  Admin-protected `GET /shadow/status` & `GET /shadow/metrics` (`verify_admin_access`)
        │  Ingestion counts, latency P50/P95/P99, PSI drift, unsupported inputs, review backlog, CPU/RSS, per-env totals
        ▼
[9. Human Reviewer Concordance & Override Workflow]
        │  `POST /shadow/review` (admin-protected, PII-scrubbed notes) -> `human_override_rate` & backlog update
        ▼
[10. Retention Enforcement]
           `POST /shadow/purge` enforces `retention_days` atomically across JSONL + SQLite tables + `RETENTION_PURGE` audit event
```

---

## 2. Explicit Separation Between Simulated, Staging, and Production Environments

| Mode | Configuration (`NEXUS_PILOT_ENVIRONMENT_MODE`) | HMAC Requirement | Authorization Flag (`NEXUS_PILOT_AUTHORIZED`) | Meaning & Guardrail |
|---|---|---|---|---|
| `LOCAL_SIMULATION` | `LOCAL_SIMULATION` (default) | Optional (`hmac_salt` recommended; ephemeral warning otherwise) | `false` | Replays synthetic/test tickets locally. Strictly isolated SQLite/metric counters; never counted as staging or production. |
| `AUTHORIZED_STAGING` | `AUTHORIZED_STAGING` | **Mandatory persistent `>= 32` char secret** | `false` / `true` | Mirrored traffic in a partner sandbox ticketing instance under written staging sign-off. Fails closed if secret missing/weak. |
| `AUTHORIZED_PRODUCTION_SHADOW` | `AUTHORIZED_PRODUCTION_SHADOW` | **Mandatory persistent `>= 32` char secret** | `true` | Active production mirroring under formal authorization. Only this mode may report live production counts. |

---

## 3. Structural Non-Mutation Enforcement

1. `ShadowPipeline.execute_customer_action(...)` unconditionally raises `PermissionError` (`CRITICAL SAFETY VIOLATION`).
2. `POST /shadow/ingest` sets HTTP headers `X-Nexus-Shadow-Mode: true` and `X-Nexus-Ticket-Mutated: false` and returns `customer_ticket_mutated: false`.
3. Zero external ticketing write clients (Zendesk, Freshdesk, Jira, Salesforce write SDKs) exist in source or dependencies (`pyproject.toml`).
