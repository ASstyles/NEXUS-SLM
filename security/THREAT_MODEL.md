# NEXUS-SLM Formal Threat Model

**Version:** `1.0` (`2026-12-14`)  
**Scope:** FastAPI inference API (`api/`), Shadow Pilot (`src/pilot/`), Annotation Dashboard & Reviewer Portal (`evaluation/`, `api/reviewer_portal.py`), Model Artifact Supply Chain (`src/models/`, `models/`), and Persistence (`SQLite WAL`, `JSONL`, optional `Redis`).

---

## 1. Trust Boundaries & Data Flows

```text
[External Client / Webhook]
       |  TLS terminated at Ingress Reverse Proxy (external responsibility)
       v  (Trust Boundary 1: Payload Size Limit, CORS, Trusted Proxy IP, Rate Limit)
[FastAPI Edge Middleware]  ---> SecurityHeadersMiddleware, MaxRequestBodySizeMiddleware
       |
       +---> Public Paths (/health, /ready, /predict, /shadow/health)
       |        -> Pydantic validation -> sanitize_pii validation logs -> Fallback/Model -> Telemetry
       |
       +---> Admin / Webhook Paths (/shadow/ingest, /shadow/status, /shadow/metrics, /model/rollback, /human-eval*)
                (Trust Boundary 2: Bearer NEXUS_ADMIN_KEY constant-time verify_admin_access + optional X-Nexus-Signature HMAC)
                -> PrivacyRedactor -> Non-invasive Shadow Queue -> Async Inference -> SQLite WAL + Hash-Chained Events
```

---

## 2. Prioritized Threat Matrix

| ID | Asset | Threat | Attack Vector | Preconditions | Impact | Existing Mitigations | Missing Controls / Residual Risk | Remediation & Verification |
|---|---|---|---|---|---|---|---|---|
| **TM-01** | Admin & Governance Endpoints (`/model/rollback`, `/shadow/*`, `/human-eval*`) | Unauthorized control-plane takeover or data disclosure | Forged/missing `Authorization` header, timing attacks, or env-var bypass | Weak or leaked `NEXUS_ADMIN_KEY`, `NEXUS_ENFORCE_ADMIN_AUTH=false` | High: unauthorized rollback, leakage of shadow/eval metrics or records | `verify_admin_access` constant-time `hmac.compare_digest`; production startup rejects weak/short defaults (`>=32` chars); zero `PYTEST_CURRENT_TEST` bypass | Key rotation without downtime still requires secret manager rollout; no per-operator OIDC SSO inside single shared Bearer key | Verified across `18` `TestAdminKeySecurity` tests + `test_admin_auth_enforced_across_all_shadow_endpoints` (`PASSED`). |
| **TM-02** | Customer Support Tickets & Telemetry Logs | PII exposure in error responses, logs, or telemetry files | Malformed JSONL inputs echoing invalid field text, card/email/phone strings inside exception traces | Application error or validation rejection under crafted input | High: GDPR/DPDP PII exposure in application logs or JSONL files | `PrivacyRedactor`, `sanitize_pii()`, `log_ticket_text=False` default, truncated shadow log excerpts | Regex-based PII redaction can miss uncommon free-text names or obscured addresses | **Phase 6 (`SEC-03`):** Scrubbed validation summaries & `TelemetryLogger` `error_msg` via `sanitize_pii()`. Verified (`PASSED`). |
| **TM-03** | Model Weights & HF Supply Chain | Malicious pickle code execution or unpinned upstream weight swap | Compromised remote Hugging Face branch (`main` mutation) or tampered local `.pt` file | `torch.load` without `weights_only=True` or unpinned HF `from_pretrained` without `revision` SHA | Critical: RCE on model load or silent model drift/backdoor | All `src/`, `api/`, `nexus/` `torch.load` calls verified using `weights_only=True`; `trust_remote_code=False`; runtime `manifest_sha256.json` checks | `17` offline research/CLI scripts still lack default commit `revision` pins | **Phase 6 (`SEC-01`):** Added `KNOWN_PINNED_HF_REVISIONS` & `resolve_hf_revision()` to `src/models/loader.py` & `api/main.py`. Verified (`PASSED`). |
| **TM-04** | Blind Human Annotation Integrity | Biasing human labels via leaked model outputs | Annotator calls admin/prediction endpoint or views hidden model metadata in UI response | Shared credentials or overly permissive dashboard API filtering | High: invalidates external benchmark independence (`0/300` protocol) | Separate RBAC (`reviewer` vs `admin`), server-side blind filtering omitting model fields from reviewer views | Requires external operational governance to enforce distinct non-author annotators | Phase 3 suite + `evaluation/ANNOTATION_SECURITY.md` safeguards. |
| **TM-05** | Shadow Ticket Pseudonyms (`ticket_id`) & Webhook Replay | Ticket linkability attack or forged shadow ingestion | Ephemeral/weak HMAC salt loss or forged `POST /shadow/ingest` payload | Missing `NEXUS_PILOT_HMAC_SALT` or disabled webhook signature checks | Medium–High: breaks longitudinal dedup or poisons shadow metrics | Fail-closed persistent HMAC validation (`>=32` chars in staging/prod), constant-time `verify_ticket_pseudonym`, SQLite unique `(environment_mode, idempotency_key)` constraint | Legacy pre-Phase 4 local simulation IDs from ephemeral salts remain non-relinkable | Verified in `test_hmac_fail_closed_in_staging_prod_and_stable_with_rotation` & `test_shadow_backup_verify_restore_and_tamper_detection` (`PASSED`). |
| **TM-06** | Availability / Inference Service | Memory exhaustion or API worker starvation | Large payloads (`>1MB`), request floods, or slow neural CPU requests | Unbounded JSON body or `DISABLE_RATE_LIMIT` left active; deploying heavy CPU neural model without worker sizing | Medium: OOM or P99 latency degradation | `MaxRequestBodySizeMiddleware`, `SlidingWindowRateLimiter` / Redis Lua limiter, trusted-proxy validation | Live multi-worker Redis rate limiter unverified locally (requires live Redis); CPU MuRIL P95 `155.6ms` exceeds `150ms` G6 gate | Fallback `1053.49 req/s` (`tracemalloc` `<32MB`); Redis verified in CI `redis:7.4-alpine` job. |
| **TM-07** | Shadow Persistence & Audit Trail | Silent database tampering or unrecoverable corruption | Direct SQLite table modification or filesystem crash | Compromised local host write access to `shadow_store.sqlite3` | Medium: loss of audit provenance or duplicate processing | SQLite WAL + SHA-256 hash-chained `shadow_events` (`prev_hash -> entry_hash`) | Single-node SQLite lacks built-in remote replication | **Phase 6 (`REL-03`):** Added `backup_database()` + `verify_backup()`, tested full restore & tamper detection (`PASSED`). |
| **TM-08** | HTTP Browser / Proxy Responses | Clickjacking, MIME-sniffing, or cached sensitive admin JSON | Framing API responses or browser caching admin metrics | Browser client or intermediate cache mishandling headers | Low–Medium: stale credential/metric exposure | Security headers added uniformly via `SecurityHeadersMiddleware` (`nosniff`, `DENY`, `no-referrer`, `no-store`, prod `HSTS`) | TLS termination relies on ingress reverse proxy (`nginx`/`Envoy`/cloud LB) | **Phase 6 (`SEC-02`):** Verified by `test_security_headers_middleware_enforced_and_hsts_prod_only` (`PASSED`). |
