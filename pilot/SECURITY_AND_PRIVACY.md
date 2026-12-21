# NEXUS-SLM Shadow Pilot Security & Privacy Controls

---

## 1. Authentication, Access Controls & Public Health Boundary
- **All Operational Endpoints Protected (`TD-06` Resolved):** `GET /shadow/status`, `GET /shadow/metrics`, `POST /shadow/ingest`, `POST /shadow/review`, and `POST /shadow/purge` enforce `Depends(verify_admin_access)` (`Authorization: Bearer <NEXUS_ADMIN_KEY>` via constant-time `hmac.compare_digest` in `api/auth.py`). Missing credentials return `401`; invalid credentials return `403` without echoing expected secrets or internal configuration.
- **Minimal Public Health Endpoint:** `GET /shadow/health` is intentionally unauthenticated for load-balancer liveness checks and returns only four static booleans/strings (`{"status": "ok", "shadow_mode": true, "customer_action_blocked": true, "pii_redaction_enabled": true}`) — zero counts, zero secrets, zero queue depth, zero RSS memory.
- **Production Configuration Guard:** `src/utils/config.py` validates startup security invariants so insecure defaults (`CORS=*`, `NEXUS_ENFORCE_ADMIN_AUTH=false`, short/placeholder `NEXUS_ADMIN_KEY`, or missing/weak `NEXUS_PILOT_HMAC_SALT` in staging/production) fail closed before serving traffic.

---

## 2. Persistent HMAC Secret Management & Key Rotation (`TD-07` Resolved)
- **Fail-Closed Persistent Secret (`validate_hmac_secret`):** In `AUTHORIZED_STAGING`, `AUTHORIZED_PRODUCTION_SHADOW`, or whenever `authorization_granted=True` / `NEXUS_PILOT_REQUIRE_PERSISTENT_HMAC=true`, `ShadowPipeline` and `AppConfig` require `NEXUS_PILOT_HMAC_SALT` to be explicitly configured with `>= 32` characters and free of placeholder/default values (`KNOWN_INSECURE_KEYS`). Silent ephemeral secret generation in production is eliminated.
- **Constant-Time Verification:** Ticket pseudonyms (`verify_ticket_pseudonym`) and inbound webhook signatures (`X-Nexus-Signature`, verified by `verify_payload_signature` when `NEXUS_PILOT_REQUIRE_SIGNATURE=true` or when provided) use `hmac.compare_digest`.
- **Controlled Key Rotation:** Configure `NEXUS_PILOT_HMAC_KEY_VERSION` (e.g., `v2`), supply the new secret in `NEXUS_PILOT_HMAC_SALT`, and keep the retiring key temporarily in `NEXUS_PILOT_HMAC_SALT_PREVIOUS` during the transition window so both `verify_ticket_pseudonym` and `verify_payload_signature` validate old and new records without service downtime. Each persisted `shadow_predictions` row records its `hmac_key_version`.
- **Honest Limitation on Legacy Ephemeral Records:** Any historical local records generated previously without a persisted `NEXUS_PILOT_HMAC_SALT` (`hmac_salt_source="ephemeral_local_simulation_only"`) **cannot** have their `anon_*` pseudonyms cryptographically re-verified after process restart because the ephemeral in-memory salt is discarded. They are quarantined inside `LOCAL_SIMULATION` logs/tables.

---

## 3. PII Detection, Redaction & Honest Limitations
- **Pre-Queue & Metadata Scrubbing:** `PrivacyRedactor.redact_sensitive_data()` and `PrivacyRedactor.sanitize_metadata()` (`src/pilot/privacy_redactor.py`) scrub payloads **before** queuing, inference, or logging.
- **Covered Identifier Classes:** Payment cards (`[CARD_REDACTED_ENDING_XXXX]`), CVV/CVC (`[CVV_REDACTED]`), email addresses (`[EMAIL_REDACTED]`), phone numbers (`[PHONE_REDACTED]`), UPI VPAs (`[REDACTED_UPI]`), PAN (`[REDACTED_PAN]`), IFSC (`[REDACTED_IFSC]`), Aadhaar (`[REDACTED_AADHAAR]`), API keys / JWTs / Bearer tokens / PEM headers (`[SECRET_TOKEN_REDACTED]` / `[REDACTED_TOKEN]` / `[PRIVATE_KEY_REDACTED]`), passwords & OTPs, URLs, account/customer IDs (`[REDACTED_ACCOUNT_ID]`), street/postal addresses (`[REDACTED_ADDRESS]`), and prefixed/titled person names (`[REDACTED_NAME]`).
- **Exception & Review Note Sanitization:** Error messages saved from failed inference (`error_msg`) and reviewer notes (`record_human_review`) are scrubbed via `PrivacyRedactor.redact_sensitive_data()` prior to persistence, and raw ticket text is never exposed in `/shadow/metrics` or `/shadow/status`.
- **Documented Limitations:** Automated regex/rule redaction is **not** 100% exhaustive — free-form unprefixed personal names (e.g., lowercase casual mentions without honorifics or labels) or novel proprietary ID formats can bypass pattern matching. Production operators must pair automated redaction with minimal retention (`NEXUS_SHADOW_RETENTION_DAYS=30`) and encrypted volumes.

---

## 4. Transactional Storage, Hash-Chained Audit Trail & Encryption
- **Transactional SQLite WAL Store (`shadow_store.sqlite3`):** Persists `shadow_predictions`, `shadow_escalations`, `shadow_reviews`, and append-only SHA-256 hash-chained `shadow_events` (`verify_audit_chain()`).
- **Retention Pruning:** `POST /shadow/purge` prunes expired records older than `retention_days` atomically from both JSONL files and SQLite tables (scoped to active `environment_mode`) and logs a `RETENTION_PURGE` event.
- **Encryption in Transit & At Rest:** Production deployment requires TLS 1.2+/1.3 termination at the ingress proxy (`nginx`/Envoy/ALB), TLS `rediss://` for distributed Redis rate limiting, and KMS/CMEK encrypted disks for `NEXUS_SHADOW_LOG_DIR`.
