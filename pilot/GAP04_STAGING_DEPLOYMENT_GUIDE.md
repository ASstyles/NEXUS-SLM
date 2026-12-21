# NEXUS-SLM GAP-04 Staging Deployment Guide (`AUTHORIZED_STAGING`)

**Compose Stack:** [`docker-compose.staging.yml`](file:///c:/Users/avira/Desktop/NEXUS-SLM/docker-compose.staging.yml)  
**Ingress Proxy:** [`deploy/nginx/staging_tls13.conf`](file:///c:/Users/avira/Desktop/NEXUS-SLM/deploy/nginx/staging_tls13.conf)  
**Preflight CLI:** [`scripts/deployment/run_staging_preflight.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/scripts/deployment/run_staging_preflight.py)  
**Current Traffic Processed (`AUTHORIZED_STAGING`):** `0` staging tickets

---

## 1. Staging Isolation & Architecture Boundaries

| Layer | Configuration | Security Boundary |
|---|---|---|
| Ingress (`nexus-staging-ingress`) | `nginx:1.27-alpine`, port `8443` only | **Strict TLS 1.3 only (`ssl_protocols TLSv1.3`)**; HSTS, `X-Frame-Options: DENY`, `client_max_body_size 1m`; cert renewal monitored `< 14` days via `validate_tls_certificate()` |
| Internal Network | `nexus-staging-internal` (`internal: true`) | API & Redis have no direct public host port exposure; internal NGINX -> API hop is private Docker bridge (require service-mesh mTLS if expanded beyond single host) |
| API Service (`nexus-staging-api`) | Single replica (`NEXUS_REPLICA_COUNT=1`), `1536M` limit | Non-root user (`nexususer`), `cap_drop: [ALL]`, `no-new-privileges: true`; reads `/run/secrets` Vault mounts read-only |
| Secret Management (`Vault` + `KMS`) | `src/pilot/secret_manager.py` | Reads `/run/secrets/{NEXUS_ADMIN_KEY,NEXUS_PILOT_HMAC_SALT}`; requires `NEXUS_KMS_KEY_ID`, key rotation, encrypted volume (`shadow-staging-data`), and encrypted backups |
| Rate Limiting (`nexus-staging-redis`) | `redis:7.4-alpine`, `--requirepass`, AOF, `maxclients 256` | Fail-closed sliding window (`RATE_LIMIT_FAIL_CLOSED=true`); cross-node deployments require `rediss://` TLS |
| Persistence (`shadow_store.sqlite3`) | SQLite WAL single-writer (`replica_count=1`) | **Horizontal scaling (`replica_count > 1`) is NOT supported on SQLite WAL** and is blocked by preflight; multi-replica requires migrating shadow tables to external PostgreSQL |

---

## 2. Deployment & Staging Replay Execution Procedure

Execute **only after written partner authorization (`EXT-01`)** and Vault/KMS/TLS/Redis provisioning:
1. Run strict preflight and fail closed on any error:
   ```bash
   python scripts/deployment/run_staging_preflight.py --target AUTHORIZED_STAGING --ping-redis --strict
   ```
2. Launch isolated staging stack:
   ```bash
   docker compose -f docker-compose.staging.yml up -d --build
   ```
3. Verify `GET https://<staging-gateway>:8443/shadow/health` (`200 OK`) and `GET /shadow/status` (`environment_mode=AUTHORIZED_STAGING`, `is_persistent=true`).
4. Replay partner-sanitized staging tickets with signed `X-Nexus-Signature`, confirm `X-Nexus-Ticket-Mutated: false`, verify `ShadowPipeline.verify_audit_chain()`, test QA review queue (`GET /shadow/review/queue`), and capture staging sign-off evidence before requesting production shadow authorization.
