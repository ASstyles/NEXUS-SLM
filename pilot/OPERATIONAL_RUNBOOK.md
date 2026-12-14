# NEXUS-SLM Shadow Pilot Operational Runbook

**Deployment State:** `READY FOR AUTHORIZED DEPLOYMENT — NOT YET RUNNING IN PRODUCTION`

---

## 1. Service Startup, Secrets & Health Verification

### Mandatory Environment Variables (Authorized Staging / Production Shadow)
```bash
NEXUS_ENV=production
ACTIVE_MODEL_VERSION=dual_stream_gated_muril
NEXUS_ENFORCE_ADMIN_AUTH=true
# Generate secrets cleanly via: python -c "import secrets; print(secrets.token_urlsafe(32))"
NEXUS_ADMIN_KEY=<32+ char admin API key from KMS/Vault>
NEXUS_PILOT_HMAC_SALT=<32+ char persistent HMAC secret from KMS/Vault>
NEXUS_PILOT_HMAC_KEY_VERSION=v1
NEXUS_PILOT_HMAC_SALT_PREVIOUS=        # set only during controlled rotation windows
NEXUS_PILOT_REQUIRE_SIGNATURE=true     # recommended for webhook mirroring
NEXUS_PILOT_ENVIRONMENT_MODE=AUTHORIZED_STAGING   # set AUTHORIZED_PRODUCTION_SHADOW only after sign-off
NEXUS_PILOT_AUTHORIZED=false                      # set true only with written authorization
NEXUS_SHADOW_LOG_DIR=/var/log/nexus-shadow
NEXUS_SHADOW_SAMPLING_RATE=1.0
NEXUS_SHADOW_RETENTION_DAYS=30
NEXUS_SHADOW_MAX_RETRIES=1
```

### Health & Readiness Checks
- **Minimal Public Shadow Health Probe:** `GET /shadow/health` -> HTTP `200` (`status="ok"`, `shadow_mode=true`, zero secrets/metrics)
- **Service Liveness / Readiness:** `GET /live` and `GET /ready` -> HTTP `200`
- **Authenticated Shadow Status:**
  ```bash
  curl -fsS https://<gateway>/shadow/status \
    -H "Authorization: Bearer $NEXUS_ADMIN_KEY"
  ```
  Confirm `customer_action_blocked: true`, `hmac_persistence.is_persistent: true`, and correct `environment_mode`.

---

## 2. Monitoring Endpoints & Alert Thresholds

Poll `GET /shadow/metrics` (`-H "Authorization: Bearer $NEXUS_ADMIN_KEY"`) continuously:

| Signal | Metric Path | Warning Threshold | Action |
|---|---|---|---|
| Failed Inference Rate | `failed_inference_rate` | `> 0.01` (1%) | Inspect sanitized errors (`timeouts` vs `errors`); verify model artifact checksum & memory |
| Unsupported / Malformed Outputs | `counts.unsupported_inputs` | `> 0` sustained | Audit fallback/model output validity logs in `shadow_predictions` |
| P95 / P99 Latency | `latency_ms.p95`, `latency_ms.p99` | `P95 > 400ms` / `P99 > 800ms` | Inspect CPU contention / batch sizing / worker memory |
| Queue Backpressure | `counts.backpressure_drops` | `> 0` | Lower `NEXUS_SHADOW_SAMPLING_RATE` (e.g. `0.25`) or scale workers |
| Persistence Write Failures | `resource_utilization.resource_failures` | `> 0` | Check disk capacity, WAL lock contention & mount permissions immediately |
| Category Distribution Drift | `drift_indicators.category_psi_vs_uniform` | `PSI >= 0.25` (with `N >= 20`) | Compare recent prediction mix vs V5 reference distribution |
| Human Override Rate & Backlog | `human_review.human_override_rate`, `pending_review_backlog` | `override_rate > 0.15` over >=50 reviews | Audit disagreements in `shadow_reviews` and escalate to QA lead |

---

## 3. Operational Procedures: Retention, Backup/Restore, Key Rotation & Rollback

### A. Database Backup & Recovery (`shadow_store.sqlite3`)
Because SQLite runs in WAL mode (`PRAGMA journal_mode=WAL`), create consistent online backups using SQLite's online backup API rather than copying raw files mid-write:
```bash
python -c "import sqlite3; src=sqlite3.connect('/var/log/nexus-shadow/shadow_store.sqlite3'); dst=sqlite3.connect('/var/backups/nexus-shadow/shadow_store_$(date -u +%Y%m%dT%H%M%SZ).sqlite3'); src.backup(dst); dst.close(); src.close()"
```
Verify audit chain integrity after restore:
```bash
python -c "from src.pilot.shadow_pipeline import ShadowPipeline; p=ShadowPipeline(predictions_log_path='/var/log/nexus-shadow/shadow_predictions.jsonl'); print(p.verify_audit_chain())"
```

### B. Controlled HMAC Secret Rotation
1. Generate a new secret (`python -c "import secrets; print(secrets.token_urlsafe(32))"`).
2. Set `NEXUS_PILOT_HMAC_SALT_PREVIOUS` to the retiring `v1` secret, set `NEXUS_PILOT_HMAC_SALT` to the new `v2` secret, and increment `NEXUS_PILOT_HMAC_KEY_VERSION=v2`.
3. Rolling-restart the API; existing webhook signatures and previous `anon_*` pseudonyms continue validating via `verify_ticket_pseudonym` / `verify_payload_signature` while new rows tag `hmac_key_version="v2"`.
4. After the 30-day retention window expires, unset `NEXUS_PILOT_HMAC_SALT_PREVIOUS`.

### C. Enforcing Data Retention Pruning
```bash
curl -fsS -X POST https://<gateway>/shadow/purge \
  -H "Authorization: Bearer $NEXUS_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"retention_days": 30}'
```

### D. Emergency Deactivation (Kill Switch) & Model Rollback
1. Stop forwarding webhook events at the helpdesk router or set `NEXUS_SHADOW_SAMPLING_RATE=0.0`.
2. Preserve `shadow_store.sqlite3` and JSONL logs on encrypted storage before recycling pods.
3. To roll back active neural weights:
   ```bash
   curl -fsS -X POST "https://<gateway>/model/rollback?target_version=<verified_version>" \
     -H "Authorization: Bearer $NEXUS_ADMIN_KEY"
   ```
   Confirm `GET /ready` returns HTTP `200`.
