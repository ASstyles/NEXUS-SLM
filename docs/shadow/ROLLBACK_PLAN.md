# Shadow Pilot Rollback & Safe Disengagement Plan

Because shadow deployment is **strictly read-only and asynchronous**, rollback carries **zero risk to live customer-support queues**:

1. **Soft Pause (`< 30s`):** Set `NEXUS_PILOT_AUTHORIZED=false` and restart `nexus-staging-api` (or stop webhook relay). All `/shadow/ingest` calls immediately fail closed with HTTP `403` and `X-Nexus-Ticket-Mutated: false`.
2. **Model/Policy Version Rollback (`< 60s`):** Admin calls `POST /model/rollback?target_version=heuristic_fallback_v3` with Bearer `NEXUS_ADMIN_KEY`; manifest SHA-256 and transition audit log verified (`models/commercial_artifact_manifest.json`).
3. **Container / Stack Rollback:** Pin prior digest image in `docker-compose.staging.yml` and run `docker compose -f docker-compose.staging.yml up -d --no-build`.
4. **Database Recovery:** Restore most recent verified SQLite WAL snapshot via `ShadowPipeline.verify_backup()`, remove stale `-wal`/`-shm` sidecars, and confirm `GET /shadow/audit/verify` returns `valid: true`.
5. **Post-Pilot Decommission:** Execute final encrypted archive (if authorized), run `POST /shadow/purge` per DPA retention SLA, verify `0` residual customer text on ephemeral disks, revoke all admin/HMAC/QA credentials, and issue written deletion certificate.
