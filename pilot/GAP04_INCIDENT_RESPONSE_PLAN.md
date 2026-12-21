# NEXUS-SLM GAP-04 Incident Response & Rollback Plan

**Guarantee:** Disabling or restarting NEXUS-SLM shadow inference has **zero** operational impact on the partner's live customer ticketing workflow.

---

## 1. Standard 9-Step Incident Response Protocol

Every operational security or reliability incident follows this sequence:
1. **Detection** (health probes, `/shadow/metrics`, Redis/DB alerts, Vault/cert monitors).
2. **Alert** (notify partner SecOps & NEXUS `incident_responder` on-call).
3. **Immediate Isolation** (block external webhook ingress at NGINX / firewall / partner router).
4. **Shadow Inference Shutdown** (set `NEXUS_SHADOW_SAMPLING_RATE=0.0` or stop `nexus-staging-api`).
5. **Secret Rotation** (if auth/HMAC/Vault compromise suspected: issue new `NEXUS_ADMIN_KEY`, `NEXUS_PILOT_HMAC_SALT`, `NEXUS_STAGING_REDIS_PASSWORD`).
6. **Evidence Preservation** (snapshot encrypted SQLite WAL + JSONL logs + `shadow_events` hash chain before container recycling).
7. **Recovery & Backup Restore** (restore KMS-encrypted snapshot & verify `ShadowPipeline.verify_backup()`).
8. **Revalidation** (re-run `run_staging_preflight.py --strict` and synthetic canary).
9. **Reauthorization** (written sign-off from Partner SecOps & NEXUS SRE Lead prior to resuming traffic).

---

## 2. Failure Mode Playbook (All 13 Required Scenarios)

| Scenario | Detection Signal | Immediate Mitigation & Rollback |
|---|---|---|
| Authentication failure / brute force | Spike in `401`/`403` on `/shadow/*` or admin routes | Rate-limit/block source IP at NGINX ingress; verify `NEXUS_ADMIN_KEY` integrity |
| HMAC signature verification failure | Rejects (`403`) on `X-Nexus-Signature` | Verify partner signer key version; rotate `NEXUS_PILOT_HMAC_SALT` cleanly |
| Redis outage | `RATE_LIMIT_FAIL_CLOSED=true` rejects (`503`) | Restore `nexus-staging-redis`; shadow outage stays isolated from live ticketing |
| Database outage (`shadow_store.sqlite3`) | `counts.db_write_failures > 0` | Stop ingress; restore consistent backup via `ShadowPipeline.verify_backup()` |
| Model loading failure | `model_load_failures_total > 0` / `/ready` degraded | Engage `POST /model/rollback` or `NEXUS_FALLBACK_ONLY=true` |
| PII redaction failure | Reviewer spots unredacted entity in sanitized log | Halt ingestion (`sampling_rate=0.0`), run `POST /shadow/purge`, patch `PrivacyRedactor` |
| Inference timeout | `counts.timeouts > 0` or `failed_inference_rate > 0.01` | Timeout isolation (`3.0s`) logs escalation locally; reduce `NEXUS_SHADOW_SAMPLING_RATE` |
| Audit-chain integrity failure | `verify_audit_chain()["valid"] == false` | Freeze DB volume read-only for forensics; restore last verified KMS backup |
| Excessive latency | `latency_ms.p95 > 400ms` or `p99 > 800ms` | Enable ONNX Runtime FP32 (`threads=4`) or fail over to deterministic rules |
| Abnormal prediction distribution | `category_psi_vs_uniform >= 0.25` (`N >= 20`) | Freeze downstream analytics; trigger QA lead triage audit |
| Unauthorized access attempt | Unexpected caller IP / admin token misuse | Revoke all tokens, rotate Vault secrets, preserve audit logs |
| Secret compromise | Exposed key/salt suspected | Follow Step 5 immediate rotation; invalidate prior credentials |
| Storage exhaustion | Disk threshold alert / `prediction_write_failures > 0` | Execute `POST /shadow/purge` per 30-day retention policy; expand encrypted PVC |
