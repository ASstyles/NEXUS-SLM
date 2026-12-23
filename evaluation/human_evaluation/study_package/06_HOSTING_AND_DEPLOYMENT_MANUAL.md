# Hosting, Security & Production Deployment Manual — NEXUS-SLM GAP-02

**Portal Version:** `2.2.1` (`evaluation/annotation_dashboard.py` + `evaluation/canonical_store.py`)  
**Deployment Stack:** [`deploy/annotation_portal/`](../../../deploy/annotation_portal/) (`Dockerfile.annotation_portal`, `docker-compose.annotation.yml`, `Caddyfile`)  
**Current Infrastructure State:** `READY_FOR_TLS_PROVISIONED_HOST_DEPLOYMENT` (no public VM, domain, or TLS certificate provisioned in this workspace)

> **Entry-Point Accuracy Note:** The canonical 300-sample portal is served by **`evaluation.annotation_dashboard`** (`build_fastapi_app(...)`), **not** `uvicorn api.reviewer_portal:app` (`api/reviewer_portal.py` exports a FastAPI `APIRouter` only). Always deploy `deploy/annotation_portal/docker-compose.annotation.yml` for external human evaluation.

---

## 1. Host Prerequisites

1. **Compute:** Dedicated Linux VM (minimum `1 vCPU`, `1–2 GB RAM`, `10 GB` encrypted disk). Never use ephemeral Kaggle/Colab notebooks for persistent annotation storage.
2. **Encryption at Rest:** Host volume backing `/srv/gap02/eval` and `/srv/gap02/backups` must use LUKS or cloud-provider volume encryption.
3. **DNS & Firewall:**
   - Domain (`PORTAL_DOMAIN`) DNS `A`/`AAAA` record pointing to the VM.
   - Open TCP `80` and `443` **only** (for ACME TLS 1.3 issuance & HTTPS traffic).
   - **Block port `8510` externally** (container uses `expose`, not `ports`).
4. **Software:** Docker Engine + Docker Compose v2.

---

## 2. Prepare Frozen Data & Environment Secrets

```bash
# 1. Create restricted off-repo directories
sudo mkdir -p /srv/gap02/eval /srv/gap02/backups
sudo chown -R 10001:10001 /srv/gap02/eval /srv/gap02/backups
sudo chmod 700 /srv/gap02 /srv/gap02/eval /srv/gap02/backups

# 2. Copy the frozen 300-sample CSV manifest and verify SHA-256
sudo cp evaluation/annotation_dataset_template.csv /srv/gap02/eval/annotation_dataset_template.csv
sudo chown 10001:10001 /srv/gap02/eval/annotation_dataset_template.csv
sudo chmod 600 /srv/gap02/eval/annotation_dataset_template.csv
sha256sum /srv/gap02/eval/annotation_dataset_template.csv
# Expected: 7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc

# 3. Generate a high-entropy NEXUS_ADMIN_KEY (>= 32 chars)
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

Create `deploy/annotation_portal/.env` (chmod `600`, **NEVER commit to Git**):

```env
PORTAL_DOMAIN=eval.yourdomain.org
NEXUS_ADMIN_KEY=<generated-secret-min-32-chars>
EVAL_DATA_DIR=/srv/gap02/eval
EVAL_BACKUP_DIR=/srv/gap02/backups
NEXUS_PORTAL_RATE_LIMIT_PER_MIN=60
NEXUS_CORS_ORIGINS=
# Recommended: set TRUSTED_PROXIES to Caddy's container IP or Docker bridge subnet
# so unauthenticated requests behind Caddy get distinct per-client rate-limit buckets.
TRUSTED_PROXIES=<caddy-container-ip-or-bridge>
```

---

## 3. Launch & Verify HTTPS Production Stack

```bash
cd deploy/annotation_portal
docker compose -f docker-compose.annotation.yml up -d --build
docker compose -f docker-compose.annotation.yml ps

# Verify HTTPS + TLS 1.3 + security headers
curl -fsS -I "https://${PORTAL_DOMAIN}/health"
curl -fsS "https://${PORTAL_DOMAIN}/api/status"

# Verify fail-closed admin auth (MUST return 401)
curl -i -s "https://${PORTAL_DOMAIN}/api/admin/reviewers" | head -n 5

# Verify authenticated admin access
curl -fsS -H "Authorization: Bearer ${NEXUS_ADMIN_KEY}" "https://${PORTAL_DOMAIN}/api/admin/audit/verify"
```

---

## 4. Day-2 Operations: Reviewer Onboarding, Assignment & Token Lifecycle

All `/api/admin/*` endpoints require `Authorization: Bearer ${NEXUS_ADMIN_KEY}`:

| Operation | Endpoint | Key Notes |
|---|---|---|
| Onboard reviewer | `POST /api/admin/reviewers/onboard` | Pass `consent_acknowledged: true`, `consent_version: "v2.2.0"`, `coi_declared: true`, `no_ai_agreed: true`, `eligibility_verified: true`, `qualification_score` (`>= 8`), `qualification_safety_passed: true`, `token_ttl_hours: 336` (verify externally via `scripts/evaluation/score_reviewer_qualification.py` before calling!) |
| Balanced cohort assignment | `POST /api/admin/assign/balanced` | `{"seed": 42}` creates `600` randomized balanced slots (`100 EN × 2`, `100 HI × 2`, `100 HG × 2`) |
| Single assignment | `POST /api/admin/assign` | Enforces `UNIQUE(sample_id, slot)` and `UNIQUE(sample_id, annotator_pseudonymous_id)` |
| Rotate token | `POST /api/admin/reviewers/rotate-token` | Issues new token & invalidates old immediately |
| Revoke token | `POST /api/admin/reviewers/revoke` | Marks `REVOKED` & wipes token hash; preserves submissions |
| Withdraw reviewer | `POST /api/admin/reviewers/withdraw` | Marks `WITHDRAWN`, deletes drafts & unsubmitted slots, preserves submissions |
| Flag questionable record | `POST /api/admin/flag` | Flags `independent_annotations` non-destructively |
| Verify audit chain | `GET /api/admin/audit/verify` | Validates full SHA-256 hash chain |
| Export records | `GET /api/admin/export?fmt=csv\|json\|jsonl&include_model_predictions=false` | Keep `include_model_predictions=false` during active collection |

> **Security Delivery Rule:** Deliver each reviewer's one-time `api_token` exclusively over an encrypted out-of-band channel. Never log, email in plaintext archives, or commit tokens to Git.

---

## 5. Backups, Disaster Recovery & Rollback

### Automated Daily Online Backup (Cron)
```bash
0 2 * * * curl -fsS -X POST -H "Authorization: Bearer ${NEXUS_ADMIN_KEY}" "https://${PORTAL_DOMAIN}/api/admin/backup" >> /var/log/gap02_backup.log 2>&1
```
Copy `/srv/gap02/backups/*.sqlite3` off-host daily to encrypted object storage (and verify SHA-256 returned by `POST /api/admin/backup`).

### Restore Procedure (Safe WAL Handling)
1. Stop the portal container: `docker compose -f docker-compose.annotation.yml stop annotation-portal`.
2. **Important:** Remove or archive any stale `-wal` and `-shm` sidecar files (`annotation_dataset_template.sqlite3-wal`, `-shm`) **before** replacing the database file (prevents old WAL frames from replaying over a restored snapshot!).
3. Restore via `CanonicalAnnotationStore.restore_store(backup_path, csv_path=..., target_db_path=..., expected_sha256=...)` — verifies SHA-256 and full `audit_log` hash chain.
4. Restart: `docker compose -f docker-compose.annotation.yml start annotation-portal` and re-check `/api/admin/audit/verify`.

### Rollback
- Retain the previous container image tag (`docker tag ...`) before rebuilds.
- Roll back application code only **without** downgrading or truncating `/srv/gap02/eval/annotation_dataset_template.sqlite3`.

---

## 6. Post-Collection Audit & Seal Verification

Once all `600` individual submissions (`300` paired samples) and all disagreements are adjudicated:

```bash
python3 -m evaluation.inter_annotator_agreement \
  --csv /srv/gap02/eval/annotation_dataset_template.csv \
  --output-json evaluation/iaa_summary.json \
  --output-md evaluation/human_evaluation_report.md
```

Verify `category` Cohen's $\kappa \ge 0.80$, `priority` linear-weighted Cohen's $\kappa \ge 0.80$, `provenance_error_count == 0`, `pending_adjudication_count == 0`, and `audit_chain.valid == true`.
