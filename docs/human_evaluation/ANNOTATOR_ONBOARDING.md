# GAP-02 Annotator & Study Coordinator Onboarding Runbook

**Portal Code:** [`evaluation/annotation_dashboard.py`](../../evaluation/annotation_dashboard.py) | **Deployment Stack:** [`deploy/annotation_portal/`](../../deploy/annotation_portal/)

---

## 1. Coordinator Setup Checklist (Before Sending Tokens)

1. Confirm signed ethics/IRB approval and funding (`[TBD]`).
2. Generate high-entropy `NEXUS_ADMIN_KEY` (≥ 32 chars) via `src.utils.config.generate_secure_admin_key()`; inject via secret manager / Vault (never commit to Git).
3. Start the hardened TLS 1.3 portal (`deploy/annotation_portal/docker-compose.annotation.yml`) or run locally for staging verification:
   ```bash
   NEXUS_ENV=production NEXUS_ADMIN_KEY="<from-vault>" \
     python evaluation/annotation_dashboard.py \
     --csv evaluation/annotation_dataset_template.csv \
     --port 8510 --require-auth
   ```
   *(In `production`, refusing `--require-auth` fails closed at startup.)*
4. Onboard each qualified reviewer (`POST /api/admin/reviewers/onboard` with Bearer `NEXUS_ADMIN_KEY`):
   - Include `coi_declared=true`, `no_ai_agreed=true`, `eligibility_verified=true`, `qualification_score`, `qualification_safety_passed=true`, and `token_ttl_hours` (e.g., `336` for 14 days).
   - Deliver the returned one-time `nxs_rev_...` token over an encrypted channel (never Slack/email plaintext logs). The server stores only PBKDF2-HMAC-SHA256 salted hashes.
5. Run balanced blind assignment: `POST /api/admin/assign/balanced` (`{"seed": 42}`).

## 2. Reviewer First-Login Walkthrough

1. Open the HTTPS portal URL provided by the coordinator (`https://[TBD-portal-domain]`).
2. Enter your **Pseudonymous Reviewer ID** and personal **Reviewer Token** (kept in browser memory only — cleared on logout or tab close).
3. Click **Check My Progress** to confirm your assigned queue (`100` items for primary reviewers).
4. Click **Fetch Next Assigned Blind Ticket** -> **Accept Assignment** -> label all 5 fields -> optionally **Save Draft** -> **Submit Blind Annotation**.
5. Report suspected PII or corrupted text using `FLAG_QUESTIONABLE: ...` in Notes and notify `[TBD — Coordinator Contact]`.

## 3. Lifecycle Operations & Recovery

- **Token rotation / revocation:** `POST /api/admin/reviewers/rotate-token` or `POST /api/admin/reviewers/revoke` immediately invalidates the old token without deleting submitted annotations.
- **Voluntary withdrawal:** `POST /api/admin/reviewers/withdraw` preserves immutable prior submissions, removes drafts, and releases unsubmitted slots for reassignment.
- **Backup & integrity check:** `POST /api/admin/backup` (online SQLite WAL snapshot + SHA-256) and `GET /api/admin/audit/verify`.
- **Reproducible verified export:** `GET /api/admin/export?fmt=json&include_integrity=true` returns SHA-256 checksum, audit-chain status, and synthetic-provenance verification (also emitted as `X-Nexus-Export-SHA256` and `X-Nexus-Audit-Chain-Valid` headers on every export).
- **Live IAA refresh:**
  ```bash
  python evaluation/inter_annotator_agreement.py \
    --csv evaluation/annotation_dataset_template.csv \
    --output-json evaluation/iaa_summary.json \
    --output-md evaluation/human_evaluation_report.md
  ```
