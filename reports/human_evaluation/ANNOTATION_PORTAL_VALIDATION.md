# Annotation Portal Validation Report

**Generated (UTC):** `2026-12-27`  
**Status:** **`COMPLETE_VERIFIED`** *(software & local security controls; production TLS 1.3 hosting pending external domain)*

## Verified Portal Capabilities (`evaluation/annotation_dashboard.py` & `evaluation/canonical_store.py`)
- **Authentication & RBAC:** PBKDF2-HMAC-SHA256 (`120,000` rounds) per-reviewer tokens (`nxs_rev_*`), TTL expiry, `hmac.compare_digest`, explicit `ACTIVE` / `REVOKED` / `WITHDRAWN` enforcement, `rotate_reviewer_token()` invalidating old tokens, `revoke_reviewer_token()` wiping stored hash/salt.
- **Reviewer onboarding:** `onboard_reviewer(..., enforce_qualification=True)` enforces consent, COI, no-AI pledge, eligibility verification, `qualification_score >= 8`, and `qualification_safety_passed=True`.
- **Save-and-resume drafts:** `annotation_drafts` table per `(sample_id, annotator_pseudonymous_id)` with assignment ownership check; cleared upon final immutable submission.
- **Immutability & audit trail:** SQLite triggers prevent `DELETE` on `independent_annotations`, `UPDATE` on label/metadata columns, `UPDATE`/`DELETE` on `adjudications`, and `UPDATE`/`DELETE` on `audit_log`; `BEGIN IMMEDIATE` SHA-256 hash chain verified (`valid=true`, `entries=1` on live clean store).
- **Backup, restore & export:** `backup_store()`, `restore_store()` (removes stale `-wal`/`-shm` sidecars, verifies SHA-256 & audit chain), deterministic `csv`/`json`/`jsonl` exports via `export_verified_bundle()` with SHA-256 digest.
- **Legacy bridge:** `api/reviewer_portal.py` `GET /human-eval/v2/canonical/status` redacts local filesystem path and audit head hash.
- **PII protection:** `PrivacyRedactor` scrubs ticket text on hydration AND scrubs `annotator_notes` / adjudication `reasoning` on submission (`0/300` residual triggers in frozen CSV template).
- **Container hardening:** `deploy/annotation_portal/Dockerfile.annotation_portal` + `Caddyfile` + `docker-compose.annotation.yml` verified by `test_annotation_portal_dockerfile_avoids_ds0031_and_preserves_runtime_auth`.
