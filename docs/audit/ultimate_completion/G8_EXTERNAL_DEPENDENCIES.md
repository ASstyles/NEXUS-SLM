# G8 External Dependencies

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `cat evidence/shadow/g8_preflight_12_matrix.json`
- **Primary Evidence:** `evidence/shadow/g8_preflight_12_matrix.json`

---

1. Written partner authorization (`NEXUS_PILOT_AUTHORIZED=true`, `NEXUS_PARTNER_AUTH_REF`).
2. Executed DPA (`NEXUS_DPA_APPROVED=true`).
3. High-entropy `NEXUS_ADMIN_KEY` & approved `ALLOWED_ORIGINS`.
4. Persistent `NEXUS_PILOT_HMAC_SALT` (`>=32` chars) & `NEXUS_PILOT_REQUIRE_SIGNATURE=true`.
5. CA-signed TLS 1.3 certificate & private key mounted at `/etc/nexus-staging/certs`.
6. KMS key ARN/URI (`NEXUS_KMS_KEY_ID`) + encryption at rest/backup.
7. External Vault/secret agent populating `/run/secrets` (`vault_*` sources).
8. Live Redis TLS (`rediss://`) instance with auth + `strict_reject` fail-closed rate limiting.
9. Staffed QA reviewer roster (`>=1` `shadow_reviewer` + `>=1` `shadow_lead`).
10. `5,000` authorized real tickets across `>= 14` continuous observation days.
