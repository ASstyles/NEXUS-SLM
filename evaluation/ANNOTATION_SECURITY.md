# NEXUS-SLM Human Annotation Security & Privacy Architecture

**Module Scope:** `evaluation/canonical_store.py`, `evaluation/annotation_dashboard.py`, `api/reviewer_portal.py`, `evaluation/inter_annotator_agreement.py`

---

## 1. Threat Model & Key Controls

| Control Area | Implemented Mechanism | Verification |
|---|---|---|
| **PII Minimization** | All 300 V5 evaluation tickets pass through `PrivacyRedactor` (`src/pilot/privacy_redactor.py`) prior to entering `annotation_dataset_template.csv` and `CanonicalAnnotationStore`, replacing emails, phones, cards, UPI VPAs, and account IDs with `[REDACTED_*]`. | `evaluation/annotation_dataset_template.csv` schema inspection + `tests/test_evaluation_package.py` |
| **Blind Isolation** | `get_next_blind_sample()` and `get_assigned_queue()` explicitly strip `nexus_slm_pred_*`, `ground_truth_*`, peer annotator labels/notes, and prior adjudication decisions from API payloads and UI views. | `tests/test_phase3_human_eval.py::test_canonical_store_sqlite_constraints_immutability_and_audit_chain` |
| **Reviewer Authentication** | Reviewers receive random high-entropy tokens stored exclusively as per-user random-salt **PBKDF2-HMAC-SHA256** (`120,000` iterations) hashes (`hmac.compare_digest` verification). | `CanonicalAnnotationStore.authenticate_reviewer` |
| **Role-Based Access Control (RBAC)** | Enforces distinct `annotator_a`, `annotator_b`, `adjudicator`, and `study_admin` permissions. In `--require-auth` mode, unauthenticated calls receive `401`, wrong roles or cross-annotator impersonation attempts receive `403`, and `/api/admin/*` requires `Authorization: Bearer <NEXUS_ADMIN_KEY>`. | `tests/test_phase3_human_eval.py::test_dashboard_rbac_assignments_drafts_flag_and_exports` |
| **Conflict of Interest (COI) Prevention** | SQLite `UNIQUE(sample_id, slot)` and `UNIQUE(sample_id, annotator_pseudonymous_id)` prevent one person from holding both A and B slots; adjudication rejects `adjudicator_id in {annotator_a, annotator_b}` with `PermissionError` / HTTP `403`. | `CanonicalAnnotationStore.submit_adjudication` |
| **Immutability & Non-Destructive Adjudication** | `independent_annotations` rows are write-once (`UNIQUE` constraint, no silent overwrites). Adjudications write strictly to `adjudications` and materialized consensus rows in `reference_labels`. | `tests/test_phase3_human_eval.py::test_canonical_store_sqlite_constraints_immutability_and_audit_chain` |
| **Tamper-Evident Audit Trail** | Every onboarding, assignment, draft, blind submission, flagging, adjudication, and export appends an entry to `audit_log` with SHA-256 hash chaining (`prev_hash` -> `entry_hash`). | `CanonicalAnnotationStore.verify_audit_chain()` |
| **Pseudonymous Reporting & Export Safety** | All exports strip reviewer credentials and map annotators to pseudonymous IDs (`ann_01`, `ann_02`, ...); unblinded model prediction fields are excluded by default (`include_model_predictions=False`) and restricted to admin exports. | `tests/test_phase3_human_eval.py::test_dashboard_rbac_assignments_drafts_flag_and_exports` |

---

## 2. Deployment Requirements Before External Collection

1. Always start the portal with `--require-auth`, `NEXUS_ENFORCE_ADMIN_AUTH=true`, and a dedicated high-entropy `NEXUS_ADMIN_KEY` (>= 32 characters).
2. Terminate TLS at a reverse proxy (HTTPS only) so `X-Reviewer-Token` and `Authorization: Bearer ...` headers are encrypted in transit.
3. Restrict SQLite DB file permissions (`chmod 600` on POSIX hosts / NTFS ACLs on Windows) and retain campaign backups strictly within authorized governance boundaries (90-day retention default unless extended for reproducibility archival).
4. Never commit unanonymized support logs or live `.sqlite3` databases containing reviewer email mappings to Git (`*.sqlite3` and `*.db` are ignored via `.gitignore`).

---

## 3. Known Security Limitations

1. **Default Unauthenticated Local Dev Signature:** `build_fastapi_app(csv_path)` defaults `require_auth=False` so offline single-user development workflows remain accessible; production/external campaigns **must** pass `--require-auth`.
2. **Heuristic PII Redaction:** `PrivacyRedactor` covers structured tokens (emails, phones, cards, UPI, PAN, IFSC, Aadhaar, URLs, keys, OTP/passwords) but cannot guarantee 100% recall on arbitrary unstructured personal names or addresses.
3. **Single-Host SQLite Concurrency:** SQLite WAL/locking suits small annotation teams (2–20 concurrent reviewers), not high-QPS multi-replica clusters.
4. **Admin Endpoint Dependency on AppConfig:** `/api/admin/*` relies on `api.auth.verify_admin_access`; setting `NEXUS_ENFORCE_ADMIN_AUTH=false` in development disables admin checks across routes (blocked in `NEXUS_ENV=production`).
