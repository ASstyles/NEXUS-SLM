# NEXUS-SLM GAP-02 Final Execution Baseline Audit

**Audit Date (UTC):** `2026-12-21`  
**Repository:** `https://github.com/ASstyles/NEXUS-SLM`  
**Audited Branch:** `feat/nexus-slm-final-evidence-closure` (base commit `9ee0d02`, synced with remote, clean working tree)  
**Overall GAP-02 Status:** `BLOCKED_EXTERNAL_DEPENDENCY`  
**Infrastructure Status:** `INFRASTRUCTURE_READY` (prior status label: `READY_FOR_EXTERNAL_ANNOTATOR_EXECUTION`)

---

## 1. Live Database & Frozen Artifact Verification

All checks below were performed read-only against the live working tree without modifying frozen datasets or creating synthetic records.

| Artifact / Check | Expected | Verified Live State | Match |
|---|---|---|---|
| `evaluation/annotation_dataset_template.csv` | `300` samples, SHA-256 `7eecf260...` | `99,413` bytes, SHA-256 `7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc` | `EXACT MATCH` |
| `evaluation/human_evaluation_protocol.md` (`v2.2.1`) | SHA-256 `74cc5838...` | `16,215` bytes, SHA-256 `74cc58384ddcaee68cc49ac0d59a649fab73d41d51e97ba53f8c48739bae9293` | `EXACT MATCH` |
| `evaluation/annotation_schema.json` (`v2.2.0`) | SHA-256 `4143c440...` | `9,148` bytes, SHA-256 `4143c440af1b8c6f170048d8b38fb1e6a8597c7161a46b3c7858dea82c99972a` | `EXACT MATCH` |
| `evaluation/iaa_summary.json` | `0` paired, `null` IAA | `2,736` bytes, SHA-256 `de34cdc33154ec596a13126d3d1db248022f3b4b3e21d71366d1e786309a69bc` | `VERIFIED` |
| Live SQLite DB `evaluation/annotation_dataset_template.sqlite3` | Hydrated with 300 frozen samples (gitignored) | Exists locally (`286,720` bytes, SHA-256 `dce3ccb962bfca29cceb56e0c4396cad75614d8db73836f77cab06839900d350`) | `VERIFIED` |
| Cohort distribution in live DB | `100` EN / `100` HI / `100` HG | `english: 100`, `hindi: 100`, `hinglish: 100` (all `PENDING`) | `EXACT MATCH` |
| Split distribution in live DB | Held-out V5 splits | `multilingual_test: 125`, `challenge_v5: 77`, `natural_test: 70`, `natural_unseen_org: 23`, `natural_future_time: 5` | `EXACT MATCH` |
| Zero residual PII scan | `0 / 300` PrivacyRedactor triggers | Confirmed via `test_gap02_frozen_300_template_manifest_and_zero_residual_pii` | `PASS` |
| Zero train-split leakage | `0` ID / text / group overlap | Confirmed in `evidence/human_evaluation/gap02/sample_selection_manifest.json` | `PASS` |
| Audit chain in live DB | Hash-chained, valid | `1` entry (`HYDRATE_SAMPLES`, `count: 300`, `head_hash: f9ea9deb...`, valid) | `PASS` |

> **Documentation Discrepancy Found:** `evaluation/GAP02_ANNOTATOR_ASSIGNMENT_REPORT.md` states *"Zero live `.sqlite3` database exists in `evaluation/` at freeze time"*. In reality, a gitignored local database `evaluation/annotation_dataset_template.sqlite3` exists and was hydrated on `2026-12-16T16:57:51.428277+00:00` with the 300 frozen samples and zero reviewers/assignments/annotations.

---

## 2. Actual Live Collection Counters (Zero Fabrication)

| Metric | Target | Live DB Count | Status |
|---|---:|---:|---|
| Frozen evaluation samples | `300` | `300` | `READY` |
| English / Hindi / Hinglish samples | `100 / 100 / 100` | `100 / 100 / 100` | `READY` |
| Onboarded primary reviewers | `6` | `0` | `BLOCKED_EXTERNAL_DEPENDENCY` |
| Onboarded independent adjudicators | `1–2` | `0` | `BLOCKED_EXTERNAL_DEPENDENCY` |
| Assignment slots created | `600` | `0` | `NOT_STARTED` |
| Assignments accepted | `600` | `0` | `NOT_STARTED` |
| Drafts started | `N/A` | `0` | `NOT_STARTED` |
| First human submissions (samples with >=1 rating) | `300` | `0` | `NOT_STARTED` |
| Total independent human ratings (individual submissions) | `600` | `0` | `NOT_STARTED` |
| Complete paired samples | `300` | `0` | `NOT_STARTED` |
| Disagreements detected | `N/A` | `0` | `NOT_STARTED` |
| Adjudications completed | All disagreements | `0` | `NOT_STARTED` |
| Final human reference labels | `300` | `0` | `NOT_STARTED` |
| Category Cohen's kappa | `>= 0.80` | `null` | `PENDING` |
| Priority linear-weighted Cohen's kappa | `>= 0.80` | `null` | `PENDING` |

---

## 3. Baseline Implementation Audit Matrix (12 Checks)

| # | Capability | Baseline Status | Defect / Finding Identified Before Remediation |
|---|---|---|---|
| 1 | Frozen 300 samples intact | `PASS` | None — exact SHA-256 match |
| 2 | Checksum matches manifest | `PASS` | None — matches `sample_selection_manifest.json` |
| 3 | Provenance checks pass | `PASS` | Synthetic/LLM ID tokens blocked (`qwen`, `smollm`, `gpt`, `llm`, `synthetic`, `heuristic`, `model_`, `claude`, `gemini`) |
| 4 | Balanced dual assignments supported | `PARTIAL` | `assign_sample()` did not validate reviewer exists/is ACTIVE/has annotator role; `get_next_blind_sample()` unassigned fallback did not filter by reviewer language cohort |
| 5 | Reviewer onboarding works | `PARTIAL` | Missing columns for `consent_version`, `coi_declared`, `no_ai_agreed`, `eligibility_verified`, `qualification_score`, `qualification_safety_passed`; no explicit token revoke/rotate endpoints |
| 6 | Token authentication works | `PARTIAL` | PBKDF2-HMAC-SHA256 + TTL + `hmac.compare_digest` present, but `build_fastapi_app()` did not fail-closed when `NEXUS_ENV=production` and `require_auth=False`, and portal lacked rate limiting / HSTS / security headers / strict CORS |
| 7 | Blind annotation hides predictions & GT | `PASS` | `_redact_blind_sample()` and `get_adjudication_queue()` strip `ground_truth_*`, `nexus_slm_pred_*`, confidence, and peer labels |
| 8 | Submission immutability works | `PARTIAL` | UNIQUE constraints prevent duplicate inserts, but SQLite lacked `BEFORE UPDATE` / `BEFORE DELETE` immutability triggers on `independent_annotations`, `adjudications`, and `audit_log`; HTTP `/api/submit` accepted client-supplied `submitted_at`, and allowed `language=None` / `sentiment=None` |
| 9 | Reviewer withdrawal works | `PASS` | Sets `WITHDRAWN`, revokes auth, deletes unsubmitted assignments/drafts, preserves submitted annotations |
| 10 | Disagreement detection works | `PASS` | Compares all 5 fields (`category`, `priority`, `language`, `sentiment`, `requires_human`) and routes diffs to `PENDING_ADJUDICATION` |
| 11 | Adjudication works | `PARTIAL` | COI check works; HTTP `/api/adjudication/submit` allowed `language=None`, `sentiment=None`, and empty `notes`; did not enforce adjudicator role when called directly on store |
| 12 | IAA calculation works on original ratings | `PARTIAL` | Core Cohen's/Fleiss'/Krippendorff's math verified; lacked explicit `total_individual_submissions` (0..600), standardized `lifecycle_status`, confusion matrices, and class prevalence tables |

---

## 4. Additional Operational & Reporting Defects Found

1. `evaluation/canonical_store.py::get_progress_summary()` called `_sync_csv_from_db()` on every read-only `GET /api/status`, risking race conditions and unnecessary disk writes.
2. `evaluation/canonical_store.py::_connect()` did not enable `PRAGMA journal_mode = WAL` or `PRAGMA busy_timeout = 15000`.
3. `evaluation/annotation_dashboard.py` `/api/status` exposed local `csv_path` and `audit_chain.head_hash` to unauthenticated callers; HTML UI lacked adjudication tab, self-progress panel, accept-assignment button, flag/logout controls, blank default selects, and used `innerHTML` for status rendering.
4. `evaluation/annotation_dashboard.py::api_admin_export` accepted `fmt` only, while `evaluation/ANNOTATION_ADMIN_GUIDE.md` documented `format`.
5. `evaluation/ANNOTATION_ADMIN_GUIDE.md` referenced `DISAGREEMENT_PENDING_ADJUDICATION`, whereas code uses `PENDING_ADJUDICATION`.
6. `scripts/evaluation/build_human_eval_final_collection.py` hardcoded `onboarded_human_reviewers=0` and `onboarded_human_adjudicators=0`, and mapped `completed_individual_submissions` to `first_annotations_completed` (0..300) instead of total submissions (0..600).
7. `scripts/evaluation/reviewer_progress_dashboard.py` marked `gap02_completed` without checking `>= 6` primary reviewers, `>= 1` adjudicator, `provenance_error_count == 0`, or Cohen's kappa `>= 0.80`.
8. Missing: formal `ethics_and_consent/` package, recruitment tracking/comms/Google Form setup docs, standalone qualification quiz scorer CLI, production HTTPS deployment bundle (`Dockerfile`, `docker-compose`, `Caddyfile`), and canonical final evidence bundle generator (`evaluation/reports/GAP02_FINAL_EXTERNAL_HUMAN_EVALUATION/`).

---

## 5. Pre-Remediation Baseline Test Status

Command: `python -m pytest tests/test_gap02_human_evaluation.py tests/test_gap02_closure_full_system.py tests/test_phase3_human_eval.py -q`  
Result: **`9 passed`** (`0 failed`, 11 warnings from Starlette deprecation & single-label sklearn test fixtures).

---

## 6. External Dependencies Blocking GAP-02 Completion

These dependencies **cannot** be satisfied by software engineering alone:

1. **Institutional Ethics Clearance / Exemption:** Documented IRB/ethics approval or exemption determination from the research owner before enrolling external human participants.
2. **External Human Workforce Recruitment:** 6 genuine, independent, qualified primary reviewers (`2` EN, `2` HI, `2` HG) + `1–2` independent adjudicators with signed consent, COI, confidentiality, and no-AI declarations, passing the 10-item synthetic qualification quiz (`>= 8/10` overall and `3/3` on safety items).
3. **Production HTTPS Hosting:** Public domain/host with TLS 1.3 certificate, persistent encrypted disk volume, off-host backups, and injected `NEXUS_ADMIN_KEY` (`>= 32` chars).
4. **Genuine Human Data Collection:** `600` authentic server-timestamped individual submissions (`300` complete independent pairs) and adjudication of all disagreements.
