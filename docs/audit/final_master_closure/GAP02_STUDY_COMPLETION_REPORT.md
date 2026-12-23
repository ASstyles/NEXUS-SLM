# GAP-02 Human Evaluation & Annotation Portal — Study Completion & Readiness Report

**Report Date (UTC):** `2026-12-23`  
**Branch / Commit Audited:** `feat/nexus-slm-comprehensive-closure` (`f8ec485`)  
**Overall GAP-02 Status:** **`BLOCKED_EXTERNAL_DEPENDENCY`**  
**Infrastructure Status:** **`INFRASTRUCTURE_READY`** (`41/41` GAP-02 & evaluation pytest checks passed, exit code `0`)  
**Machine-Readable Evidence:** [`evidence/gap02/gap02_technical_verification.json`](../../../evidence/gap02/gap02_technical_verification.json) | [`GAP02_FINAL_STATUS.json`](GAP02_FINAL_STATUS.json)

> [!IMPORTANT]
> **Strict Non-Fabrication & Track-Separation Notice:** Zero human participants, consent forms, IRB approvals, or human annotations have been fabricated. Verified live counts are **`0 / 600` individual submissions**, **`0 / 300` complete paired samples**, **`0` qualified/onboarded reviewers**, **`0` adjudications**, and **`null` IAA $\kappa$**. Automated AI Judge outputs (`GAP-02A`, *Built with glm-4*) are strictly separate and **do NOT count** toward GAP-02 human evaluation.

---

## 1. Frozen Manifest & SQLite Database Verification

| Check | Expected | Verified Live Result | Status |
|---|---|---|---|
| `evaluation/annotation_dataset_template.csv` SHA-256 | Matches `sample_selection_manifest.json` | `7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc` (`99,413` bytes, `37` cols) | `EXACT MATCH` |
| Cohort counts | `100` EN / `100` HI / `100` HG (`300` pairs, `600` target submissions) | `english: 100`, `hindi: 100`, `hinglish: 100` (`300` unique IDs) | `EXACT MATCH` |
| Split distribution | Held-out V5 splits | `multilingual_test: 125`, `challenge_v5: 77`, `natural_test: 70`, `natural_unseen_org: 23`, `natural_future_time: 5` | `VERIFIED` |
| Residual PII scan (`PrivacyRedactor`) | `0 / 300` hits | `0` hits across `300/300` rows | `PASS` |
| Train-split ID overlap | `0` | `0` overlapping IDs | `PASS` |
| CSV human submission counts | Zero fabrication | `annotator_a: 0`, `annotator_b: 0`, `final: 0`, `PENDING: 300` | `VERIFIED` |
| Linked protocol / schema SHA-256 | Frozen `v2.2.1` / `v2.2.0` | Protocol `74cc5838...` / Schema `4143c440...` | `EXACT MATCH` |
| `evaluation/human_evaluation/final_collection/checksums.sha256` | `5/5` intact | `5/5` exact SHA-256 match | `PASS` |
| Live SQLite DB (`evaluation/annotation_dataset_template.sqlite3`) | WAL mode, triggers, hash chain | `290,816` bytes, SHA-256 `0735088c...`, `journal_mode=wal`, `300` IDs match CSV exactly, `6` immutability triggers, `reviewers=0`, `assignments=0`, `independent_annotations=0`, `adjudications=0`, `reference_labels=0` | `VERIFIED` |
| SQLite `audit_log` hash chain | Valid | `valid: true`, `1` entry (`HYDRATE_SAMPLES`, `2026-12-16T16:57:51.428277+00:00`, head `f9ea9deb...`) | `PASS` |
| Legacy stores (`data/human_eval_v2/`, `experiments/human_eval/reviews.json`) | Zero uncounted human submissions | `0` annotations/adjudications in `data/human_eval_v2/`; `0` records in `reviews.json` | `VERIFIED` |

*Note on historical drift:* Older baseline doc `docs/audit/GAP02_FINAL_EXECUTION_BASELINE.md` captured the SQLite file at `286,720` bytes and `iaa_summary.json` at `2,736` bytes prior to schema hardening migrations; live hashes above reflect the current repository state.

---

## 2. Pytest Verification Results (Re-Run `2026-12-23`)

| Test Run | Command | Passed | Failed | Warnings | Exit Code | Duration |
|---|---|---:|---:|---:|---:|---:|
| GAP-02 & Human Eval Suites (7 files) | `.venv/Scripts/python.exe -m pytest tests/test_gap02_human_evaluation.py tests/test_gap02_closure_full_system.py tests/test_gap02_portal_hardening.py tests/test_gap02_and_shadow_negative_paths.py tests/test_phase3_human_eval.py tests/test_human_eval_v2.py tests/test_human_eval_v2_portal.py -v` | **`28`** | `0` | `15` | **`0`** | `96.27s` |
| Evaluation Package & Consistency (2 files) | `.venv/Scripts/python.exe -m pytest tests/test_evaluation_package.py tests/test_evaluation_consistency.py -v` | **`13`** | `0` | `1` | **`0`** | `19.50s` |
| **Combined Total** | **9 test files** | **`41`** | **`0`** | **`16`** | **`0`** | `115.77s` |

---

## 3. Technical Security & Functionality Audit Summary

| Area | Status | Notes |
|---|---|---|
| Auth (PBKDF2-HMAC-SHA256 + salt + constant-time) | `PASS` | `120,000` iter; TTL/revoke/rotate/withdraw in `CanonicalAnnotationStore` |
| Default-credential & production fail-closed guard | `PASS` | `src/utils/config.py` blocks missing/short/insecure `NEXUS_ADMIN_KEY`; `annotation_dashboard.py` refuses `require_auth=False` in production |
| Blindness, duplicate prevention, server UTC timestamps | `PASS` | `UNIQUE` constraints, stripped GT/prediction/peer payloads, `server_generated_timestamp_only=True` |
| Language balancing & reviewer isolation | `PASS` | `assign_balanced_cohort(seed=42)`, cohort filtering, `/api/me/progress` self-only |
| SQLite immutability triggers & audit hash chain | `PASS_WITH_NOTE` | 6 triggers active, chain valid; `GET /api/admin/export` does not yet log an audit event |
| Adjudication workflow & IAA calculation | `PASS` | Separate immutable `adjudications`; unweighted & linear/quadratic weighted Cohen's $\kappa$, Fleiss' $\kappa$, Krippendorff's $\alpha$, 95% CIs, thresholds `>= 0.80` unchanged |
| HTTPS/TLS 1.3 deployment kit | `PASS` | Caddy 2.9 TLS 1.3, HSTS preload, header redaction, non-root UID `10001` container |
| Qualification gating in code | `PARTIAL` | DB columns & CLI scorer exist, but `onboard_reviewer()` does not block missing/failing scores server-side |
| Backup & recovery | `PARTIAL` | `restore_store()` does not delete stale `-wal`/`-shm` sidecar files before `shutil.copy2` |
| Legacy `src/evaluation/human_eval.py` | `LEGACY_UNUSED` | Unauthenticated JSON logger (`0` reviews); must not be used for GAP-02 |

### Exact Patches Recommended for Integration Coordinator (Read-Only Files Not Edited)

1. **`PATCH-GAP02-01` (`HIGH`) — `evaluation/canonical_store.py::restore_store()`:** Unlink stale `-wal` and `-shm` sidecar files before `shutil.copy2(src, dst_db)` to prevent WAL replay over a restored snapshot.
2. **`PATCH-GAP02-02` (`MEDIUM`) — `evaluation/canonical_store.py::onboard_reviewer()` / `assign_sample()`:** Enforce `qualification_score >= 8`, `qualification_safety_passed=True`, `coi_declared=True`, `no_ai_agreed=True`, and `eligibility_verified=True` (via a strict flag enabled by default on HTTP onboarding), and require reviewer existence + cohort language match in `assign_sample()`.
3. **`PATCH-GAP02-03` (`MEDIUM`) — `api/reviewer_portal.py::get_canonical_human_eval_status()`:** Strip local `csv_path` and `audit_chain.head_hash` to match hardened `annotation_dashboard.py /api/status`.
4. **`PATCH-GAP02-04` (`MEDIUM`) — `nexus/human_eval_portal.py::onboard_reviewer()`:** Enforce `validate_annotator_provenance()` (reject synthetic/LLM tokens) and add token TTL/revocation (or deprecate legacy V2 intake endpoints).
5. **`PATCH-GAP02-05` (`LOW`) — `evaluation/annotation_dashboard.py`:** Append `EXPORT_RECORDS` to `audit_log` on `GET /api/admin/export`; restrict `/api/next` and `/api/queue` to `["annotator_a", "annotator_b"]`; mount `MaxRequestBodySizeMiddleware`.
6. **`PATCH-GAP02-06` (`LOW`) — `deploy/annotation_portal/docker-compose.annotation.yml`:** Assign fixed Caddy IP/subnet and set `TRUSTED_PROXIES` so unauthenticated traffic behind Caddy does not share one 60 req/min bucket.
7. **`PATCH-GAP02-07` (`LOW`) — `evaluation/annotation_schema.json`:** Align `annotator_id` regex with Python blocklist (add `claude`, `gemini`, `glm`, `ai_judge`, case-insensitive check).
8. **`PATCH-GAP02-08` (`LOW`) — `evaluation/human_evaluation/final_collection/HTTPS_ACCESS_AND_SECURITY_RUNBOOK.md`:** Fix stale `uvicorn api.reviewer_portal:app` reference (only `APIRouter` exists; deploy `evaluation.annotation_dashboard` via Docker Compose).

---

## 4. Study Package Created (Standalone Missing Documents)

Created under [`evaluation/human_evaluation/study_package/`](../../../evaluation/human_evaluation/study_package/README_STUDY_PACKAGE_INDEX.md) with zero fabricated names, signatures, or approvals:

- `README_STUDY_PACKAGE_INDEX.md` — full 11-item required artifact mapping
- `01_ETHICS_IRB_APPLICATION_EXEMPTION_PACKAGE.md` — `[TEMPLATE — PENDING IRB/OWNER FILL-IN]`
- `02_PARTICIPANT_INFORMATION_AND_CONSENT_FORM.md` — `[TEMPLATE — PENDING IRB/OWNER FILL-IN]`
- `03_PRIVACY_NOTICE_AND_CONFIDENTIALITY_AGREEMENT.md` — `[TEMPLATE — PENDING IRB/OWNER FILL-IN]`
- `04_COMPENSATION_WITHDRAWAL_AND_RETENTION_POLICY.md` — `[TEMPLATE — PENDING IRB/OWNER FILL-IN]`
- `05_ADJUDICATION_INSTRUCTIONS.md` — standalone protocol `v2.2.1` adjudicator handbook
- `06_HOSTING_AND_DEPLOYMENT_MANUAL.md` — consolidated Docker/Caddy/backup/restore/WAL deployment manual

---

## 5. Exact External Requirements Remaining to Unblock GAP-02

1. **IRB / Ethics Approval or Exemption:** Obtain official institutional review determination and archive signed copy **off-repo** (fill placeholders in `01_ETHICS_IRB_APPLICATION_EXEMPTION_PACKAGE.md` and `02_PARTICIPANT_INFORMATION_AND_CONSENT_FORM.md`).
2. **Owner Legal / Policy Fill-Ins:** Complete PI/IRB contacts, compensation/credit disclosure, retention window, and third-party dataset licensing confirmation for the 105 upstream-restricted rows noted in `dataset_and_protocol_verification.json`.
3. **Human Workforce Recruitment & Qualification:** Recruit, verify consent/COI/no-AI declarations, and pass `scripts/evaluation/score_reviewer_qualification.py` (`>= 8/10` overall, `3/3` safety) for **`6` primary bilingual reviewers** (`2` EN, `2` HI, `2` HG) and **`1–2` independent adjudicators**.
4. **Production HTTPS Hosting:** Provision encrypted Linux VM + domain + TLS 1.3 via `deploy/annotation_portal/docker-compose.annotation.yml`, inject `NEXUS_ADMIN_KEY` (`>= 32` chars) and `TRUSTED_PROXIES`, and schedule daily encrypted off-host backups.
5. **Authentic Data Collection & Threshold Verification:** Collect **`600 / 600` server-timestamped blind submissions (`300 / 300` pairs)**, adjudicate all disagreements, and run `evaluation.inter_annotator_agreement` to confirm **Category Cohen's $\kappa \ge 0.80$** and **Linear-Weighted Priority Cohen's $\kappa \ge 0.80$**.
