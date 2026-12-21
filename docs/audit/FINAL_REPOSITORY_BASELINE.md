# NEXUS-SLM Final Repository Baseline Audit

**Audit Date (UTC):** `2026-12-21`  
**Repository:** `https://github.com/ASstyles/NEXUS-SLM`  
**Active Branch:** `feat/nexus-slm-final-evidence-closure` (base `d02309b`, ahead of `main`)  
**Primary Candidate Model:** `hing_roberta_cls` — **`EXPERIMENTAL_NOT_PROMOTED`**

---

## 1. Verified Repository State (Live Inspection)

| Dimension | Verified Fact | Evidence / Check |
|---|---|---|
| Branch & tree | `feat/nexus-slm-final-evidence-closure` at `d02309b` (clean prior to this mission) | `git status`, `git log` |
| Python runtime & lockfile | Core `19` specs synchronized with `pyproject.toml`; reproducible lockfile present | `python scripts/ci/check_dependency_sync.py` (`PASS`) |
| Dashboard (`dashboard/`) | Next.js `16.5.1` + React `19.3.1` + TypeScript (`tsc --noEmit`), ESLint, `node --test` | `typecheck: PASS`, `lint: PASS`, `test: 6/6 PASS` |
| Ruff (`src`, `api`, `nexus`, `evaluation`) | `0` lint errors across core modules; `3` `E402` warnings in `scripts/deployment/run_security_audit.py` | `python -m ruff check` |
| Mypy | Not installed in local Windows Python (`3.14`) environment; enforced in CI | Local check output |
| MLOps data & registry | `DatasetV5=True`, `Registry=True`, `Records=28` | `python -m nexus.mlops verify-all` |
| Security audit script | `overall_security_status=PASS`, `findings=0`, `allowlisted_fixtures=4` | `python scripts/deployment/run_security_audit.py` |
| Preserved runtime logs | `shadow_predictions.jsonl` (`7` lines), `shadow_escalations.jsonl` (`6` lines), `telemetry.jsonl` (`285` lines) | Direct line count |
| Frozen GAP-02 template | `evaluation/annotation_dataset_template.csv` SHA-256 `7eecf260...` intact; live DB `0/600` individual, `0/300` paired | Read-only SQLite + SHA-256 |
| AI Judge V4 (`full_300_v4/`) | `900/900` slots (`VALID=835`, `ABSTAINED=65`, `FAILED=0`), `0` checksum mismatches | `checksums.sha256` + `final_v4_accounting_report.json` |
| Documentation validator | Canonical artifacts, hashes, archives, manifests & synced blocks verified | `scripts/evaluation/check_documentation_consistency.py` (`PASS`) |

---

## 2. Actual System Architecture (Facts vs Generic Assumptions)

- **Backend:** FastAPI (`api/main.py`, `api/shadow.py`, `api/reviewer_portal.py`), Pydantic v2 (`api/schemas.py`), security/rate-limiting middleware (`api/middleware.py`).
- **Authentication:** Constant-time Bearer `NEXUS_ADMIN_KEY` (`api/auth.py`, `hmac.compare_digest`) + salted PBKDF2-HMAC-SHA256 (`120,000` iter) scoped reviewer tokens (`evaluation/canonical_store.py`). *(Note: repository does NOT use Argon2id, JWT, SQLAlchemy, or Alembic; persistence uses SQLite WAL with inline schema migrations and immutability triggers.)*
- **Rate Limiting:** Redis Lua atomic sliding-window (`RedisSlidingWindowRateLimiter`) with explicit in-memory fallback (`SlidingWindowRateLimiter`) for single-process/dev outages.
- **ML Runtime:** `ClassifierInferenceEngine` (`src/inference/engine.py`), `ScriptAwareDualStreamClassifier` (`src/models/multilingual_dual_stream.py`), `HumanEscalationPolicy V3.1` (`src/inference/policy.py`), and `PrivacyRedactor` (`src/pilot/privacy_redactor.py`).
- **Frontend:** Next.js 16 App Router / Pages dashboard (`dashboard/`, React 19, TypeScript).

---

## 3. Canonical Model Research & Promotion Status (`PROMOTION_GATE_ASSESSMENT.json`)

| Candidate (`hing_roberta_cls`) | G1 Nat F1 | G2 ML Macro-F1 (target >= 0.85) | G3 Script | G4 Calib | G5 Safety (`hr70` FNs) | G6 CPU P95 (<= 150 ms) | G7 5-Seed | G8 Ext Eval | Promotion |
|---|---:|---:|---|---|---|---:|---|---|---|
| `baseline_hing_roberta_cls` | `PASS` (`0.8657`) | `FAIL` (`0.7347`, gap `0.1153`) | `PASS` | `PASS` | `PASS` (`[0,0,0,0,0]`) | `PASS` (`122.78 ms`) | `PASS` | `FAIL` (`0/300`, `0`) | `EXPERIMENTAL_NOT_PROMOTED` |
| `v1_arm4_ml5x_full_ft_ep8` | `PASS` (`0.8809`) | `FAIL` (`0.7804`, gap `0.0696`) | `PASS` | `PASS` | `FAIL` (`[1,1,0,1,1]`) | `PASS` (`125.79 ms`) | `PASS` | `FAIL` (`0/300`, `0`) | `EXPERIMENTAL_NOT_PROMOTED` |
| `v2_arm4_hardmine_aug_dualstream` | `PASS` (`0.8760`) | `FAIL` (`0.7482`, gap `0.1018`) | `PASS` | `PASS` | `FAIL` (`[1,0,0,1,1]`) | `FAIL` (`199.81 ms`) | `PASS` | `FAIL` (`0/300`, `0`) | `EXPERIMENTAL_NOT_PROMOTED` |
| `v3_arm3_dapt_mlm_cw035` | `PASS` (`0.8761`) | `FAIL` (`0.7673`, gap `0.0827`) | `PASS` | `PASS` | `FAIL` (`[1,1,1,1,0]`) | `PASS` (`142.61 ms`) | `PASS` | `FAIL` (`0/300`, `0`) | `EXPERIMENTAL_NOT_PROMOTED` |

Root cause of V1/V3 `G5` failures: sample `hrc_056` (*"मेरा पार्सल पिछले पांच दिनों से एक ही हब पर अटका हुआ है।"*) — higher Devanagari confidence (`0.8689–0.9636 >= 0.85`) stopped triggering policy rule #12 while `risk_prob < 0.5`.

---

## 4. Verified Unresolved Defects & Discrepancies Identified

1. **`README.md` critically outdated on three key facts:**
   - States `12 / 20` five-seed runs verified (actual synced table in README itself shows `20 / 20` completed on Tesla T4).
   - States `GAP-02A` is `BLOCKED_EXTERNAL_AUTHORIZATION / 0 API calls` (actual `evaluation/ai_judge/full_300_v4/` shows `900 / 900` executed: `835` valid, `65` abstained, `0` failed, `"Built with glm-4"` under `glm-4-9b-license`).
   - States `10` synthetic shadow tickets (actual preserved `shadow_predictions.jsonl` has `7` `LOCAL_SIMULATION_UNLABELLED` lines, `shadow_escalations.jsonl` has `6` lines).
   - Omits the V1/V2/V3 multilingual closure results (`PROMOTION_GATE_ASSESSMENT.json`) and `EXPERIMENTAL_NOT_PROMOTED` verdict.
2. **CodeQL taint-flow clarity in `scripts/deployment/run_security_audit.py`:**
   - Lines `355` (`write_text`) and `378` (`print`) carry tainted names/dicts from `audit_git_tracked_secrets()` + 3 Ruff `E402` lint errors.
3. **Broken local workstation links (`file:///C:/...`):**
   - Found across 21 `docs/*.md` files (plus 3 in `docs/audit/GAP02_PORTAL_DEPLOYMENT_AND_SECURITY_REPORT.md` from the previous commit!).
4. **External / Unverified Dependencies:**
   - Live GitHub Code Scanning API alert state is not readable offline from the local workspace (explicitly disclosed).
   - `GAP-02` genuine external human evaluation: `0 / 600` individual submissions, `0 / 300` paired annotations.
   - `G8` authorized production shadow pilot: `0 / 5,000` live tickets (`AUTHORIZATION_PENDING`).
   - `G2` multilingual macro-F1 `>= 0.85` requires additional genuine multilingual training data & Kaggle GPU runs.
   - Local Python `3.14` lacks `mypy`; full live Redis container integration test requires connected CI or local Redis daemon.

---

## 5. Prioritized Remediation Plan (This Mission)

1. **P0 — Security & Static Analysis:** Refactor `scripts/deployment/run_security_audit.py` to break CodeQL clear-text taint flow cleanly via closed literal rule-label mapping & strict primitive serialization (zero suppressions) + fix 3 Ruff `E402` errors; investigate any security test failures from `task-214`.
2. **P1 — Documentation Truthfulness & Link Hygiene:** Update `README.md` top status block & sections to match `20/20` runs, `GAP-02A full_300_v4` (`900/900`, `835` valid, `65` abstained, `0` failed, `glm-4-9b-license`), preserved shadow log counts (`7`/`6`/`285`), and V1/V2/V3 closure results; fix `file:///C:/` links in `docs/audit/GAP02_PORTAL_DEPLOYMENT_AND_SECURITY_REPORT.md` and `docs/*.md` where safe; update `docs/model_card.md` & `docs/dataset_card.md` cross-references.
3. **P1 — ML Parity & Privacy Verification:** Verify `PrivacyRedactor` linear worst-case timing (`< 20 ms` on 20k chars), verify training-serving parity tests pass, and document `hrc_056` honestly without modifying labels/gates.
4. **P2 — Final Audit & Readiness Deliverables:** Write `docs/security/FINAL_SECURITY_AUDIT.md`, `docs/audit/FINAL_10_OF_10_READINESS_REPORT.md`, and `docs/audit/final_readiness.json`, run validation checks, commit cleanly, and push to GitHub.
