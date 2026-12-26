# NEXUS-SLM Human Evaluation — HTTPS Access & Security Runbook (`GAP-02`)

**Infrastructure Scope:** [canonical_store.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/canonical_store.py), [reviewer_portal.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/api/reviewer_portal.py), [annotation_dashboard.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/annotation_dashboard.py), and [ANNOTATION_SECURITY.md](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/ANNOTATION_SECURITY.md).

---

## 1. Blind Annotation & Least-Privilege Guarantees

1. **Zero Prediction / GT Leakage:** Blind payload serializers expose ONLY `sample_id`, `cohort`, `split`, `anonymized_ticket`, draft state, and label enums. Columns `ground_truth_*`, `nexus_slm_pred_*`, `nexus_slm_confidence`, and co-annotator decisions remain strictly stripped on reviewer GET/POST routes until final unblinded export.
2. **RBAC Role Separation:**
   - `reviewer`: May view ONLY `assignments` belonging to `authenticated_reviewer_id`, save drafts, and submit final immutable records (`save_draft`, `submit_blind_annotation`). Cannot read `/admin/*`, export tables, or other reviewers' queues.
   - `adjudicator`: May review ONLY `PENDING_ADJUDICATION` items where `adjudicator_id not in (annotator_a_id, annotator_b_id)`.
   - `admin`: Manages sample assignment, flags/reviews questionable records, exports CSV/JSON/JSONL packages, and runs `inter_annotator_agreement.py`.
3. **Database Enforcement & Audit Chain:**
   - SQLite CHECK constraints block self-pairing (`annotator_a_id != annotator_b_id`) and enforce pseudonymous human IDs (`^(?![^\s]*(?:qwen|smollm|gpt|llm|synthetic|heuristic|model_))[A-Za-z0-9_.-]{3,64}$`).
   - All lifecycle mutations append to an immutable SHA-256 hash-chained `audit_log` verified automatically via `store.verify_audit_chain()`.

---

## 2. HTTPS Reverse-Proxy Deployment Checklist (Pre-Onboarding)

1. Terminate TLS 1.3 at a reverse proxy (Caddy/Nginx) forwarding to `127.0.0.1` loopback using the dedicated portal stack (`deploy/annotation_portal/docker-compose.annotation.yml`, running `evaluation.annotation_dashboard:build_fastapi_app` with `--require-auth`); never bind reviewer auth portals on plaintext HTTP across public networks. Note that `api/reviewer_portal.py` exports only an `APIRouter` mounted on `api.main:app`, not a standalone ASGI `app`.
2. Issue unique per-reviewer scoped bearer tokens via cryptographically random entropy (`secrets.token_urlsafe(32)`) mapped to pseudonymous reviewer IDs; never share credentials across reviewers.
3. Enable HSTS, strict CORS origin allowlisting, and rate limiting (`<= 60 req/min` per reviewer token).
4. Back up `evaluation/annotation_dataset_template.sqlite3` via SQLite online backup API (`sqlite3 .backup`) daily before batch exports.

---

## 3. Exact Pre-Collection & Post-Collection Admin Commands

```powershell
# 1. Verify store integrity & zero premature claims
.venv\Scripts\python.exe scripts\evaluation\build_human_eval_final_collection.py

# 2. Verify live tests on blind UI, RBAC, COI & IAA
.venv\Scripts\python.exe -m pytest tests\test_phase3_human_eval.py tests\test_gap02_human_evaluation.py -q

# 3. Assign dual blind reviewers after onboarding (example via CanonicalAnnotationStore)
#    Ensure 2 distinct reviewers per sample, balanced EN/HI/HG cohorts, and >=1 independent adjudicator.
```
