# NEXUS-SLM Human Evaluation Administrator Guide

**Scope:** Operating `evaluation/canonical_store.py`, `evaluation/annotation_dashboard.py`, `evaluation/inter_annotator_agreement.py`, and managing the 300-sample independent evaluation campaign.

---

## 1. Installation & Environment Setup

1. Activate the project environment with FastAPI, Pydantic, Uvicorn, scikit-learn, and SQLite support:
   ```bash
   python -m venv .venv
   # POSIX: source .venv/bin/activate | Windows PowerShell: .\.venv\Scripts\Activate.ps1
   pip install -r requirements-runtime.txt
   ```
2. Configure mandatory authentication secrets (`NEXUS_ADMIN_KEY` or `ADMIN_API_KEY` read by `src/utils/config.py`, plus `NEXUS_ENFORCE_ADMIN_AUTH=true`) before launching with `--require-auth`:
   ```bash
   export NEXUS_ENFORCE_ADMIN_AUTH=true
   export NEXUS_ADMIN_KEY="<high-entropy-admin-secret-min-32-chars>"
   ```
   (`Authorization: Bearer <admin_api_key>` is verified by `api.auth.verify_admin_access` via `hmac.compare_digest`.)
3. Launch the portal in authenticated production mode:
   ```bash
   python -m evaluation.annotation_dashboard --csv evaluation/annotation_dataset_template.csv --port 8510 --require-auth
   ```
4. Verify zero synthetic records exist and check milestone counts:
   ```bash
   python -m evaluation.annotation_dashboard --csv evaluation/annotation_dataset_template.csv --cli-status
   ```

---

## 2. Onboarding Reviewers & Creating Independent Assignments

1. **Onboard Reviewers (`annotator` or `adjudicator` roles):**
   Use `POST /api/admin/reviewers/onboard` (requires `Authorization: Bearer <admin_api_key>`) or `CanonicalAnnotationStore.onboard_reviewer(...)`.
   - Assign strictly pseudonymous identifiers (e.g., `ann_en_01`, `ann_hi_01`, `adj_lead_01`).
   - Never reuse model/automated prefixes (`qwen`, `smollm`, `gpt`, `llm`, `synthetic`, `heuristic`, `model_`) — provenance validation rejects them.
   - Deliver the returned one-time `api_token` securely out-of-band; only its PBKDF2-HMAC-SHA256 hash (`token_hash`) and salt are persisted in SQLite.

2. **Assign Dual Independent Slots (`annotator_a` and `annotator_b`):**
   Use `POST /api/admin/assign` with `{ "sample_id": "...", "annotator_id": "ann_en_01", "slot": "annotator_a" }`.
   - SQLite enforces `UNIQUE(sample_id, slot)` and `UNIQUE(sample_id, annotator_pseudonymous_id)`, preventing accidental self-pairing or slot overwrites.
   - Ensure language coverage matches ticket cohorts (`100` English, `100` Hindi, `100` Hinglish).

---

## 3. Quality Control, Flagging, and Non-Destructive Adjudication

1. **Questionable Annotation Flagging:**
   Admins can flag low-quality or suspicious submissions via `POST /api/admin/flag`:
   ```json
   {
     "annotation_id": "<uuid>",
     "admin_id": "admin_ops",
     "reason": "Contradictory priority vs critical safety escalation"
   }
   ```
   Flagged entries remain in `independent_annotations` (`flagged_questionable = 1`) and are logged in the hash-chained `audit_log`.

2. **Disagreement Detection & Adjudication:**
   When `annotator_a` and `annotator_b` differ on any of `{category, priority, language, sentiment, requires_human}`, `CanonicalAnnotationStore` automatically marks the sample `PENDING_ADJUDICATION` and routes it to `GET /api/adjudication/queue`.
   - An independent `adjudicator` (verified not to equal `annotator_a` or `annotator_b`) resolves via `POST /api/adjudication/submit`.
   - Original records in `independent_annotations` are **never** overwritten; the resolution writes to `adjudications` and seals the consensus row in `reference_labels`.

---

## 4. Export, IAA Verification, and Reporting

1. **Validated Exports:**
   Admin endpoint `GET /api/admin/export?fmt=csv|json|jsonl&include_model_predictions=false` (also accepts `format=` alias):
   - Keep `include_model_predictions=false` during active collection so model outputs never leak to annotators.
   - Export `json` or `jsonl` after collection freezes to archive normalized `independent_annotations`, `adjudications`, and `reference_labels`.

2. **Regenerate Official Audit Summary & Report:**
   ```bash
   python -m evaluation.inter_annotator_agreement \
     --csv evaluation/annotation_dataset_template.csv \
     --output-json evaluation/iaa_summary.json \
     --output-md evaluation/human_evaluation_report.md
   ```
3. **Audit Chain Integrity:**
   Verify tamper evidence on SQLite logs via `CanonicalAnnotationStore.verify_audit_chain()` or `GET /human-eval/v2/audit/verify` for `reviewer_portal` sessions.

---

## 5. Troubleshooting

| Symptom | Cause | Resolution |
|---|---|---|
| HTTP `401 Missing Bearer authorization token` on `/api/admin/*` | `NEXUS_ENFORCE_ADMIN_AUTH=true` active without `Authorization: Bearer <key>` | Pass `-H "Authorization: Bearer $NEXUS_ADMIN_KEY"` on admin calls |
| HTTP `403` on `/api/next` or `/api/submit` with `--require-auth` | Missing/invalid `X-Reviewer-Token` or token role mismatch (`annotator_a` vs `adjudicator`) | Re-check onboarded `api_token` and ensure `annotator_id` matches the token owner |
| HTTP `400 Assignment conflict` | Attempting to assign the same `annotator_id` to both `annotator_a` and `annotator_b`, or slot already occupied | Assign a different pseudonymous reviewer (`annotator_b`) |
| Startup `ValueError` in `NEXUS_ENV=production` | `NEXUS_ADMIN_KEY` missing, default/known insecure, or `< 32` characters | Generate a >= 32-char secret with `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `iaa_summary.json` shows `PENDING` | Fewer than 300 paired complete & adjudicated rows exist | Continue blind collection; partial/single-annotator rows do not advance finalized status |
