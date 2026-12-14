# NEXUS-SLM Shadow Pilot Human Reviewer Guidelines

## 1. Purpose of Shadow Review
Human reviewers evaluate **post-hoc** whether NEXUS-SLM shadow predictions match actual support operations triage decisions, without impacting live customer SLAs or mutating upstream helpdesk tickets.

---

## 2. Privacy & Handling Rules
1. Never copy raw customer names, emails, phone numbers, card numbers, postal addresses, or account IDs into external notes or spreadsheets.
2. Work strictly with HMAC-pseudonymized ticket IDs (`anon_<hash>`) and PII-redacted text persisted in `shadow_predictions` / `shadow_predictions.jsonl`. Reviewer `notes` submitted to `/shadow/review` are also sanitized automatically by `PrivacyRedactor` before storage.
3. Never treat low-confidence shadow predictions (`confidence < 0.70`), invalid/unsupported predictions (`output_validity = false`), or fallback predictions (`inference_mode = heuristic_fallback`) as authoritative triage truth.

---

## 3. Recording Decisions via Shadow Review API

For each reviewed shadow ticket:
- Set `agreed_with_prediction = true` only when **all four triage outputs** (`category`, `priority`, `language`, `requires_human`) are operationally acceptable.
- If **any** output requires correction, set `agreed_with_prediction = false` and supply corrected values (`corrected_category`, `corrected_priority`, `corrected_language`, `corrected_requires_human`) plus brief rationale (`notes`).

```bash
curl -fsS -X POST https://<gateway>/shadow/review \
  -H "Authorization: Bearer $NEXUS_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "anon_...",
    "reviewer_id": "qa_lead_01",
    "agreed_with_prediction": false,
    "corrected_priority": "critical",
    "corrected_requires_human": true,
    "notes": "Account compromise signal warrants critical escalation."
  }'
```

Reviews atomically update `shadow_reviews` and transition the corresponding `shadow_predictions` row from `PENDING_REVIEW` to `REVIEWED`, decrementing `human_review.pending_review_backlog` and updating `disagreement_counts` / `human_override_rate` in `GET /shadow/metrics`.

---

## 4. Safety Escalation Priority Rules
Any missed safety-critical trigger (`fraud_report`, unauthorized account takeover, legal/regulatory demand, double debit / payment loss, physical harm/outage) MUST be logged as an override (`agreed_with_prediction: false`, `corrected_requires_human: true`) and flagged for calibration threshold review.
