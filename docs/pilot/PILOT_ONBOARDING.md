# Pilot Partner Onboarding Guide — NEXUS-SLM

> **Status:** `READY_FOR_PARTNER_DPA` | **Live Partners Connected:** `0` (`PENDING`)

## 1. Prerequisites Before Data Transfer or Shadow Wiring

1. Signed Data Processing Addendum (DPA) / research consent form defining retention window (default: 30 days) and deletion SLA.
2. Explicit opt-out/opt-in confirmation prohibiting training on unredacted personal data.
3. Completion of the Partner Taxonomy Crosswalk mapping internal queue names -> NEXUS-SLM 14 categories and 4 priorities (`low`, `medium`, `high`, `critical`).
4. Pre-pilot PII dry-run verification on 25 de-identified sample rows using `python -m nexus.pilot_cli ingest-anonymize`.

## 2. Onboarding Checklist

- [ ] Assign Partner Technical Contact and Support Operations Lead.
- [ ] Configure deployment secret keys (`NEXUS_ADMIN_API_KEY`, `NEXUS_PSEUDONYM_SALT` — never default/dev secrets).
- [ ] Export sample historical ticket dump (`JSONL` or `CSV`: fields `ticket_id`, `text`, optional `timestamp_utc`, `org_queue`, `true_category`, `true_priority`).
- [ ] Run mandatory local PII scrubbing (`PrivacyRedactor`) and inspect sample output manually for domain-specific entity patterns (e.g., partner order prefixes, internal employee IDs).
- [ ] Confirm shadow webhook isolation: ensure consumer reads from read-only queue and writes ONLY to `pilot_logs/shadow_predictions.jsonl`.
- [ ] Establish weekly KPI review cadence (`Category Macro-F1`, `Critical Safety Recall`, `Human Override Rate`, `P95 Latency ms`, `ECE`).
