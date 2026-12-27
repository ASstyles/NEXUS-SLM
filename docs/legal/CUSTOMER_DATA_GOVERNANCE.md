# Customer Data Governance Policy

**Companion Protocol:** [`docs/data/FIRST_PARTY_COLLECTION_PROTOCOL.md`](../data/FIRST_PARTY_COLLECTION_PROTOCOL.md)  
**Enforcement Controls:** `src/pilot/privacy_redactor.py`, `src/pilot/shadow_pipeline.py`, `src/data/commercial_guard.py`

1. **Data Separation by Origin & Environment:** Strictly isolate `LOCAL_SIMULATION`, `AUTHORIZED_STAGING`, and `AUTHORIZED_PRODUCTION_SHADOW`. Never blend test fixtures, synthetic examples, or public research rows into customer shadow metrics or training corpora.
2. **Consent & Opt-In Gate:** Shadow observation operates strictly under partner DPA authorization (`NEXUS_PILOT_AUTHORIZED=true`, `NEXUS_DPA_APPROVED=true`). Repurposing tickets into training datasets requires separate explicit consent or legally cleared de-identification + Data License Addendum.
3. **Zero-PII Persistence Rule:** Raw unredacted ticket bodies are scrubbed before inference/logging (`PrivacyRedactor` covers 17 categories: credit card, CVV, email, phone, API key, private key, password, PAN, IFSC, Aadhaar, UPI VPA, OTP, URL, bearer token, account ID, address, explicit names). Raw ticket text is **never** returned in `GET /shadow/review/queue`.
4. **Suppression & Withdrawal:** Maintain an immutable hash-only suppression list (`withdrawal_token_hash`) excluding withdrawn records from all future dataset rebuilds.
5. **Non-Commercial Quarantine:** `CC-BY-NC-SA-4.0` and `LICENSE_UNVERIFIED` rows remain isolated in research-only `data/v5/` and are physically blocked from commercial pipelines via `src/data/commercial_guard.py`.
6. **Auditability:** Record SHA-256 dataset manifest hashes, consent policy version, retention purges, and export events in append-only hash-chained logs.
