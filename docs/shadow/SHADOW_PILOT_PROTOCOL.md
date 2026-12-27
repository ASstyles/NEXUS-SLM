# G8 Read-Only Shadow Pilot Protocol

1. **Strict Non-Mutation Contract:** Every shadow response carries `X-Nexus-Shadow-Mode: true` and `X-Nexus-Ticket-Mutated: false`. `ShadowPipeline.execute_customer_action()` unconditionally raises `PermissionError`.
2. **Environment Isolation:** `LOCAL_SIMULATION`, `AUTHORIZED_STAGING`, and `AUTHORIZED_PRODUCTION_SHADOW` are isolated in SQLite queries (`WHERE environment_mode = ?`), metrics counters, and JSONL logs. Test/local rows **never** count toward the `5,000`-ticket target.
3. **Runtime Engine Under Shadow Observation:** Default clean-clone `heuristic_fallback_v3` (Layer A `HumanEscalationPolicy V3.1` + Layer B synthetic-seed semantic risk backstop OR-gate; `confidence=null` on rules). Any future neural candidate must first pass `G1–G7` before replacing the shadowed engine.
4. **Data Pipeline & Pseudonymization:** Webhook signature verified (`X-Nexus-Signature`) -> `PrivacyRedactor` scrubs 17 PII/secret classes -> versioned HMAC-SHA256 ticket ID (`anon_<hash>`) -> bounded async queue (`max_queue_size=500`, timeout `3.0s`) -> transactional SQLite WAL + SHA-256 hash-chained `shadow_events`.
5. **Human QA Concordance Sampling:** `ShadowQARoster` reviewers authenticate with per-reviewer `X-Nexus-QA-Token` headers and review pseudonymized predictions (no raw ticket text exposed via `/shadow/review/queue`).
6. **Exit / Gate Passage Criteria (All Mandatory):**
   - Signed partner authorization + DPA + InfoSec approval.
   - `>= 5,000` unique deduplicated `AUTHORIZED_PRODUCTION_SHADOW` tickets.
   - `>= 14` continuous calendar days observed.
   - `0` Sev-1 safety/security/privacy incidents.
   - Valid `shadow_events` hash chain verified via `GET /shadow/audit/verify`.
   - Independent review report signed off.
