# 14-Day Shadow Pilot Operations Runbook

## Daily Checklist (Days 1–14 UTC)

1. **Liveness & Auth:** Probe `GET /shadow/health`, confirm TLS cert expiry `>= 14` days, verify Redis `PONG` and `rate_limiter.mode == redis_distributed`.
2. **Volume & Environment Purity:** Record unique `AUTHORIZED_PRODUCTION_SHADOW` count toward `5,000` (verify `LOCAL_SIMULATION` = `0` inside production DB).
3. **Safety & Quality Metrics (`GET /shadow/metrics`):** Check escalation rate, critical-risk review backlog, confidence/abstention distribution, category PSI drift (`threshold >= 20` samples), failed inference rate (`target < 1%`), backpressure drops (`target 0`), CPU P50/P95/P99 latency.
4. **Audit Chain & Backup:** Call `GET /shadow/audit/verify` (`valid: true`); run daily encrypted online SQLite WAL backup + checksum log.
5. **QA Review Cadence:** Confirm `shadow_reviewer` clears daily stratified sample and escalates any suspected Sev-1 miss to `shadow_lead` within 4 hours.
6. **Log & Retention Hygiene:** Confirm `PrivacyRedactor` self-test passes and scheduled retention purges respect DPA window.

## Exit Report Contents (Day 14+ / `>= 5,000` Tickets)

- Total unique authorized tickets & exact UTC start/end timestamps (`>= 14` continuous days).
- Zero-mutation confirmation + complete `shadow_events` hash-chain verification proof.
- Latency P50/P95/P99, error/timeout/drop rates, memory/CPU headroom.
- Human QA sample size, agreement/override rates by language & risk tier, and adjudicated disagreement themes.
- Complete incident log (`0` Sev-1 required for G8 passage).
- Independent reviewer sign-off recommendation.
