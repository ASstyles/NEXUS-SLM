# Shadow Pilot Incident Response Playbook

## 1. Severity Definitions

- **Sev-1 (Immediate Stop):** Any confirmed PII leak to logs/exports, unauthorized customer mutation, broken `shadow_events` hash chain, unauthenticated endpoint exposure, leaked HMAC/admin secret, or confirmed safety-escalation bypass on a real high-risk ticket.
- **Sev-2 (Urgent, < 4h):** Sustained error rate > `5%`, Redis outage causing fail-closed HTTP `503` > `10 min`, queue saturation / backpressure drops > `2%`, TLS cert expiry < `14` days.
- **Sev-3 (Standard, < 24h):** Drift alert (PSI jump), single-reviewer token lockout, elevated QA override rate (> `20%`).

## 2. Immediate Containment Actions (Sev-1)

1. **Disable Partner Mirroring:** Pause webhook relay on partner side (primary triage remains 100% unaffected because shadow mode is decoupled and read-only).
2. **Revoke & Isolate:** Set `NEXUS_PILOT_AUTHORIZED=false`, rotate `NEXUS_ADMIN_KEY`, `NEXUS_PILOT_HMAC_SALT` (bump `NEXUS_PILOT_HMAC_KEY_VERSION`, retain `_PREVIOUS` strictly for forensic verification if uncompromised), and revoke affected `X-Nexus-QA-Token` entries.
3. **Preserve Forensics:** Capture online SQLite WAL backup (`ShadowPipeline.backup_database`) and `GET /shadow/audit/verify` output into immutable encrypted incident storage.
4. **Assess Scope:** Confirm `environment_mode`, ticket count affected, zero downstream mutations, and exact PII categories exposed.
5. **Notify:** Trigger partner DPO / SecOps notification per DPA SLA (`[TBD — e.g., within 24h]`). Do **not** resume pilot until root-cause fix passes regression tests and partner signs off restart.

## 3. Escalation Contacts (Blank Until Pilot Kickoff)

| Role | Contact | On-Call Channel |
|---|---|---|
| Shadow Pilot Owner | `[TBD]` | `[TBD]` |
| Partner SecOps Lead | `[TBD]` | `[TBD]` |
| Partner DPO / Privacy | `[TBD]` | `[TBD]` |
| SRE On-Call | `[TBD]` | `[TBD]` |
