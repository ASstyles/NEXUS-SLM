# External Actions Required

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `python scripts/audit/generate_ultimate_completion_package.py`
- **Primary Evidence:** `evidence/ultimate_completion/execution_ledger.json`

---

| Blocker | Owner | Action Required | Acceptance Evidence |
|---|---|---|---|
| Ethics / IRB Approval | Research Owner / IRB | Approve protocol v2.2.1 & consent forms | Signed approval ID |
| 6 Primary Reviewers + 1-2 Adjudicators | Research Ops | Recruit & qualify EN/HI/HG annotators | 600 genuine submissions, 300 pairs, kappa >= 0.80 |
| Commercial Dataset Rights & Legal Sign-off | Legal Counsel | License IndicSentiment/Flipkart or acquire consented HI/HG corpus | Signed legal memo |
| Partner Authorization & DPA | Partner Sponsor / DPO | Execute pilot auth + DPA | `NEXUS_PILOT_AUTHORIZED=true`, signed DPA |
| Prod TLS 1.3, KMS, Vault, Redis TLS | SRE / SecOps | Provision certs, KMS ARN, `/run/secrets`, `rediss://`, `TRUSTED_PROXIES` | Preflight `12/12` PASS |
| 14-Day Shadow Observation | Partner / Ops | Mirror `>=5,000` authorized real tickets | 0 Sev-1, verified audit chain |
| Real Public HI/HG Data Expansion | Data / ML Lead | Collect genuine consented Hindi/Hinglish banking/support tickets | G2 `>=0.8500` on frozen/V6 eval |
