# External Dependencies Register

**Date (UTC):** `2026-12-18`

All engineering, software, statistical, and Kaggle GPU experimentation work that can be executed within the repository has been completed. The following external dependencies remain outside the reach of automated execution:

| Dependency ID | Gate Blocked | Current State | Exact Action Required to Unblock |
|---|---|---|---|
| **EXT-01 (External Human Annotators & Adjudicators)** | `GAP-02`, `G8` | `0` onboarded reviewers; `0 / 300` paired annotations; `0 / 600` individual submissions | Account owner authorizes distribution of `evaluation/human_evaluation/recruitment_package/` to real bilingual English/Hindi/Hinglish annotators + 1–2 adjudicators, deploys TLS HTTPS portal (`--require-auth`), executes balanced assignment, and collects `600` blind submissions + adjudications. |
| **EXT-02 (Additional Authentic Multilingual Training Data)** | `G2` (`>= 0.85` Multilingual Macro F1) | `ml_train` contains only `277` rows (`7–18` per tail class); V1/V2/V3 training interventions on frozen `277` rows plateau below `0.85` | Acquire/curate additional genuine, licence-cleared Hindi (Devanagari & mixed-script) and Romanized Hinglish customer-support training examples (especially for `refund_request`, `payment_failure`, `order_cancel`, `account_access`, `order_tracking`) without touching locked test splits. |
| **EXT-03 (Authorized Live Shadow Pilot Partner & Infra)** | `G8` (`>= 5,000` live tickets / `>= 14` days) | `0 / 5,000` `AUTHORIZED_PRODUCTION_SHADOW` tickets; preflight `AUTHORIZATION_PENDING` (`4/12` checks pass locally) | Obtain signed partner authorization (`NEXUS_PILOT_AUTHORIZED`, `NEXUS_PARTNER_AUTH_REF`) and DPA (`NEXUS_DPA_APPROVED`), provision TLS cert, KMS, Vault, `rediss://` Redis, `NEXUS_ADMIN_KEY`, `NEXUS_PILOT_HMAC_SALT`, and staff `ShadowQARoster`. |
