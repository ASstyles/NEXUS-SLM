# G8 Shadow Deployment Report

**Status:** **`AUTHORIZATION_PENDING`** (`0 / 5,000` `AUTHORIZED_PRODUCTION_SHADOW` tickets; `4 / 12` local preflight checks passing)  
**Canonical Preflight Details:** [`evaluation/reports/final_human_validation_multilingual_closure/SHADOW_PILOT_READINESS.md`](../../../evaluation/reports/final_human_validation_multilingual_closure/SHADOW_PILOT_READINESS.md)

## Key Fix Verified in This Closure

- **Fail-Closed Production Authorization (`SEC-NEW-01`):** Previously, `ShadowPipeline.ingest_ticket()` checked HMAC salt length in staging/prod init but did not reject ticket ingestion when `authorization_granted=False`. Fixed in `src/pilot/shadow_pipeline.py` and `api/shadow.py` (`AUTHORIZATION_REQUIRED` -> HTTP `403 Forbidden`).
- **Verification:** `tests/test_shadow_fail_closed_auth.py` + `tests/test_phase4_shadow_security.py` + `tests/test_shadow_endpoints.py` + `tests/test_gap04_deployment_readiness.py` (**`15 / 15 PASS`**).
- **Non-Mutation Guarantee:** `/shadow/ingest` sets `X-Nexus-Shadow-Mode: true` and `X-Nexus-Ticket-Mutated: false`; `execute_customer_action()` raises `PermissionError`.
- **Environment Isolation:** Preserved `7` `LOCAL_SIMULATION_UNLABELLED` predictions, `6` local escalations, and `285` telemetry rows are excluded from `G8` counters (`0 / 5,000`).
