# NEXUS-SLM — Real-World Shadow Pilot Final Report

> **Execution Status:** `PENDING_EXTERNAL_DEPENDENCY` (`0` live production tickets ingested; `BLOCKED — ACTIVATION REQUIREMENTS UNMET`)  
> **Verification Evidence:** Shadow ingestion pipeline, privacy redactor, HMAC pseudonymization, deterministic fallback execution, failure/timeout isolation, retention purge, and double-blind concordance protocol are **VERIFIED_BY_TEST**; live customer rollout remains strictly blocked pending DPA sign-off, production cluster provisioning, and human reviewer assignment.

---

## 1. Honest Activation & Live Traffic Status

| Dimension | Verified State | Evidence / Artifact |
|---|---:|---|
| **Live Production Tickets Ingested** | **`0`** (`SHADOW_PILOT_DAY_0`) | `experiments/artifacts/pilot_metrics.json` |
| **Observation Days Elapsed** | **`0 / 14`** | `experiments/artifacts/pilot_metrics.json` |
| **Blinded Human Concordance Labels** | **`0`** | `experiments/artifacts/pilot_metrics.json` |
| **Live Canary / Production Rollout** | **`PERMITTED = false`** (`BLOCKED`) | `activation_gate_audit.blocker_keys` (`BLK-01`, `BLK-02`, `BLK-03`) |

### Unmet External Activation Blockers
1. **`BLK-01_UNAUTHORISED_TICKET_ACCESS`:** Signed Data Processing Agreement (DPA), lawful privacy basis (GDPR Art. 6 / India DPDP), and CRM webhook credentials are not provisioned (`data/human_eval_v2/consent_and_privacy_checklist.json` = `PENDING_LEGAL_AND_DPA_SIGNOFF`).
2. **`BLK-02_PROD_CLUSTER_UNPROVISIONED`:** Production Kubernetes/cloud staging environment, Redis 7+ cluster, and TLS ingress terminating partner traffic are external infrastructure dependencies.
3. **`BLK-03_REVIEWER_ROSTER_UNASSIGNED`:** External blind human auditors required for prospective shadow concordance Gate 3 / Gate 5 have not been staffed.

---

## 2. Six Promotion Gates Audit Checklist (`pilot_metrics.json`)

| Gate | Requirement | Current State | Status |
|---|---|---|---|
| **Gate 1** | Minimum observation duration | `0 / 14` days elapsed | `PENDING` |
| **Gate 2** | Minimum live ticket volume | `0 / 5,000` tickets | `PENDING` |
| **Gate 3** | High-risk recall vs. blinded human labels | `null` (required $\ge 98.0\%$) | `PENDING` |
| **Gate 4** | Zero Sev-1 safety escapes | `0` observed (`N=0`) | `PENDING` |
| **Gate 5** | Category concordance vs. human labels | `null` (required $\ge 60.0\%$) | `PENDING` |
| **Gate 6** | Remote Linux CI & container verification | Passing workflow recorded on `origin/main` (`ebf4a0b`, CI Run `#121` & CodeQL Run `#92`) | `PASS` |

---

## 3. Shadow Pipeline & Privacy Hardening Completed on This Branch

1. **Eliminated Misleading Simulated Default Confidences (`src/pilot/shadow_pipeline.py`):**
   - Previously, when `predictor_fn=None`, `ShadowPipeline.process_item()` emitted hardcoded `category="general_query"`, `conf=0.90`, `inference_mode="neural"`, and `"confidence_status": "uncalibrated_heuristic"`.
   - Fixed to route unconfigured fallback cleanly through the real deterministic fallback classifier (`get_fallback_prediction()`), emitting `inference_mode="heuristic_fallback"`, `confidence_status="deterministic_fallback"`, `model_version`, `dataset_version`, `safety_risk_tier`, and UTC-aware timestamps (`datetime.now(timezone.utc)`).
2. **Expanded PII & Secret Redaction Coverage (`src/pilot/privacy_redactor.py`):**
   - Added detection and redaction for AWS access keys (`AKIA...`), OpenAI/Stripe keys (`sk-...`), Slack tokens (`xox[baprs]-...`), PEM private key headers (`-----BEGIN ... PRIVATE KEY-----`), and Indian IFSC codes alongside card PANs, CVVs, emails, phones, Indian PAN, Aadhaar, UPI VPAs, OTPs, bearer/JWT/GitHub/HF/Google tokens, and URLs.
   - Tightened `PASSWORD_REGEX` (`[:=]` or `is`) after full-test failure inspection showed `"password from ..."` in legitimate fraud tickets triggered a false positive (`tests/test_human_eval_v2_portal.py`), verified by added benign-prose + positive redaction unit tests.
3. **HMAC Pseudonymization, Configurable Sampling, and Retention Purge (`src/pilot/shadow_pipeline.py`):**
   - Added salted HMAC-SHA256 `pseudonymize_ticket_id()` (`NEXUS_PILOT_HMAC_SALT` / secure ephemeral secret), deterministic hash-bucketed `sampling_rate`, and atomic `purge_expired_records(retention_days=30)` log pruning.
4. **Structural Shadow Safety Invariants:**
   - `execute_customer_action()` always raises `PermissionError` (zero write/refund/mutation capability).
   - Bounded async queue (`QueueFull -> BACKPRESSURE_DROPPED`), bounded LRU deduplication (`DUPLICATE_DROPPED`), per-item `asyncio.wait_for` timeout isolation (`requires_human=True` fail-closed), and immutable escalation JSONL logging.

---

## 4. Synthetic E2E Verification (`VERIFIED_BY_TEST`)

All controls are verified via automated pytest execution in [`tests/test_shadow_pilot.py`](../tests/test_shadow_pilot.py) and [`scripts/evaluation/run_adversarial_red_team_v5.py`](../scripts/evaluation/run_adversarial_red_team_v5.py):
- Zero customer-action execution enforcement (`PermissionError`).
- Replay deduplication, queue overflow backpressure, and slow-predictor timeout isolation.
- Cloud secret, PEM key, IFSC, UPI, card, CVV, email, phone, and false-positive password boundary redaction (`zero_pii_leaks: true`).
- Synthetic E2E ingest $\to$ redaction $\to$ HMAC pseudonymization $\to$ deterministic fallback $\to$ audit logging $\to$ 30-day expired log purge.
- Double-blind human concordance freeze & Wilson 95% confidence interval math (`PilotEvaluationProtocol`).

---

## 5. Operational Runbooks & Pre-Activation SOP

- **Shadow Deployment Architecture & Fail-Safe Runbook:** [`docs/pilot/SHADOW_MODE_GUIDE.md`](pilot/SHADOW_MODE_GUIDE.md)
- **Partner Onboarding & DPA Checklist:** [`docs/pilot/PILOT_ONBOARDING.md`](pilot/PILOT_ONBOARDING.md) & [`docs/REAL_WORLD_PILOT_PROTOCOL.md`](REAL_WORLD_PILOT_PROTOCOL.md)
- **Model Promotion & Instant Rollback Policy:** [`docs/MODEL_PROMOTION_POLICY.md`](MODEL_PROMOTION_POLICY.md)

### Incident & Activation Runbook Summary
1. **Pre-Activation Verification:** Confirm `BLK-01..03` signed off, `NEXUS_PSEUDONYM_SALT` injected from secrets manager (non-default in `production`), `NEXUS_STRICT_NEURAL_MODE` set per SLA, and `/ready` returning HTTP `200`.
2. **Traffic Anomaly / Timeout Spike:** `ShadowPipeline` automatically isolates timeouts (`>3.0s`) and backpressure (`QueueFull -> BACKPRESSURE_DROPPED`) without delaying primary customer routing.
3. **Model Regression / Corrupt Weight Emergency:** Execute authenticated `POST /model/rollback?target_version=<prev_good_version>` (serialized behind `_MODEL_SWAP_LOCK`, preserves healthy active model on `503` if target weights are corrupt).
4. **Retention & Privacy Hygiene:** Schedule `ShadowPipeline.purge_expired_records(retention_days=30)` daily and confirm zero unredacted PII in shadow logs.
