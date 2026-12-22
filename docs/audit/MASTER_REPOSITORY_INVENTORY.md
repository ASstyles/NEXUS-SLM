# Master Repository Inventory

**Audit Date (UTC):** `2026-12-22`  
**Repository:** `https://github.com/ASstyles/NEXUS-SLM`  
**Base Commit:** `76c1fd08ef3af89aac026c43cc9fd62b50a8ced4` (`feat/nexus-slm-final-evidence-closure`, 22 commits ahead of `origin/main` `bc99d93`)  
**Closure Branch:** `feat/nexus-slm-comprehensive-closure`

---

## Subsystem Inventory

| Subsystem | Intended Purpose | Exists? | Active Runtime? | Independently Tested? | Meaningful Tests? | Security Sensitive? | Classification | Evidence |
|---|---|---|---|---|---|---|---|---|
| `api/main.py` | FastAPI inference, health, metrics, rollback, benchmark endpoints | Yes | Yes | Yes | Yes | Yes | Production-facing | `tests/test_api*.py`, `455/455` CPU pytest |
| `api/auth.py` | Constant-time Bearer `NEXUS_ADMIN_KEY` admin guard | Yes | Yes | Yes | Yes | Yes (Critical) | Production-facing | `hmac.compare_digest`, `tests/test_security_remediation.py` |
| `api/middleware.py` | Security headers, body limits, trusted-proxy IP, Redis/memory rate limit | Yes | Yes | Yes | Yes | Yes | Production-facing | `tests/test_distributed_reliability_and_safety.py`, `tests/test_redis_production_acceptance.py` |
| `api/shadow.py` + `src/pilot/shadow_pipeline.py` | Non-mutating shadow ingestion, HMAC pseudonymization, SQLite WAL + hash chain | Yes | Opt-in / Shadow | Yes | Yes | Yes (Critical) | Production-facing (hardened fail-closed auth in this branch) | `tests/test_shadow_fail_closed_auth.py`, `tests/test_phase4_shadow_security.py` |
| `src/pilot/privacy_redactor.py` | Linear-time regex PII redaction | Yes | Yes | Yes | Yes | Yes | Production-facing | `test_codeql_security_remediation.py`, linear `<20ms` timing |
| `src/pilot/preflight.py` | 12-check staging/production shadow preflight validator | Yes | Ops CLI | Yes | Yes | Yes | Production-facing | `tests/test_gap04_deployment_readiness.py` (`4/12` pass locally) |
| `src/inference/policy.py` | `HumanEscalationPolicy V3.1` deterministic safety guardrails | Yes | **Default Runtime** | Yes | Yes | Yes (Critical) | Production-facing | `tests/test_safety_adversarial_comprehensive.py` |
| `src/inference/rules.py` | Deterministic heuristic fallback classifier | Yes | **Default Runtime** | Yes | Yes | Yes | Production-facing | `tests/test_heuristic_and_safety_regression.py` |
| `src/inference/engine.py` | Parity-checked neural checkpoint inference (`weights_only=True`) | Yes | Opt-in | Yes | Yes | Yes | Experimental | `tests/test_neural_inference_and_lifecycle.py` |
| `src/models/multilingual_dual_stream.py` | Byte/char CNN + script fusion dual-stream architecture | Yes | Research only | Yes | Yes | Low | Experimental (negative result documented) | `tests/test_dual_stream_architecture_comprehensive.py` |
| `src/models/registry.py` + `models/registry.json` | 7-state promotion governance registry (12 entries, 0 neural approved) | Yes | Yes | Yes | Yes | Medium | Production-facing | `python -m nexus.mlops verify-all` |
| `evaluation/canonical_store.py` | Blind GAP-02 SQLite WAL store, PBKDF2-HMAC-SHA256 auth, immutability triggers | Yes | Portal | Yes | Yes | Yes (Critical) | Ready (awaiting external humans) | `tests/test_gap02_portal_hardening.py` |
| `evaluation/annotation_dashboard.py` | Blind human annotation & adjudication FastAPI web portal | Yes | Portal | Yes | Yes | Yes | Ready (awaiting TLS host & IRB) | `tests/test_gap02_portal_hardening.py` |
| `evaluation/inter_annotator_agreement.py` | Cohen's/Fleiss'/Krippendorff's IAA calculator | Yes | Eval CLI | Yes | Yes | Low | Production-facing | `tests/test_gap02_human_evaluation.py` |
| `dashboard/` | Next.js `16.5.1` + React `19.3.1` + TS operator dashboard | Yes | UI | Yes | Yes | Medium | Production-facing | `tsc`: 0, `eslint`: 0, `node --test`: `6/6` |
| `nexus/` | CLI (`mlops`, `validate-documentation`, `reproduce`, `v5_builder`, `audit_data`) | Yes | CLI / CI | Yes | Yes | Medium | Production-facing | `python -m nexus.mlops verify-all` |
| `data/v5/` | Frozen V5 dataset (`4,144` rows; `1,476` NC-SA + `285` unverified) | Yes | Research benchmark | Yes | Yes | Governance | Research-only (frozen) | `data/v5/dataset_v5_manifest.json` |
| `data/v5_commercial_subset/` | Commercially permitted / repo-authored subset (`2,383` rows; `0` NC/unverified) | Yes | Added in this branch | Yes | Yes | Governance | Commercial-isolated subset | `tests/test_dataset_licensing_isolation.py` |
| `deploy/annotation_portal/` | Caddy TLS 1.3 + Dockerfile + Compose for GAP-02 portal | Yes | Deploy kit | Yes | Yes | Yes | Ready (external host needed) | `tests/test_gap02_portal_hardening.py` |
| `scripts/ci/run_master_validation.py` | Deterministic local validation orchestrator with strict exit codes | Yes | Added in this branch | Yes | Yes | Low | Tooling | `docs/audit/final_master_closure/master_validation_local.json` |
| `scripts/deployment/run_final_e2e_validation.py` | Legacy E2E smoke script (stale SmolLM log fixed) | Yes | Manual only | Not in CI | Manual | Low | Legacy / optional | Fixed line 83 log label |
| `.github/workflows/ci.yml` + `codeql.yml` | Python 3.10–3.13 matrix, Redis 7.4, Trivy, pip-audit, CodeQL, Docker smoke | Yes | CI | Remote | Remote | Yes | Production-facing | Remote run required post-push |
