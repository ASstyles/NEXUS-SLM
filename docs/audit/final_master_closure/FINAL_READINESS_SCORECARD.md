# Final Readiness Scorecard (Evidence-Based, Zero Inflation)

**Date (UTC):** `2026-12-22`  
**Rule:** No points awarded for plans, unused infrastructure, synthetic success, or unverified claims.

| Dimension | Score | Evidence-Based Rationale |
|---|---:|---|
| ML quality | **7.5 / 10** | Strong natural F1 (`0.8809`), clean OOD (`0.8411`), classical refs verified; ML F1 `0.7804 < 0.85` target |
| Multilingual robustness | **6.5 / 10** | EN/HI/HG script transfer balanced (`0.768/0.763/0.763`); `277` ML train rows cap generalization (`0.7804`) |
| Safety | **7.5 / 10** | Prod default `HumanEscalationPolicy V3.1` catches `60/60` `hr70`; V1–V3 fail `hrc_056`, and `v5_challenge` exposes 5 regex-missed `tier_4` rows |
| Research methodology | **9.0 / 10** | Zero leakage, 5-seed protocol, negative results kept, `hrc_056` & preprocessing ablations honest, no label tampering |
| Reproducibility | **9.0 / 10** | Pinned revisions, SHA-256 manifests, offline SBOM, `run_master_validation.py`, exact JSON/CSV artifacts |
| Human validation (`GAP-02`) | **2.0 / 10** | Hardened portal/ethics/recruitment infra complete & tested, **but `0/600` real submissions & `0/300` pairs** |
| Software architecture | **8.5 / 10** | Clean modular FastAPI + SQLite WAL + Next.js `16.5.1`; ADRs, component justification, failure modes documented |
| Backend engineering | **9.0 / 10** | `455/455` CPU pytest, `0` Mypy errors (`96` files), `0` Ruff core, shadow fail-closed auth fixed (`15/15`) |
| Frontend engineering | **8.5 / 10** | `tsc` `0`, `eslint` `0`, `node --test` `6/6` pass; clean SSR & error handling |
| Security | **8.0 / 10** | `0` core Bandit findings, `0` audit script findings, fail-closed shadow auth fixed; online `pip-audit`/Trivy/CodeQL & 56 offline `B615` pending |
| Performance | **8.0 / 10** | Fallback `1.628 ms` P95, V1 `125.79 ms` P95 (`<=150ms`), V2/dual-stream bottleneck cleanly diagnosed |
| Data governance | **7.0 / 10** | `data/v5_commercial_subset/` cleanly isolates `1,476` NC-SA + `285` unverified rows; **commercial HI/HG data still absent** |
| Production readiness | **3.5 / 10** | Local code/infra hardened, **but `0/5,000` live shadow tickets, `4/12` preflight, unpromoted model, NC-SA restriction** |
| Documentation | **9.0 / 10** | `README.md` reconciled with live `.venv` checks, `docs/data/*`, `docs/architecture/*`, `FINAL_SECURITY_ASSESSMENT.md`, 22-file closure package |
