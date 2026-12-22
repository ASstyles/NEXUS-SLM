# Final Readiness Scorecard (Evidence-Based, Zero Inflation)

**Date (UTC):** `2026-12-22`  
**Rule:** Zero points for plans, unused infrastructure, synthetic data, or unverified claims.

| Dimension | Score | Evidence-Based Rationale |
|---|---:|---|
| ML quality | **7.5 / 10** | Strong natural F1 (`0.8809`), `tfidf_char_wb_lr_5x` = `0.6833` ML F1, 5-seed SGD & T4 studies verified; `G2` `0.7804 < 0.85` |
| Multilingual robustness | **6.5 / 10** | `0.0000` UNK rate proven across all 190 `v5_multilingual_test` rows; `277` ML train rows cap F1 at `0.7804` |
| Safety | **8.5 / 10** | `enriched_safety_challenge_v5` FN dropped `30 -> 12` (`True`) / `52 -> 16` (`False`), `tier_1/2/4 = 0`, FP `-1`, `80/80` tests; `hrc_056` label-policy mismatch & `v5_chl_0204` remain honestly open |
| Research methodology | **9.5 / 10** | Zero leakage, `sample_weight` CV isolation, negative ablations kept, exact PR-snapshot tokenizer bug fixed, zero label tampering |
| Reproducibility | **9.5 / 10** | Remote CI lockfile clean install + `pip-audit` GREEN, pinned SHAs, offline SBOM, deterministic validators & benchmarks |
| Human validation (`GAP-02`) | **2.0 / 10** | Hardened portal/TLS/ethics/recruitment + negative-path tests complete, **but `0/600` real submissions & `0/300` pairs** |
| Data governance | **7.5 / 10** | Online HF license verification done (`IndicSentiment`, `flipkart`, `hpe-ai` wrapper flags verified); `1,476` NC-SA + `285` unverified isolated; `CC-BY-4.0` candidates identified |
| Commercial readiness | **3.0 / 10** | Clean subset has `0` NC-SA/unverified rows, **but `0` real public HI/HG rows** and full V5 models remain research-only |
| Architecture | **8.5 / 10** | `src/` module usage fully mapped (25 runtime / 19 script / 2 unimported), ADRs/failure modes accurate, zero misleading claims |
| Backend engineering | **9.5 / 10** | Full CPU pytest + `38` new edge-case tests + `0` Mypy (`96` files) + `0` Ruff core + live Redis `7.4` CI GREEN + fail-closed shadow `403` w/ headers |
| Frontend engineering | **8.5 / 10** | `tsc` `0`, `eslint` `0`, `node --test` `6/6`, `4/4` runtime deps used |
| Security | **9.0 / 10** | `0` prod Bandit `-ll`, **all 57 `scripts/` `B615` triaged**, **all 6 open CodeQL alerts fixed**, top supply-chain & compose risks remediated, Trivy CI GREEN *(remote CodeQL re-check pending push)* |
| Performance | **8.5 / 10** | Live ASGI c=1/c=4, SQLite WAL contention (`54.96 -> 39.79 rps`), linear 99k `PrivacyRedactor` (`<101 ms`, fail-closed `0.0068 ms`), V1 `125.79 ms` P95 |
| Reliability | **8.5 / 10** | Hash-chain tamper detection verified across `92` WAL rows, backup/restore verified, fail-closed auth & rate limiting tested |
| Production readiness | **3.5 / 10** | Local/CI engineering strong, **but `0/5,000` live shadow tickets, `4/12` preflight, unpromoted model, NC-SA restriction** |
| Documentation | **9.5 / 10** | Every README/audit/security/data/architecture claim synced with live code, online HF checks, and GitHub CI |
