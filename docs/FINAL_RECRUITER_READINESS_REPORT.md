# NEXUS-SLM — Final Recruiter & Principal Reviewer Readiness Report

> **[HISTORICAL / SUPERSEDED — PR #33 SNAPSHOT]** Preserved for audit lineage prior to remote Kaggle GPU completion (Stages 1–4 + 3/5 seeds) and final closure hardening. For current authoritative scores and evidence, see [`FINAL_10_OF_10_EVIDENCE_AUDIT.md`](FINAL_10_OF_10_EVIDENCE_AUDIT.md).

> **Assessment Verdict:** **Engineering & Security Production-Hardened; Research Execution Queue-Blocked; External Validation `PENDING`**  
> **Honest Evidence-Earned Score (Section 13 Fixed 100-Point Rubric):** **`70.0 / 100`** (up **`+9.0`** from **`61.0 / 100`** at baseline re-audit on `main` commit `4999573d`). Do **not** declare `10/10`: `15.0` points remain gated behind queued Kaggle 5-seed remote GPU completion (`Research`, `ML`, `5-Seed Stats`), `13.0` points remain strictly gated on `PENDING_EXTERNAL_DEPENDENCY` (`Human Eval V2` `0/300` and `Shadow Pilot` `0` tickets), and `2.0` points reflect immutable V5 calibration tail sparsity / offline `npm audit` proxy limits.

---

## 1. Domain-by-Domain Evidence Score Breakdown (`61.0 -> 70.0 / 100`)

| Domain | Max | Baseline (`4999573d`) | Current Branch | Delta | Evidence Basis & Remaining Gap |
|---|---:|---:|---:|---:|---|
| **Problem definition and architecture** | 8 | 7.5 | **8.0** | `+0.5` | Added isolated `char_only` & `script_only` ablation paths in `ScriptAwareDualStreamClassifier`; unified 6-tier `safety_risk_tier` taxonomy across policy, portal, protocol, and guides. |
| **Dataset quality and governance** | 10 | 8.5 | **8.5** | `0.0` | `4,144` V5 rows verified (`0` cross-split/org/temporal collisions); `-1.5` retained for immutable `<5` `cal` tail counts and `61.6%` curated share in `multilingual/test`. |
| **ML implementation and benchmark quality** | 12 | 8.5 | **11.5** | `+3.0` | Fixed 10% learning-curve `CalibratedClassifierCV` crash, gated `bf16` to `sm_80+` with `fp16_gradscaler` + FP32 retry, caught & fixed Kaggle `transformers 5.20.2` MuRIL `vocab_size=5` bug, added `char_only`/`script_only` & 4-backbone 5-seed harness; `-0.5` pending remote run completion. |
| **Research contribution and experiment completion** | 15 | 3.5 | **4.0** | `+0.5` | `9` completed V5 models verified on disk + disaggregated public vs curated baseline proof; `-11.0` pending Kaggle GPU queue (`XLM-R`, `IndicBERTv2`, `HingRoBERTa`, `MuRIL`, `ScriptAwareDualStreamClassifier`, 5-seed ablations). |
| **Statistical rigor and reproducibility** | 10 | 5.0 | **6.5** | `+1.5` | Exact McNemar, Holm-Bonferroni, cluster bootstrap 95% CIs, disaggregated public vs curated, and Wilson safety recall intervals computed over all `9` verified on-disk models; `-3.5` pending 5-seed `multiseed_runs.json`. |
| **API and backend engineering** | 10 | 9.0 | **10.0** | `+1.0` | `/ready` lazy manifest verification + 503 fail-closed, `/model/rollback` strict-mode atomic preservation + 503 fail-closed, `utcnow()` eliminated in `human_eval.py` & `shadow_pipeline.py`. |
| **Security, privacy and safety** | 10 | 8.5 | **10.0** | `+1.5` | `0` High Bandit, `B310` eliminated (`HTTPSConnection` HTTPS-only), `trust_remote_code=False` defaults, portal intake PII blocking, expanded AWS/`sk-`/`xox`/PEM/IFSC redaction + benign prose password fix, `14/14` red-team + `6/6` negative controls + `0` PII leaks. |
| **MLOps, CI/CD and deployment engineering** | 10 | 9.0 | **9.5** | `+0.5` | `ShadowPipeline` wired to deterministic fallback, HMAC pseudonymization, sampling, 30-day retention purge + E2E synthetic tests alongside `18/18` dependency sync & Trivy CI; `-0.5` for unhashed Docker runtime install / proxy `npm audit` `502`. |
| **Independent human validation** | 8 | 0.0 | **0.0** | `0.0` | Infrastructure hardened (`100 EN / 100 HI / 100 HG / 20 mixed`, PII blocking, per-language $\kappa$), while `0 / 300` human annotations exist (`PENDING_EXTERNAL_DEPENDENCY`; zero unearned points). |
| **Real-world shadow pilot** | 5 | 0.0 | **0.0** | `0.0` | Pipeline hardened and E2E-tested synthetically, while `0` live customer tickets exist (`PENDING_EXTERNAL_DEPENDENCY`; `BLK-01..03`). |
| **Documentation and recruiter presentation** | 2 | 1.5 | **2.0** | `+0.5` | Overhauled `README.md` (<5 min 5-question navigator, architecture flow, 15-min demo, lessons learned) + all final domain reports strictly verified against disk artifacts. |
| **TOTAL EVIDENCE-EARNED SCORE** | **100** | **61.0** | **70.0** | **`+9.0`** | **No unearned points awarded for queued GPU runs or pending external validation.** |

---

## 2. How to Review NEXUS-SLM in Under 5 Minutes

1. **Read the Executive Framing:** [`README.md`](../README.md) (`Architecture -> Five Questions -> What I Built, Measured, Learned -> Demo Commands`).
2. **Verify Data & Benchmark Integrity Directly:** Run `python -m nexus audit-data && python -m nexus validate-results`.
3. **Inspect Statistical Honesty & Negative Results:** Read [`docs/RESEARCH_STATISTICAL_VALIDATION_REPORT.md`](RESEARCH_STATISTICAL_VALIDATION_REPORT.md) (`calibrated_linear_svm` vs `mbert_cls` non-significance on Nat F1, `qwen25_05b_hybrid_v2` curated vs public collapse).
4. **Verify Safety, Privacy & Fail-Closed Production Engineering:** Run `python scripts/evaluation/run_adversarial_red_team_v5.py && python scripts/deployment/run_security_audit.py`.
5. **Audit External Gate Discipline:** Check `experiments/artifacts/human_eval_v2_validation_status.json` (`0/300` `PENDING`) and `experiments/artifacts/pilot_metrics.json` (`0` live tickets, `BLK-01..03` blocking canary).

---

## 3. Exact Path to Close Remaining Points

1. **Remote GPU Dequeue & Retrieval (`+15.0` points when completed cleanly):** Once `nexus-slm-research-v5-remote-gpu` (v4) or `nexus-slm-v5-gpu-p100` (v2) transitions from `QUEUED` to `COMPLETE`, run `--retrieve-only`, `python -m nexus.statistical_postprocess`, `python -m nexus generate-reports`, and `python -m nexus validate-results`.
2. **External Human Eval V2 Collection (`+8.0` points):** Recruited independent bilingual annotators author & blind-annotate $\ge 100$ English, $\ge 100$ Devanagari Hindi, and $\ge 100$ Hinglish tickets achieving $\kappa \ge 0.80$.
3. **14-Day Live CRM Shadow Pilot (`+5.0` points):** Execute 14-day DPA-approved CRM shadow mirroring over $\ge 5,000$ production tickets passing all 6 canary gates.
