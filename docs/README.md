# NEXUS-SLM Documentation Directory

This directory contains the authoritative engineering, scientific, experimental, security, and operational documentation for **NEXUS-SLM**.

---

## Authoritative Closure & Research Deliverables (`2026-12-09`)

1. **[Final Evidence Audit & 100-Point Scorecard](./FINAL_10_OF_10_EVIDENCE_AUDIT.md)** — Exact claim-to-artifact-to-command evidence ledger and conservative rubric evaluation.
2. **[Initial Gap Analysis](./FINAL_10_OF_10_GAP_ANALYSIS.md)** — Independent pre-remediation repository audit separating verified facts, partial executions, and defects.
3. **[Research Contribution & Dual-Stream Ablation Report](./RESEARCH_CONTRIBUTION_AND_ABLATION_FINAL_REPORT.md)** — Component (`encoder_only`, `encoder_char`, `encoder_script`, `full`, `char_script_only`, `char_only`, `script_only`), fusion (`concat`, `gated`, `attention`, `residual`), adaptation, seq-len, learning-curve, and honest negative-result analysis.
4. **[5-Seed / 3-Seed Statistical Validation Report](./FIVE_SEED_STATISTICAL_VALIDATION_REPORT.md)** — Historical Dec-09 snapshot (McNemar, Holm-Bonferroni, and 2,000-resample cluster-bootstrap comparisons; full 5-seed `[7, 42, 99, 1337, 2026]` matrix subsequently completed — see [`docs/audit/final_master_closure/`](./audit/final_master_closure/)).
5. **[Remote GPU Model Ladder Report](./REMOTE_GPU_MODEL_LADDER_FINAL_REPORT.md)** & **[Kaggle GPU Recovery Report](./KAGGLE_GPU_RECOVERY_REPORT.md)** — Full 12-model V5 ladder + batch-2 resume hardening.
6. **[Independent Reproduction Guide](./INDEPENDENT_REPRODUCTION_GUIDE.md)** — Clean-environment `python -m nexus reproduce` workflow, pinned HF commit SHAs, prediction JSONL traceability, and locally verified classical exact matches.
7. **[Neural Serving & Load Test Report](./NEURAL_SERVING_AND_LOAD_TEST_REPORT.md)** — Real PyTorch/HF serving integration, atomic concurrency swaps, throughput/tail latency sweeps, and 12 failure-injection checks.
8. **[Security & Threat Model Report](./SECURITY_FINAL_ACCEPTANCE_REPORT.md)** — Mapped Threat Model, `32/32` adversarial probes + 100-trial seeded fuzzing, fail-closed `NaN`/label guards, and Bandit/CodeQL verification.
9. **[Human Eval V2 Report](./HUMAN_EVAL_V2_FINAL_REPORT.md)** & **[Real-World Shadow Pilot Report](./REAL_WORLD_PILOT_FINAL_REPORT.md)** — Infrastructure verified (`0/300` human annotations, `0` live tickets; strictly `PENDING_EXTERNAL_DEPENDENCY`).

*(Older PR #32 / PR #33 snapshot audits—`FINAL_10_OF_10_BASELINE_AUDIT.md`, `FINAL_10_OF_10_TRANSFORMATION_REPORT.md`, `FINAL_RECRUITER_READINESS_REPORT.md`, `RESEARCH_COMPLETION_REPORT.md`, `RESEARCH_STATISTICAL_VALIDATION_REPORT.md`, `FINAL_FLAGSHIP_AUDIT_V5.md`, `FINAL_RECRUITER_AUDIT.md`—are preserved with `[HISTORICAL / SUPERSEDED]` banners; never deleted.)*

---

## Prior Engineering & Dataset Reference Deliverables

1. **[Final 10/10 Engineering Report](./FINAL_10_OUT_OF_10_ENGINEERING_REPORT.md)** — Executive synthesis of all 15 engineering workstreams, independent gate statuses, and strict separation between verified evidence and pending gates.
2. **[Final Experimental Integrity Report](./FINAL_EXPERIMENTAL_INTEGRITY_REPORT.md)** — Single-source-of-truth `python -m nexus` pipeline, full reproduction of heuristic V3, TF-IDF baselines, Qwen2.5-0.5B LoRA, and Hybrid V2, plus pool-overlap disclosures.
3. **[Dataset V4 Quality Report](./DATA_V4_QUALITY_REPORT.md)** — Forensic audit across 28 files, reproduction of the 41 priority conflicts among 291 unique `test_clean` texts, Rubric `4.0.0`, zero-conflict V4 splits, and cluster-aware bootstrap vs. row Wilson confidence intervals.
4. **[Final Model Leaderboard](./FINAL_MODEL_LEADERBOARD.md)** — Fair 10-model evaluation across V4 (`N=144`), V3 (`N=150`), and Legacy Qwen LoRA, multi-seed stability, latency/memory efficiency, and objective candidate selection.
5. **[Priority Intelligence Final Report](./PRIORITY_INTELLIGENCE_FINAL_REPORT.md)** — Root-cause analysis of noisy V2 priority collapse (41–48%) vs. 10-formulation V3/V4 benchmarks showing `rule_assisted_priority` (`84.03%` accuracy, `0.8414` Macro-F1, `1.0000` Critical Recall) passing all acceptance gates.
6. **[Final Neural Model Research](./FINAL_NEURAL_MODEL_RESEARCH.md)** — Controlled V4 neural study (`qwen_hybrid_multitask_v2`, `exp_v4_hybrid_gated`, `exp_v4_distilled_student`) with validation selection, held-out `v4/cal` temperature scaling, and error taxonomy.
7. **[Multilingual Final Validation](./MULTILINGUAL_FINAL_VALIDATION.md)** — English, Devanagari Hindi, Romanized Hinglish, and mixed-script evaluation, Unicode NFC normalization, script-boundary detection, and Devanagari fallback governance.
8. **[Final Safety Research](./FINAL_SAFETY_RESEARCH.md)** — 5-tier `safety_risk_tier` taxonomy separation from operational urgency, zero-FN adversary/control regression tests, and generalizable policy rules.
9. **[Final Independent Evaluation Report](./FINAL_INDEPENDENT_EVALUATION_REPORT.md)** — `human_eval_v2` 400-slot protocol, leakage prevention, automated PII check (`sanitize_pii`), and explicit `PENDING` (`0/300`) status.
10. **[Final Model Reproducibility](./FINAL_MODEL_REPRODUCIBILITY.md)** — SHA-256 verification via `models/artifact_manifest.json` (`python -m nexus fetch-models`), non-mock GGUF/ONNX test gating, and real Qwen LoRA + Hybrid V2 smoke tests.
11. **[Cross-Platform Final Report](./CROSS_PLATFORM_FINAL_REPORT.md)** — `.gitattributes` LF rules, dual raw/logical SHA-256 hashing (`src/utils/hashing.py`), Python `3.10–3.13` / NumPy `<2.4.0` support, Windows/Linux path hygiene, and `pip-audit` disclosure.
12. **[Docker & Redis Production Acceptance](./DOCKER_REDIS_PRODUCTION_ACCEPTANCE.md)** — Minimal `requirements-runtime.txt` container build, Compose/CI alias normalization, fail-closed distributed Redis rate limiting, body-size limits, and live HTTP failover/concurrency verification.
13. **[Final CI Quality Report](./FINAL_CI_QUALITY_REPORT.md)** — GitHub Actions Python `3.10–3.13` matrix, Ruff, Mypy, Bandit SAST, `pip-audit` artifact archival, Trivy image scan, `--cov-fail-under=60`, and result-sync drift enforcement.
14. **[Final Dashboard & API Report](./FINAL_DASHBOARD_AND_API_REPORT.md)** — FastAPI security/UTC hardening, `safety_risk_tier` & `priority_context_status` schema fields, `/evaluation/summary` parity, and Next.js dashboard updates (`npm run build`).
15. **[Final Repository Hygiene](./FINAL_REPOSITORY_HYGIENE.md)** — Archival of 66 superseded intermediate reports to `docs/archive/`, Apache-2.0 license consistency across repo metadata, registry cleanup, and workspace path sanitization.
16. **[Real-World Pilot Readiness](./REAL_WORLD_PILOT_READINESS.md)** — `ShadowPipeline`, `PrivacyRedactor`, and `PilotEvaluationProtocol` readiness, rollback SLAs, and pre-deployment blocking gates (`NOT_DEPLOYED`).

---

## Core Reference & Auto-Synchronized Cards

- **[Automated Results Ledger](./RESULTS.md)** (synchronized via `python -m nexus sync-results`)
- **[Dataset Card](./dataset_card.md)** | **[Model Card](./model_card.md)**
- **[Architecture](./architecture.md)** | **[Inference & Policy](./inference.md)** | **[Deployment](./deployment.md)** | **[Monitoring](./monitoring.md)** | **[Security](./security.md)** | **[Limitations](./limitations.md)** | **[Demo Guide](./DEMO_GUIDE.md)**

---

> Historical intermediate engineering notes (66 superseded sprint reports) are preserved in [`docs/archive/`](./archive/) so active `docs/` remains navigable and free of conflicting status claims.
