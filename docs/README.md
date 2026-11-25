# NEXUS-SLM Documentation Directory

Documentation organized by operational purpose. All authoritative current benchmark numbers come exclusively from canonical JSON artifacts (`experiments/results/canonical/`) synchronized via `python -m nexus generate-reports`.

## Getting Started & Authoritative Overview
- [Repository README](../README.md)
- [`FINAL_ENGINEERING_RECOVERY_REPORT.md`](FINAL_ENGINEERING_RECOVERY_REPORT.md) — Executive engineering recovery summary & 25-item audit sign-off
- [`RESULTS.md`](RESULTS.md) — Single authoritative current benchmark tables & CIs
- [`DEMO_GUIDE.md`](DEMO_GUIDE.md) — End-to-end local API and Next.js dashboard demo guide

## Data Forensics & Dataset V3
- [`CLAUDE_AUDIT_REPRODUCTION.md`](CLAUDE_AUDIT_REPRODUCTION.md) — Independent verification of all 11 external audit findings
- [`DATASET_FORENSIC_AUDIT.md`](DATASET_FORENSIC_AUDIT.md) — Complete duplicate, label conflict, leakage, and diversity audit across 24 corpora
- [`DATASET_V3_SPECIFICATION.md`](DATASET_V3_SPECIFICATION.md) — Schema, rubric V3.0.0 adjudication rules, and partition hashes
- [`DATASET_V3_RESULTS.md`](DATASET_V3_RESULTS.md) — Evaluation on deduplicated, leak-free Dataset V3 test split (`N=150`)
- [`dataset_card.md`](dataset_card.md) — Synchronized dataset card

## Modeling, Priority Research, Calibration & Safety
- [`BASELINE_MODEL_COMPARISON.md`](BASELINE_MODEL_COMPARISON.md) — 7-model 3-seed baseline ladder & honest LM cost-benefit analysis
- [`PRIORITY_MODEL_RESEARCH.md`](PRIORITY_MODEL_RESEARCH.md) — Priority classification formulations & failure mode resolution
- [`MODEL_ARTIFACT_REPRODUCIBILITY.md`](MODEL_ARTIFACT_REPRODUCIBILITY.md) — SHA-256 artifact manifests & non-fallback neural smoke tests
- [`CONFIDENCE_AND_ABSTENTION_REPORT.md`](CONFIDENCE_AND_ABSTENTION_REPORT.md) — Multiclass calibration (ECE/Brier), per-language ECE, risk-coverage curve
- [`SAFETY_POLICY_REVALIDATION.md`](SAFETY_POLICY_REVALIDATION.md) — 5-tier safety risk separation & negative/positive control suite
- [`INDEPENDENT_HUMAN_VALIDATION.md`](INDEPENDENT_HUMAN_VALIDATION.md) — Sealed Human Eval V2 protocol (`PENDING` independent human annotators)
- [`model_card.md`](model_card.md) — Synchronized model card

## Architecture, Reproducibility, CI/CD, Deployment & Observability
- [`architecture.md`](architecture.md) / [`PROJECT_ARCHITECTURE.md`](PROJECT_ARCHITECTURE.md)
- [`CROSS_PLATFORM_REPRODUCIBILITY.md`](CROSS_PLATFORM_REPRODUCIBILITY.md) — `.gitattributes` LF rules & cross-platform Unicode NFC JSONL hashing
- [`CI_QUALITY_AND_COMPATIBILITY.md`](CI_QUALITY_AND_COMPATIBILITY.md) — Python 3.10–3.14 matrix, Ruff/Mypy/Bandit/pip-audit, CodeQL & Dependabot
- [`DOCKER_PRODUCTION_HARDENING.md`](DOCKER_PRODUCTION_HARDENING.md) — Multi-stage non-root Dockerfile & Redis Docker Compose architecture
- [`OBSERVABILITY_ACCEPTANCE.md`](OBSERVABILITY_ACCEPTANCE.md) — Structured JSON logs, Prometheus `/metrics`, live dashboard & HTTP probes
- [`REPOSITORY_HYGIENE_AUDIT.md`](REPOSITORY_HYGIENE_AUDIT.md) — Tokenizer deduplication, 85-script inventory, telemetry archive, link sanitization
- [`security.md`](security.md) / [`SECURITY_REMEDIATION_REPORT.md`](SECURITY_REMEDIATION_REPORT.md)

## Historical Archive (Superseded / Immutable)
- [`archive/`](archive/) — Superseded V1/legacy engineering audits and archived self-assessments preserved for traceability
