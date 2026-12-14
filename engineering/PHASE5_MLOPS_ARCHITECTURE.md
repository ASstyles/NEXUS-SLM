# NEXUS-SLM Phase 5 MLOps Architecture

**Scope:** Centralized experiment tracking, streaming dataset integrity, model registry lifecycle governance, automated regression & evidence generation, and CPU-safe CI/CD.

---

## 1. End-to-End MLOps Control Plane

```
[Immutable V5 Data Splits] ──(nexus.mlops verify-data)──► [Streaming SHA-256 & Zero-Leakage Check]
                                                                       │
[Cloud GPU / Remote Session] ─(run_remote_research_v5.py)──► [multiseed_runs.json + Checkpoints]
                                                                       │
                              (compile_five_seed_report.py) ───────────┼──► [five_seed_results.json / seed_manifest.json / experiment_matrix.json]
                                                                       │
                              (nexus.mlops verify-experiments) ────────┴──► [experiments/experiment_index.json]
                                                                                   │
[Model Registry & Governance] ─(src/models/registry.py + models/registry.json) ────┼──► [verify-registry + regression-report]
                                                                                   │
[CI/CD + Redis Service] ──────(.github/workflows/ci.yml + strict pytest markers) ──┴──► [evidence/ci/, evidence/reproducibility/, evidence/experiments/]
```

---

## 2. Core Components Implemented

1. **Centralized MLOps Verifier ([mlops.py](file:///c:/Users/avira/Desktop/NEXUS-SLM/nexus/mlops.py)):** CPU-only verification CLI (`python -m nexus.mlops verify-all --generate-evidence`) reconciling experiments, streaming dataset hashes, model registry lifecycle/checksums, regression reports, and CI evidence manifests.
2. **Governance Model Registry ([registry.py](file:///c:/Users/avira/Desktop/NEXUS-SLM/src/models/registry.py), [registry.json](file:///c:/Users/avira/Desktop/NEXUS-SLM/models/registry.json)):** Standardized 7-state lifecycle (`REGISTERED`, `EXPERIMENTAL`, `EVALUATED`, `CANDIDATE`, `APPROVED`, `REJECTED`, `ARCHIVED`) enforcing `docs/MODEL_PROMOTION_POLICY.md` before any promotion to `APPROVED`.
3. **Separated Pytest Architecture ([pyproject.toml](file:///c:/Users/avira/Desktop/NEXUS-SLM/pyproject.toml)):** Explicit strict markers (`unit`, `integration`, `api`, `data`, `inference`, `neural`, `gpu`, `onnx`, `llamacpp`, `redis`, `security`) preventing heavy GPU/weight/external tests from contaminating ordinary laptop/CI feedback loops.
4. **Hardened Multi-Job CI Pipeline ([ci.yml](file:///c:/Users/avira/Desktop/NEXUS-SLM/.github/workflows/ci.yml)):** Python 3.10–3.13 core matrix + Redis `7.4-alpine` service container with non-skip enforcement on `-m redis`, neural/ONNX/llama.cpp isolated compatibility jobs, lockfile hash check, and MLOps evidence upload.

---

## 3. External & Cloud Milestones Preserved Honestly

- **Phase 2 Five-Seed Matrix:** `12 / 20` target transformer runs `VERIFIED` (`[42, 1337, 2026]`); `8 / 20` (`[7, 99]`) remain `BLOCKED_CLOUD_COMPUTE` (must execute sequentially on cloud GPU).
- **Phase 3 Human Evaluation:** `0 / 300` paired external annotations (`IMPLEMENTED — AWAITING INDEPENDENT EXTERNAL ANNOTATORS`).
- **Phase 4 Shadow Pilot:** `READY_FOR_AUTHORIZED_DEPLOYMENT` (`10` synthetic local simulation tickets; `0` staging / `0` production tickets).
