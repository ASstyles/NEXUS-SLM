# NEXUS-SLM: Multilingual Customer Support Triage & Safety-Gated Inference

**Start here — plain-English summary (`2026-12-27`):**

### Main Experimental Finding (MuRIL, 5 Seeds)
**Adding our custom dual-stream character/script branch to MuRIL did *not* beat plain MuRIL, and slowed CPU inference by ~56%:**

| Model (`5` seeds: `[7, 42, 99, 1337, 2026]`) | English Natural Macro-F1 (`N=750`) | Multilingual Macro-F1 (`N=190`) | CPU P95 Latency (`n=3`) |
|---|---:|---:|---:|
| **Plain `muril_cls`** | **`0.8431 ± 0.0080`** | **`0.7322 ± 0.0179`** | **`110.67 ms`** |
| `dual_stream_gated_muril` | `0.8348 ± 0.0102` | `0.7160 ± 0.0205` | `172.51 ms` (**`+55.9%`**) |
| `dual_stream_concat_muril` | `0.8385 ± 0.0091` | `0.7177 ± 0.0362` | `167.35 ms` (`+51.2%`) |

*(Source: [`experiments/five_seed_results.json`](experiments/five_seed_results.json). Single-stream `hing_roberta_cls` leads V5 baselines at `0.8657 ± 0.0049` natural / `0.7347 ± 0.0160` multilingual, still short of the `0.8500` multilingual promotion gate.)*

### Quick Answers Before You Dive In
- **What is NEXUS-SLM?** A FastAPI + Next.js customer-support ticket triage and safety-escalation platform for **English**, **Devanagari Hindi**, and **Romanized Hinglish** (`14` categories, `4` priorities, `3` languages, binary human escalation).
- **What problem does it solve?** It catches high-risk support tickets (self-harm, financial fraud, physical/fire hazards, data leaks, prompt injection) and routes them to humans while keeping neural models strictly gated behind explicit promotion rules instead of shipping unvalidated predictions.
- **What is the core research question?** Whether adding a UTF-8 byte/character morphology stream to multilingual transformers improves multilingual classification and calibration beyond classical TF-IDF baselines and plain encoders. **Current answer: No** for MuRIL dual-stream on Dataset V5.
- **Strongest verified results (Dataset V5, `N=4,144`):**
  - Rules fallback (`Production Heuristic V3.1`): **`0.4010`** natural Macro-F1 *(the historical `94.67%` score on `v3/test` is **dev-tuned after error inspection**, pre-hardening was `64.00%`)*
  - Classical baselines (full V5): TF-IDF Word LR `0.8126`, CharWB LR `0.8243`, Calibrated Linear SVM `0.8332`, Word+Char LR `0.8413`
  - Commercial-subset classical LR (`606` permissive EN rows, regenerable locally): `0.8172` natural (`N=522`), drops to `0.1628` unseen-org / `0.2074` multilingual
  - Plain 5-seed transformers: `muril_cls` `0.8431` nat / `0.7322` ML; `hing_roberta_cls` **`0.8657`** nat / **`0.7347`** ML (best historical V1 multilingual study: `0.7804 ± 0.0206`)
- **What runs in a fresh clone?** **`0` model weights are committed to Git.** A fresh clone runs **`deterministic_heuristic_fallback`** explicitly (`is_trained_model=false`, `confidence=null`) plus a lightweight clean-clone **Layer B semantic risk backstop** (`layer_b_tfidf_lr_v1_synthetic_seed`) combined via a strict **OR-gate** so model uncertainty or risk adds escalation and never suppresses mandatory Layer A safety rules (including dedicated `self_harm_risk_detected`).
- **Why isn't a trained model served or published by default?** (1) No neural candidate clears all promotion gates (best ML Macro-F1 `0.7804 < 0.8500`, legacy dual-stream MuRIL misses CPU P95 `150 ms`). (2) V5 research weights were trained on `CC-BY-NC-SA-4.0` (`1,476` rows) and `LICENSE_UNVERIFIED` (`285` rows) data, and even `data/v5_commercial_subset/` awaits external legal review (`legal_counsel_signoff = PENDING_EXTERNAL_LEGAL_REVIEW`), so public Hugging Face upload is blocked. You can opt into a checksum-verified local TF-IDF baseline via `scripts/training/train_classical_baseline.py` + `NEXUS_CLASSICAL_MODEL_DIR`.
- **Known limitations & what remains:** Only **`73`** real public rows exist in V5 multilingual test (`0` real public Hindi/Hinglish rows in the commercial subset); independent human evaluation has **`0 / 600`** submissions (`0 / 300` paired); shadow deployment has **`0 / 5,000`** authorized real tickets (`4 / 12` local preflight pass; `9/9` prior code findings reconciled `REMEDIATED_VERIFIED`); commercial status remains **`RESEARCH_ONLY`** (`legal_review_completed=false`, `publication_enabled=false`); blind external safety evaluation is not yet collected.
- **What is complete vs. not complete (canonical tracker):** See [`docs/audit/ULTIMATE_EXTERNAL_READINESS_CLOSURE_REPORT.md`](docs/audit/ULTIMATE_EXTERNAL_READINESS_CLOSURE_REPORT.md) and CI-enforced [`evidence/readiness/external_readiness.json`](evidence/readiness/external_readiness.json).
  - **Complete (engineering & research):** Safety-gated fallback + Layer B backstop OR-gate, hardened blind annotation portal + recruitment kit ([`docs/human_evaluation/`](docs/human_evaluation/)), non-mutating shadow pipeline + dashboard UI tab + partner kit ([`docs/shadow/`](docs/shadow/)), commercial subset guard + rights-blocked artifact publisher + legal package ([`docs/legal/`](docs/legal/)), forensic multilingual audit V2 + V6 blind protocol & custodian CLI ([`INDEPENDENT_EVALUATION_PROTOCOL_V6.md`](docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md), [`v6_blind_custodian.py`](scripts/evaluation/v6_blind_custodian.py)), unified 9-gate readiness validator ([`validate_final_readiness.py`](scripts/validate_final_readiness.py)), **CI/CodeQL + `5/5` Dependabot ecosystems green on `main` (`c2a0726`)**, **5-seed calibrated `ens_v3_40_muril_40_tfidf_20` ensemble (`0.8118 ± 0.0241` ML, `0.8527` HI, `0.7507` HG; `ValBal #1` `ens_v3_muril_hing_equal`: `0.7999 ± 0.0135`)**, and **end-to-end ONNX FP32 `G6 PASS` (`118.35 ms` parallel / `146.01 ms` seq. P95 w/ policy)**.
  - **Not complete (external / promotion gates):** Independent human study (`0/600`), V6 blind cohort (`0/2,400`), authorized partner shadow pilot (`0/5,000`, `0/14` days), legal counsel sign-off, commercial weight redistribution, `0.8500` aggregate multilingual target (`-0.0382` gap), and neural model promotion (`0` promoted). See [`reports/final_closure/FINAL_READINESS_REPORT.md`](reports/final_closure/FINAL_READINESS_REPORT.md).
- **How to read this repo:** Start with [`RESULTS.md`](RESULTS.md), [`docs/audit/ULTIMATE_EXTERNAL_READINESS_CLOSURE_REPORT.md`](docs/audit/ULTIMATE_EXTERNAL_READINESS_CLOSURE_REPORT.md), [`docs/audit/SPREADSHEET_FINDINGS_REMEDIATION_REPORT.md`](docs/audit/SPREADSHEET_FINDINGS_REMEDIATION_REPORT.md), [`docs/audit/ultimate_completion/ULTIMATE_COMPLETION_REPORT.md`](docs/audit/ultimate_completion/ULTIMATE_COMPLETION_REPORT.md), and [`docs/DOCUMENTATION_INDEX.md`](docs/DOCUMENTATION_INDEX.md) (index of preserved Markdown files).
- **Licensing:** Top-level **`Apache-2.0` ([`LICENSE`](LICENSE)) covers source code only** — third-party datasets carry separate licenses (including **`CC-BY-NC-SA-4.0`** and unverified sources); see [`data/NOTICE.md`](data/NOTICE.md) and [`docs/data/DATASET_LICENSE_REGISTER.md`](docs/data/DATASET_LICENSE_REGISTER.md).
- **Quick run:** Bash: `python -m venv .venv && pip install -e ".[dev]" && NEXUS_ENV=development uvicorn api.main:app --host 127.0.0.1 --port 8000` | PowerShell: `python -m venv .venv; pip install -e ".[dev]"; $env:NEXUS_ENV="development"; uvicorn api.main:app --host 127.0.0.1 --port 8000` (see Sections 12–16 below; Docker Compose requires `ADMIN_API_KEY`).

---

## Detailed Reference & Verification Summary

> **Current Verified Status (`2026-12-27` — Ultimate Completion + Spreadsheet Remediation):**  
> - **Default Runtime Tier:** `deterministic_heuristic_fallback` (`HumanEscalationPolicy V3.1` Layer A + `layer_b_tfidf_lr_v1_synthetic_seed` Layer B OR-gate; `0.896 ms` CPU P95, `2,746.32 req/s` `n=1,000` local benchmark; `confidence = null`, `confidence_status = "unavailable"`). Dedicated **`self_harm_risk_detected`** (`tier_1_self_harm_crisis`) separated from `physical_safety_hazard_detected`. `muril` `encoder_only` ONNX FP32 (`n=200`) achieves **`69.979 ms` CPU P95** (`100.0%` argmax parity, `8e-7` max diff, passes `G6 <= 150 ms`).  
> - **Five-Seed Transformer Matrix (V5 Baseline):** **`20 / 20`** five-seed runs verified on Kaggle `Tesla T4` (`[7, 42, 99, 1337, 2026]`). **`0` neural models promoted** (`hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED`).  
> - **Multilingual G2 Closure Studies (`V1` / `V2` / `V3` + `V4` in progress):** Best verified multilingual Macro-F1 is **`0.7804 ± 0.0206`** (`v1_arm4`, gap **`-0.0696`** to `0.85` `G2` target). Baseline passes `G5` (`[0,0,0,0,0]` `hr70` FNs) and `G6` (`122.78 ms`), whereas `V1`/`V2`/`V3` fail `G5` (`hrc_056`). See [`docs/audit/ultimate_completion/ULTIMATE_COMPLETION_REPORT.md`](docs/audit/ultimate_completion/ULTIMATE_COMPLETION_REPORT.md) and [`PROMOTION_GATE_ASSESSMENT.json`](evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json).  
> - **Independent Blind Human Evaluation (`GAP-02`):** `BLOCKED_EXTERNAL_DEPENDENCY` (`INFRASTRUCTURE_READY`) — protocol frozen (`v2.2.1`), `300`-row PII-clean cohort, hardened RBAC/WAL/trigger-protected portal (notes/reasoning PII redaction, flagged-annotation IAA exclusion, `BEGIN IMMEDIATE` audit chain), TLS 1.3 deployment stack ([`deploy/annotation_portal/`](deploy/annotation_portal/)), ethics/consent kit, and recruitment toolkit complete; **`0 / 600`** individual submissions, **`0 / 300`** paired annotations collected.  
> - **Automated Multi-Judge AI Track (`GAP-02A` — `full_300_v4`):** **`900 / 900` slots executed** (`VALID=835`, `ABSTAINED=65`, `FAILED=0`, `$0.00` commercial API cost) across `Qwen/Qwen2.5-7B-Instruct`, `arcee-ai/AFM-4.5B`, and `zai-org/glm-4-9b-chat-hf` (*Built with glm-4*, `glm-4-9b-license`). **AI Judge results are surrogate signals and NEVER replace `GAP-02` human evaluation.** See [`evaluation/ai_judge/full_300_v4/evaluation_summary.md`](evaluation/ai_judge/full_300_v4/evaluation_summary.md).  
> - **Shadow Pilot (`G8`):** **`AUTHORIZATION_PENDING`** (`4 / 12` local preflight checks pass; preserved local logs contain `7` `LOCAL_SIMULATION_UNLABELLED` predictions, `6` escalations, `285` telemetry events; **`0 / 5,000`** `AUTHORIZED_PRODUCTION_SHADOW` tickets).  
> - **Local Verification & Security Snapshot (`2026-12-27`):** `659 passed, 0 failed, 1 deselected` (`-m "not gpu and not redis"`), `dashboard` `6/6` tests + `typecheck`/`lint`/`build` + `0` `npm audit` vulns, `ruff=0`, `mypy=0` (`96` files), `bandit` core `0` HIGH/MED (`63` triaged script `B615` findings), live `pip-audit` on legacy Py3.10 `.venv` = `99` entries / `95` unique IDs across `4` packages (see [`evidence/security/final_vulnerability_register.json`](evidence/security/final_vulnerability_register.json)).

---

## 1. Concise Product Description & Project Objectives

Support queues in South Asia and global fintech/e-commerce environments mix English, Devanagari Hindi, and Romanized Hinglish while carrying high-consequence financial fraud, physical hazard/self-harm reports, regulatory demands (`GDPR` / `RBI ombudsman`), and Unicode obfuscation or prompt-injection attempts.

NEXUS-SLM addresses three core engineering and research objectives:

1. **Leakage-Audited Multilingual Benchmarking (`Dataset V5`, `N = 4,144`):** Disaggregate public human corpora, unseen-organization splits, future temporal shifts, real multilingual data, and curated stress samples rather than conflating synthetic template accuracy with generalization.
2. **Evidence-Backed ML Governance:** Hold all neural candidates against strict promotion gates ([`docs/MODEL_PROMOTION_POLICY.md`](docs/MODEL_PROMOTION_POLICY.md), `G1`–`G8`) covering natural F1, out-of-organization transfer, multilingual equity, calibration (`ECE` / `AURC`), safety recall, CPU latency, 5-seed reproducibility, and external validation.
3. **Production-Hardened Shadow & API Serving:** Provide an RBAC-protected FastAPI inference service, fail-closed secret validation, PII scrubbing, online SQLite WAL backup/recovery with SHA-256 hash-chained audit logs, and CI reproducibility checks.

---

## 2. Problem Statement & Core Research Question

> **Research Question:** *Does fusing explicit UTF-8 byte/Unicode character morphology and script indicators with pretrained multilingual transformers (`MuRIL`, `HingRoBERTa`, `IndicBERTv2`, `XLM-RoBERTa`) improve multilingual ticket classification, calibration, and selective abstention beyond classical TF-IDF/Linear SVM and single-stream encoders under strict deployment constraints?*

Naive regex rules collapse on real public data (`0.4010` Macro-F1 on Dataset V5 Natural), and autoregressive 0.5B decoding (`Qwen2.5-0.5B` LoRA) exhibits slow CPU latency and weak out-of-domain generalization (`0.4298` Nat F1 on V5). Encoder-based classification + calibrated probability estimation closes most of the accuracy gap, while requiring strict safety guardrails and honest latency budgeting.

---

## 3. Key Capabilities

### Supported Taxonomy (`ScriptAwareDualStreamClassifier` & Fallback Rules)
- **Categories (`14`):** `account_access`, `account_closure`, `billing`, `delivery_issue`, `fraud_report`, `general_query`, `order_cancel`, `order_tracking`, `password_reset`, `payment_failure`, `product_complaint`, `refund_request`, `subscription`, `technical_issue`
- **Priorities (`4`):** `low`, `medium`, `high`, `critical`
- **Languages (`3`):** `english`, `hindi` (Devanagari), `hinglish` (Romanized code-switched Hindi)
- **Safety Escalation (`requires_human`):** Binary human-review routing + 5-tier Safety Risk taxonomy (tiers 1–5 plus tier 0 `none`, `HumanEscalationPolicy V3.1`)

> **Explicit Non-Support Boundary:** Current trained NEXUS-SLM models do **not** implement a sentiment classification head or autonomous customer-reply/ticket-mutation actions. Human-evaluation templates collect sentiment solely as ground-truth annotation metadata.

---

## 4. System Architecture

```mermaid
flowchart LR
    A["Support Ticket Input\n(EN / Devanagari HI / Hinglish)"] --> B["Security Middleware & PII Filter\n(SecurityHeaders, Size Limit, Rate Limit, sanitize_pii)"]
    B --> C["Prompt-Injection & Homoglyph Scan\n(NFKD + Cyrillic/Greek Fold)"]
    C --> D{"Runtime Engine\n(api/main.py)"}
    D -->|"Default CPU Fallback"| E["HumanEscalationPolicy V3.1\n1.628 ms P95 Local / 1053.49 req/s"]
    D -->|"Configured Shadow / Async Route"| F["ShadowPipeline\n(Non-mutating, HMAC ID, SQLite WAL + Hash Chain)"]
    D -->|"Opt-In Neural Classifier"| G["ClassifierInferenceEngine\nMuRIL / Dual-Stream (155.644 ms CPU P95 - G6 Fail)"]
    E --> H["Confidence / Abstention Gate"]
    F --> H
    G --> H
    H -->|"Critical / High-Risk / NaN / Low Conf"| I["Escalate requires_human=true\n+ Telemetry JSONL (PII Scrubbed)"]
    H -->|"Safe Routine"| J["Structured JSON Triage Response"]
```

---

## 5. Model Architecture

- **`ScriptAwareDualStreamClassifier`** ([`src/models/multilingual_dual_stream.py`](src/models/multilingual_dual_stream.py)):
  - **Semantic Stream:** Pretrained multilingual transformer backbone (`google/muril-base-cased`, `l3cube-pune/hing-roberta`, `ai4bharat/IndicBERTv2-MLM-only`, or `FacebookAI/xlm-roberta-base`) adapted via LoRA (`r=16`, merged at evaluation/export).
  - **Character & Script Morphology Stream:** Bounded UTF-8 byte sequence + Unicode character sequence `CharMorphologyEncoder` paired with continuous script-distribution features (`extract_script_linguistic_features`).
  - **Fusion Modes:** Concatenation (`concat`) or learned sigmoid gate (`gated`), feeding category (`14`), ordinal/multi-class priority (`4`), and binary risk logits calibrated via fitted scalar temperatures (`temperature_cat`, `temperature_prio`).
- **`ClassifierInferenceEngine`** ([`src/inference/engine.py`](src/inference/engine.py)):
  - Loads exported checkpoints (`model_state_dict`) as well as V5 research `.pt` checkpoints (`trainable_state_dict` + LoRA merge + temperature buffers) with `torch.load(..., weights_only=True)`, enforcing identical training-serving `max_len`/`max_bytes`/`max_chars` bounds and failing closed on non-finite logits.

---

## 6. Dataset & Evaluation Methodology

- **Dataset V5 (`N = 4,144` deduplicated records, zero train/held-out leakage):**
  - **Natural Public (`3,363` rows, 100% public English corpora):** `train = 1,624`, `val = 290`, `cal = 232`, `test = 750`, `test_unseen_org = 270` (`0` org overlap), `test_future_time = 197` (`>= 2023-07-01`).
  - **Multilingual (`577` rows, `test = 190`):** Explicitly disaggregated into `73` real public rows (`real_public_only`) and `117` curated cross-script stress rows (`curated_multilingual_stress_v5`).
  - **Challenge (`204` rows):** Adversarial Unicode homoglyph, prompt-injection, and hazard/financial escalation test slice (`data/v5/challenge/`).
- **Licensing Constraint:** `1,476 / 4,144` V5 rows derive from `MohammadOthman/mo-customer-support-tweets-945k` under **`CC-BY-NC-SA-4.0`** (research/non-commercial use permitted; commercial production requires substituting permissively licensed data). See [`docs/DATASET_V5_DATA_CARD.md`](docs/DATASET_V5_DATA_CARD.md) and [`docs/DATASET_GOVERNANCE.md`](docs/DATASET_GOVERNANCE.md).
- **Streaming Verification:** `python -m nexus.mlops verify-data` verifies SHA-256 hashes, schemas, missing fields, and `0` train/held-out overlap across all `11` V5 splits without loading datasets unnecessarily.

---

## 7. Benchmark Results & Promotion Gate Reality

### Verified Local CPU & API Benchmarks (Phase 6)
Measured locally on Windows 10 x64 CPU (`12` logical cores / `8` Torch threads, `CUDA = false`, `torch 2.14.1+cpu`, local cached MuRIL SHA `afd9f36c7923d54e97903922ff1b260d091d202f` — **not a cloud GPU or production load SLA**; see [`performance/PERFORMANCE_REPORT.md`](performance/PERFORMANCE_REPORT.md)):

| Engine / Endpoint | Sample Size (`n`) | P50 (ms) | P95 (ms) | P99 (ms) | Notes & `G6` Gate (`<= 150 ms` CPU P95) |
|---|---:|---:|---:|---:|---|
| **Fallback Rule Engine (`HumanEscalationPolicy`)** | `150` | `0.818` | **`1.628`** | `2.434` | `1053.49 req/s`, `+0.81 MB` RSS (`PASSES G6` CPU fast tier) |
| **Cached `dual_stream_gated_muril` (`s42` merged LoRA)** | `18` | `129.378` | **`155.644`** | `167.026` | **`98.99%` forward pass** (`0.658 ms` tok, `0.644 ms` morph), `+734.52 MB` RSS (**`FAILS G6`**) |
| **`POST /predict` (in-process ASGI, fallback)** | `60` | `6.756` | `9.988` | `22.903` | `0` errors (`TestClient`; excludes TCP/TLS/external Redis hops) |
| **`POST /predict` (`concurrency = 4`, ASGI)** | `24` | `23.877` | `37.038` | `39.291` | `0` errors |
| **`POST /shadow/ingest` (ASGI + SQLite WAL)** | `40` | `19.196` | `23.304` | `24.648` | PII redaction + SHA-256 `shadow_events` hash chain |

### Auto-Synced V5 Experimental & Baseline Ledger
All numbers between the `SYNC:RESULTS_SUMMARY` markers below are generated directly from canonical JSON artifacts via `python -m nexus generate-reports`:

<!-- SYNC:RESULTS_SUMMARY:START -->
**Historical Synthetic Test (`v2_clean_template_grouped`):** `data/v2_clean_template_grouped/test_clean.jsonl` (`N=746` rows, `291` unique raw texts, `66` template clusters; LF SHA-256 `7e32c5111284db50...`, Logical SHA-256 `d5c8b4f75ef645c3...`)  
**Exact Language Support Counts (`test_clean`):** English `246`, Hindi (Devanagari) `178`, Hinglish (Romanized) `322`  
**Deduplicated Adjudicated V3 Test (`data/v3/test.jsonl`):** `N=150` unique rows (`150` independent groups, 0 label conflicts; LF SHA-256 `7c39ee5cdb4fabaa...`)  
**Archive Notice:** Superseded historical runs (`Policy V1`, pre-PR#4 `13:47Z`, and double-adapter contaminated `scratch_merged_qwen`) are preserved immutably under [`experiments/results/archive_v1/`](experiments/results/archive_v1/ARCHIVE_MANIFEST.json).

### Historical Locked Synthetic Test (`test_clean.jsonl`, $N=746$ rows / $291$ unique texts)

| Metric | Heuristic Policy V1 (Archive) | Heuristic Policy V2 (Refined) | Current Hardened Heuristic V3.1 | Qwen2.5-0.5B LoRA (True Uncontaminated Base) |
|---|---:|---:|---:|---:|
| **Category Accuracy** | 57.51% | 57.51% | **92.63%** | 53.89% |
| - Cluster Bootstrap 95% CI | — | — | [83.92%, 99.86%] | [40.28%, 66.86%] |
| **Category Macro-F1** | 0.6516 | 0.6516 | **0.9300** | 0.5375 |
| **Priority Accuracy** *(50.54% Always-Medium)* | 35.79% | 36.46% | 42.49% | **44.24%** |
| **Priority Macro-F1** | 0.3816 | 0.3827 | **0.3820** | 0.2491 |
| **Language ID Accuracy** | 81.23% | 81.23% | **94.64%** | 84.58% |
| **High-Risk Escalation Recall** | 100.00% (0 FN) | 84.69% (32 FN) | 85.17% (31 FN*) | 100.00% (0 FN, conf=null) |
| **Critical Priority Recall** | 100.00% (0 FN) | 100.00% (0 FN) | **100.00% (0 FN)** | **100.00% (0 FN)** |
| **Overall Escalation Rate** | 100.00% | 70.64% | **72.92%** | 100.00% (Rule 12 conservative) |
| **Direct CPU P50 / P95 Latency** | ~0.04 ms | 0.04 / 0.18 ms | **0.148 / 0.590 ms** | 1006.3 / 1384.6 ms |

*Note on `test_clean` false negatives:* 19 of the non-critical FN rows are stochastic label noise injected by `generate_dataset_v2.py` (random 10% priority flip on routine queries); critical safety recall is **100.00% (0 FN)**.

### Development-Exposed Human Scenario Audit ($N=184$ Active + $16$ Pending)

| Metric | Heuristic V1 ($N=184$) | Refined Policy V2 ($N=184$) | Hardened Policy V3.1 ($N=184$) |
|---|---:|---:|---:|
| **Category Accuracy / Macro-F1** | 56.52% / 0.5965 | 60.33% / 0.6278 | **87.50% / 0.8814** |
| **Priority Accuracy / Macro-F1** | 51.09% / 0.5280 | 59.78% / 0.6519 | **63.59% / 0.6763** |
| **Language Accuracy (EN 80 / HI 46 / HG 58)** | 97.28% | 97.28% | **99.46%** |
| **Overall Escalation Rate** | 100.00% | 58.70% | **63.04%** |
| **High-Risk Recall / FN** | 100.00% (0 FN) | 85.71% (9 FN) | 92.06% (5 FN) |
| **Critical Safety Recall** | 100.00% (0 FN) | 100.00% (0 FN) | **100.00% (0 FN)** |

### Dataset V3 Baseline Ladder (`data/v3/test.jsonl`, $N=150$, Zero Duplicates & Zero Label Conflicts, 3 Seeds — Heuristic Row Is Dev-Tuned)

| Model / Engine | Cat Acc (Mean±Std) | Cat Macro-F1 | Prio Acc (Mean±Std) | Prio Macro-F1 | Lang Acc | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **Majority Class Baseline** | 6.67% | 0.0089 | 39.33% | 0.1411 | 42.67% | 0.000 |
| **TF-IDF Word (1-2) + LogReg** | 78.00% ± 0.00% | 0.7687 ± 0.0000 | 62.67% ± 0.00% | 0.6536 ± 0.0000 | 96.00% | 1.58 |
| **TF-IDF CharWB (3-5) + LogReg** | 86.67% ± 0.00% | 0.8623 ± 0.0000 | 71.33% ± 0.00% | 0.7708 ± 0.0000 | 95.33% | 2.47 |
| **TF-IDF Word+Char + LogReg** | 84.67% ± 0.00% | 0.8409 ± 0.0000 | 70.67% ± 0.00% | 0.7771 ± 0.0000 | 97.33% | 3.33 |
| **Calibrated Linear SVM** | 86.67% ± 0.00% | 0.8646 ± 0.0000 | 72.00% ± 0.00% | 0.7741 ± 0.0000 | 98.67% | 7.98 |
| **Production Heuristic V3.1** | 94.67% | 0.9414 | 73.33% | 0.7699 | 98.00% | 0.269 |
| **Hybrid Qwen2.5-0.5B + Lexical V2** | 88.89% ± 1.13% | 0.8847 ± 0.0105 | 72.89% ± 0.31% | 0.8033 ± 0.0017 | 97.33% | 288.78 |

*`DEV_TUNED_AFTER_ERROR_INSPECTION` notice (`Production Heuristic V3.1` on `v3/test`):* The `94.67%` figure is **NOT** a held-out generalization score. It reflects `2026-11-28` regex hardening performed after inspecting V3 errors (pre-hardening `2026-11-25` scored `64.00%`). On unseen V4 (`77.08%`) and V5 natural (`0.4010` Macro-F1), regex generalization collapses.

### Dataset V4 Baseline Ladder (`data/v4/test.jsonl`, $N=144$ Conflict-Free Rubric V4.0.0 Test)

| Model / Engine | Cat Acc (Mean±Std) | Cat Macro-F1 | Prio Acc (Mean±Std) | Prio Macro-F1 | HR Recall | HR Precision | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Majority Class Baseline** | 9.03% | 0.0118 | 58.33% | 0.1842 | 100.00% | 34.27% | 0.000 |
| **TF-IDF Word (1-2) + LogReg** | 79.17% ± 0.00% | 0.7955 ± 0.0000 | 70.14% ± 0.00% | 0.6976 ± 0.0000 | 95.92% | 38.52% | 1.66 |
| **TF-IDF CharWB (3-5) + LogReg** | 85.42% ± 0.00% | 0.8548 ± 0.0000 | 66.67% ± 0.00% | 0.6911 ± 0.0000 | 95.92% | 40.52% | 1.68 |
| **TF-IDF Word+Char + LogReg** | 84.72% ± 0.00% | 0.8502 ± 0.0000 | 72.22% ± 0.00% | 0.7438 ± 0.0000 | 95.92% | 40.87% | 3.92 |
| **Calibrated Linear SVM** | 83.33% ± 0.00% | 0.8342 ± 0.0000 | 71.53% ± 0.00% | 0.6977 ± 0.0000 | 95.92% | 40.52% | 7.36 |
| **Production Heuristic V3.1** | 77.08% | 0.7900 | 64.58% | 0.6780 | 95.92% | 48.45% | 0.377 |
| **Hybrid Qwen2.5-0.5B + Lexical V2** | 85.65% ± 0.87% | 0.8582 ± 0.0089 | 71.76% ± 1.31% | 0.7319 ± 0.0060 | 93.88% | 41.07% | 288.78 |

### Dataset V5 Benchmark Summary (`data/v5/`, $N=4144$ Unique: Natural 3363 + Multilingual 577 + Challenge 204)

> **Complete Five-Seed GPU Evaluation (`best_backbone=muril`):** Natural (`N=3,363`) is 100% public human data (`real_public_*`); `multilingual/test.jsonl` (`N=190`) is explicitly reported both overall and disaggregated (`real_public_only` $n=73$ vs. `curated_stress` $n=117$). Classical linear solvers are deterministic references; all 4 transformer finalists span 5 verified training seeds (`[42, 1337, 2026, 7, 99]`) executed on `Tesla T4 (fp16_gradscaler), cuda:0 (fp16_gradscaler)` under locked V5 splits.

| Model / Engine | Status | Nat F1 | Unseen Org F1 | Future Time Acc / F1* | ML Overall F1 (Real / Curated) | Nat ECE / AURC | CPU P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Production Heuristic V3.1** | COMPLETED | 0.4010 | 0.4646 | 22.84% / 0.2058 | 0.4554 (0.212 / 0.504) | 0.305 / 0.536 | 2.27 |
| **TF-IDF Word (1-2) + LogReg** | COMPLETED | 0.8126 | 0.8124 | 75.13% / 0.2847 | 0.5524 (0.610 / 0.473) | 0.028 / 0.049 | 3.63 |
| **TF-IDF CharWB (3-5) + LogReg** | COMPLETED | 0.8243 | 0.7052 | 74.11% / 0.4079 | 0.6423 (0.763 / 0.564) | 0.054 / 0.050 | 5.38 |
| **TF-IDF Word+Char + LogReg** | COMPLETED | 0.8413 | 0.7543 | 73.60% / 0.2833 | 0.6310 (0.735 / 0.576) | 0.038 / 0.041 | 9.13 |
| **Calibrated Linear SVM** | COMPLETED | 0.8332 | 0.7977 | 75.13% / 0.2943 | 0.6023 (0.762 / 0.527) | 0.033 / 0.042 | 14.68 |
| **Qwen2.5-0.5B Hybrid V2 (Legacy)** | COMPLETED | 0.4298 | 0.4070 | 20.30% / 0.1618 | 0.6024 (0.293 / 0.740) | 0.344 / 0.334 | 476.95 |
| **Char-CNN + Script Stream** | COMPLETED | 0.7412 | 0.6452 | 74.62% / 0.3420 | 0.4616 (0.593 / 0.368) | 0.040 / 0.086 | 58.84 |
| **Distil-mBERT LoRA r=16** | COMPLETED | 0.7914 | 0.7883 | 78.17% / 0.3242 | 0.5060 (0.552 / 0.463) | 0.025 / 0.053 | 57.93 |
| **mBERT LoRA r=16** | COMPLETED | 0.8307 | 0.7401 | 76.65% / 0.3728 | 0.5316 (0.541 / 0.493) | 0.040 / 0.040 | 112.45 |
| **HingRoBERTa LoRA r=16** | COMPLETED | 0.8680 | 0.8397 | 77.66% / 0.3580 | 0.7242 (0.690 / 0.726) | 0.035 / 0.036 | 117.84 |
| **MuRIL LoRA r=16** | COMPLETED | 0.8443 | 0.7307 | 80.71% / 0.3899 | 0.7028 (0.675 / 0.707) | 0.030 / 0.041 | 113.86 |
| **IndicBERTv2 LoRA r=16** | COMPLETED | 0.8647 | 0.7364 | 79.70% / 0.4243 | 0.6889 (0.681 / 0.685) | 0.033 / 0.034 | 115.20 |
| **XLM-RoBERTa LoRA r=16** | COMPLETED | 0.8642 | 0.8308 | 80.20% / 0.4388 | 0.6805 (0.608 / 0.695) | 0.037 / 0.034 | 116.72 |
| **ScriptAwareDualStream (concat: muril)** | COMPLETED | 0.8403 | 0.7411 | 75.63% / 0.3214 | 0.7059 (0.770 / 0.680) | 0.049 / 0.041 | 178.69 |
| **ScriptAwareDualStream (gated: hing_roberta)** | COMPLETED | 0.8547 | 0.8070 | 78.17% / 0.4298 | 0.6986 (0.568 / 0.719) | 0.025 / 0.041 | 198.90 |
| **ScriptAwareDualStream (gated: indicbert_v2)** | COMPLETED | 0.8627 | 0.8091 | 77.66% / 0.4119 | 0.7386 (0.670 / 0.748) | 0.031 / 0.038 | 181.44 |
| **ScriptAwareDualStream (gated: muril)** | COMPLETED | 0.8438 | 0.7401 | 78.17% / 0.3704 | 0.7162 (0.742 / 0.699) | 0.036 / 0.040 | 176.73 |
| **ScriptAwareDualStream (gated: xlmr)** | COMPLETED | 0.8561 | 0.8074 | 81.73% / 0.4325 | 0.6543 (0.590 / 0.685) | 0.037 / 0.043 | 187.56 |

### Dataset V5 Five-Seed Stability (`[42, 1337, 2026, 7, 99]`)

| Model | Stochastic Init? | `N` Seeds | Nat Test Macro-F1 (Mean ± Std) | Unseen-Org Macro-F1 (Mean ± Std) | ML Test Macro-F1 (Mean ± Std) | Nat ECE / AURC |
|---|:---:|---:|---:|---:|---:|---:|
| **calibrated_linear_svm** | No (Convex Solver CV) | 4 | 0.8332 ± 0.0000 | 0.7977 ± 0.0000 | 0.6023 ± 0.0000 | 0.033 / 0.042 |
| **char_cnn_script_only** | Yes (Neural) | 4 | 0.7395 ± 0.0131 | 0.7012 ± 0.0393 | 0.4800 ± 0.0387 | 0.049 / 0.082 |
| **muril_cls** | Yes (Neural) | 5 | 0.8431 ± 0.0080 | 0.7463 ± 0.0345 | 0.7322 ± 0.0179 | 0.032 / 0.040 |
| **hing_roberta_cls** | Yes (Neural) | 5 | 0.8657 ± 0.0049 | 0.8054 ± 0.0404 | 0.7347 ± 0.0160 | 0.031 / 0.036 |
| **dual_stream_gated_muril** | Yes (Neural) | 5 | 0.8348 ± 0.0102 | 0.7395 ± 0.0201 | 0.7160 ± 0.0205 | 0.040 / 0.044 |
| **dual_stream_concat_muril** | Yes (Neural) | 5 | 0.8385 ± 0.0091 | 0.7820 ± 0.0311 | 0.7177 ± 0.0362 | 0.042 / 0.043 |

*Note on `v5_future_time` (`N=197`):* Composed 100% of post-2023-07-01 CFPB complaints covering 5 of 14 categories (`billing=129`, `fraud_report=52`, `account_access=9`, `payment_failure=4`, `account_closure=3`), so unweighted Macro-F1 penalizes sparse 3–4 row tail classes regardless of binary/top accuracy.
<!-- SYNC:RESULTS_SUMMARY:END -->

See [`RESULTS.md`](RESULTS.md) and [`docs/RESULTS.md`](docs/RESULTS.md) for per-class precision/recall, statistical intervals, negative findings, and historical V2/V3/V4 comparisons.

---

## 8. Experimental Reproducibility (`20 / 20` Five-Seed Matrix + V1–V3 Closure Studies)

- **Baseline Transformer Matrix (`4 × 5 = 20`):** [`muril_cls`, `hing_roberta_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril`] across seeds `[7, 42, 99, 1337, 2026]` — **`20 / 20` completed** on Kaggle `Tesla T4` GPUs (`fp16_gradscaler`), verified in [`experiments/seed_manifest.json`](experiments/seed_manifest.json) and [`experiments/experiment_matrix.json`](experiments/experiment_matrix.json).
- **Multilingual G2 Closure Studies (`hing_roberta_cls`, 5 seeds each, Kaggle T4):** Recorded canonically in [`evaluation/reports/final_human_validation_multilingual_closure/FINAL_RESEARCH_REPORT.md`](evaluation/reports/final_human_validation_multilingual_closure/FINAL_RESEARCH_REPORT.md) and [`PROMOTION_GATE_ASSESSMENT.json`](evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json):
  - `baseline_hing_roberta_cls`: ML Macro-F1 `0.7347 ± 0.0160` (`G2 FAIL`), `G5 PASS` (`[0,0,0,0,0]`), `G6 PASS` (`122.78 ms`).
  - `v1_arm4_ml5x_full_ft_ep8`: ML Macro-F1 **`0.7804 ± 0.0206`** (`G2 FAIL`), `G5 FAIL` (`[1,1,0,1,1]`), `G6 PASS` (`125.79 ms`).
  - `v2_arm4_hardmine_aug_dualstream`: ML Macro-F1 `0.7482 ± 0.0145` (`G2 FAIL`), `G5 FAIL` (`[1,0,0,1,1]`), `G6 FAIL` (`199.81 ms`).
  - `v3_arm3_dapt_mlm_cw035`: ML Macro-F1 `0.7673 ± 0.0193` (`G2 FAIL`), `G5 FAIL` (`[1,1,1,1,0]`), `G6 PASS` (`142.61 ms`).
- **Final Promotion Decision:** **`hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED`** (immutable `G1–G8` gates preserved).

---

## 9. MLOps Infrastructure

- **Centralized Experiment Tracking ([`nexus/mlops.py`](nexus/mlops.py)):** Normalizes [`experiments/experiment_index.json`](experiments/experiment_index.json) linking dataset hash, config SHA-256, seed, hardware, precision, and checkpoint hashes.
- **Model Registry Lifecycle ([`src/models/registry.py`](src/models/registry.py), [`models/registry.json`](models/registry.json)):** Enforces 7 states (`REGISTERED -> EXPERIMENTAL -> EVALUATED -> CANDIDATE -> APPROVED | REJECTED -> ARCHIVED`); no neural candidate transitions to `APPROVED` without clearing [`docs/MODEL_PROMOTION_POLICY.md`](docs/MODEL_PROMOTION_POLICY.md) gates `G1`–`G8`.
- **CI/CD Pipeline ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Python `3.10–3.13` matrix, Ruff, Mypy, Bandit, `pip-audit`, dependency sync (`check_dependency_sync.py`), strict pytest markers, non-skip `redis:7.4-alpine` `-m redis` job, MLOps verification (`python -m nexus.mlops verify-all --generate-evidence`), and report-sync enforcement. *(Live Redis & PyPI CVE checks require connected CI runners; skipped/blocked inside local offline sandbox.)*

---

## 10. Security Architecture & Independent Audit

- **Threat Model & Audit:** [`security/THREAT_MODEL.md`](security/THREAT_MODEL.md), [`security/SECURITY_AUDIT.md`](security/SECURITY_AUDIT.md), [`security/DEPENDENCY_SECURITY_REPORT.md`](security/DEPENDENCY_SECURITY_REPORT.md), and [`evidence/security/security_findings.json`](evidence/security/security_findings.json).
- **Verified Controls:**
  - Constant-time `verify_admin_access` Bearer authentication across mutating and sensitive routes (`POST /model/rollback`, `POST /human-eval`, `/shadow/{status,metrics,ingest,review,review/queue,roster/register,audit/verify}`, and admin reviewer-portal routes); read-only summary/telemetry routes (`GET /evaluation/summary`, `GET /human-eval`, `GET /human-eval/v2/status`, `/metrics`, `/registry`, `/experiments`) are unauthenticated.
  - Fail-closed startup secrets validation (`NEXUS_ADMIN_KEY`, `NEXUS_PILOT_HMAC_SALT` `>= 32` chars, placeholder blocklist in production/staging).
  - `SecurityHeadersMiddleware` (`nosniff`, `DENY`, `no-referrer`, `Permissions-Policy`, `no-store`, prod `HSTS`), `MaxRequestBodySizeMiddleware`, trusted-proxy IP resolution, and expanded `sanitize_pii()` scrubbing (emails, phones, cards, UPI, PAN, Aadhaar, IFSC, OTP, CVV, passwords, PEM keys, API tokens).
  - Runtime HF revision SHA pinning (`KNOWN_PINNED_HF_REVISIONS`) and `torch.load(..., weights_only=True)` across `src/`, `api/`, `nexus/`.
- **Open Security Items:** Core `bandit -r src api nexus evaluation -ll` reports **`0 HIGH, 0 MEDIUM`** (`scripts/` retains `63 MEDIUM B615` individually triaged in [`evidence/security/final_vulnerability_register.json`](evidence/security/final_vulnerability_register.json)); `mypy src api nexus evaluation` reports **`0` errors across `96` files**; live `pip-audit` on legacy Python 3.10 `.venv` reports `99` entries (`95` unique advisory IDs across `filelock`, `pillow`, `transformers`, `diskcache`); `dashboard` `npm audit` reports `0` vulnerabilities. See [`docs/audit/ultimate_completion/FINAL_SECURITY_REPORT.md`](docs/audit/ultimate_completion/FINAL_SECURITY_REPORT.md).

---

## 11. Shadow Pilot & Blind Human Evaluation Systems

- **Shadow Pilot (`AUTHORIZATION_PENDING`, `4 / 12` Local Preflight Checks):** Non-mutating router [`api/shadow.py`](api/shadow.py) + [`src/pilot/shadow_pipeline.py`](src/pilot/shadow_pipeline.py) with **fail-closed authorization guard** (HTTP `403` / `AUTHORIZATION_REQUIRED` when `authorization_granted=False` in staging/prod), persistent HMAC pseudonymization, key rotation (`NEXUS_PILOT_HMAC_KEY_VERSION` + `_PREVIOUS`), linear-time `PrivacyRedactor`, SQLite WAL persistence with SHA-256 hash-chained `shadow_events`, and verified backup/restore. **Preserved logs:** `7` `LOCAL_SIMULATION_UNLABELLED` predictions, `6` escalations, `285` telemetry rows; **`0 / 5,000`** `AUTHORIZED_PRODUCTION_SHADOW` tickets. See [`evaluation/reports/final_human_validation_multilingual_closure/SHADOW_PILOT_READINESS.md`](evaluation/reports/final_human_validation_multilingual_closure/SHADOW_PILOT_READINESS.md).
- **Blind Human Evaluation (`GAP-02`: `BLOCKED_EXTERNAL_DEPENDENCY`, `0 / 600` Individual / `0 / 300` Paired):** Hardened SQLite WAL + immutability-trigger canonical store ([`evaluation/canonical_store.py`](evaluation/canonical_store.py)), production fail-closed RBAC/rate-limited/TLS-ready portal ([`evaluation/annotation_dashboard.py`](evaluation/annotation_dashboard.py), [`deploy/annotation_portal/`](deploy/annotation_portal/)), ethics/consent kit ([`evaluation/human_evaluation/ethics_and_consent/`](evaluation/human_evaluation/ethics_and_consent/README_ETHICS_AND_CONSENT_PACKAGE.md)), recruitment kit + quiz scorer, and honest 10-file evidence exporter ([`evaluation/reports/GAP02_FINAL_EXTERNAL_HUMAN_EVALUATION/`](evaluation/reports/GAP02_FINAL_EXTERNAL_HUMAN_EVALUATION/)).
- **Automated Multi-Judge AI Evaluation (`GAP-02A`: `full_300_v4` Executed, NOT Human Evaluation):** `900 / 900` Kaggle T4 slots (`VALID=835`, `ABSTAINED=65`, `FAILED=0`, `$0.00` API cost) across `Qwen/Qwen2.5-7B-Instruct` (`236` valid / `64` abstained), `arcee-ai/AFM-4.5B` (`299` valid / `1` abstained), and `zai-org/glm-4-9b-chat-hf` (`300` valid / `0` abstained; **`glm-4-9b-license`**, attribution: **Built with glm-4**). See [`evaluation/ai_judge/full_300_v4/evaluation_summary.md`](evaluation/ai_judge/full_300_v4/evaluation_summary.md).

---

## 12. Installation & Environment Setup (CPU Dev vs. Cloud GPU vs. Staging/Prod)

### A. Local CPU Development Setup (Recommended for Audit, Inference, & Tests)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0,<2.16.0"
pip install -e ".[dev]"
python scripts/ci/check_dependency_sync.py
```

### B. Cloud GPU Training Environment (Kaggle T4 / Colab / HF Jobs — `>= 15 GB VRAM`)
```bash
pip install -e ".[dev,neural]"
# Execute ONE (model, seed) pair at a time via:
#   notebooks/phase2_single_seed_cloud_gpu.ipynb
# or:
python scripts/training/submit_kaggle_research_v5.py --model-subset muril_cls --seed-subset 7
```
> **Never launch multi-seed transformer training on a CPU laptop.**

### C. Authorized Staging / Production Shadow Deployment Prerequisites
Do **not** reuse local development secrets or test fixtures. Configure KMS/Vault secrets per [`.env.example`](.env.example):
- `NEXUS_ENV=production`
- `NEXUS_ADMIN_KEY` (`>= 32` chars random cryptographic secret)
- `NEXUS_PILOT_ENVIRONMENT_MODE=AUTHORIZED_STAGING` (or `AUTHORIZED_PRODUCTION_SHADOW` only after written DPA/authorization)
- `NEXUS_PILOT_HMAC_SALT` (`>= 32` chars persistent secret, optional `NEXUS_PILOT_HMAC_KEY_VERSION` & `NEXUS_PILOT_HMAC_SALT_PREVIOUS`)
- `REDIS_URL=redis://...` + TLS 1.3 ingress reverse proxy + encrypted volume for SQLite/backups.

---

## 13. Configuration & Key Environment Variables

| Variable | Purpose | Production Rule |
|---|---|---|
| `NEXUS_ENV` | `development` \| `test` \| `staging` \| `production` | Must be `production` or `staging` on servers |
| `NEXUS_ADMIN_KEY` | Bearer secret protecting admin/shadow/eval endpoints | Mandatory, `>= 32` chars, fails closed on placeholders |
| `NEXUS_PILOT_HMAC_SALT` | Secret salt for HMAC ticket pseudonymization | Mandatory `>= 32` chars in staging/prod; fails closed if missing |
| `NEXUS_PILOT_ENVIRONMENT_MODE` | `LOCAL_SIMULATION` \| `AUTHORIZED_STAGING` \| `AUTHORIZED_PRODUCTION_SHADOW` | Strictly isolates metric & DB counters |
| `NEXUS_FALLBACK_ONLY` | Forces deterministic rule engine without heavy weights | Default `true` in container |
| `NEXUS_STRICT_NEURAL_MODE` | Returns HTTP `503` if binary model weights fail to load | Use when heuristic fallback is disallowed |
| `REDIS_URL` | Distributed atomic rate-limiter backend | Falls back to in-memory limiter if unreachable |

---

## 14. Running Inference, Benchmarks & Tests

```bash
# 1. Start local FastAPI service (deterministic fallback by default; production default requires NEXUS_ADMIN_KEY)
# Bash / Linux / macOS:
NEXUS_ENV=development uvicorn api.main:app --host 127.0.0.1 --port 8000

# Windows PowerShell:
$env:NEXUS_ENV="development"; uvicorn api.main:app --host 127.0.0.1 --port 8000

# 2. Verify Dataset V5 SHA-256 hashes, zero leakage & model registry
python -m nexus.mlops verify-all

# 3. Validate canonical results, evidence manifest & documentation consistency
python -m nexus.validate_documentation

# 4. Reproduce classical V5 benchmark deterministically
python -m nexus reproduce --suite v5 --model tfidf_word_char_lr --verify

# 5. Run lightweight CPU unit, MLOps & security tests (excluding Redis/GPU)
pytest --strict-markers -m "not neural and not onnx and not llamacpp and not redis and not gpu" -q

# 6. Run local shadow simulation (10 synthetic tickets) & Phase 6 benchmark script
python scripts/deployment/run_shadow_local_simulation.py
python scripts/evaluation/run_phase6_benchmarks.py
```

---

## 15. Reproducing Experiments & Retrieving Artifacts

Detailed cloud reproduction procedures and checkpoint SHA-256 locks live in [`experiments/reproduce_experiments.md`](experiments/reproduce_experiments.md) and [`docs/INDEPENDENT_REPRODUCTION_GUIDE.md`](docs/INDEPENDENT_REPRODUCTION_GUIDE.md). Use `python nexus/models_fetch.py` or Kaggle/Colab single-seed runs and recompile via `scripts/experiments/compile_five_seed_report.py`.

---

## 16. Deployment Instructions (Docker & Shadow Ops)

`docker compose up` runs in `production` mode by default and fails closed without a strong `ADMIN_API_KEY` (at least 32 characters; no default key is provided). Generate one locally and pass it via your shell environment:

```bash
# Bash / Linux / macOS (container image: non-root nexususer, fallback mode)
export ADMIN_API_KEY="$(python -c 'from src.utils.config import generate_secure_admin_key; print(generate_secure_admin_key())')"
docker compose up --build
```

```powershell
# Windows PowerShell:
$env:ADMIN_API_KEY = python -c "from src.utils.config import generate_secure_admin_key; print(generate_secure_admin_key())"
docker compose up --build
```
Operational DR, SQLite WAL backup (`ShadowPipeline.backup_database`), and failure isolation procedures are documented in [`pilot/OPERATIONAL_RUNBOOK.md`](pilot/OPERATIONAL_RUNBOOK.md) and [`reliability/DISASTER_RECOVERY_REPORT.md`](reliability/DISASTER_RECOVERY_REPORT.md).

---

## 17. Centralized Evidence Index & Completion Tracking

- **Evidence Catalog:** [`evidence/EVIDENCE_INDEX.md`](evidence/EVIDENCE_INDEX.md)
- **SHA-256 Evidence Manifest (`v2`):** [`evidence/manifests/evidence_manifest.json`](evidence/manifests/evidence_manifest.json)
- **Completion Trackers:** [`engineering/PROJECT_STATUS.json`](engineering/PROJECT_STATUS.json) (authoritative Phase 0–8 source) and [`project_completion_status.json`](project_completion_status.json) (synchronized machine-readable view)
- **Audit Logs:** [`engineering/EXECUTION_LOG.md`](engineering/EXECUTION_LOG.md), [`engineering/PHASE6_EXECUTION_REPORT.md`](engineering/PHASE6_EXECUTION_REPORT.md), [`engineering/PHASE7_DOCUMENTATION_REPORT.md`](engineering/PHASE7_DOCUMENTATION_REPORT.md), [`engineering/PHASE7_EVIDENCE_AUDIT.md`](engineering/PHASE7_EVIDENCE_AUDIT.md)

---

## 18. Current Limitations & Negative Research Results

1. **Multilingual Gate `G2` (`>= 0.85`) Unmet:** Best verified 5-seed Macro-F1 is `0.7804 ± 0.0206` (`v1_arm4`, gap `-0.0696` to `0.85`); `v3_arm3` achieved `0.7673 ± 0.0193`. `hing_roberta_cls` remains **`EXPERIMENTAL_NOT_PROMOTED`**.
2. **Devanagari Safety Regression (`G5`, `hrc_056`):** Baseline passes `hr70_challenge` (`[0,0,0,0,0]` FNs), while `V1`/`V2`/`V3` fail (`[1,1,0,1,1]`, `[1,0,0,1,1]`, `[1,1,1,1,0]`) due to higher confidence stopping rule #12 fallback on `hrc_056`.
3. **CPU Latency Gate (`G6`) on Dual-Stream Models:** `v2_arm4` (`199.81 ms`) and `dual_stream_gated_muril` (`155.644 ms`, `n = 18`) exceed the `150 ms` CPU P95 gate.
4. **Domain & Temporal Shift:** `v5_unseen_org` drops for MuRIL (`0.7463`) vs `hing_roberta_cls` (`0.8054`) and `calibrated_linear_svm` (`0.7977`), and `v5_future_time` unweighted Macro-F1 drops (`0.29–0.42`) under skewed post-2023 class support.
5. **External Validation Pending:** `GAP-02` human evaluation has `0 / 600` individual / `0 / 300` paired external annotations; `G8` shadow pilot has `0 / 5,000` authorized production tickets (`LOCAL_SIMULATION_UNLABELLED = 7` rows in preserved log). `GAP-02A` AI Judge V4 (`900/900`) is automated LLM consensus, **not** human evaluation.
6. **Licensing Attribution & Commercial Isolation:** `Dataset V5` includes `1,476 / 4,144` `CC-BY-NC-SA-4.0` rows and `285 / 4,144` `LICENSE_UNVERIFIED` rows; an isolated commercial-permitted subset (`data/v5_commercial_subset/`, `2,383` rows, `0` NC/unverified) and license register live in [`docs/data/COMMERCIAL_USE_READINESS.md`](docs/data/COMMERCIAL_USE_READINESS.md). `zai-org/glm-4-9b-chat-hf` in `GAP-02A` is governed by `glm-4-9b-license` (**Built with glm-4**).
7. **Tooling / Environment Caveats:** `.venv` (Python `3.10.11`) passes `mypy` (`0` errors / `96` files), core `bandit -ll` (`0` findings), `ruff` core (`0` errors), and full CPU pytest (**`455 passed, 0 failed`**); live Redis `7.4` daemon, `pip-audit` PyPI CVE lookup, Trivy container scans, and GitHub CodeQL alert closure require connected CI runners.

---

## 19. Research & Engineering Roadmap

1. **External Blind Human Study (`GAP-02` Unblock):** Obtain ethics clearance, deploy `deploy/annotation_portal/` over TLS 1.3, onboard `6` qualified primary reviewers (`2` EN / `2` HI / `2` HG) + `1–2` adjudicators, collect `600` real submissions (`300` pairs), verify Cohen's $\kappa \ge 0.80$.
2. **Multilingual G2 & Safety Research (Kaggle GPU):** Expand genuine permissively licensed Hindi/Hinglish training coverage, address Devanagari safety escalation calibration on `hrc_056`-class parcel delays with a principled policy, and re-run 5-seed `G1–G8` evaluation.
3. **Authorized Staging & Shadow Pilot (`G8` Unblock):** Obtain partner DPA, provision Vault/KMS + Redis + TLS 1.3 ingress, staff QA roster, and collect `5,000` real `AUTHORIZED_PRODUCTION_SHADOW` tickets.
4. **Live CodeQL Verification:** Review GitHub Code Scanning alerts after pushing remediation commit to confirm `run_security_audit.py` clear-text alerts close cleanly.

---

## 20. Technology Stack

- **ML / NLP:** Python `3.10–3.13`, PyTorch, Hugging Face `transformers` & `peft` (LoRA), `scikit-learn`, `numpy`, `scipy`
- **Serving & Security:** FastAPI, Pydantic v2, Uvicorn, Redis (`5+` atomic Lua rate limiter), `sqlite3` WAL, HMAC-SHA256 / `sanitize_pii`
- **QA & MLOps:** Pytest (`--strict-markers`), Ruff, Mypy, Bandit, `pip-audit`, Docker multi-stage (`python:3.15-slim-trixie`), GitHub Actions
