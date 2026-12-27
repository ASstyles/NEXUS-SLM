# Initial Human Evaluation Audit (`GAP-02` + `V6`)

**Generated (UTC):** `2026-12-27`  
**Audit Branch:** `feat/human-evaluation-master-execution` (base `63aeed0` / PR #73 off `origin/main` `c2a0726`)  
**Protocols Audited:** [`evaluation/human_evaluation_protocol.md`](../../evaluation/human_evaluation_protocol.md) (`v2.2.1`), [`docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md`](../../docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md) (`v6.0.0-draft-locked`)

---

## 1. Protocol Rule Reconciliation (Verified Directly from Code & Docs)

| Question | Verified Answer | Source |
|---|---|---|
| Are the `300` paired items included in the `600` primary submissions? | **YES.** `300` unique tickets (`100` EN, `100` HI, `100` HG) × `2` independent reviewers (`annotator_a`, `annotator_b`) = **`600` individual submissions**. | `human_evaluation_protocol.md` §2 |
| Exact `GAP-02` staffing requirement | **`6` qualified primary reviewers** (`2` EN, `2` Devanagari HI, `2` Hinglish) + **`1–2` qualified adjudicators** (never rated same item as A/B). | `RECRUITMENT_PROTOCOL.md` §1 |
| Exact `GAP-02` agreement threshold | Cohen's `κ >= 0.80` on **`category` (unweighted)** AND **`priority` (linear weighted)**; also reports Fleiss' `κ`, Krippendorff's `α`, quadratic-weighted `κ`, `P_o`, 95% CIs (overall & per cohort). | `human_evaluation_protocol.md` §6 |
| How are `V6` blind rows counted? | Separate cohort of **`>= 2,400` rows** across `6` slices (`500` EN, `500` HI, `500` HG, `300` unseen-org, `300` future-time, `300` red-team safety). | `INDEPENDENT_EVALUATION_PROTOCOL_V6.md` §2 |
| Does `V6` require double annotation on every row? | **YES.** `2` independent human ratings per row = **`>= 4,800` individual V6 annotations**, Cohen's `κ >= 0.80` on `category`, `priority` (linear), AND `requires_human`. | `INDEPENDENT_EVALUATION_PROTOCOL_V6.md` §3 |
| Can `GAP-02` / `V5` rows be reused as `V6` blind rows? | **NO.** `GAP-02` samples come from exposed `V5` test splits (`BENCHMARK_REPORTED_NOT_BLIND`); `V6` must be a separately controlled, freshly licensed/consented blind cohort. | `INDEPENDENT_EVALUATION_PROTOCOL_V6.md` |
| Relationship between `GAP-02` human template & AI-judge `clean_full_v1` | `195` shared sample IDs; `105` licence-restricted rows in `annotation_dataset_template.csv` were replaced in `clean_full_v1` before Kaggle AI transmission. **AI-judge slots (`900/900`) NEVER count toward human evaluation.** | `dataset_and_protocol_verification.json` |

## 2. Current Verified Component Status

| Component | Path | Status | Verified State |
|---|---|---|---|
| Canonical SQLite+CSV store | `evaluation/canonical_store.py` | `COMPLETE_VERIFIED` | WAL, `UNIQUE` constraints, immutability triggers, hash-chained `audit_log` (`valid=true`, `entries=1`), PBKDF2-HMAC tokens, `enforce_qualification=True`, backup/restore |
| Primary blind portal UI & API | `evaluation/annotation_dashboard.py` | `COMPLETE_VERIFIED` | Blind stripping, drafts, RBAC, balanced assignment, adjudication, verified export |
| Legacy V2 portal bridge | `api/reviewer_portal.py` | `COMPLETE_VERIFIED` | Exposes redacted `/human-eval/v2/canonical/status` |
| Qualification quiz & scorer | `scripts/evaluation/score_reviewer_qualification.py` | `COMPLETE_VERIFIED` | `>= 8/10` + `100%` safety items required |
| Progress dashboard & exporter | `scripts/evaluation/reviewer_progress_dashboard.py`, `export_gap02_final_evidence.py` | `COMPLETE_VERIFIED` | Read-only live readout (`0/600`, `0/300`) |
| Admin ops & reminder CLI | `scripts/evaluation/human_eval_ops.py` | `COMPLETE_VERIFIED` | Unified `GAP-02`+`V6`+tracker readout, pseudonymous reminder drafts (excludes `WITHDRAWN`/`REVOKED`), strict readiness validator |
| V6 blind custodian CLI | `scripts/evaluation/v6_blind_custodian.py` | `COMPLETE_VERIFIED` | PII/origin/license/leakage gate, double-blind stripping, AI/synthetic IAA exclusion, one-use invocation lock |
| TLS 1.3 portal deployment | `deploy/annotation_portal/` | `COMPLETE_VERIFIED` | Caddyfile, Compose, hardened Dockerfile |
| Study & recruitment kit | `evaluation/human_evaluation/`, `docs/human_evaluation/` | `COMPLETE_VERIFIED` | 23 package files + 7 protocol docs |
| Real primary evaluation (`GAP-02`) | `evaluation/annotation_dataset_template.sqlite3` | **`BLOCKED_EXTERNAL`** | **`0/600` individual, `0/300` paired, `0` recruited** |
| Real blind evaluation (`V6`) | `evidence/research/locked_eval_protocol_v6.json` | **`BLOCKED_EXTERNAL`** | **`0/2,400` rows, `0/4,800` annotations, custodian `TBD`** |
| Ethics / IRB / TLS domain / budget | `docs/human_evaluation/CONSENT_AND_ETHICS_CHECKLIST.md` | **`BLOCKED_EXTERNAL`** | No approval letter or production domain exists yet |
