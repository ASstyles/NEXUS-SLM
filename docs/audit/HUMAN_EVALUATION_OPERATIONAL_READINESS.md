# GAP-02 Human Evaluation — Operational Readiness Report

**Date (UTC):** `2026-12-27`  
**Status:** **`BLOCKED_EXTERNAL` (`INFRASTRUCTURE_READY — 0 / 600 INDIVIDUAL / 0 / 300 PAIRED`)**  
**Canonical Evidence:** [`evaluation/iaa_summary.json`](../../evaluation/iaa_summary.json), [`evaluation/human_evaluation_report.md`](../../evaluation/human_evaluation_report.md), [`evidence/readiness/external_readiness.json`](../../evidence/readiness/external_readiness.json)

## 1. Live Collection Status (Zero Synthetic Counts)

| Metric | Current Value | Target |
|---|---:|---:|
| Recruited / Qualified / Active primary reviewers | `0` / `0` / `0` | `6` (`2` EN / `2` HI / `2` HG) |
| Active adjudicators | `0` | `1–2` |
| Assignments issued / accepted | `0` / `0` | `600` (`300 × 2`) |
| Genuine individual submissions | **`0`** | **`600`** |
| Completed paired cases | **`0`** | **`300`** |
| Adjudications completed / pending | `0` / `0` | All disagreements resolved |
| Provenance / synthetic errors | `0` | `0` |
| Cohen's κ (category unweighted / priority linear) | `null` / `null` | `≥ 0.80` / `≥ 0.80` |
| Flagged / excluded records | `0` | Documented & excluded from IAA |

## 2. Technical Hardening Completed (`2026-12-27`)

- **Thread-safe atomic CSV synchronization** (`evaluation/canonical_store.py`): Added `RLock` + `tempfile.mkstemp` + `fsync` + `os.replace`, eliminating concurrent write collisions on `.csv.tmp`.
- **Serialized write transactions** (`evaluation/canonical_store.py`): `BEGIN IMMEDIATE` acquired before blind submission & adjudication reads to prevent concurrent race conditions.
- **Reproducible verified export envelope** (`evaluation/canonical_store.py`, `evaluation/annotation_dashboard.py`): Added `export_verified_bundle()` and `X-Nexus-Export-SHA256`, `X-Nexus-Audit-Chain-Valid`, `X-Nexus-Integrity-Verified`, `X-Nexus-Schema-Version` headers + `include_integrity=true` JSON envelope.
- **Enhanced IAA statistics** (`evaluation/inter_annotator_agreement.py`): Added deterministic nonparametric bootstrap 95% CIs (`n_boot=500`, `seed=42`) plus PABAK, prevalence index (`PI`), and bias index (`BI`) while strictly returning `null` when `paired_count == 0`.
- **Full lifecycle & resilience tests** (`tests/test_gap02_lifecycle_and_resilience.py`): 10-step lifecycle, 8-thread concurrent submissions, simulated crash rollback, RBAC/revocation failures, malformed labels, client timestamp rejection, SQLite trigger immutability, verified export checksums, and IAA math (`19 / 19` GAP-02 tests pass).
- **Complete 7-file recruitment & operations kit:** [`docs/human_evaluation/`](../human_evaluation/) (`RECRUITMENT_PROTOCOL.md`, `ANNOTATOR_INVITATION.md`, `REVIEWER_ELIGIBILITY.md`, `CONSENT_AND_ETHICS_CHECKLIST.md`, `ANNOTATOR_TRAINING_GUIDE.md`, `ADJUDICATION_GUIDE.md`, `ANNOTATOR_ONBOARDING.md`).

## 3. Remaining External Blockers

1. Formal IRB/ethics determination (`[TBD]`).
2. TLS 1.3 hosting domain, secret provisioning, and reviewer compensation approval.
3. Recruiting, screening, and qualifying 6 independent reviewers (2 EN / 2 HI / 2 HG) + 1–2 adjudicators and collecting `600` blind ratings (`300` pairs) achieving Cohen's κ ≥ 0.80.
