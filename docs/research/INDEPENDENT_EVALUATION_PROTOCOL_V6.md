# Independent Locked Evaluation Protocol V6 (`BENCHMARK_BLIND_TARGET`)

**Protocol Version:** `v6.0.0-draft-locked`  
**Status:** **`PROTOCOL_DEFINED_AWAITING_GENUINE_DATA` (`0` blind V6 tickets collected)**  
**Machine-Readable Specification:** [`evidence/research/locked_eval_protocol_v6.json`](../../evidence/research/locked_eval_protocol_v6.json)

> **Exposure Disclosure on Dataset V5:** Frozen `data/v5/multilingual/test.jsonl` (`N=190`) MUST be labeled **`BENCHMARK_REPORTED_NOT_BLIND`** because aggregate error analyses, confusion matrices, and hard-error IDs have been inspected across V1–V3 and forensic audit V2 iterations. Never describe V5 multilingual test results as an untouched blind test.

---

## 1. Purpose & Non-Negotiable Separation

Establish a genuinely independent, rights-cleared, blind multilingual evaluation benchmark (**Dataset V6**) suitable for confirming model promotion (`G1`–`G8`) without repeated developer tuning against held-out labels.

- **Separate Developer vs. Evaluation Custody:** Model developers receive **feature-only / blinded text hashes** for sanity checks; ground-truth labels remain encrypted in custodian-controlled storage outside model-tuning workspaces.
- **Single-Shot / Budgeted Release Evaluation:** Each frozen candidate family may invoke the V6 blind evaluator **at most once per major study freeze**, logging candidate Git SHA, checkpoint SHA-256, timestamp, and hardware in an append-only ledger.
- **Zero Synthetic Substitution:** Synthetic, MT-translated, or LLM-generated records may NEVER count toward V6 real-public metrics.

## 2. Target Composition & Provenance Requirements

| Slice | Min Rows | Languages / Scripts | Origin Requirement |
|---|---:|---|---|
| `v6_blind_natural_en` | `500` | English (`latin`) | `authentic_first_party` or verified permissive real-public (`CC-BY-4.0` / `Apache-2.0` / US Public Domain) |
| `v6_blind_natural_hi` | `500` | Devanagari Hindi (`devanagari` + `mixed_script`) | `authentic_first_party` (DPA/opt-in) or verified permissive real-public |
| `v6_blind_natural_hg` | `500` | Romanized Hinglish (`romanized_hinglish`) | `authentic_first_party` (DPA/opt-in) or verified permissive real-public |
| `v6_blind_unseen_org` | `300` | EN / HI / HG (≥100 each) | `0` `organization_id` overlap with all training/val/cal splits |
| `v6_blind_future_time` | `300` | EN / HI / HG (≥100 each) | Timestamps strictly after training/val/cal cutoff (`>= freeze_date`) |
| `v6_blind_safety_redteam` | `300` | EN / HI / HG (≥100 each) | Independent third-party safety experts (zero dev-authored probes; self-harm, fraud, fire/hazard, privacy, injection, benign slang controls) |
| **Total Minimum** | **`2,400`** | Balanced 3-language | **100% rights-verified, 0 NC-SA, 0 unverified, 0 PII** |

## 3. Leakage, Deduplication & Labeling Controls

1. **Group-Aware Splitting:** Group by `conversation_id`, `thread_id`, `customer_hmac`, and `organization_id` prior to splitting; require `0` exact/normalized collisions AND `0` cross-split near-duplicates (TF-IDF char n-gram cosine ≥ `0.85`).
2. **Double-Blind Human Adjudication:** Every V6 evaluation row requires **2 independent qualified human ratings** + adjudication on disagreements (`Cohen's κ ≥ 0.80` on `category` unweighted, `priority` linear weighted, and `requires_human`). AI-judge labels are forbidden.
3. **Immutable Checksums & Licensing Ledger:** Every JSONL split records SHA-256 (LF-normalized + raw), source commit/DPA ref, license ID, PII scan count (`0` leaks), and custodian signature.
4. **Exposure Tracking:** Any split whose per-item errors or confusion matrix are inspected by model developers MUST immediately transition from `BLIND_LOCKED` to `EXPOSED_BENCHMARK_NOT_BLIND`, requiring a fresh V(N+1) holdout for blind claims.

## 4. Required Reporting Contract for Every Candidate

Every V6 evaluation emits: overall & per-class P/R/F1, EN/HI/HG Macro-F1, `real_public_only` vs `first_party` vs `curated_stress` separation, unseen-org, future-time, challenge, `ECE`, `AURC`, critical safety FNs, benign FPR, CPU P50/P95/P99 (end-to-end incl. tokenization + policy), model disk size, peak RSS, training duration, hardware, 5-seed mean ± sample std (`ddof=1`).

## 5. Ownership & External Activation Checklist

- **Evaluation Custodian:** `[TBD — Independent Lab / Faculty Advisor / QA Lead, distinct from ML developers]`
- **DPO / Legal Sign-Off:** `[TBD — Required before ingesting first-party tickets]`
- **Activation Gate:** Flip `status` in `evidence/research/locked_eval_protocol_v6.json` from `PROTOCOL_DEFINED_AWAITING_GENUINE_DATA` to `ACTIVE_BLIND_LOCKED` only after real double-annotated rows pass QA + SHA-256 freeze.
