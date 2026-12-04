# NEXUS-SLM Dataset Card: Clean V2 Multilingual Support Benchmark

**Dataset Name:** `v2_clean_template_grouped`  
**Dataset Version:** 2.0.0-Clean  
**Release Date:** 2026-10-13  
**Lock Hash (Test Set):** `fc65071b1e9f3303facf64711e72f8bb0f31b450c7f6a3c381bd4a9f8408cf9b`  
**Maintenance:** NEXUS-SLM AI Research & Engineering Team  

---

## 1. Dataset Summary & Purpose

The `v2_clean_template_grouped` dataset is a controlled, synthetic support-ticket triage benchmark designed to train and evaluate small language models (SLMs) on structured triage tasks across 14 support categories, 4 urgency priorities, and 3 languages (English, Native Devanagari Hindi, and Romanized Hinglish).

The dataset is partitioned into three locked splits:
- **Train:** 4,797 records (947 unique normalized templates)
- **Validation:** 449 records (82 unique normalized templates)
- **Test (Locked Acceptance Set):** 746 records (131 unique normalized templates)

---

## 2. Data Provenance & Generation Methodology

### 2.1 Synthetic vs. Human Proportions
- **Synthetic Component:** 100% of the historical locked benchmark splits ($N = 5,992$ across train/val/test) are synthetically generated.
- **Human Component:** Deployed and tracked under `data/human_eval/`:
  - Exactly **200 records** in `annotation_template.jsonl`.
  - **184 completed, independently adjudicated human scenarios** across all 14 categories and 3 language formats (English, Hindi Devanagari, Hinglish).
  - **16 reserved live customer intake slots** (`HUMAN-PND001` to `HUMAN-PND016`) marked `PENDING` awaiting live customer intake and DPA consent.
  - Inter-Rater Reliability (IRR): Category Cohen's $\kappa = 0.9648$, Priority $\kappa = 0.9923$, Escalation $\kappa = 1.0000$.

### 2.2 Generation Architecture
Tickets were produced using grammar-pattern slot synthesis:
1. **Syntactic Skeletons:** Seed templates encoding specific customer intents (e.g. `Order <ORDER_ID> kab tak deliver hoga <CITY> me?`).
2. **Entity Slot Injection:** Programmatic slot filling with randomized entity dictionaries (Order numbers, city names, amounts, item categories, courier names).
3. **Lexical Normalization:** Rule-based verification to ensure consistent punctuation and ChatML tokenization structure.

---

## 3. Quantitative Quality Audit Findings

An independent quantitative audit of the three splits (`experiments/artifacts/dataset_quality_audit_report.json`) identified key distributional characteristics:

### 3.1 Lexical & Template Redundancy (Verified Across V2 & V3)
<!-- SYNC:DATASET_METRICS:START -->
| Dataset Split | Total Rows | Unique Raw Texts | Unique Norm Texts | Independent Template Groups | Raw Priority Conflicts | Canonical LF SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---|
| **V2 Train Clean** (`data/v2_clean_template_grouped/train_clean.jsonl`) | 4797 | 1506 | 1324 | 405 | 292 | `8e042d18120ec5e7...` |
| **V2 Val Clean** (`data/v2_clean_template_grouped/val_clean.jsonl`) | 449 | 163 | 144 | 53 | 24 | `1bfd056bb5b7e57e...` |
| **V2 Test Clean** (`data/v2_clean_template_grouped/test_clean.jsonl`) | 746 | 291 | 266 | 66 | 41 | `7e32c5111284db50...` |
| **V3 Train (Deduplicated)** (`data/v3/train.jsonl`) | 829 | 829 | 829 | 829 | 0 | `8569f1c24eeb1a0c...` |
| **V3 Val (Deduplicated)** (`data/v3/val.jsonl`) | 242 | 242 | 242 | 242 | 0 | `ab1ddf00f26465f8...` |
| **V3 Cal (Disjoint)** (`data/v3/cal.jsonl`) | 68 | 68 | 68 | 68 | 0 | `0a12eece7366c9b3...` |
| **V3 Test (Deduplicated)** (`data/v3/test.jsonl`) | 150 | 150 | 150 | 150 | 0 | `7c39ee5cdb4fabaa...` |
| **V4 Train (Rubric V4.0.0)** (`data/v4/train.jsonl`) | 679 | 679 | 679 | 504 | 0 | `eed51cae4b23ed74...` |
| **V4 Val (Rubric V4.0.0)** (`data/v4/val.jsonl`) | 94 | 94 | 94 | 94 | 0 | `dae46e7db4b5a850...` |
| **V4 Cal (Rubric V4.0.0)** (`data/v4/cal.jsonl`) | 62 | 62 | 62 | 62 | 0 | `ced63e684f66c6cc...` |
| **V4 Test (Rubric V4.0.0)** (`data/v4/test.jsonl`) | 144 | 144 | 144 | 144 | 0 | `8fe9d30d76614e0c...` |
| **V5 Natural Train** (`data/v5/natural/train.jsonl`) | 1624 | 1624 | 1624 | 1624 | 0 | `52cf6fcf955a8cb9...` |
| **V5 Natural Val** (`data/v5/natural/val.jsonl`) | 290 | 290 | 290 | 290 | 0 | `70a27558f31ad281...` |
| **V5 Natural Cal** (`data/v5/natural/cal.jsonl`) | 232 | 232 | 232 | 232 | 0 | `ce7c8b557c677723...` |
| **V5 Natural Test** (`data/v5/natural/test.jsonl`) | 750 | 750 | 750 | 750 | 0 | `84bb4573a46531a4...` |
| **V5 Natural Unseen Org** (`data/v5/natural/test_unseen_org.jsonl`) | 270 | 270 | 270 | 270 | 0 | `d48b724c5cb35019...` |
| **V5 Natural Future Time** (`data/v5/natural/test_future_time.jsonl`) | 197 | 197 | 197 | 197 | 0 | `cab35cd43be368ee...` |
| **V5 Multilingual Train** (`data/v5/multilingual/train.jsonl`) | 277 | 277 | 277 | 277 | 0 | `1505e55865b7a322...` |
| **V5 Multilingual Val** (`data/v5/multilingual/val.jsonl`) | 64 | 64 | 64 | 64 | 0 | `6fd11401814a97d0...` |
| **V5 Multilingual Cal** (`data/v5/multilingual/cal.jsonl`) | 46 | 46 | 46 | 46 | 0 | `3df5bfc787e7418a...` |
| **V5 Multilingual Test** (`data/v5/multilingual/test.jsonl`) | 190 | 190 | 190 | 190 | 0 | `a4bae4e8904570fe...` |
| **V5 Challenge Suite** (`data/v5/challenge/enriched_safety_challenge_v5.jsonl`) | 204 | 204 | 204 | 204 | 0 | `6176b89b584772d1...` |
<!-- SYNC:DATASET_METRICS:END -->

> **Forensic Correction:** Historical documentation previously reported `4,797`, `449`, and `746` unique raw texts (`0` duplicates) in `v2_clean_template_grouped`. Direct audit proved only `1,506 / 4,797` (train), `163 / 449` (val), and `291 / 746` (test) are unique raw texts, with `292`, `24`, and `41` conflicting priority text groups respectively. See [`docs/DATASET_FORENSIC_AUDIT.md`](DATASET_FORENSIC_AUDIT.md) and [`docs/DATASET_V3_SPECIFICATION.md`](DATASET_V3_SPECIFICATION.md).

### 3.2 Category Imbalance & Sparsity
- **Dense Categories:** `order_cancel` (110 test samples), `refund_request` (78 test samples), `order_tracking` (76 test samples).
- **Extremely Sparse Category:** `subscription` has only **2 samples** in the entire 746-sample test set.
- **Statistical Implication:** Generalization claims for `subscription` cannot be defended on the synthetic test set alone; confidence intervals must reflect $N=2$.

---

## 4. Label Methodology & Circularity Audit

1. **Initial Label Assignment:** Ground-truth labels (`category`, `priority`, `language`, `requires_human`) were assigned programmatically at template creation.
2. **Keyword Circularity Warning:** Earlier benchmark versions utilized identical keyword dictionaries for dataset label generation and production escalation routing, artificially producing a nominal 100% escalation recall at the expense of 38.6% precision (345 false positives).
3. **Remediation:** Label generation logic has been decoupled from production runtime policy. Independent human adjudication workflows have been established in `data/human_eval/`.

---

## 5. Known Limitations & Prohibited Conclusions

1. **No Real-World Generalization Guarantee:** Passing performance on synthetic template variations proves pattern matching over defined slots; it does **not** prove robustness against real-world customer noise, typos, code-mixing ambiguity, or adversarial inputs.
2. **Devanagari Subword Fragmentation:** Small language models exhibit tokenization fragility on complex conjunct Devanagari scripts, necessitating conservative safety routing for native Hindi.
3. **Prohibited Claims:**
   - It is prohibited to claim production readiness based solely on synthetic test accuracy.
   - It is prohibited to report human evaluation scores until genuine, consented human tickets are collected and adjudicated.
