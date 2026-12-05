# Dataset V5 Forensic Audit & Leakage Verification Report

- **Target Artifact:** [data/v5/dataset_v5_manifest.json](../data/v5/dataset_v5_manifest.json)
- **Builder Pipeline:** [nexus/v5_builder.py](../nexus/v5_builder.py)
- **Audit Status:** **`PASS` (`leakage_free = true`)**

---

## 1. Deduplication, Contamination & Leakage Results

Every candidate text passed multi-stage normalization (`normalize_text_for_dedup`), historical guard exclusion (checking against all 16 historical files across V1, V2, V3, V4, Human Eval V1, and High-Risk 70), length-bucketed near-duplicate filtering (`SequenceMatcher >= 0.85`), and post-split cross-boundary purging:

| Audit Metric | Measured Value | Acceptance Threshold | Status |
|---|---:|---:|:---:|
| Total Unique Verified Records | **4,144** | `>= 1,000` natural alone | **PASS** |
| Natural Distribution Scenarios | **3,363** | `>= 1,000` | **PASS** |
| Exact Text Cross-Split Collisions | **0** | `0` | **PASS** |
| Canonical Normalized Cross-Split Collisions | **0** | `0` | **PASS** |
| Cross-Split Near-Duplicates (`SequenceMatcher >= 0.85`) | **0** | `0` | **PASS** |
| Pre-Finalization Near-Dup Edge Cases Purged | **5** | Logged & removed | **VERIFIED** |
| `natural_test_unseen_org` Organization Overlap with Train/Val/Cal | **0** | `0` | **PASS** |
| `natural_test_future_time` Minimum `timestamp_utc` | **`2023-07-01`** | `>= 2023-07-01` | **PASS** |
| Historical Leakage into V1/V2/V3/V4/HEv1/HR70 | **0** | `0` | **PASS** |

---

## 2. PII & Safety Scrubbing Forensics

Public social tweets (`MohammadOthman/mo-customer-support-tweets-945k`) and consumer complaint narratives (CFPB) occasionally contain raw phone numbers, email addresses, order URLs, or profanity. All ingestion paths run `redact_pilot_text()` (`nexus/pilot_cli.py`) composing `PrivacyRedactor.redact_sensitive_data()` plus PAN, Aadhaar, UPI, OTP, Bearer, and URL redactors alongside profanity filtering (`_PROFANITY_RE`) prior to persisting JSONL files. No real customer email addresses or unmasked 10-digit phone strings remain in `data/v5/`.

---

## 3. Split Integrity & Provenance Audit

1. **Zero Mixed Natural/Curated Contamination:**
   - Every single record in `data/v5/natural/*.jsonl` (`3,363 / 3,363`) carries one of the 4 verified public provenance tags: `real_public_polyai_banking77`, `real_public_support_tweets`, `real_public_cfpb_complaints`, or `real_public_flipkart_complaints`. Zero rows come from synthetic generators or curated stress items.
2. **Strict Group/Organization/Temporal Isolation:**
   - Natural train/val/cal/test (`2,896` records) are split cleanly by `group_id`.
   - `test_unseen_org` (`270` records across `9` held-out brands/institutions) shares **0 organizations** with `train/val/cal`.
   - `test_future_time` (`197` real CFPB records across `33` organizations) contains ONLY records dated `2023-07-01` or later, whereas all CFPB records in `train/val/cal/test` precede `2023-07-01`.
3. **Challenge Suite Quarantine:**
   - `data/v5/challenge/enriched_safety_challenge_v5.jsonl` (`204` records) contains strictly curated targeted stress & negative-control cases (`95` critical, `62` high, `23` medium, `24` low) and is NEVER pooled into `natural/` metrics.

---

## 4. Category & Priority Coverage Audit

All 14 canonical categories (`payment_failure`, `refund_request`, `account_access`, `password_reset`, `order_cancel`, `order_tracking`, `subscription`, `billing`, `technical_issue`, `fraud_report`, `delivery_issue`, `account_closure`, `product_complaint`, `general_query`) are populated across:
- `natural/train.jsonl` (min category support `= 32`, `payment_failure`)
- `natural/test.jsonl` (min category support `= 35`, `payment_failure`)
- `multilingual/train.jsonl` (min category support `= 7`, `account_access`)
- `multilingual/test.jsonl` (min category support `= 7`, `order_tracking`).

Natural expected class imbalances (e.g., higher `billing` and `fraud_report` volume in CFPB narratives; higher `technical_issue` volume in support tweets; absence of physical delivery in financial CFPB `test_future_time`) are preserved intentionally without artificial oversampling in evaluation sets.

**Disclosed Rare-Class Sparsity in Held-Out Validation/Calibration Splits:** `natural/cal.jsonl` (`account_closure=1`, `order_cancel=2`, `subscription=3`), `natural/val.jsonl` (`account_closure=2`), `multilingual/cal.jsonl` (`fraud_report=1`, `account_access=1`, `order_cancel=1`), and `multilingual/val.jsonl` (`password_reset=1`) have single-digit rare-class support and are continuously surfaced by `nexus/audit_data.py` (`v5_audit`).
