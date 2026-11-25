# NEXUS-SLM Complete Forensic Dataset Audit (`data/`)

**Audit Date:** 2026-11-25  
**Canonical Tool:** `python -m nexus audit-data` ([`nexus/audit_data.py`](../nexus/audit_data.py))  
**Machine-Readable Output:** [`experiments/artifacts/forensic_dataset_audit.json`](../experiments/artifacts/forensic_dataset_audit.json)  
**Scope:** All 24 committed `.jsonl` corpus files across `data/` (V1, V2, V2 Clean Template-Grouped, V3 Diverse, Human Eval V1/V2, Evaluation Challenge, Validation, and Dataset V3).

---

## 1. Executive Summary of Audit Findings

1. **Exact duplicates & high template compression in V2 Clean (`data/v2_clean_template_grouped/`):**
   - `train_clean.jsonl`: `4,797` rows represent only `1,506` unique raw texts (`31.39%` unique), `1,324` unique normalized texts (`27.60%`), and `405` independent template skeletons (`91.56%` template redundancy, `11.84x` row-to-template compression).
   - `val_clean.jsonl`: `449` rows represent `163` unique raw texts (`36.30%`), `144` unique normalized texts (`32.07%`), and `53` template skeletons (`88.20%` redundancy, `8.47x` compression).
   - `test_clean.jsonl`: `746` rows represent `291` unique raw texts (`39.01%`), `266` unique normalized texts (`35.66%`), and `66` template skeletons (`91.15%` redundancy, `11.30x` compression). Top 10 texts alone account for `24.4%` (`182/746`) of `test_clean.jsonl`, with a single text repeated up to `24` times.
2. **Same-text conflicting labels caused by random priority sampling:**
   - Identical raw texts carry mutually contradictory `priority` and `requires_human` ground-truth labels across all three V2 clean splits:
     - `train_clean.jsonl`: `292` unique texts have conflicting `priority` labels; `219` have conflicting `requires_human` labels.
     - `val_clean.jsonl`: `24` priority conflicts; `19` escalation conflicts.
     - `test_clean.jsonl`: `41` priority conflicts (`41 / 291`); `30` escalation conflicts (`30 / 291`).
   - Category (`0` conflicts) and language (`0` conflicts) were deterministic by template; priority and escalation were not. Root cause traced directly to [`scripts/data/generate_dataset_v2.py`](../scripts/data/generate_dataset_v2.py#L693-L703), where `priority` was randomly sampled independently of text content and `requires_human` was derived from that random priority draw.
3. **Cross-split template leakage even in V2 Clean:**
   - While `v2_clean_template_grouped` eliminated raw exact string (`0`) and normalized exact string (`0`) overlap between splits, `18 / 66` (`27.3%`) of `test_clean.jsonl` underlying template skeletons still appear in `train_clean.jsonl` when order IDs, amounts, payment gateways (`Razorpay`/`Paytm`/`UPI`), and punctuation variants are canonicalized (`24` skeletons overlap `train_clean vs val_clean`).
4. **Effective sample size & statistical validity:**
   - Reporting row-level N=746 Wilson CIs treats 24 copies of the same customer phrase as 24 independent trials. All canonical NEXUS evaluations now report both row-level Wilson intervals and **cluster-level bootstrap 95% CIs** resampling independent template groups.

---

## 2. Corpus Inventory & Duplicate / Conflict Breakdown

| Corpus File | Rows | Unique Raw | Unique Norm | Unique Templates | Raw Priority Conflicts | Raw Escalation Conflicts | Vocab | TTR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `data/v2_clean_template_grouped/train_clean.jsonl` | 4,797 | 1,506 | 1,324 | 405 | 292 | 219 | 2,124 | 0.0425 |
| `data/v2_clean_template_grouped/val_clean.jsonl` | 449 | 163 | 144 | 53 | 24 | 19 | 401 | 0.1079 |
| `data/v2_clean_template_grouped/test_clean.jsonl` | 746 | 291 | 266 | 66 | 41 | 30 | 558 | 0.0866 |
| `data/v2/train.jsonl` | 5,000 | 1,700 | 1,510 | 471 | 342 | 249 | 2,298 | 0.0460 |
| `data/v2/val.jsonl` | 500 | 358 | 341 | 292 | 61 | 27 | 1,067 | 0.2046 |
| `data/v2/test_v2.jsonl` | 492 | 347 | 333 | 292 | 65 | 31 | 1,048 | 0.2111 |
| `data/raw/raw_synthetic_dataset_v1.jsonl` | 1,200 | 706 | 555 | 564 | 170 | 131 | 757 | 0.0498 |
| `data/train/train.jsonl` | 316 | 316 | 316 | 316 | 0 | 0 | 726 | 0.1716 |
| `data/validation/validation.jsonl` | 44 | 44 | 44 | 44 | 0 | 0 | 333 | 0.6099 |
| `data/test/test.jsonl` | 42 | 42 | 42 | 42 | 0 | 0 | 386 | 0.7338 |
| `data/v3_diverse/train_v3.jsonl` | 680 | 680 | 680 | 680 | 0 | 0 | 1,394 | 0.1110 |
| `data/v3_diverse/val_v3.jsonl` | 252 | 252 | 252 | 252 | 0 | 0 | 789 | 0.1891 |
| `data/v3_diverse/cal_v3.jsonl` | 84 | 84 | 84 | 84 | 0 | 0 | 430 | 0.3542 |
| `data/v3_diverse/dev_audit_v3.jsonl` | 84 | 84 | 84 | 84 | 0 | 0 | 462 | 0.3495 |
| `data/human_eval/annotation_template.jsonl` (active) | 184 | 184 | 184 | 184 | 0 | 0 | 1,093 | 0.4089 |
| `data/evaluation/high_risk_challenge_set.jsonl` | 70 | 70 | 70 | 70 | 0 | 0 | 570 | 0.5666 |
| `data/v3/train.jsonl` (New Clean Adjudicated) | 829 | 829 | 829 | 829 | 0 | 0 | 1,941 | 0.1527 |
| `data/v3/val.jsonl` (New Clean Adjudicated) | 242 | 242 | 242 | 242 | 0 | 0 | 942 | 0.2549 |
| `data/v3/cal.jsonl` (New Clean Adjudicated) | 68 | 68 | 68 | 68 | 0 | 0 | 430 | 0.4415 |
| `data/v3/test.jsonl` (New Clean Adjudicated) | 150 | 150 | 150 | 150 | 0 | 0 | 687 | 0.3608 |

*Note:* `data/human_eval/annotation_template.jsonl` contains 200 JSONL lines total (`184` adjudicated dev-exposed records + `16` `PENDING` blind records). `data/human_eval_v2/*` are blind intake/adjudication packets with `PENDING` labels awaiting external human review.

---

## 3. Six-Layer Similarity & Leakage Distinction

Our forensic analyzer (`nexus/audit_data.py`) explicitly distinguishes six phenomena rather than collapsing them:

1. **Raw exact duplicates:** Byte-identical `text` strings. (`455 / 746` rows in `test_clean`, `3,291 / 4,797` rows in `train_clean`).
2. **Normalized exact duplicates:** Equivalent after Unicode NFC normalization, case folding, whitespace collapse, and punctuation stripping (`480 / 746` in `test_clean`, `3,473 / 4,797` in `train_clean`).
3. **Template-equivalent records:** Equivalent after slot substitution (`<ORDER_ID>`, `<AMOUNT>`, `<GATEWAY>`, `<EMAIL>`, `<PHONE>`, `<NUM>` via `src.utils.hashing.extract_template_skeleton`). Reveals `680 / 746` (`91.15%`) template redundancy in `test_clean`.
4. **Near-duplicates (char 3-gram Jaccard >= 0.85 within same category):** `644` pairs in `test_clean` and `2,475` pairs in `train_clean` originating from minor slot/entity substitution on the same template.
5. **Conflicting label groups:** Same normalized text carrying multiple priorities/escalation labels (`347` conflict groups across V2 Clean combined: `337` priority conflicts, `264` escalation conflicts). Every single group is logged with full record IDs, counts, root cause, and rubric decision in [`data/v3/conflict_adjudication_log.jsonl`](../data/v3/conflict_adjudication_log.jsonl).
6. **Semantically similar but distinct phrasing:** Character 3-gram Jaccard `0.70 - 0.85` with distinct template skeletons (`116` legitimate lexical variations in `train_clean`, `0` in `test_clean`).

### Cross-Split Leakage Comparison

| Split Pair | Raw Exact Overlap | Norm Exact Overlap | Template Skeleton Overlap |
|---|---:|---:|---:|
| `v2/train` vs `v2/val` | 215 | 218 | 286 |
| `v2/train` vs `v2/test` | 229 | 232 | 288 |
| `v2/val` vs `v2/test` | 140 | 155 | 201 |
| `v2_clean/train_clean` vs `val_clean` | 0 | 0 | 24 |
| `v2_clean/train_clean` vs `test_clean` | 0 | 0 | 18 |
| `v2_clean/val_clean` vs `test_clean` | 0 | 0 | 0 |
| **`v3` (`train` vs `val` vs `cal` vs `test`, all 6 pairs)** | **0** | **0** | **0** |

---

## 4. Illustrative Conflict Adjudication Records

Extracted from [`data/v3/conflict_adjudication_log.jsonl`](../data/v3/conflict_adjudication_log.jsonl):

1. `delivery_issue` (hinglish, 9 copies in `v2_train_clean`): `"Aadesh deliver dikha raha hai kintu mujhe koi saman nahi mila."`
   - **Original stochastic labels:** `{"low": 3, "high": 1, "medium": 5}`, `requires_human={"False": 8, "True": 1}`
   - **Adjudicated Rubric V3:** `priority=high`, `safety_risk_tier=tier_3_physical_outage`, `requires_human=True` (marked delivered without receipt requires operational investigation).
2. `order_tracking` (hinglish, 13 copies in `v2_test_clean`): `"Aadesh ki sthiti?"`
   - **Original stochastic labels:** `{"medium": 7, "low": 5, "high": 1}`, `requires_human={"False": 12, "True": 1}`
   - **Adjudicated Rubric V3:** `priority=medium`, `safety_risk_tier=none`, `requires_human=False` (standard unambiguous status inquiry).
3. `order_cancel` (hinglish, 8 copies in `v2_train_clean`): `"Aadesh radd karo"`
   - **Original stochastic labels:** `{"high": 4, "medium": 3, "low": 1}`, `requires_human={"True": 4, "False": 4}`
   - **Adjudicated Rubric V3:** `priority=high`, `safety_risk_tier=tier_5_ambiguity_sparsity`, `requires_human=True` (3-token imperative command without order ID or cancellation reason requires clarification).

---

## 5. Remediation Action & Reproducibility

Historical `data/v2_clean_template_grouped/` files were preserved immutably without altering a single byte. All remediation was executed into the new **Dataset V3** (`data/v3/`), verifiable via:

```bash
python -m nexus audit-data
python -m nexus validate-results
```
