# Human Adjudication Report (`GAP-02`)

**Generated (UTC):** `2026-12-27`  
**Status:** **`NOT_STARTED`** (`0` disagreements queued; `0` adjudicated)

| Counter | Current Actual |
|---|---:|
| Active qualified adjudicators | **`0`** *(target `1–2`)* |
| Disagreed pairs detected | `0` |
| Pending adjudications | `0` |
| Completed adjudications | **`0`** |

## Verified Adjudication Safeguards (`evaluation/canonical_store.py`)
- `get_adjudication_queue()` and `submit_adjudication()` block any adjudicator who rated the same item as `annotator_a` or `annotator_b` and verify `role == 'adjudicator'` and `status == 'ACTIVE'`.
- Original `independent_annotations` rows remain **immutable** (SQLite triggers); adjudications write non-destructively to `adjudications` + `reference_labels` (`source_type='ADJUDICATED'`).
- Reasoning text is scrubbed by `PrivacyRedactor`; optional `require_reasoning=True` enforces `>= 10` characters.
- No AI-generated adjudications are permitted.
