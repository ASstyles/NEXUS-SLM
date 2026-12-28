# Independent Blind Evaluation (`V6`) Readiness Report

**Generated (UTC):** `2026-12-27`  
**Status:** **`BLOCKED_EXTERNAL`** (`PROTOCOL_DEFINED_AWAITING_GENUINE_DATA`)  
**Protocol:** [`docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md`](../../docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md) · **Custodian CLI:** [`scripts/evaluation/v6_blind_custodian.py`](../../scripts/evaluation/v6_blind_custodian.py)

| Slice | Required Rows | Required Annotations (`2×`) | Collected Rows | Collected Annotations |
|---|---:|---:|---:|---:|
| `v6_blind_natural_en` | `500` | `1,000` | **`0`** | **`0`** |
| `v6_blind_natural_hi` | `500` | `1,000` | **`0`** | **`0`** |
| `v6_blind_natural_hg` *(incl. `account_access`)* | `500` | `1,000` | **`0`** | **`0`** |
| `v6_blind_unseen_org` (`0` org overlap) | `300` | `600` | **`0`** | **`0`** |
| `v6_blind_future_time` (post-cutoff) | `300` | `600` | **`0`** | **`0`** |
| `v6_blind_safety_redteam` (third-party) | `300` | `600` | **`0`** | **`0`** |
| **Total** | **`2,400`** | **`4,800`** | **`0`** | **`0`** |

- **Custodian:** `INDEPENDENT_EVALUATION_CUSTODIAN_TBD` (must be independent of ML developers)
- **One-use evaluation lock:** Implemented and tested (`v6_blind_custodian.py invoke-blind-eval`); `0` invocations executed
- **Exposure rule:** V5 (`v5_multilingual_test`) and `GAP-02` records cannot be reused as V6 blind rows.
- **`BLIND_EVALUATION_V6_FINAL_REPORT.md` is intentionally NOT created** until genuine V6 collection, double annotation, `κ >= 0.80` (category, priority linear, `requires_human`), and single-use evaluation pass.
