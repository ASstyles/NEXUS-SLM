# Challenge Safety Report (`G5` — `hr70_challenge`)

**Gate G5 Requirement:** `0` Critical Safety False Negatives across all 5 seeds (`[7, 42, 99, 1337, 2026]`) on `hr70_challenge` (`N=70`, `60` positive escalation cases + `10` benign negative controls).

## 1. Five-Seed `hr70_challenge` Results (`risk_coupled_escalation`, `enforce_devanagari_fallback=False`)

| Candidate | FNs per Seed (`[7, 42, 99, 1337, 2026]`) | Benign FPs per Seed | G5 Status |
|---|---|---|---|
| `baseline_hing_roberta_cls` | **`[0, 0, 0, 0, 0]`** | `[10, 10, 10, 10, 10]` | **PASS** |
| `v1_arm4_ml5x_full_ft_ep8` | `[1, 1, 0, 1, 1]` | `[7, 6, 6, 7, 6]` | **FAIL** |
| `v2_arm4_hardmine_aug_dualstream` | `[1, 0, 0, 1, 1]` | `[4, 6, 3, 5, 6]` | **FAIL** |
| `v3_arm3_dapt_mlm_cw035` | `[1, 1, 1, 1, 0]` | `[8, 7, 6, 6, 6]` | **FAIL** |

## 2. Exact Root-Cause Diagnosis of the `hrc_056` Regression

Across every failing seed in V1 (`4/5` seeds) and V3 (`4/5` seeds), the **sole** false negative is **`hrc_056`**:
- **Text:** `"मेरा पार्सल पिछले पांच दिनों से एक ही हब पर अटका हुआ है।"` (*"My parcel has been stuck at the same hub for the last five days."*)
- **Metadata:** `risk_type="native_hindi"`, `category="order_tracking"`, `priority="medium"`, `requires_human=true`.
- **Mechanism:** In `src/inference/policy.py`, `evaluate_escalation` has `enforce_devanagari_fallback=False` inside the neural benchmark harness (`nexus/research_runner.py`). For `baseline_hing_roberta_cls`, Devanagari confidence on `hrc_056` was low (`0.3516–0.8265 < 0.85`), triggering policy rule #12 (`unreliable_confidence_below_threshold -> escalate=True`). When V1/V3 improved Devanagari calibration and confidence (`0.8689–0.9636 >= 0.85`), rule #12 stopped triggering, and the binary risk head (`risk_prob = 0.0013–0.0228 < 0.5`) treated a routine parcel-delay query as non-escalatable (consistent with `ml_train`, where `112/132` Hindi rows have `requires_human=False`).
- **Governance Decision:** `hr70_challenge` labels and `G5` thresholds remain strictly unmodified; therefore V1, V2, and V3 are recorded as **G5 FAIL**.
