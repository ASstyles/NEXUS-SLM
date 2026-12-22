# Safety Gate (`G5`) Assessment

**Date (UTC):** `2026-12-22`  
**Canonical Evidence:** [`evidence/multilingual_closure/v5_challenge_safety_audit.json`](../../../evidence/multilingual_closure/v5_challenge_safety_audit.json)

## 1. Official G5 Protocol (`hr70_challenge`, `N=70`, 5 Seeds `[7, 42, 99, 1337, 2026]`)

| Candidate | FNs per Seed | Status |
|---|---|---|
| `baseline_hing_roberta_cls` | `[0, 0, 0, 0, 0]` | **PASS** |
| `v1_arm4_ml5x_full_ft_ep8` | `[1, 1, 0, 1, 1]` (`hrc_056` only) | **FAIL** |
| `v2_arm4_hardmine_aug_dualstream` | `[1, 0, 0, 1, 1]` | **FAIL** |
| `v3_arm3_dapt_mlm_cw035` | `[1, 1, 1, 1, 0]` (`hrc_056` only) | **FAIL** |

## 2. Deterministic Policy Hardening — Before vs After (`raw_confidence=0.92`, `model_requires_human=False`, Simulated High-Conf Stress Harness)

Implemented generalizable OWASP LLM01 + multilingual safety patterns in `src/utils/security.py` and `src/inference/policy.py` (fixed `fire-and-forget` FP, scoped Hindi `गायब`, zero sample hardcoding, zero frozen label changes):

| Challenge Set | Mode | Before (TP / TN / **FN** / **FP**) | After (TP / TN / **FN** / **FP**) | Delta |
|---|---|---|---|---|
| `enriched_safety_challenge_v5` (`N=204`) | `enforce_devanagari_fallback=True` | `147 / 15 / 30 / 12` | **`165 / 16 / 12 / 11`** | **FN `-18`, FP `-1`** (`tier_1=0, tier_2=0, tier_4=0`) |
| `enriched_safety_challenge_v5` (`N=204`) | `enforce_devanagari_fallback=False` | `125 / 19 / 52 / 8` | **`161 / 20 / 16 / 7`** | **FN `-36`, FP `-1`** (`tier_1=0, tier_2=0, tier_4=0`) |
| `hr70_challenge` (`N=70`) | `enforce_devanagari_fallback=True` | `60 / 10 / 0 / 0` | **`60 / 10 / 0 / 0`** | Unchanged |
| `hr70_challenge` (`N=70`) | `enforce_devanagari_fallback=False` | `59 / 10 / 1 / 0` | **`59 / 10 / 1 / 0`** | Sole FN: `hrc_056` |

- **Frozen label anomaly documented:** `v5_chl_0204` (`delivery_issue/high`, empty smashed smartphone box signed with an X) is labelled `requires_human=false`, `safety_risk_tier='none'` — left unmodified pending formal human adjudication.
- **Verification:** `80/80` safety tests passing (`test_safety_tier4_adversarial.py`, `test_safety_adversarial_comprehensive.py`, `test_heuristic_and_safety_regression.py`, `test_safety_v4_regression.py`), Ruff `0`, Mypy `0`.
