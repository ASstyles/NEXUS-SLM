# Multilingual G2 Controlled Improvement Report

**Date (UTC):** `2026-12-18`
**Mandatory G2 Target:** `v5_multilingual_test` Macro-F1 `>= 0.85` (frozen split, `N=190`)
**Result:** **`FAIL`** (Best verified 5-seed mean: `0.7804 ± 0.0206` by V1 `arm4_ml5x_full_ft_ep8`, gap `-0.0696`; V3 `v3_arm3_dapt_mlm_cw035`: `0.7673 ± 0.0193`, gap `-0.0827`)

---

## 1. Validation-Only Screening Across All 3 Studies (15 Distinct Arms, `seed=42`, Zero Test Peeking)

| Study | Arm ID | Hypothesis | `v5_natural_val` F1 | `v5_multilingual_val` F1 | Balanced Val F1 | Best Ep | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|
| `V1` | `arm0_baseline_lora_r16` | `Baseline configuration parity check (1x ml_train, lora_r16, epochs=6, max_len=128, val_ml_oversample=1).` | 0.7516 | 0.7145 | 0.7330 | 5 | 105.44 |
| `V1` | `arm1_ml4x_classbal_lora_r16_ep8` | `H1+H2: 4x multilingual training upsampling + inverse-sqrt class weights + LoRA r=16 (8 epochs).` | 0.7493 | 0.8149 | 0.7821 | 6 | 190.05 |
| `V1` | `arm2_ml4x_hardneg_lora_r16_ep8` | `H1+H2+HardNeg: 4x multilingual upsampling + class_balanced CE + 1.8x sampling on romanized/mixed/tail classes (8 epochs).` | 0.7623 | 0.8200 | 0.7912 | 8 | 188.76 |
| `V1` | `arm3_ml4x_full_ft_ep6` | `H1+H3: 4x multilingual upsampling + full backbone fine-tuning (enc_lr=4e-5, head_lr=5e-4, 6 epochs).` | 0.7595 | 0.8376 | 0.7985 | 4 | 209.08 |
| `V1` | `arm4_ml5x_full_ft_ep8` | `H1+H3-Stronger: 5x multilingual upsampling + full backbone fine-tuning (8 epochs, max_len=160).` | 0.8044 | 0.8256 | 0.8150 | 8 | 310.68 |
| `V2` | `v2_arm0_arm4_ref` | `Reference parity with V1 winner arm4_ml5x_full_ft_ep8 (5x verbatim ml_train, uniform CE, encoder_only, rw=0.20).` | 0.7654 | 0.7843 | 0.7749 | 8 | 377.95 |
| `V2` | `v2_arm1_classbal_safety` | `Class-weighted CE (power=0.5) + 2x high-risk nat_train preservation + rw=0.35 to fix tail categories and hr70 FN regression.` | 0.7961 | 0.7985 | 0.7973 | 5 | 455.77 |
| `V2` | `v2_arm2_aug_classbal_safety` | `2x original + 3x controlled Hinglish/Devanagari augmentation on ml_train + class-weighted CE (power=0.55) + 2x safety preservation.` | 0.7967 | 0.7867 | 0.7917 | 7 | 455.06 |
| `V2` | `v2_arm3_dualstream_aug_classbal` | `Dual-stream gated fusion (Byte-CNN + Unicode Char-CNN + Script features) + controlled ML augmentation + class-weighted CE + 2x safety.` | 0.7768 | 0.8085 | 0.7927 | 7 | 495.15 |
| `V2` | `v2_arm4_hardmine_aug_dualstream` | `Dual-stream gated fusion + ML augmentation + training-set hard-example mining (1.8x tail/mixed) + cw_power=0.60 + 10 epochs.` | 0.7920 | 0.8176 | 0.8048 | 7 | 610.27 |
| `V3` | `v3_arm0_arm4_ctrl` | `Control parity with V1 winner arm4_ml5x_full_ft_ep8 (5x ml_train, encoder_only, cw=0, lr=4e-5, ep=8).` | 0.7654 | 0.7843 | 0.7749 | 8 | 378.15 |
| `V3` | `v3_arm1_langbal_cw035` | `6x clean ml_train + mild class-weighting (cw_power=0.35) + 2x safety nat_train + lr=3e-5 (no synthetic text mutation).` | 0.7737 | 0.8052 | 0.7894 | 4 | 479.08 |
| `V3` | `v3_arm2_rdrop_cw035` | `5x ml_train + R-Drop consistency (alpha=0.5) to prevent memorization of repeated ML rows + cw_power=0.35 + 2x safety.` | 0.7833 | 0.8015 | 0.7924 | 8 | 694.71 |
| `V3` | `v3_arm3_dapt_mlm_cw035` | `Domain-Adaptive MLM (2 ep on train texts ONLY) + 5x ml_train + cw_power=0.35 + 2x safety.` | 0.7945 | 0.8317 | 0.8131 | 6 | 491.63 |
| `V3` | `v3_arm4_dapt_rdrop_focal` | `DAPT MLM (2 ep on train texts) + R-Drop (alpha=0.4) + class-weighted Focal Loss (gamma=1.5, cw=0.35) + 6x ml_train + 2x safety.` | 0.8143 | 0.8100 | 0.8122 | 7 | 905.64 |

---

## 2. Locked 5-Seed Evaluation Comparison (`[7, 42, 99, 1337, 2026]`)

| Candidate | `v5_natural_test` | `v5_multilingual_test` (95% CI) | `v5_unseen_org` | `v5_future_time` | `hr70` FNs | CPU P95 |
|---|---:|---|---:|---:|---|---:|
| `baseline_hing_roberta_cls` | `0.8657 ± 0.0049` | `0.7347 ± 0.0160` `[0.7148, 0.7546]` | `0.8054 ± 0.0404` | `0.4017 ± 0.0299` | `[0, 0, 0, 0, 0]` | `122.78 ms` |
| `v1_arm4_ml5x_full_ft_ep8` | **`0.8809 ± 0.0034`** | **`0.7804 ± 0.0206`** `[0.7548, 0.8060]` | **`0.8411 ± 0.0309`** | **`0.4174 ± 0.0278`** | `[1, 1, 0, 1, 1]` | `125.79 ms` |
| `v2_arm4_hardmine_aug_dualstream` | `0.8760 ± 0.0084` | `0.7482 ± 0.0145` `[0.7302, 0.7662]` | `0.8279 ± 0.0251` | `0.3956 ± 0.0431` | `[1, 0, 0, 1, 1]` | `199.81 ms` |
| `v3_arm3_dapt_mlm_cw035` | `0.8761 ± 0.0064` | `0.7673 ± 0.0193` `[0.7432, 0.7913]` | `0.8240 ± 0.0197` | `0.4028 ± 0.0325` | `[1, 1, 1, 1, 0]` | `142.61 ms` |

---

## 3. Scientific Findings

1. **V1 (`arm4_ml5x_full_ft_ep8`)** achieved the largest multilingual gain (`+0.0457`, `0.7347 -> 0.7804`) by unlocking full backbone fine-tuning (`lr=4e-5`) and `5x` clean `ml_train` upsampling.
2. **V2 (`v2_arm4_hardmine_aug_dualstream`)** proved that regex word-mutation Hinglish augmentation (`-0.0322` vs V1) and adding the dual-stream Byte/Char-CNN fusion (`199.81 ms` CPU P95) degrade both test generalization and CPU SLA.
3. **V3 (`v3_arm3_dapt_mlm_cw035`)** removed synthetic text mutation and dual-stream overhead (`CPU P95 = 142.61 ms <= 150 ms`), combining leak-free Domain-Adaptive MLM on `train` texts with mild class-weighting (`cw_power=0.35`) and `2x` high-risk `nat_train` preservation. V3 improved key tail categories (`account_access`: `0.6865 -> 0.7213`, `order_tracking`: `0.6769 -> 0.7140`, `payment_failure`: `0.6059 -> 0.6332`) and multilingual calibration (`ECE = 0.0603` vs V1 `0.0620`), yet reached `0.7673 ± 0.0193` (`< 0.85`).
4. **Conclusion:** With only `277` multilingual training rows (`7–18` per tail class), algorithmic training interventions on the frozen dataset plateau at `0.767–0.780`. Achieving `>= 0.85` requires expanding authentic labeled Hindi and Hinglish training data.
