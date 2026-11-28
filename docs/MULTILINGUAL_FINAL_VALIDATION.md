# Multilingual Final Validation Report — EN / HI / Hinglish (Workstream 6)

> **Status:** Validated Across V3, V4 & Challenge Suite | **Verification:** `pytest tests/test_multilingual_and_safety_regression.py tests/test_safety_v4_regression.py` (`BypassSandbox: true`, 39 tests passing with safety/heuristic regressions) & `scripts/evaluation/run_multilingual_and_safety_audit.py`

---

## 1. Script Taxonomy & Normalization Mechanics

NEXUS-SLM handles four concrete text regimes defined explicitly in `nexus/v4_builder.py` (`detect_language_and_script_v4`) and `src/inference/rules.py` (`detect_language`):
1. **`english` (`latin_english`):** ASCII/Latin customer text without Hindi lexical markers.
2. **`hindi` (`devanagari_hindi` / `mixed_script`):** Devanagari Unicode block (`U+0900–U+097F`), including pure Devanagari and mixed Devanagari + English/Roman code-mixing.
3. **`hinglish` (`roman_hinglish`):** Latin-script Hindi/code-mixed text identified by curated romanized lexicon (`V4_HINGLISH_TOKENS`: e.g., `mera`, `paise`, `kat`, `gaya`, `nahi`, `kardo`, `bhej`, `chuka`, `chuki`, `dedo`, `lagate`, `laga`, `dhokha`, `khata`, etc.) **and** Arabic/Urdu-Roman mixed sequences when Arabic-script tokens appear alongside Latin without Devanagari (`test_safety_v4_regression.py`).
4. **Unicode Normalization (`src/utils/hashing.py`):** NFD decomposed Devanagari matras are normalized to canonical **NFC** prior to keyword matching, hashing, and TF-IDF extraction (`normalize_unicode_nfc`).

---

## 2. Quantitative Per-Language Performance

### 2.1 Dataset V4 Held-Out Test Split (`data/v4/test.jsonl`: EN=47, HI=39, HG=58)

| Engine / Model | English Cat Acc / F1 | Hindi Cat Acc / F1 | Hinglish Cat Acc / F1 | Language ID Accuracy (EN / HI / HG) |
|---|---|---|---|---|
| `heuristic_v3` (Policy V3.1) | 70.21% / 0.7024 | 79.49% / 0.7902 | 81.03% / 0.8083 | **100.00%** (100% / 100% / 100%) |
| `tfidf_word_logreg` | 76.60% / 0.7985 | 76.92% / 0.7288 | 82.76% / 0.7726 | 97.22% (93.6% / 100% / 98.3%) |
| `tfidf_char_logreg` | 80.85% / 0.8293 | **84.62% / 0.8308** | 89.66% / 0.8845 | 97.22% (93.6% / 100% / 98.3%) |
| `tfidf_word_char_logreg` | 78.72% / 0.8204 | **84.62%** / 0.7975 | 89.66% / 0.8704 | 97.22% (93.6% / 100% / 98.3%) |
| `linear_svm_calibrated` | 80.85% / 0.8293 | 82.05% / 0.7876 | 86.21% / 0.8393 | 97.22% (93.6% / 100% / 98.3%) |
| `qwen_hybrid_multitask_v2` | **87.23%** / 0.8856 | 79.49% / 0.8070 | **91.38%** / 0.8968 | 98.61% (97.9% / 100% / 98.3%) |
| `exp_v4_hybrid_gated` | 85.11% / **0.9000** | 82.05% / 0.8073 | 89.66% / 0.8859 | 97.92% (95.7% / 100% / 98.3%) |
| `exp_v4_distilled_student` | 76.60% / 0.7871 | 74.36% / 0.6899 | 89.66% / **0.9036** | 95.83% (93.6% / 97.4% / 96.6%) |
| `qwen_05b_clean_v2_lora_true_base` | 65.96% / 0.5968 | **38.46% / 0.3071** | 58.62% / 0.5392 | 88.19% (66.0% / 100% / 98.3%) |

### 2.2 Dedicated Multilingual & Script Audit (`scripts/evaluation/run_multilingual_and_safety_audit.py`)

- **Language Detection Accuracy:** **100.00%** across English, Devanagari Hindi, and Romanized Hinglish audit slices.
- **Category Accuracy (`N=48`, 16/language):** English `100.00%`, Hindi `100.00%`, Hinglish `93.75%` (single ambiguous code-mixed miss `ml_hg_16` `order_cancel -> refund_request`, safely escalated).

---

## 3. Multilingual Engineering Fixes Verified

1. **Hinglish & Romanized Fraud/Hazard Parity:** Expanded `src/inference/rules.py` and `src/inference/policy.py` with generalizable Romanized safety and operational signals (`chingari`, `dhua`, `aag`, `current lag`, `jalne`, `"mere dwara nahi"`, `"khata freeze"`, `"bina otp"` delivery-excluding fraud rule, `"sadasyata"` subscription patterns) without hardcoding literal test examples.
2. **Mixed-Script Disambiguation Fixed:** Resolved conflict between Arabic/Urdu+Roman (`"App بار بار..." -> "hinglish"`) and Devanagari+Roman (`"App बार बार..." -> "hindi"`), validated in [`tests/test_safety_v4_regression.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/tests/test_safety_v4_regression.py).
3. **Mandatory Devanagari Safeguard:** Autoregressive `Qwen2.5-0.5B LoRA` still drops to `38.46%` on unseen V4 Devanagari tickets due to BPE token fragmentation (`SmolLM-135M` previously `14.3%`). Accordingly, `HumanEscalationPolicy` continues to enforce `native_hindi_devanagari_unreliable_tokenization` escalation for neural inference on Devanagari inputs while allowing character n-gram TF-IDF (`84.62%` V4 Hindi accuracy) or heuristic V3.1 (`79.49%` V4 Hindi / `95.12%` V3 Hindi) to perform category/priority triage cleanly.
