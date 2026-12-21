# NEXUS-SLM GAP-02A — Model Licence Compatibility Report

- **Verification Date (UTC):** `2026-12-16`
- **Evaluator Scope:** Three open-weight models loaded locally on Kaggle GPU container (no external commercial APIs).
- **Mandatory Attribution:** **Built with glm-4**

---

## 1. Per-Model Verified Licences

| Judge ID | Hugging Face Model ID | Verified Commit SHA | Declared Licence | Verified Licence File / Source | Research Use Permitted? | Commercial Restriction |
|---|---|---|---|---|---|---|
| `judge_a` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `Apache-2.0` | Repo `LICENSE` (`11,343` bytes) | **Yes** | None (retain Apache-2.0 notices) |
| `judge_b` | `arcee-ai/AFM-4.5B` | `e84d19711eca5817c1608cb344d931bf05c966dd` | `Apache-2.0` | Repo `README.md` (`5,739` bytes) | **Yes** | None (retain Apache-2.0 notices) |
| `judge_c` | `zai-org/glm-4-9b-chat-hf` | `8599336fc6c125203efb2360bfaf4c80eef1d1bf` | `glm-4-9b-license` | Repo `LICENSE` (`6,511` bytes, ZH + EN bilingual text) | **Yes (academic research free)** | Commercial deployment requires free registration at `https://open.bigmodel.cn/mla/form` |

---

## 2. Exact `glm-4-9b-license` Conditions Verified (`zai-org/glm-4-9b-chat-hf/LICENSE`)
- **Section 2 (License):** Non-exclusive, worldwide, non-transferable, non-sublicensable, revocable, royalty-free copyright license permitting **free academic research**.
- **Section 2(A)–(B) (Redistribution / Product Use Notice):** If distributing Zhipu AI materials or products/services using them, provide a copy of the agreement and prominently display **`Built with glm-4`**.
- **Section 2 (Derivative AI Models):** Prefix `"glm-4"` only if creating/training/fine-tuning a distributed derivative AI model (not applicable to zero-shot evaluation inference here).
- **Section 3 (Restrictions):** Prohibits military, illegal, national-security/public-order-harming, or third-party rights-infringing uses.
- **Section 6 (Governing Law):** Laws of the People's Republic of China (Haidian District People's Court, Beijing).

---

## 3. Compatibility Assessment & Dataset Distinction
- **Research Compatibility:** All three evaluator licences (`Apache-2.0`, `Apache-2.0`, `glm-4-9b-license`) permit non-commercial academic evaluation on Kaggle hardware without violating model terms, provided `Built with glm-4` and Apache-2.0 notices are preserved.
- **Separation of Model vs. Dataset Licences:** Model licences govern **weights and model outputs**, not upstream dataset copyright or third-party privacy rights. Passing model licence review does **not** clear `ml-hub/flipkart-reviews` (`UNSPECIFIED` licence) or unreviewed `MohammadOthman/mo-customer-support-tweets-945k` records.
