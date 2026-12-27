# Third-Party Attribution & Notice Register

**Last Updated (UTC):** `2026-12-27`

## 1. Datasets
- **`PolyAI/banking77`** (`CC-BY-4.0`) — Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*, ACL 2020. URL: https://huggingface.co/datasets/PolyAI/banking77. *Changes made:* taxonomy crosswalk mapping into NEXUS-SLM 14-class schema and PII scrubbing.
- **`hpe-ai/customer-complaints` / US CFPB Consumer Complaint Database** (`Apache-2.0` declared in HF README `e5fec64e1f06`, underlying US federal work public domain under `17 U.S.C. § 105`). URL: https://huggingface.co/datasets/hpe-ai/customer-complaints.
- **`MohammadOthman/mo-customer-support-tweets-945k`** (`CC-BY-NC-SA-4.0` — **research-only, excluded from commercial subset**). URL: https://huggingface.co/datasets/MohammadOthman/mo-customer-support-tweets-945k.

## 2. Pretrained Models & Judges
- **`google/muril-base-cased`** (`Apache-2.0`) — Khanuja et al., *MuRIL: Multilingual Representations for Indian Languages*.
- **`FacebookAI/xlm-roberta-base`** (`MIT`) — Conneau et al., ACL 2020.
- **`l3cube-pune/hing-roberta`** — verify exact upstream license text prior to commercial redistribution.
- **`ai4bharat/IndicBERTv2-MLM-only`** — verify exact upstream license text prior to commercial redistribution.
- **`zai-org/glm-4-9b-chat-hf`** (`glm-4-9b-license`, used solely in `GAP-02A` surrogate AI judge benchmark): **Built with glm-4**.
- **`facebook/nllb-200-distilled-600M`** (`CC-BY-NC-4.0`, research-only MT expansion in V4 script).

## 3. Core Runtime Python Dependencies (Verified `.venv`, `2026-12-27`)
| Package | Version | License |
|---|---|---|
| `torch` | `2.14.1+cpu` | `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause` |
| `scikit-learn` | `1.7.2` | `BSD-3-Clause` |
| `scipy` | `1.15.3` | `BSD-3-Clause` (Enthought / SciPy Developers) |
| `numpy` | `2.0.2` | `BSD-3-Clause` (NumPy Developers) |
| `joblib` | `1.6.0` | `BSD-3-Clause` |
| `fastapi` | `0.143.0` | `MIT` |
| `uvicorn` | `0.54.0` | `BSD-3-Clause` |
| `pydantic` | `2.14.1` | `MIT` |
| `PyYAML` | `6.0.3` | `MIT` |
| `python-dotenv` | `1.2.4` | `BSD-3-Clause` |
| `httpx` | `0.28.1` | `BSD-3-Clause` |
| `requests` | `2.34.2` | `Apache-2.0` |
| `psutil` | `7.2.2` | `BSD-3-Clause` |
| `redis` | `8.1.0` | `MIT` |
| `certifi` | `2026.11.20` | **`MPL-2.0`** *(weak file-level copyleft; retain unmodified)* |
| `filelock` | `4.1.0` | `MIT` |
| `opentelemetry-api` | `1.45.3` | `Apache-2.0` |
