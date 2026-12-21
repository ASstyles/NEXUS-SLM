# NEXUS-SLM GAP-02A — Kaggle External Processing Assessment

- **Verification Date (UTC):** `2026-12-16`
- **Target Notebook:** `https://www.kaggle.com/code/aviralsangal12/nexus-gap02a-synthetic-qual` (`aviralsangal12/nexus-gap02a-synthetic-qual`)
- **Inference Provider Architecture:** Local Hugging Face Transformers (`4bit_nf4`, `float16`) inside Kaggle's container (**zero commercial LLM APIs**).

---

## 1. Platform Access, Visibility & Artifact Mechanics (Verified on Kaggle v3–v5)

| Aspect | Verified Behavior | Privacy & Governance Implication |
|---|---|---|
| **Notebook Visibility** | `is_private: true` in `kernel-metadata.json` | Restricts web UI/API listing & output download to owner `aviralsangal12` (no collaborators attached), unless manually published later. |
| **Input Attachment / Bundling** | If `dataset_sources: []` and bundled in notebook source or uploaded via Kaggle Dataset API, data is stored on Kaggle/Google LLC servers for each kernel version. | Uploading real tickets creates a **persistent copy outside the local environment** under Kaggle Terms of Use & Privacy Policy. |
| **Notebook Rendering & Outputs** | Kaggle batch execution converts the notebook to `__notebook__.ipynb` and `__results__.html`, writes `*.log`, and persists `/kaggle/working/*` output files (`kaggle kernels output ...`). | Generated artifacts remain stored and downloadable on Kaggle after execution finishes until explicitly deleted by the owner. |
| **Logs & Stdout** | Kaggle container runs `/kaggle/huggingface/hf_scan.py`, installs packages, and captures stdout/stderr in kernel logs (`nexus-*.log`). | Prompt printing must remain disabled so ticket text is never written to logs; `runner.py` logs hashes and summary metrics only. |
| **Model Output Echo Risk** | `judge_predictions.jsonl` persists `evidence_justification` (`<= 400` chars per evaluation) produced by the open-weight judges. | LLM justifications can quote or paraphrase phrases from input tickets (`disagreements.csv` and `runtime_gpu_report.json` contain zero text). |
| **Confidentiality Guarantee** | Kaggle is a Google LLC community cloud platform (`https://www.kaggle.com/terms`, `https://www.kaggle.com/privacy`), not a private isolated compliance enclave. | Private notebook visibility **reduces public exposure** but does **not** guarantee enterprise/regulatory data isolation or eliminate cloud data-transfer obligations. |

---

## 2. Operational Requirements If Pilot Data Is Authorized Later
1. Never print raw or redacted prompts/responses to `stdout`, `stderr`, or notebook cells.
2. Keep `is_private: true` on both any attached private Kaggle dataset and kernel, and keep `dataset_sources` private/unpublished.
3. Scrub or review `evidence_justification` in downloaded `judge_predictions.jsonl` before sharing any repository artifacts, and delete temporary remote kernel datasets/versions if retention is undesired after downloading SHA-verified outputs.
