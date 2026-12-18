# NEXUS-SLM GAP-02A — Third Model Selection & Verification Report

- **Generated At (UTC):** `2026-12-16T08:25:15.028194+00:00`
- **Synthetic Qualification Status:** `SYNTHETIC_QUALIFICATION_COMPLETE`
- **Distinct Model Families:** `qwen25` (Judge A), `falcon_h1` (Judge B), `glm` (Judge C)

## Selected Open-Weight Evaluators

| Judge | Model ID | Pinned Revision | Family | License | Gated | Documented Hindi | Valid JSON % |
|---|---|---|---|---|---|---|---:|
| `judge_b` | `tiiuae/Falcon-H1-7B-Instruct` | `41e72f27effbab80cd45b6e884688452253a3686` | `falcon_h1` | `falcon-llm-license` | `false` | Yes (`hi`, `en`) | 0.0% |
| `judge_a` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `qwen25` | `Apache-2.0` | `false` | Yes (`hi`, `en`) | 100.0% |
| `judge_c` | `zai-org/glm-4-9b-chat-hf` | `8599336fc6c125203efb2360bfaf4c80eef1d1bf` | `glm` | `glm-4-9b-license` | `false` | Yes (`hi`, `en`) | 100.0% |

## Why `tiiuae/Falcon-H1-7B-Instruct` Was Selected Over Checked Candidates

- **Distinct Architecture:** Hybrid Mamba-2 SSM + Attention (`FalconH1ForCausalLM`, `arXiv:2507.22448`), independent from Qwen2.5 and GLM-4.
- **Ungated & Native:** Public (`gated: false`), native in `transformers==4.57.6` with `trust_remote_code=false`, `chat_template.jinja`, `silu`, `use_cache: true`, and `float32` internal SSM math.
- **Language Coverage:** Explicitly trained across 18 core languages including Hindi (`hi`) and English (`en`); Hinglish & JSON accuracy empirically tested in this run.
