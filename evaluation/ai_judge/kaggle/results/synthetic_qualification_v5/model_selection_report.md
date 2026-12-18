# NEXUS-SLM GAP-02A — Third Model Selection & Verification Report

- **Generated At (UTC):** `2026-12-16T08:45:40.805709+00:00`
- **Synthetic Qualification Status:** `SYNTHETIC_QUALIFICATION_COMPLETE`
- **Distinct Model Families:** `qwen25` (Judge A), `arcee` (Judge B), `glm` (Judge C)

## Selected Open-Weight Evaluators

| Judge | Model ID | Pinned Revision | Family | License | Gated | Documented Hindi | Valid JSON % |
|---|---|---|---|---|---|---|---:|
| `judge_b` | `arcee-ai/AFM-4.5B` | `e84d19711eca5817c1608cb344d931bf05c966dd` | `arcee` | `Apache-2.0` | `false` | Yes (`hi`, `en`) | 100.0% |
| `judge_a` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `qwen25` | `Apache-2.0` | `false` | Yes (`hi`, `en`) | 100.0% |
| `judge_c` | `zai-org/glm-4-9b-chat-hf` | `8599336fc6c125203efb2360bfaf4c80eef1d1bf` | `glm` | `glm-4-9b-license` | `false` | Yes (`hi`, `en`) | 100.0% |

## Why `arcee-ai/AFM-4.5B` Was Selected Over Checked Candidates

- **Distinct Architecture & Apache-2.0 License:** Pretrained from scratch by Arcee.ai (`ArceeForCausalLM`, SFT + RL instruct) and released under permissive `Apache-2.0`.
- **Ungated & Native:** Public (`gated: false`), native in `transformers==4.57.6` with `trust_remote_code=false`, built-in `chat_template`, `silu`/`relu2` standard Transformer attention (no Mamba 6D naive scan OOM risk), and 4.5B size fits easily on T4 `14.56 GB`.
- **Language Coverage:** Explicitly documents Hindi (`hi`) and English (`en`); Hinglish & T4 FP16 `relu2` stability empirically tested in v5.
