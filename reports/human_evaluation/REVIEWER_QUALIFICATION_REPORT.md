# Reviewer Qualification Report (`GAP-02` + `V6`)

**Generated (UTC):** `2026-12-27`  
**Status:** **`BLOCKED_EXTERNAL`** (`0` reviewers qualified)

| Cohort | Required Primary | Qualified Primary | Adjudicator Target | Qualified Adjudicators |
|---|---:|---:|---:|---:|
| English (`english`) | `2` | **`0`** | `1–2` shared | **`0`** |
| Devanagari Hindi (`hindi`) | `2` | **`0`** | *(shared)* | *(0)* |
| Romanized Hinglish (`hinglish`) | `2` | **`0`** | *(shared)* | *(0)* |
| **Total** | **`6`** | **`0`** | **`1–2`** | **`0`** |

## Qualification Gate Enforcement (Verified in Code)
`CanonicalAnnotationStore.onboard_reviewer(..., enforce_qualification=True)` rejects onboarding unless ALL hold:
1. `consent_acknowledged=True`
2. `coi_declared=True` (no NEXUS-SLM code/dataset/model authorship)
3. `no_ai_agreed=True` (no LLMs, ChatGPT, Gemini, Claude, Google Translate)
4. `eligibility_verified=True` (language proficiency incl. Romanized Hinglish & code-switching verified externally)
5. `qualification_score >= 8` (out of 10, scored by [`scripts/evaluation/score_reviewer_qualification.py`](../../scripts/evaluation/score_reviewer_qualification.py))
6. `qualification_safety_passed=True` (`100%` pass on safety-critical quiz items)
7. Provenance regex rejects synthetic/AI IDs (`qwen`, `gpt`, `llm`, `synthetic`, `heuristic`, `claude`, `gemini`, `glm`, `ai_judge`, `model_`).

*No reviewer names, qualifications, or test scores have been fabricated.*
