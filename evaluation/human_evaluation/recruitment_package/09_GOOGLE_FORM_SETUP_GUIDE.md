# Manual Google Form Setup Guide (Reviewer Application & Qualification Intake)

> **Important Disclosure:** No authorized Google Forms API integration is connected in this environment. No external Google Form was created or published automatically. Use this guide to create the form manually once institutional ethics clearance is obtained.

---

## Step 1 — Create Form Settings

1. Go to Google Forms (using your institutional account with restricted access).
2. Title: `NEXUS-SLM GAP-02 — Independent Bilingual Evaluator Application`
3. Settings:
   - **Collect email addresses:** OFF in public export (or restrict to a private coordinator response sheet stored **outside** Git).
   - **Limit to 1 response:** ON (if using Google sign-in; disclose in privacy notice).
   - **Do NOT share response spreadsheet publicly.**

## Step 2 — Add Sections Matching `03_REVIEWER_APPLICATION_FORM.md`

1. **Section 1 — Pseudonymous Handle & Role**
   - Short answer (required): Preferred pseudonymous handle (`3-64` chars, `[A-Za-z0-9_.-]`, must NOT contain `qwen`, `smollm`, `gpt`, `llm`, `synthetic`, `heuristic`, `model_`, `claude`, `gemini`).
   - Multiple choice (required): Target role (`Primary Annotator`, `Independent Adjudicator`).
2. **Section 2 — Language Proficiency**
   - Multiple-choice grid (`English`, `Hindi Devanagari`, `Romanized Hinglish` × `Native`, `Professional`, `Conversational`, `None`).
   - Paragraph (optional): Relevant customer-support, fintech/e-commerce, linguistics, or NLP annotation experience.
3. **Section 3 — Independence & Ethics Consent**
   - Checkboxes (all required):
     - No prior involvement in NEXUS-SLM code, heuristics, or Dataset V5 labels.
     - Have not inspected `ground_truth_*` or `nexus_slm_pred_*`.
     - Voluntary participation & withdrawal understood.
     - Confidentiality & no-redistribution agreed.
     - No external LLMs (ChatGPT/Gemini/Claude), translation APIs, or automated tools agreed.
     - No peer coordination agreed.
4. **Section 4 — 10-Item Synthetic Qualification Quiz**
   - Copy the 10 synthetic prompts verbatim from `qualification_assessment.json` (zero held-out test rows).
   - For each item ask: `category` (14-class dropdown), `priority` (4-class dropdown), `requires_human` (`true` / `false`).

## Step 3 — Score Responses Locally (No PII in Git)

Export candidate quiz answers into a **local off-repo** JSON file keyed by `qual_01..qual_10` and run:

```bash
python scripts/evaluation/score_reviewer_qualification.py --responses-json /path/outside/repo/candidate_quiz.json
```

Accept **only** when `"passed": true` (`>= 8/10` category AND `3/3` safety items `qual_03`, `qual_06`, `qual_09`).
