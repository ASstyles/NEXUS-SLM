# Final Independent Human Evaluation Report — NEXUS-SLM

> **HONEST VALIDATION STATUS:**
> - **Technical & Governance Infrastructure:** **COMPLETE AND VERIFIED**
> - **External Human Validation Cohort (Human Eval V2):** **PENDING (`0 / 300` independently authored & dual-blind adjudicated scenarios collected)**
> - Per Section 3 Research Rules #1, #2, and #11, **zero human scenarios, annotators, or paired labels have been fabricated**, and the 184 development-exposed Human Eval V1 scenarios remain strictly excluded from blind final validation claims.

---

## 1. Executive Summary

Independent human evaluation is the binding evidence gate for real-world deployment claims. Prior repository state left Human Eval V2 as a 400-slot empty scaffold (`data/human_eval_v2/intake_collection_template.jsonl`) alongside 184 development-exposed Human Eval V1 items (`data/human_eval/annotation_template.jsonl`). In this transformation, we completed the end-to-end technical, cryptographic, statistical, API, and recruitment governance infrastructure required to collect, blind, adjudicate, verify, and seal an independent Human Eval V2 cohort of $\ge 300$ scenarios (`320` sealed evaluation targets + `80` dev calibration targets) once qualified external human reviewers are onboarded.

**Important Separation of Claims:**
1. **Human Eval V1 (`N = 184`)** is explicitly quarantined as **development-exposed** (`canon_human_development_heuristic`, 87.50% category accuracy) and MUST NEVER be reported as independent blind validation.
2. **Human Eval V2 (`N = 0 / 300` sealed)** remains honestly `PENDING` as verified by `.venv/Scripts/python.exe scripts/data/human_eval_v2_manager.py validate` (`experiments/artifacts/human_eval_v2_validation_status.json`). All blind validation performance claims on external humans are withheld pending genuine human collection.

---

## 2. Upgraded Governance & Technical Infrastructure

The Human Eval V2 architecture operates through three integrated modules:

1. **Governance Store & Agreement Engine ([nexus/human_eval_portal.py](file:///c:/Users/avira/Desktop/NEXUS-SLM/nexus/human_eval_portal.py))**
   - **Role-Based Access Control (`HumanEvalPortalStore`):** Distinct roles `study_admin`, `author`, `annotator_a`, `annotator_b`, and `adjudicator`, authenticated with per-user salted `PBKDF2-HMAC-SHA256` tokens (`120,000` iterations, constant-time `hmac.compare_digest` verification).
   - **Consent & Onboarding Gate:** Blocks reviewer registration unless `consent_acknowledged=True` and explicit `consent_version` (`v2.0.0`) are supplied.
   - **Blind Leakage & Author Separation Controls:**
     - `submit_authored_scenario` rejects any text matching exposed V1/V2/V3/V4/V5/Human Eval V1 corpora on exact, canonical normalized, template-skeleton, or `>= 0.85` SequenceMatcher near-duplicate checks, and refuses model predictions or hint fields.
     - `get_blind_packet_for_reviewer` deterministically shuffles items per reviewer via `HMAC-SHA256(reviewer_id, scenario_id)`, strips ground-truth hints, model predictions, and peer annotator labels, and automatically excludes any scenario authored by that reviewer.
     - `submit_blind_annotation` prevents duplicate submissions per slot and prevents the same reviewer identity from filling both Annotator A and Annotator B slots.
   - **Third-Party Adjudication Separation:** `get_adjudication_queue` and `submit_adjudication` require an independent `adjudicator` identity distinct from the author, Annotator A, and Annotator B, and mandate a `>= 10` character rubric rationale.
   - **Immutable Audit Chain:** Every onboarding, authoring, blind packet fetch, annotation submission, adjudication, and sealed export event appends a SHA-256 hash-chained log entry (`prev_entry_sha256 -> entry_sha256`) verifiable via `verify_audit_chain()`.
   - **Full IAA & Hard Sealing Gate (`Kappa >= 0.80`):** Computes unweighted Category Cohen's $\kappa$, Linear & Quadratic Weighted Priority $\kappa$, Language $\kappa$, Safety-Risk Tier $\kappa$, Escalation $\kappa$, 95% asymptotic CIs, full disagreement matrices, and adjudication rate, reported **separately** for `natural_distribution` vs `enriched_challenge` cohorts. `export_sealed` refuses (`RuntimeError` / HTTP 409) unless paired count $\ge 300$, pending adjudications $= 0$, Category $\kappa \ge 0.80$, Priority Linear $\kappa \ge 0.80$, and the audit chain validates cleanly.

2. **CLI Governance Manager ([scripts/data/human_eval_v2_manager.py](file:///c:/Users/avira/Desktop/NEXUS-SLM/scripts/data/human_eval_v2_manager.py))**
   - Backward-compatible `init-scaffold`, `prepare-blind-packets`, and upgraded `validate` (now reporting quadratic priority $\kappa$, 5-tier safety-risk $\kappa$, disagreement matrices, adjudication rate, and enforcing the $\kappa \ge 0.80$ readiness gate).
   - Added portal CLI subcommands: `onboard-reviewer`, `portal-status`, and `export-sealed`.

3. **Authenticated FastAPI Reviewer Portal ([api/reviewer_portal.py](file:///c:/Users/avira/Desktop/NEXUS-SLM/api/reviewer_portal.py), mounted on [api/main.py](file:///c:/Users/avira/Desktop/NEXUS-SLM/api/main.py))**
   - `GET /human-eval/v2/status` (public aggregate gate counts only; zero sealed texts exposed)
   - `POST /human-eval/v2/reviewers/onboard` (admin Bearer-protected)
   - `POST /human-eval/v2/scenarios` (`author` / `study_admin` role)
   - `GET /human-eval/v2/packet` (`annotator_a` / `annotator_b` role)
   - `POST /human-eval/v2/annotations` (`annotator_a` / `annotator_b` role)
   - `GET /human-eval/v2/adjudication/queue` & `POST /human-eval/v2/adjudication` (`adjudicator` role)
   - `GET /human-eval/v2/audit/verify` & `POST /human-eval/v2/seal` (admin Bearer-protected)
   - Dual-mounted under `/api/v1/human-eval/v2/*`.

---

## 3. Target Cohort Design & External Reviewer Kit

Per [data/human_eval_v2/allocation_plan_v2.json](file:///c:/Users/avira/Desktop/NEXUS-SLM/data/human_eval_v2/allocation_plan_v2.json) and `data/human_eval_v2/intake_collection_template.jsonl`:

| Partition / Stratum | Planned Target | Current Collected | Status |
|---|---:|---:|---|
| Total Intake Slots | 400 | 0 authored | `PENDING` |
| Sealed Final Evaluation Target | 320 (min 300) | 0 paired / 0 sealed | `PENDING` |
| Dev Calibration Reserved | 80 | 0 paired | `PENDING` |
| Language Allocation (Sealed Target) | EN 100, HI 80, HG 90, Mixed 50 | 0 | `PENDING` |
| Category Allocation (14 Classes) | 22-23 per category | 0 | `PENDING` |
| Priority Allocation (4 Classes) | Low 68, Med 99, High 88, Crit 65 | 0 | `PENDING` |
| Paired Blind Inter-Annotator Agreement | Category $\kappa \ge 0.80$, Priority Linear $\kappa \ge 0.80$ | `N=0` (`INSUFFICIENT_DATA`) | `PENDING` |

**Complete External Participant Kit Created (`docs/human_eval/`):**
- [INVITATION_KIT.md](file:///c:/Users/avira/Desktop/NEXUS-SLM/docs/human_eval/INVITATION_KIT.md) — Role definitions, conflict-of-interest barriers, language proficiency criteria, and compensation/conflict disclosures.
- [CONSENT_FORM.md](file:///c:/Users/avira/Desktop/NEXUS-SLM/docs/human_eval/CONSENT_FORM.md) — Privacy/de-identification rules, voluntary participation, withdrawal rights, and PII prohibition.
- [REVIEWER_INSTRUCTIONS.md](file:///c:/Users/avira/Desktop/NEXUS-SLM/docs/human_eval/REVIEWER_INSTRUCTIONS.md) — Operational rubric definitions covering all 14 categories, 4 priorities, language/script tags, 5-tier safety risk taxonomy, and escalation boundaries without model exposure.
- [ADJUDICATOR_GUIDE.md](file:///c:/Users/avira/Desktop/NEXUS-SLM/docs/human_eval/ADJUDICATOR_GUIDE.md) — Conflict resolution rules, rubric remediation protocol if pilot $\kappa < 0.80$ (revise ONLY on dev partition before fresh final annotation), and sealing sign-off criteria.

---

## 4. Automated Verification of Evaluation Infrastructure

End-to-end verification tests ([tests/test_human_eval_v2.py](file:///c:/Users/avira/Desktop/NEXUS-SLM/tests/test_human_eval_v2.py) and [tests/test_human_eval_v2_portal.py](file:///c:/Users/avira/Desktop/NEXUS-SLM/tests/test_human_eval_v2_portal.py)) confirm:
1. Repository scaffold strictly reports `status == "PENDING"`, `authored_scenarios == 0`, `paired_blind_annotations == 0`, `sealed_final_eval_ready == 0`.
2. Conflict-of-interest, duplicate authoring, duplicate annotation, un-adjudicated exports, low-Kappa exports, and tampered audit logs are deterministically blocked.
3. FastAPI portal enforces admin Bearer authentication on onboarding/audit/sealing and strict role separation across `X-Reviewer-Token` users.

## 5. Required Actions to Reach `COMPLETE_SEALED`

1. Recruit independent bilingual/multilingual scenario authors (distinct from annotators/adjudicators) covering English, Devanagari Hindi, Romanized Hinglish, and mixed-script support writing.
2. Execute a small development-partition calibration pilot (`<= 80` slots from `dev_calibration_reserved`), compute pilot IAA $\kappa$, and refine rubric guidance *before* freezing Rubric V2.0.0 for final collection (never tuning rubric after inspecting model test scores).
3. Collect $\ge 300$ independent scenarios in `sealed_final_eval`, obtain two independent blind annotations per scenario, adjudicate all disagreements via third-party adjudicators, verify $\kappa \ge 0.80$, and run `python scripts/data/human_eval_v2_manager.py export-sealed`.
