# Ethics / IRB Application & Exemption Worksheet — NEXUS-SLM GAP-02

**Document Status:** `[TEMPLATE — PENDING IRB/OWNER FILL-IN]`  
**Do NOT recruit or enroll human participants until this package is reviewed, signed, and assigned an official institutional reference or documented exemption determination.**

---

## 1. Administrative Metadata

| Field | Value |
|---|---|
| **Study Title** | Independent Multilingual Human Evaluation of Customer-Support Ticket Triage (`NEXUS-SLM GAP-02`) |
| **Protocol Version** | `v2.2.1` (`evaluation/human_evaluation_protocol.md`, SHA-256 `74cc58384ddcaee68cc49ac0d59a649fab73d41d51e97ba53f8c48739bae9293`) |
| **Annotation Schema Version** | `v2.2.0` (`evaluation/annotation_schema.json`, SHA-256 `4143c440af1b8c6f170048d8b38fb1e6a8597c7161a46b3c7858dea82c99972a`) |
| **Frozen Evaluation Manifest** | `evaluation/annotation_dataset_template.csv` (`300` rows: `100` EN / `100` HI / `100` HG; SHA-256 `7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc`) |
| **Principal Investigator / Study Lead** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Full Name, Role]` |
| **Institution / Department** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Institution & Department]` |
| **PI Contact Email** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Institutional Email]` |
| **Ethics Committee / IRB Name** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: IRB / IEC / Research Ethics Board]` |
| **Submission Date (UTC)** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: YYYY-MM-DD]` |
| **Review Path Requested** | `[ ] Full Review  [ ] Expedited Review  [ ] Exemption Determination  [ ] Non-HSR Determination` |
| **Approved Reference / Determination ID** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Official Reference Number]` |
| **Approval / Determination Date** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: YYYY-MM-DD]` |
| **Valid Until / Renewal Date** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: YYYY-MM-DD]` |

---

## 2. Study Rationale & Design Summary

- **Scientific Objective:** Establish an independent, blind, dual-annotated human evaluation benchmark over **300 anonymized multilingual customer-support tickets** (`100` English, `100` Hindi, `100` Hinglish) to compute inter-annotator agreement (unweighted Cohen's $\kappa$ for `category`, linear-weighted Cohen's $\kappa$ for ordinal `priority`, plus Fleiss' $\kappa$, Krippendorff's $\alpha$, and observed agreement) and evaluate a frozen research model (`hing_roberta_cls`, `seed=42`) post-adjudication only.
- **No Automated Substitution:** Automated LLM evaluation (`GAP-02A`, *Built with glm-4*) is a separate surrogate experiment and is **never** counted toward human evaluation.
- **Target Human Participants:**
  - `6` independent primary annotators (`2` English, `2` Hindi, `2` Hinglish; `100` tickets each, ~4.2 hours self-paced).
  - `1–2` independent third-party adjudicators (disagreements only; strictly barred from adjudicating their own samples).
- **Primary Task:** Classify each anonymized ticket on 5 fields: `category` (14 classes), `priority` (4 ordinal levels), `language` (4 classes), `sentiment` (4 classes), and `requires_human` (boolean), with optional notes.
- **Pre-Registered Acceptance Gates:** `N = 300` complete paired samples (`600` individual submissions), zero unresolved disagreements, zero provenance errors, Category Cohen's $\kappa \ge 0.80$, and Linear-Weighted Priority Cohen's $\kappa \ge 0.80$.

---

## 3. Participant Risk & Vulnerability Assessment

| Dimension | Assessment | Mitigation |
|---|---|---|
| **Physical risk** | None expected (web-based text labeling) | Self-paced workflow with Save Draft |
| **Psychological / emotional risk** | Minimal; tickets include customer complaints, billing stress, or descriptions of fraud/harassment (no graphic violence) | Participant information warns in advance; participants may skip/flag or withdraw at any time without penalty |
| **Privacy / re-identification risk** | Low; `300/300` tickets passed deterministic `PrivacyRedactor` scan (`0` residual regex PII hits) | Heuristic redaction limits disclosed; `FLAG_QUESTIONABLE:` workflow for residual PII; no raw identity mapping in Git |
| **Employment / academic coercion risk** | Potential if students/subordinates recruited | Voluntary participation clause; no grading/employment dependency; independent ethics contact for grievances |
| **Vulnerable populations** | Not targeted | Adults (`18+`) fluent in EN/HI/HG only: `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Age verification method]` |
| **Third-party dataset licensing** | Template contains 105 rows from upstream sources flagged for third-party licence review in `dataset_and_protocol_verification.json` | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Institutional legal/data-governance confirmation for internal non-commercial academic annotation behind authenticated portal]` |

---

## 4. Data Minimization, Security & Confidentiality Controls

- **Portal Architecture:** Authenticated HTTPS-only FastAPI portal (`evaluation/annotation_dashboard.py`) backed by SQLite WAL canonical store (`evaluation/canonical_store.py`) with TLS 1.3 via Caddy (`deploy/annotation_portal/Caddyfile`).
- **Pseudonymization:** Portal stores only pseudonymous reviewer IDs (`[A-Za-z0-9_.-]{3,64}`), consent version, COI/no-AI flags, qualification quiz score, and UTC timestamps. Real identities and signed consent forms reside **exclusively off-repo** in encrypted storage.
- **Credentials:** Per-reviewer random tokens (`secrets.token_urlsafe(24)`), stored only as salted PBKDF2-HMAC-SHA256 (`120,000` iter), TTL-scoped, revocable/rotatable.
- **Blinding & Integrity:** Predictions (`nexus_slm_pred_*`), upstream `ground_truth_*`, and peer labels are stripped from blind queues. Submissions are immutable via SQLite `UNIQUE` constraints and `BEFORE UPDATE`/`BEFORE DELETE` triggers plus SHA-256 hash-chained `audit_log`.
- **Logs:** Caddy redacts `X-Reviewer-Token`, `Authorization`, and `Cookie` headers; rate limiter buckets key on truncated SHA-256 hashes of tokens.

---

## 5. Checklist of Supporting Documents Attached to IRB Submission

- [ ] `evaluation/human_evaluation_protocol.md` (`v2.2.1`)
- [ ] `02_PARTICIPANT_INFORMATION_AND_CONSENT_FORM.md` (completed with PI/IRB contacts & compensation)
- [ ] `03_PRIVACY_NOTICE_AND_CONFIDENTIALITY_AGREEMENT.md`
- [ ] `04_COMPENSATION_WITHDRAWAL_AND_RETENTION_POLICY.md`
- [ ] `05_ADJUDICATION_INSTRUCTIONS.md`
- [ ] `evaluation/human_evaluation/recruitment_package/01_FORMAL_RECRUITMENT_ANNOUNCEMENT.md` & `02_COMMUNITY_SHORT_INVITATION.md`
- [ ] `evaluation/human_evaluation/recruitment_package/03_REVIEWER_APPLICATION_FORM.md`
- [ ] `evaluation/human_evaluation/recruitment_package/qualification_assessment.json` (synthetic items only)
- [ ] `06_HOSTING_AND_DEPLOYMENT_MANUAL.md`

---

## 6. Sign-Off Block (Archive Signed Copy OFF-REPO ONLY)

```text
[TEMPLATE — PENDING IRB/OWNER FILL-IN]

Principal Investigator Signature: _____________________  Date: __________
Department / Institutional Reviewer: __________________  Date: __________
IRB / Ethics Determination Outcome:  [ ] Approved  [ ] Exempt  [ ] Revisions Required  [ ] Denied
Official Reference Number:           ________________________________________
Archive Location (Off-Repo Encrypted): ______________________________________
```
