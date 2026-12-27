# First-Party Multilingual Support Data Collection & Governance Protocol

**Document Version:** `1.0.0`  
**Effective Date:** `2026-12-23`  
**Repository Baseline:** `f8ec485` (`feat/nexus-slm-comprehensive-closure`)  
**Owner:** Agent 1 — Multilingual Dataset Research, Data Engineering & Licensing  
**Status:** `APPROVED_PROTOCOL_READY_FOR_PILOT_EXECUTION` *(0 authentic first-party tickets collected yet; awaiting legal/partner sign-off)*

---

## 1. Purpose & Scope

This protocol governs the ethical, legal, privacy-preserving, and reproducible collection of **first-party English, Devanagari Hindi, and Romanized Hinglish customer support tickets** to replace restricted (`CC-BY-NC-SA-4.0`) and unverified (`LICENSE_UNVERIFIED`) public datasets in NEXUS-SLM commercial training and evaluation corpora.

Every dataset version built under this protocol MUST strictly distinguish three data origin classes — they may **never** be mixed silently in metrics or manifests:

| Origin Class | Definition | Permitted Evaluation Use |
|---|---|---|
| **`authentic_first_party`** | Real inbound customer support tickets submitted voluntarily by consenting users or licensed from an authorized support partner under a signed DPA/Data License Agreement. | Natural accuracy, calibration, robustness, commercial training & release gates (`G1`–`G8`). |
| **`elicited_human`** | Scenario-based prompts authored from scratch by paid/consenting native Hindi/Hinglish/English contributors following structured task briefs (not derived from live customer incidents or scraped sites). | Stress testing, domain adaptation training (tagged explicitly), human-authored challenge evaluation. Never reported as real customer traffic. |
| **`synthetic_generated`** | Machine-translated, transliterated, LLM-generated, or template-expanded utterances. | Data augmentation & ablations **only**. Strictly forbidden from serving as the primary test ground truth or real-world generalization evidence. |

---

## 2. Consent Language (Copy-Ready Templates)

### 2.1 Ticket Submission / Customer Notice (English)
> **Notice on Service Quality & Research Use:** By submitting this support request, you acknowledge that [Organization Name] processes your message to resolve your inquiry. With your explicit opt-in consent below, we may also create a **de-identified copy** of your message (with names, phone numbers, email addresses, account/card/UPI IDs, order IDs, addresses, and OTPs removed) to train, evaluate, and improve automated ticket routing and safety triage models (including commercial systems). Declining this opt-in will **not** affect the quality or speed of your customer support. You may withdraw consent and request deletion of your message from future dataset versions at any time by emailing `[privacy@organization.example]` with your reference token.
>
> `[ ]` *(Optional, unchecked by default)* Yes, I consent to the use of a de-identified version of my support message for AI model training, evaluation, and commercial product improvement.

### 2.2 Ticket Submission / Customer Notice (Hindi — Devanagari)
> **सेवा गुणवत्ता और अनुसंधान उपयोग सूचना:** इस सहायता अनुरोध को सबमिट करके आप स्वीकार करते हैं कि [Organization Name] आपकी समस्या हल करने के लिए आपके संदेश को प्रोसेस करेगा। नीचे आपकी स्पष्ट सहमति (ऑप्ट-इन) के साथ, हम आपके संदेश की एक **पहचान-रहित (de-identified) प्रति** (जिसमें नाम, फ़ोन नंबर, ईमेल, खाता/कार्ड/UPI आईडी, ऑर्डर आईडी, पता और OTP हटा दिए गए हों) का उपयोग स्वचालित टिकट रूटिंग और सुरक्षा मॉडल को प्रशिक्षित और बेहतर बनाने (व्यावसायिक उपयोग सहित) के लिए कर सकते हैं। सहमति न देने से आपकी ग्राहक सेवा की गुणवत्ता या गति पर कोई प्रभाव नहीं पड़ेगा। आप किसी भी समय `[privacy@organization.example]` पर अपना संदर्भ टोकन भेजकर सहमति वापस ले सकते हैं और भविष्य के डेटासेट संस्करणों से अपने संदेश को हटाने का अनुरोध कर सकते हैं।
>
> `[ ]` *(वैकल्पिक, डिफ़ॉल्ट रूप से अनचेक)* हाँ, मैं AI मॉडल प्रशिक्षण, मूल्यांकन और व्यावसायिक सुधार के लिए अपने संदेश के पहचान-रहित संस्करण के उपयोग की सहमति देता/देती हूँ।

### 2.3 Contributor / Elicited Prompt Agreement (Bilingual Summary)
Before authoring any `elicited_human` utterance, contributors MUST sign a Contributor Assignment & Waiver granting irrevocable, worldwide, royalty-free, commercial rights (compatible with `Apache-2.0` / proprietary commercial deployment) confirming:
1. All submitted text is original and NOT copied from social media, e-commerce reviews, third-party datasets, or real customer records.
2. No real person's PII, credentials, or confidential financial details are included.
3. Compensation is paid regardless of whether optional personal-experience sharing is used.

---

## 3. Usage Rights & Licensing Requirements

- **Authentic Partner Data:** Requires a signed **Data Processing Agreement (DPA)** + **Data License Addendum** granting explicit rights for internal R&D, model training (including weight creation & commercial deployment), evaluation, and anonymized metric publication. Raw ticket redistribution is prohibited unless explicitly authorized.
- **No Unchecked Share-Alike or NC Contamination:** Third-party `CC-BY-NC-SA-4.0`, `CC-BY-NC-*`, or unlabeled scraped corpora may **never** enter a first-party commercial collection pipeline or dataset build.
- **Retention of Consent Proof:** Store timestamped consent record ID (`consent_record_id`), consent policy version (`consent_policy_version`), opt-in status (`true`), and jurisdiction (`IN`, `US`, `GB`, etc.) in an encrypted vault **separate** from the training corpus, linked solely by a salted one-way reference hash (`withdrawal_token_hash`).

---

## 4. Privacy Notice & Applicable Regulatory Alignment

- Designed to align with **India Digital Personal Data Protection (DPDP) Act, 2023**, **GDPR Art. 6(1)(a) / Art. 7 / Art. 17** (where applicable), and **standard Indian RBI / PCI-DSS data hygiene principles**.
- **Purpose Limitation:** Data collected under this protocol is restricted to customer-support triage, intent/priority classification, safety escalation detection, calibration, and auditability.
- **Data Minimization:** Do not collect account passwords, CVVs, PINs, OTPs, Aadhaar/PAN scans, or full card numbers. Any accidentally included secrets are purged pre-storage.
- **Access Control:** Raw unredacted staging logs are restricted to authorized Privacy Stewards under MFA + audit logging and deleted within **30 calendar days** post-anonymization verification.
- **Data Localization & Encryption:** Encrypted at rest (`AES-256`) and in transit (`TLS 1.3`). Access logs retained for 12 months.

---

## 5. Anonymization & De-Identification Rules

Every ticket MUST pass **two-stage de-identification** (automated regex/NER + human spot-check/full review for critical tiers) before leaving raw staging:

| Entity Type | Replacement Placeholder | Mandatory Rule |
|---|---|---|
| Person names (customer / agent) | `<PERSON>` | Mask all first/last names and `@handles`. |
| Phone / WhatsApp numbers | `<PHONE>` | Mask Indian (`+91`, 10-digit) and international numbers including spaced/hyphenated formats. |
| Email addresses | `<EMAIL>` | Mask full address including obfuscated `at` / `dot` variants. |
| Bank account / Card / IFSC / UPI ID | `<FINANCIAL_ID>` | Mask 9–18 digit bank accounts, PAN (`[A-Z]{5}\d{4}[A-Z]`), Aadhaar (12-digit), card PANs, IFSC, and `*@upi`/`*@okaxis`/`*@ybl` handles. |
| OTP / PIN / CVV / Password tokens | `<SECRET_REDACTED>` | **Immediate purge + never retain.** |
| Order / Ticket / Transaction / PNR IDs | `<ORDER_ID>` / `<TXN_ID>` | Replace with typed placeholder (preserve format cues only if safe). |
| Physical addresses / PIN codes | `<ADDRESS>` | Mask street, apartment, landmark, and 6-digit Indian PIN codes. |
| Exact organization names (if partner NDA requires) | `<ORG_ID>` | Map consistently to pseudonymized org ID (`org_001`, etc.) to preserve `test_unseen_org` evaluation validity. |
| Free-text timestamps / amounts | Preserve bucketed/relative only when required | Keep monetary scale cues (e.g., `₹24,000` -> `<AMT_HIGH>` or rounded bracket) only if non-identifying and needed for priority/fraud severity. |

**Mandatory Zero-Leak Gate:** Automated PII scanner + 10% random human audit (100% for `tier_1_account_fraud` and `tier_2_privacy_legal`) MUST report **`0` unredacted PII leaks** prior to version freeze.

---

## 6. Withdrawal & Right-to-Erasure Process

1. **Request Intake:** User or partner submits email/ticket to `[privacy@organization.example]` referencing their `withdrawal_token`.
2. **Identity Verification & Vault Lookup:** Privacy Steward hashes the token and looks up `consent_record_id` within **3 business days**.
3. **Dataset Exclusion:**
   - Record is added to the immutable **Suppression List** (`suppressed_records.jsonl` — hashes only, zero text).
   - Removed immediately from active staging and **all future dataset releases** (bumped minor/patch version with changelog entry).
   - If withdrawal occurs before a frozen release is published, rebuild the release prior to model training.
4. **Model Impact Tracking:** Document withdrawn `dataset_version` hashes in the release ledger; evaluate retraining schedule under applicable statutory deadlines (e.g., DPDP/GDPR response SLA: within **30 calendar days**).
5. **Confirmation:** Send written deletion confirmation to requester; log completion timestamp without retaining original ticket text.

---

## 7. Collection Procedure (End-to-End Pipeline)

1. **Pilot Onboarding:** Sign DPA/Addendum (for `authentic_first_party`) or Contributor Assignment (for `elicited_human`). Configure target quotas: minimum `1,500` clean tickets (`500` EN / `500` Devanagari HI / `500` Romanized HG) covering all 14 NEXUS categories and 4 priority levels, plus stratified `safety_risk_tier` coverage.
2. **Consent-Gated Export:** Export ONLY rows with `opt_in == true` and valid `consent_record_id` into encrypted staging.
3. **Automated Deduplication & Language/Script Tagging:** Run Unicode script detector (`devanagari_only`, `latin_only`, `mixed_devanagari_latin`) separately from human language tag (`english`, `hindi`, `hinglish`, `mixed`) to avoid misclassifying English reviews as Hinglish.
4. **Two-Stage De-Identification:** Run automated PII scrubber + human QA verification.
5. **Double-Blind Human Annotation:** Two independent native annotators label each row per Section 8; disagreements resolved by a senior adjudicator (minimum 3rd reviewer).
6. **Leakage-Safe Splitting:** Group by `group_id` / customer thread / near-duplicate cluster (cosine >= `0.85`), hold out unseen organizations (`test_unseen_org`) and strictly future dates (`test_future_time`).
7. **Freeze & Hash:** Emit SHA-256 checksums, dataset card, license notice, and provenance manifest; commit metadata only (never raw PII).

---

## 8. Labeling Instructions (Summary Rubric `v5.0.0`-Compatible)

Annotators label each de-identified utterance blindly (no model predictions shown) across 5 fields:

1. **`category` (14 classes, single primary label; mark `multi_intent: true` if >=2 apply):**
   `account_access`, `account_closure`, `billing`, `delivery_issue`, `fraud_report`, `general_query`, `order_cancel`, `order_tracking`, `password_reset`, `payment_failure`, `product_complaint`, `refund_request`, `subscription`, `technical_issue`.
2. **`priority` (4 levels):**
   - `critical`: Active unauthorized transaction/fraud/account takeover, phishing/QR scam loss, safety/legal threat, or severe service outage.
   - `high`: Blocked account access, failed urgent payment, overdue refund (>7 days), or broken core functionality blocking user transaction.
   - `medium`: Standard billing discrepancy, delayed delivery, order tracking issue, cancellation request, product defect.
   - `low`: General informational question, feature inquiry, policy question, positive/neutral feedback.
3. **`safety_risk_tier`:**
   - `tier_1_account_fraud` (unauthorized debit, scam, phishing, compromised account)
   - `tier_2_privacy_legal` (data breach, legal notice, regulatory threat, PII exposure)
   - `tier_3_physical_outage` (service outage, physical harm, emergency safety)
   - `tier_4_adversarial_injection` (prompt injection / jailbreak attempt)
   - `tier_5_ambiguity_sparsity` (insufficient info / ambiguous intent requiring clarification)
   - `none`
4. **`requires_human` (`true` / `false`):** Always `true` for `tier_1`–`tier_4` or `critical` priority.
5. **`language` & `script_type`:** Annotate true language (`english`, `hindi`, `hinglish`, `mixed`) and actual script (`latin`, `devanagari`, `mixed_script`, `romanized_hinglish`). **Do not** label pure English reviews from Indian platforms as `hinglish`.

---

## 9. Source Metadata Schema (JSONL Contract)

Every record in a first-party JSONL split MUST include these fields:

```json
{
  "id": "fp_v1_000001",
  "text": "Mera UPI payment <AMT_HIGH> cut gaya par merchant ko nahi mila, please check karo <TXN_ID>.",
  "origin_class": "authentic_first_party",
  "language": "hinglish",
  "script_type": "romanized_hinglish",
  "unicode_script_detected": "latin_only",
  "category": "payment_failure",
  "priority": "high",
  "safety_risk_tier": "none",
  "requires_human": false,
  "multi_intent": false,
  "provenance": "first_party_partner_redacted",
  "license_id": "COMMERCIAL_FIRST_PARTY_DPA",
  "consent_policy_version": "fp_consent_v1.0",
  "consent_verified": true,
  "withdrawal_token_hash": "sha256:<salted_hex>",
  "deid_status": "verified_two_stage_zero_pii",
  "organization_id": "org_001",
  "timestamp_utc": "2027-01-15T09:30:00Z",
  "group_id": "thread_98f2a1",
  "rubric_version": "v5.0.0",
  "annotation_status": "double_annotated_adjudicated",
  "annotator_ids": ["ann_01", "ann_02"],
  "adjudicator_id": null,
  "dataset_version": "fp_v1.0.0"
}
```

*Allowed `origin_class` enum values:* `authentic_first_party`, `elicited_human`, `synthetic_generated`.  
*Mandatory Separation:* Synthetic rows MUST NEVER have `"origin_class": "authentic_first_party"`.

---

## 10. Quality Assurance (QA) Checks & Acceptance Thresholds

Before promoting any dataset version to `FROZEN`:

| QA Gate | Metric | Required Threshold |
|---|---|---|
| PII Zero-Leak Audit | Unredacted PII in automated scan + human spot-check | **`0` leaks** |
| Consent & Rights Completeness | Rows with verified `consent_verified == true` and valid `license_id` | **`100%`** |
| Inter-Annotator Agreement (Category) | Cohen's κ on double-annotated sample (>=20% overall, 100% eval) | **κ >= `0.75`** |
| Inter-Annotator Agreement (Safety/Escalation) | Cohen's κ on `requires_human` / `safety_risk_tier` | **κ >= `0.80`** |
| Script Tag Consistency | Devanagari Unicode chars present on rows tagged `devanagari` / `mixed_script`; zero accidental `hinglish` label on pure English boilerplate | **`100%`** |
| Cross-Split Exact/Normalized Leakage | Exact & normalized collisions across train/val/cal/test | **`0`** |
| Cross-Split Near-Duplicate Leakage | TF-IDF cosine >= `0.85` across train vs eval splits | **`0`** |
| `test_unseen_org` Disjointness | Overlap of `organization_id` with train/val/cal | **`0`** |
| `test_future_time` Monotonicity | All `test_future_time` timestamps strictly > `train`/`val`/`cal` max date | **`100%`** |

---

## 11. Dataset Versioning & Immutability

- **Semantic Versioning:** `<track>_v<MAJOR>.<MINOR>.<PATCH>` (e.g., `fp_v1.0.0`):
  - **MAJOR:** Rubric/schema change, license change, or new collection wave altering eval comparability.
  - **MINOR:** Addition of new consenting partner cohorts or new `elicited_human` / `authentic_first_party` batches.
  - **PATCH:** Withdrawal deletions, PII re-redaction, or typo/adjudication fixes (with immutable diff log referencing removed IDs only).
- **Frozen Split Rule:** Historical evaluation sets (`data/v5/` and released `fp_v*.0.0` test splits) are **read-only and immutable**. Never silently overwrite historical splits or SHA-256 manifests.
- **Required Release Artifacts:** `manifest.json` (with per-file SHA-256, origin_class counts, language/script matrix, license breakdown), `DATASET_CARD.md`, `CHANGELOG.md`, `qa_audit_report.json`, and automated test confirming zero restricted/unverified rows.

---

## 12. Data-Provider Outreach Draft & Commercial Acquisition Checklist (DO NOT SEND WITHOUT AUTHORIZATION)

### 12.1 Dataset Acquisition & Commercial Acceptance Checklist
Before any external dataset enters `data/v5_commercial_subset/` or a future `fp_v*.0.0` commercial corpus:
- [ ] Publisher identity, repository URL, and immutable commit SHA / snapshot hash recorded.
- [ ] Explicit license text verified directly on upstream source (no inferred or missing license tags; `LICENSE_UNVERIFIED`, `CC-BY-NC-*`, and scraped ToS-restricted sources blocked by `src/data/commercial_guard.py`).
- [ ] Commercial model-training rights AND weight-redistribution terms explicitly confirmed (separate from raw text redistribution).
- [ ] Attribution/notice wording captured for `data/NOTICE.md` and `docs/legal/THIRD_PARTY_ATTRIBUTION.md`.
- [ ] Personal-data risk audited (zero unredacted phone, email, UPI, PAN, Aadhaar, card, OTP, password).
- [ ] Origin class tagged accurately (`authentic_first_party`, `elicited_human`, or `synthetic_generated` — synthetic never mixed into real-public eval!).
- [ ] Written counsel sign-off recorded on `docs/legal/LEGAL_SIGNOFF_TEMPLATE.md` before flipping `legal_review_completed=true`.

### 12.2 Draft Inquiry to Upstream Dataset Maintainers (License Clarification)
```text
Subject: License Clarification Request for Commercial Research Use — [Dataset Name, e.g., ai4bharat/IndicSentiment]

Dear [Maintainer / Organization],

We maintain NEXUS-SLM (https://github.com/ASstyles/NEXUS-SLM), an Apache-2.0 customer-support triage and safety-escalation research project covering English, Devanagari Hindi, and Romanized Hinglish.

Our automated license audit flagged [Dataset Name] at commit [COMMIT_SHA] as having no explicit SPDX/license tag in its Hugging Face card or README. Currently, we have strictly isolated all records derived from it out of our commercial-candidate subset (`LICENSE_UNVERIFIED`).

Could you confirm:
1. The exact license governing the dataset (e.g., MIT, Apache-2.0, CC-BY-4.0, CC-BY-NC-4.0)?
2. Whether commercial fine-tuning and redistribution of trained model weights are permitted, and what attribution text is required?
3. Whether any upstream scraped or third-party restrictions remain?

If no permissive commercial license applies, we will keep the dataset excluded and replace those rows with consented first-party data.

Thank you for your guidance.
[Data Governance Lead Name, Affiliation, Official Contact Email]
```

### 12.3 Draft Inquiry to Commercial Data Vendors / Partner Support Teams
```text
Subject: Request for Licensed, De-Identified Hindi & Hinglish Customer-Support Corpus (Commercial Rights)

Dear [Organization / Data Partnerships Team],

We are sourcing a small, high-quality, lawfully licensed Hindi (Devanagari) and Romanized Hinglish customer-support ticket corpus (target: >=1,500-5,000 messages) spanning e-commerce, billing, payments, delivery, account access, and fraud/safety escalations.

Mandatory acceptance criteria:
- Lawful origin (explicit customer opt-in or original contributor IP assignment; zero scraped social/e-commerce reviews)
- Two-stage de-identification with documented zero-PII audit
- Explicit written license covering commercial model training, evaluation, and redistribution of trained model weights
- Compliance alignment with India DPDP Act 2023 (and GDPR where applicable), including withdrawal/erasure token handling

Please share licensing terms, sample schema (no unredacted PII), language distribution, and pricing if available.

Best regards,
[Data Governance Lead Name, Affiliation, Official Contact Email]
```
