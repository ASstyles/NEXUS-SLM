#!/usr/bin/env python3
"""Governed multilingual Hindi/Hinglish candidate data source registry & acquisition gate.

Never auto-accepts a dataset solely because it is publicly accessible. Enforces:
  - explicit publisher, URL, license_id, license_evidence, collection_date
  - language composition, domain match, commercial permission status
  - PII risk, consent/authorization requirements
  - whether model training & redistribution are permitted
  - strict rejection of synthetic-as-real and unverified-license sources
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "evidence" / "data_quality" / "multilingual_candidate_sources.json"

REQUIRED_FIELDS = (
    "source_id",
    "publisher",
    "dataset_url",
    "license_id",
    "license_evidence",
    "collection_date",
    "language_composition",
    "domain",
    "commercial_permission_status",
    "personal_data_risk",
    "consent_or_authorization_requirements",
    "model_training_permitted",
    "redistribution_permitted",
    "real_customer_support",
    "acceptance_decision",
    "decision_rationale",
)

CANDIDATE_SOURCES: List[Dict[str, Any]] = [
    {
        "source_id": "polyai_banking77",
        "publisher": "PolyAI / Casanueva et al. (ACL 2020)",
        "dataset_url": "https://huggingface.co/datasets/PolyAI/banking77",
        "license_id": "CC-BY-4.0",
        "license_evidence": "Live HF API metadata checked 2026-12-26 (commit 1846984189f2bc0ac51c6fc3a600fa9e1714e0c6): cardData license=cc-by-4.0.",
        "collection_date": "2026-12-26",
        "language_composition": {"english": 1.0},
        "domain": "banking_customer_support_intents",
        "commercial_permission_status": "PERMISSIVE_WITH_ATTRIBUTION_PENDING_COUNSEL",
        "personal_data_risk": "LOW (crowdsourced anonymized banking queries)",
        "consent_or_authorization_requirements": "Attribution required under CC-BY-4.0; no customer PII.",
        "model_training_permitted": True,
        "redistribution_permitted": True,
        "real_customer_support": True,
        "acceptance_decision": "ACCEPTED_COMMERCIAL_SUBSET_EN_ONLY",
        "decision_rationale": "Included in data/v5_commercial_subset/ (1,173 rows); English only, does not solve HI/HG gap.",
    },
    {
        "source_id": "cfpb_customer_complaints",
        "publisher": "US Consumer Financial Protection Bureau (via hpe-ai/customer-complaints)",
        "dataset_url": "https://huggingface.co/datasets/hpe-ai/customer-complaints",
        "license_id": "Apache-2.0 / US-Public-Domain (17 U.S.C. § 105)",
        "license_evidence": "Live HF README checked 2026-12-26 (commit e5fec64e1f0688e47699b9cf8c26fe4ed350123a) declares apache-2.0; underlying source catalog.data.gov US gov public domain.",
        "collection_date": "2026-12-26",
        "language_composition": {"english": 1.0},
        "domain": "financial_consumer_complaints",
        "commercial_permission_status": "PERMISSIVE_PENDING_COUNSEL_WRAPPER_REVIEW",
        "personal_data_risk": "LOW (CFPB pre-redacts XXXX tokens; re-scrubbed by PrivacyRedactor)",
        "consent_or_authorization_requirements": "Prefer direct download from consumerfinance.gov in future rebuilds to avoid wrapper ambiguity.",
        "model_training_permitted": True,
        "redistribution_permitted": True,
        "real_customer_support": True,
        "acceptance_decision": "ACCEPTED_COMMERCIAL_SUBSET_EN_ONLY",
        "decision_rationale": "Included in data/v5_commercial_subset/ (683 rows); English only.",
    },
    {
        "source_id": "mo_customer_support_tweets_945k",
        "publisher": "MohammadOthman (Kaggle Thought Vector Twitter Customer Support mirror)",
        "dataset_url": "https://huggingface.co/datasets/MohammadOthman/mo-customer-support-tweets-945k",
        "license_id": "CC-BY-NC-SA-4.0",
        "license_evidence": "Live HF API metadata checked 2026-12-26 (commit edd299bba12cb076030822ea97b4329d6041f218): license=cc-by-nc-sa-4.0.",
        "collection_date": "2026-12-26",
        "language_composition": {"english": 0.89, "indic_hi_hinglish_mixed": 0.11},
        "domain": "twitter_customer_support",
        "commercial_permission_status": "PROHIBITED_NON_COMMERCIAL_SHAREALIKE",
        "personal_data_risk": "MEDIUM (public tweets; user handles/order IDs redacted)",
        "consent_or_authorization_requirements": "Commercial use prohibited without separate license from original rights holders.",
        "model_training_permitted": False,
        "redistribution_permitted": False,
        "real_customer_support": True,
        "acceptance_decision": "RESEARCH_ONLY_BLOCKED_COMMERCIAL",
        "decision_rationale": "Retained strictly in research-only data/v5/ (1,476 rows); excluded from data/v5_commercial_subset/.",
    },
    {
        "source_id": "ai4bharat_indicsentiment",
        "publisher": "AI4Bharat",
        "dataset_url": "https://huggingface.co/datasets/ai4bharat/IndicSentiment",
        "license_id": "LICENSE_UNVERIFIED",
        "license_evidence": "Live HF check 2026-12-26 (commit dc8f3f66886531c6897fedffca1e938a68fc5013): no license declared in cardData/README; GitHub AI4Bharat/IndicSentiment returned 404.",
        "collection_date": "2026-12-26",
        "language_composition": {"hindi_devanagari": 1.0},
        "domain": "product_reviews_sentiment",
        "commercial_permission_status": "BLOCKED_UNVERIFIED_LICENSE",
        "personal_data_risk": "LOW-MEDIUM (translated/reviewed product feedback)",
        "consent_or_authorization_requirements": "Requires written upstream license confirmation before commercial use.",
        "model_training_permitted": False,
        "redistribution_permitted": False,
        "real_customer_support": False,
        "acceptance_decision": "ISOLATED_BLOCKED_COMMERCIAL",
        "decision_rationale": "47 rows excluded from commercial subset; also sentiment-review domain rather than true support tickets.",
    },
    {
        "source_id": "ml_hub_flipkart_reviews",
        "publisher": "ml-hub (Hugging Face community upload)",
        "dataset_url": "https://huggingface.co/datasets/ml-hub/flipkart-reviews",
        "license_id": "LICENSE_UNVERIFIED",
        "license_evidence": "Live HF check 2026-12-26 (commit 2b7bf77a94b39334fc2fffab7491a3c18ebbf903): no license declared in cardData/README.",
        "collection_date": "2026-12-26",
        "language_composition": {"english": 0.83, "hinglish": 0.17},
        "domain": "scraped_ecommerce_reviews",
        "commercial_permission_status": "BLOCKED_UNVERIFIED_LICENSE_AND_TOS_RISK",
        "personal_data_risk": "MEDIUM (scraped e-commerce user text)",
        "consent_or_authorization_requirements": "Replace with licensed first-party or permissive source.",
        "model_training_permitted": False,
        "redistribution_permitted": False,
        "real_customer_support": False,
        "acceptance_decision": "ISOLATED_BLOCKED_COMMERCIAL",
        "decision_rationale": "238 rows excluded from commercial subset; scraped ToS/copyright risk.",
    },
    {
        "source_id": "amazon_massive_hi_in",
        "publisher": "Amazon Science (FitzGerald et al., ACL 2022)",
        "dataset_url": "https://huggingface.co/datasets/AmazonScience/massive",
        "license_id": "CC-BY-4.0",
        "license_evidence": "Public HF card declares CC-BY-4.0 (re-verify commit SHA before any ingestion).",
        "collection_date": "2026-12-26",
        "language_composition": {"hindi_devanagari": 1.0},
        "domain": "smart_assistant_voice_intents",
        "commercial_permission_status": "PERMISSIVE_WITH_ATTRIBUTION_DOMAIN_MISMATCH",
        "personal_data_risk": "LOW (crowdsourced assistant commands)",
        "consent_or_authorization_requirements": "CC-BY-4.0 attribution; verify no customer PII.",
        "model_training_permitted": True,
        "redistribution_permitted": True,
        "real_customer_support": False,
        "acceptance_decision": "REJECTED_DOMAIN_MISMATCH",
        "decision_rationale": "Weak taxonomy crosswalk from smart-home/alarm/music commands to banking/e-commerce support triage.",
    },
    {
        "source_id": "humynlabs_hinglish_banking_audio",
        "publisher": "HumynLabs",
        "dataset_url": "https://huggingface.co/datasets/HumynLabs/banking-customersupport-hinglish-audio",
        "license_id": "CC-BY-4.0",
        "license_evidence": "Inspected 2026-12-26: recorded in commercial_rights_ledger.json as ~20 repeated ASR-transcribed rows.",
        "collection_date": "2026-12-26",
        "language_composition": {"hinglish": 1.0},
        "domain": "banking_customer_support_asr",
        "commercial_permission_status": "PERMISSIVE_WITH_ATTRIBUTION_INSUFFICIENT_QUALITY",
        "personal_data_risk": "HIGH (audio/voice transcripts require PII + consent audit)",
        "consent_or_authorization_requirements": "Confirm speaker consent & ASR quality before reuse.",
        "model_training_permitted": True,
        "redistribution_permitted": True,
        "real_customer_support": True,
        "acceptance_decision": "REJECTED_INSUFFICIENT_VOLUME_AND_REPETITION",
        "decision_rationale": "Only ~20 repeated ASR-transcribed rows; unsuitable for 14-class triage training.",
    },
    {
        "source_id": "sachin099_hinglish_support_intents_india",
        "publisher": "Sachin-099 (Hugging Face community)",
        "dataset_url": "https://huggingface.co/datasets/Sachin-099/hinglish-support-intents-india",
        "license_id": "CC-BY-4.0",
        "license_evidence": "Inspected 2026-12-26 in commercial_rights_ledger.json: dataset card explicitly marks synthetic (3,000 generated messages).",
        "collection_date": "2026-12-26",
        "language_composition": {"hinglish": 1.0},
        "domain": "synthetic_customer_support",
        "commercial_permission_status": "SYNTHETIC_DEV_ONLY_CANDIDATE",
        "personal_data_risk": "LOW (no real customer messages)",
        "consent_or_authorization_requirements": "Must be labeled synthetic_generated; NEVER mix into real-public evaluation.",
        "model_training_permitted": True,
        "redistribution_permitted": True,
        "real_customer_support": False,
        "acceptance_decision": "REJECTED_AS_REAL_PUBLIC_SYNTHETIC_ONLY",
        "decision_rationale": "Explicitly synthetic; permitted only for clearly labeled development/augmentation ablations after counsel review.",
    },
    {
        "source_id": "hari5115_hinglish_retail_intent",
        "publisher": "Hari5115 (Hugging Face community)",
        "dataset_url": "https://huggingface.co/datasets/Hari5115/hinglish-retail-intent-dataset",
        "license_id": "MIT",
        "license_evidence": "Inspected 2026-12-26 in commercial_rights_ledger.json: Claude-converted synthetic from English seeds.",
        "collection_date": "2026-12-26",
        "language_composition": {"hinglish": 1.0},
        "domain": "synthetic_retail_support",
        "commercial_permission_status": "SYNTHETIC_DEV_ONLY_CANDIDATE",
        "personal_data_risk": "LOW (no real customer messages)",
        "consent_or_authorization_requirements": "Verify upstream English seed license & LLM output terms; label synthetic_generated.",
        "model_training_permitted": True,
        "redistribution_permitted": True,
        "real_customer_support": False,
        "acceptance_decision": "REJECTED_AS_REAL_PUBLIC_SYNTHETIC_ONLY",
        "decision_rationale": "Explicitly LLM-synthetic (10% spot-checked); must NOT count as real customer conversations.",
    },
    {
        "source_id": "ashish_soni08_hinglish_banking_safety_eval",
        "publisher": "ashish-soni08 (Hugging Face community)",
        "dataset_url": "https://huggingface.co/datasets/ashish-soni08/hinglish-banking-safety-eval",
        "license_id": "CC-BY-4.0",
        "license_evidence": "Inspected 2026-12-26 in commercial_rights_ledger.json: 270 hand-written EN/HI/HG banking safety prompts.",
        "collection_date": "2026-12-26",
        "language_composition": {"english": 0.33, "hindi_devanagari": 0.33, "hinglish": 0.34},
        "domain": "banking_safety_red_team_eval",
        "commercial_permission_status": "PERMISSIVE_SAFETY_EVAL_ONLY",
        "personal_data_risk": "LOW (authored prompts)",
        "consent_or_authorization_requirements": "CC-BY-4.0 attribution; keep strictly isolated as supplementary safety eval (never train).",
        "model_training_permitted": False,
        "redistribution_permitted": True,
        "real_customer_support": False,
        "acceptance_decision": "CANDIDATE_SUPPLEMENTARY_SAFETY_EVAL_ONLY",
        "decision_rationale": "Useful supplementary safety/over-refusal eval, NOT customer-support intent training data.",
    },
    {
        "source_id": "facebook_nllb200_mt_outputs",
        "publisher": "Meta AI (NLLB-200-distilled-600M)",
        "dataset_url": "https://huggingface.co/facebook/nllb-200-distilled-600M",
        "license_id": "CC-BY-NC-4.0",
        "license_evidence": "HF model card declares CC-BY-NC-4.0 (non-commercial research only).",
        "collection_date": "2026-12-26",
        "language_composition": {"hindi_devanagari": 1.0},
        "domain": "machine_translated_nat_train",
        "commercial_permission_status": "PROHIBITED_NON_COMMERCIAL",
        "personal_data_risk": "LOW (inherits source split PII risk)",
        "consent_or_authorization_requirements": "Research-only; excluded from commercial training & eval.",
        "model_training_permitted": False,
        "redistribution_permitted": False,
        "real_customer_support": False,
        "acceptance_decision": "RESEARCH_ONLY_BLOCKED_COMMERCIAL",
        "decision_rationale": "MT outputs inherit CC-BY-NC-4.0 non-commercial restrictions and synthetic provenance.",
    },
    {
        "source_id": "first_party_partner_consented_corpus",
        "publisher": "Authorized Partner (Pending Onboarding)",
        "dataset_url": "N/A — governed by docs/data/FIRST_PARTY_COLLECTION_PROTOCOL.md",
        "license_id": "COMMERCIAL_FIRST_PARTY_DPA_PENDING",
        "license_evidence": "No partner DPA executed yet (0 tickets collected).",
        "collection_date": "2026-12-27",
        "language_composition": {"english": 0.33, "hindi_devanagari": 0.33, "hinglish": 0.34},
        "domain": "authentic_customer_support_tickets",
        "commercial_permission_status": "PENDING_PARTNER_DPA_AND_CONSENT",
        "personal_data_risk": "HIGH (requires two-stage de-identification + zero-PII gate)",
        "consent_or_authorization_requirements": "Explicit opt-in / DPA + Data License Addendum + withdrawal suppression list required.",
        "model_training_permitted": False,
        "redistribution_permitted": False,
        "real_customer_support": True,
        "acceptance_decision": "TARGET_PRODUCTION_ACQUISITION_PATH",
        "decision_rationale": "Only lawful, high-quality path to real commercial Hindi/Hinglish customer-support data without scraping or NC-SA taint.",
    },
]


def validate_registry(sources: List[Dict[str, Any]]) -> List[str]:
    errors: List[str] = []
    for s in sources:
        sid = s.get("source_id", "<missing>")
        for f in REQUIRED_FIELDS:
            if f not in s or s[f] is None or (isinstance(s[f], str) and not s[f].strip()):
                errors.append(f"{sid}: missing required field '{f}'")
        if not s.get("real_customer_support") and str(s.get("acceptance_decision", "")).startswith("ACCEPTED_REAL"):
            errors.append(f"{sid}: synthetic/non-real source cannot be accepted as real public customer support")
        if s.get("license_id") in {"LICENSE_UNVERIFIED", "CC-BY-NC-SA-4.0", "CC-BY-NC-4.0"} and s.get("commercial_permission_status", "").startswith("PERMISSIVE"):
            errors.append(f"{sid}: incompatible license_id vs commercial_permission_status")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate/validate multilingual candidate data source registry.")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    errs = validate_registry(CANDIDATE_SOURCES)
    if errs:
        for e in errs:
            print(f"ERROR: {e}")
        return 1

    if args.verify_only:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        v_errs = validate_registry(data.get("sources", []))
        if v_errs:
            for e in v_errs:
                print(f"ERROR: {e}")
            return 1
        print(f"Verified {len(data['sources'])} candidate sources in {OUT_JSON}")
        return 0

    payload = {
        "schema_version": "multilingual_candidate_sources_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "Public accessibility does NOT grant commercial training/redistribution rights. Synthetic data is NEVER labeled as real public customer support.",
        "lawful_real_hindi_hinglish_sources_ready_for_commercial_training": 0,
        "sources": CANDIDATE_SOURCES,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(CANDIDATE_SOURCES)} validated sources to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
