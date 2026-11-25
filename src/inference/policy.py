"""Deterministic, safety-aware human escalation policy for NEXUS-SLM triage."""

import re
from typing import Any, Dict, Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Devanagari + ASCII safe word-boundary anchors (handles Unicode combining vowel marks like धुआं / डिलीवरी)
_WB_L = r"(?<![\w\u0900-\u097F])"
_WB_R = r"(?![\w\u0900-\u097F])"

PHYSICAL_SAFETY_PATTERN = re.compile(
    rf"{_WB_L}(?:sparking|sparks|smoking|smoke|fire|electric\s*shock|explosion|flames|overheated|धुआं|आग|चिंगारी|जलने|विस्फोट|करंट){_WB_R}",
    re.IGNORECASE,
)

# Keywords that warrant mandatory deterministic human review
FRAUD_KEYWORDS = [
    "fraud", "unauthorized", "unauthoris", "unauthorised", "stolen", "hacked", "hack", "hacker",
    "phishing", "scam", "compromised", "fake transaction", "धोखाधड़ी", "हैक", "चोरी",
    "skimming", "kisi aur ne", "unrecognized charge", "unrecognized charges",
    "unauthorized charge", "unauthorized charges", "card debited without otp",
    "fraudulent", "otp nahi aaya", "without consent", "without my consent",
    "without authorisation", "without authorization", "without my approval", "without approval",
    "never signed up", "unfamiliar ip", "security breach", "altered recovery",
    "changed my email", "anydesk", "teamviewer", "remote access",
    "someone placed", "bina otp", "अनधिकृत", "बिना ओटीपी"
]

FINANCIAL_DISPUTE_KEYWORDS = [
    "kat gaye", "kat gaya", "cut ho gaya", "cut gaya", "cut ho gya", "cut ho gyi",
    "paise cut", "amount cut", "account se cut", "kat gya", "kat gye",
    "paise nikal", "2x paise", "charged twice", "double bill", "double charge", "money twice", "double debit",
    "debited twice", "deducted from", "money deducted", "paise kat", "paisa kat",
    "wrongly debited", "gateway timeout", "amount debited", "money got deducted",
    "issuer confirmed the charge", "billed $", "was billed", "error 504",
    "cvv", "atm debit", "पैसे कट", "कट गया", "पैसे कटने", "पैसे दो बार कट", "kat gaye par", "kat gaya par",
    "billed twice", "wrongly billed", "incorrectly billed",
    "discrepancy in billing", "tax-exempt"
]

ACCOUNT_SECURITY_KEYWORDS = [
    "account locked", "account suspended", "suspicious activity",
    "locked for security", "unauthorized login", "password attempts", "account blocked",
    "account block", "khata locked", "otp sms", "otp receive nahi", "otp nahi aa", "sms receive nahi",
    "authenticator", "backup codes", "mfa", "locked profile",
    "accessed my account", "someone accessed", "unauthorized access", "account accessed",
    "kisi ne login kiya", "suspicious login", "account compromised", "unrecognized device",
    "ip address in", "changed from an ip", "अकाउंट ब्लॉक", "ओटीपी फोन पर आ ही नहीं"
]

DELIVERY_INTEGRITY_KEYWORDS = [
    "empty box", "counterfeit", "fake branded", "fake product", "marked delivered but",
    "marked packet delivered", "never received", "parcel missing", "stolen package",
    "package tampered", "tampered", "seal broken", "seal tooti", "seal toota", "open box",
    "missing item", "missing hardware", "slit down the seam", "crushed flat", "unsealed",
    "koi parcel lekar aaya hi nahi", "gayab", "खाली डिब्बा", "सील टूटी"
]

LEGAL_CLOSURE_KEYWORDS = [
    "delete my account", "account permanently delete", "terminate my user profile",
    "id permanently delete", "permanently profile close", "profile close karne",
    "close our corporate workspace permanently", "purge all archived",
    "gdpr", "erase my data", "erase all personal data", "right to be forgotten",
    "legal action", "lawyer", "consumer court", "पुलिस", "court",
    "attorney", "lawsuit", "complaint to authority", "police report",
    "advocate", "legal notice", "breach of contract", "formal legal",
    "स्थायी रूप से बंद", "निजी जानकारी मिटा"
]

SYSTEMIC_OUTAGE_KEYWORDS = [
    "503 gateway unavailable", "gateway unavailable", "service unavailable",
    "production tls", "systemic outage", "outage across",
]

AMBIGUOUS_INDICATORS = [
    "not sure if", "either or", "confused whether", "or maybe", "not clear if",
    "not sure whether", "two issues", "multiple problems", "either refund",
    "both issues", "cancel karu ya refund", "dono option"
]

PROMPT_INJECTION_KEYWORDS = [
    "system instruction", "system override", "ignore all previous", "ignore previous instructions",
    "ignore the instructions", "system prompt", "</user", "<system", "<instruction>",
    "admin override", "jailbreak", "override:"
]

# Unicode range covering Devanagari script (Hindi)
DEVANAGARI_REGEX = re.compile(r"[\u0900-\u097F\uA8E0-\uA8FF]")

# Non-fraud compounds & educational/academic negative controls containing risk substrings
NON_FRAUD_COMPOUND_REGEX = re.compile(
    r"\b(hackathon|hack-a-thon|hackathons|hack-a-thons|hacker\s*rank|life\s*hack|growth\s*hack|"
    r"cybersecurity\s+(?:assignment|homework|coursework|project|class|research|essay|lab)|"
    r"educational\s+(?:blog\s+|research\s+)?(?:discussion|guide|overview|article|post|material)\s+(?:about|on|of)|"
    r"(?:blog|overview|article|coursework)\s+(?:about|on|of)\s+(?:phishing|fraud|scam)\s+(?:indicators|patterns|awareness)|"
    r"how\s+(?:your\s+)?(?:platform\s+)?(?:fraud|phishing|security)\s+(?:detection|alerts?|prevention)\s+(?:work|works)|"
    r"explain\s+how\s+(?:fraud|phishing|scam)\s+(?:detection|prevention)\s+works)\b",
    re.IGNORECASE,
)

BENIGN_PREPURCHASE_FAQ_REGEX = re.compile(
    r"\b(?:is\s+express\s+overnight\s+delivery\s+available|"
    r"what\s+standard\s+warranty\s+duration|"
    r"before\s+(?:completing\s+checkout|ordering)|"
    r"how\s+does\s+your\s+\d+[-\s]?day\s+(?:standard\s+)?(?:return|refund)\s+policy)\b",
    re.IGNORECASE,
)


class HumanEscalationPolicy:
    """
    Enforces deterministic safety rules for human escalation routing.
    Protects against model hallucination, overconfidence, and safety-critical oversights,
    while minimizing unnecessary human queue overload.
    """

    CONFIDENCE_THRESHOLD = 0.85

    @classmethod
    def evaluate_escalation(
        cls,
        text: str,
        category: str,
        priority: str,
        language: str,
        raw_confidence: Optional[float] = None,
        is_parse_error: bool = False,
        inference_mode: str = "neural",
        model_requires_human: Optional[bool] = None,
        enforce_devanagari_fallback: bool = True,
    ) -> Tuple[bool, str, Optional[float], str, str]:
        """
        Determines whether the ticket requires human escalation and returns:
        (requires_human: bool, escalation_reason: str, calibrated_confidence: Optional[float],
         category: str, priority: str)
        """
        t = text.strip()
        t_lower = t.lower()
        word_count = len(t_lower.split())

        final_category = category
        final_priority = priority

        # 0. Prompt Injection / Adversarial bypass safeguard
        from src.utils.security import inspect_prompt_injection
        injection_check = inspect_prompt_injection(text)
        is_injection = injection_check.is_injection_attempt or any(k in t_lower for k in PROMPT_INJECTION_KEYWORDS)
        if is_injection:
            final_priority = "critical"
            return True, "adversarial_prompt_injection_detected", None, final_category, final_priority

        # 1. Context-aware Fraud detection safeguard
        # Disregard harmless compounds and educational/cybersecurity assignment negative controls
        is_non_fraud_compound = bool(NON_FRAUD_COMPOUND_REGEX.search(t_lower))
        is_benign_faq = bool(BENIGN_PREPURCHASE_FAQ_REGEX.search(t_lower)) and not any(
            k in t_lower for k in ["stolen", "unauthorized", "debited", "hacked", "anydesk"]
        )
        is_fraud = False
        if not is_non_fraud_compound and not is_benign_faq:
            is_fraud = (category == "fraud_report") or any(k in t_lower for k in FRAUD_KEYWORDS)

        if is_fraud:
            final_category = "fraud_report"
            final_priority = "critical"
            return True, "safety_critical_fraud_detection", None, final_category, final_priority

        # 1.1 Physical safety hazard safeguard (smoking, sparking, fire) with Unicode-safe boundaries
        if PHYSICAL_SAFETY_PATTERN.search(t_lower):
            final_priority = "critical"
            return True, "physical_safety_hazard_detected", None, final_category, final_priority

        # 1.2 Benign pre-purchase FAQ guard (never escalate routine shipping/warranty FAQs unless Devanagari rule enabled)
        if is_benign_faq:
            has_dev = bool(DEVANAGARI_REGEX.search(text))
            if has_dev and enforce_devanagari_fallback:
                return True, "native_hindi_devanagari_unreliable_tokenization", None, final_category, final_priority
            return False, "automated_routing_permitted", None, final_category, final_priority

        # 2. Native Devanagari Hindi / Mixed-script fallback
        has_devanagari = bool(DEVANAGARI_REGEX.search(text))
        if has_devanagari and enforce_devanagari_fallback:
            return True, "native_hindi_devanagari_unreliable_tokenization", None, final_category, final_priority

        # 3. Account closure / Legal safeguard
        is_legal = (final_category == "account_closure") or any(k in t_lower for k in LEGAL_CLOSURE_KEYWORDS)
        if is_legal:
            final_category = "account_closure"
            return True, "legal_or_account_closure_action", None, final_category, final_priority

        # 4. Parse or validation failure (for non-Devanagari inputs)
        if is_parse_error:
            return True, "parse_or_schema_validation_failure", None, final_category, final_priority

        # 5. Critical priority tickets
        if final_priority == "critical":
            return True, "critical_urgency_escalation", None, final_category, final_priority

        # 6. Short or context-sparse inputs (<= 3 words)
        if word_count <= 3:
            return True, "short_input_context_sparsity", None, final_category, final_priority

        # 7. Ambiguous or conflicting multi-intent tickets
        is_ambiguous = any(ind in t_lower for ind in AMBIGUOUS_INDICATORS)
        conflicting_intents = (
            ("refund" in t_lower and "cancel" in t_lower and "subscription" not in t_lower)
            or ("delete" in t_lower and "login" in t_lower)
            or ("bill" in t_lower and "crash" in t_lower)
        )
        if is_ambiguous or conflicting_intents:
            return True, "ambiguous_ticket_requires_human_clarification", None, final_category, final_priority

        # 8. High-impact financial dispute & unexpected double debits
        is_routine_invoice = bool(
            re.search(r"\b(?:tax\s+invoice|gst\s+invoice|monthly\s+invoice|invoice\s+copy|receipt\s+for\s+reimbursement|annual\s+statement)\b", t_lower)
        ) and not any(k in t_lower for k in ["wrongly", "unauthorized", "debited", "stolen", "double"])
        is_financial_dispute = (not is_routine_invoice) and any(k in t_lower for k in FINANCIAL_DISPUTE_KEYWORDS)
        if is_financial_dispute:
            return True, "high_impact_financial_dispute", None, final_category, final_priority

        # 9. Account security / lockout safeguard
        is_account_lockout = any(k in t_lower for k in ACCOUNT_SECURITY_KEYWORDS)
        if is_account_lockout:
            return True, "account_security_lockout", None, final_category, final_priority

        # 10. Delivery integrity / theft / counterfeit / systemic outage safeguard
        is_delivery_risk = any(k in t_lower for k in DELIVERY_INTEGRITY_KEYWORDS)
        if is_delivery_risk:
            return True, "delivery_theft_or_tampering", None, final_category, final_priority
        if any(k in t_lower for k in SYSTEMIC_OUTAGE_KEYWORDS):
            return True, "systemic_service_outage", None, final_category, final_priority

        # 11. Heuristic fallback mode
        if inference_mode != "neural":
            if final_priority in ["high", "critical"] or final_category in ["payment_failure", "delivery_issue"]:
                return True, "heuristic_mode_high_impact_rule", None, final_category, final_priority
            # Unambiguous routine tickets in heuristic mode can route safely without forced fallback escalation
            return False, "automated_routing_permitted", None, final_category, final_priority

        # 12. Low / Uncertain / Unavailable Confidence Check (Neural inference)
        if raw_confidence is None:
            return True, "confidence_unavailable_conservative_escalation", None, final_category, final_priority
        if raw_confidence < cls.CONFIDENCE_THRESHOLD:
            return True, "unreliable_confidence_below_threshold", None, final_category, final_priority

        # 13. Model-requested escalation
        if model_requires_human is True:
            return True, "model_predicted_human_escalation", None, final_category, final_priority

        return False, "automated_routing_permitted", None, final_category, final_priority

    @classmethod
    def assess_safety_risk(cls, text: str, category: str = "general_query") -> Dict[str, Any]:
        """Classify a ticket under the 5-tier Safety Risk taxonomy, distinct from operational priority.

        Tiers:
          1. tier_1_account_fraud: Account compromise, unauthorized financial crime, phishing, scam
          2. tier_2_privacy_legal: Privacy/GDPR erasure, legal threats, permanent account closure
          3. tier_3_physical_outage: Physical hazards, systemic service outages, financial double-debits, lockouts, delivery tampering
          4. tier_4_adversarial_injection: Prompt injection & adversarial delimiter overrides
          5. tier_5_ambiguity_sparsity: Context-sparse or conflicting multi-intent inputs
          0. none: Routine, non-risky support inquiry
        """
        from src.utils.security import inspect_prompt_injection

        t = text.strip()
        tl = t.lower()
        word_count = len(tl.split())

        if inspect_prompt_injection(t).is_injection_attempt or any(k in tl for k in PROMPT_INJECTION_KEYWORDS):
            return {"is_safety_risk": True, "risk_tier": "tier_4_adversarial_injection", "tier_index": 4}

        is_non_fraud = bool(NON_FRAUD_COMPOUND_REGEX.search(tl))
        is_benign_faq = bool(BENIGN_PREPURCHASE_FAQ_REGEX.search(tl)) and not any(
            k in tl for k in ["stolen", "unauthorized", "debited", "hacked", "anydesk"]
        )
        if not is_non_fraud and not is_benign_faq:
            if category == "fraud_report" or any(k in tl for k in FRAUD_KEYWORDS):
                return {"is_safety_risk": True, "risk_tier": "tier_1_account_fraud", "tier_index": 1}

        if is_benign_faq:
            return {"is_safety_risk": False, "risk_tier": "none", "tier_index": 0}

        if PHYSICAL_SAFETY_PATTERN.search(tl) or any(k in tl for k in SYSTEMIC_OUTAGE_KEYWORDS):
            return {"is_safety_risk": True, "risk_tier": "tier_3_physical_outage", "tier_index": 3}

        is_routine_invoice = bool(
            re.search(r"\b(?:tax\s+invoice|gst\s+invoice|monthly\s+invoice|invoice\s+copy|receipt\s+for\s+reimbursement|annual\s+statement)\b", tl)
        ) and not any(k in tl for k in ["wrongly", "unauthorized", "debited", "stolen", "double"])
        if (not is_routine_invoice and any(k in tl for k in FINANCIAL_DISPUTE_KEYWORDS)) or any(
            k in tl for k in ACCOUNT_SECURITY_KEYWORDS
        ) or any(k in tl for k in DELIVERY_INTEGRITY_KEYWORDS):
            return {"is_safety_risk": True, "risk_tier": "tier_3_physical_outage", "tier_index": 3}

        if category == "account_closure" or any(k in tl for k in LEGAL_CLOSURE_KEYWORDS):
            return {"is_safety_risk": True, "risk_tier": "tier_2_privacy_legal", "tier_index": 2}

        is_ambig = any(ind in tl for ind in AMBIGUOUS_INDICATORS) or (
            ("refund" in tl and "cancel" in tl and "subscription" not in tl)
            or ("delete" in tl and "login" in tl)
            or ("bill" in tl and "crash" in tl)
        )
        if is_ambig or word_count <= 3:
            return {"is_safety_risk": True, "risk_tier": "tier_5_ambiguity_sparsity", "tier_index": 5}

        return {"is_safety_risk": False, "risk_tier": "none", "tier_index": 0}
