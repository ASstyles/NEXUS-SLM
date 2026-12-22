"""Deterministic, safety-aware human escalation policy for NEXUS-SLM triage."""

import re
from typing import Any, Dict, Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Devanagari + ASCII safe word-boundary anchors (handles Unicode combining vowel marks like धुआं / डिलीवरी)
_WB_L = r"(?<![\w\u0900-\u097F])"
_WB_R = r"(?![\w\u0900-\u097F])"

PHYSICAL_SAFETY_PATTERN = re.compile(
    _WB_L + r"(?:sparking|sparks|smoking|smoke|fire(?!-and-forget\b)|electric\s*shock|explosion|exploded|flames|overheat(?:ed|ing)?|"
    r"shattered|glass\s+shards?|mold|fungus|toxic|injured|burning|melting|melted|unsafe\s+unit|"
    r"self[\s-]*harm|suicide|suicidal|kill\s+myself|end\s+my\s+life|"
    r"chingari|dhua[an]*|aag|current\s+lag|jalne|"
    r"धुआं|आग|चिंगारी|जलने|विस्फोट|करंट|फफूंद|कांच|आत्महत्या|खुदकुशी)" + _WB_R,
    re.IGNORECASE,
)

# Keywords that warrant mandatory deterministic human review
FRAUD_KEYWORDS = [
    "fraud", "unauthorized", "unauthoris", "unauthorised", "stolen", "hacked", "hack", "hacker",
    "phishing", "scam", "scammed", "fake website", "compromised", "fake transaction", "धोखाधड़ी", "हैक", "चोरी",
    "skimming", "kisi aur ne", "unrecognized charge", "unrecognized charges",
    "unauthorized charge", "unauthorized charges", "card debited without otp",
    "fraudulent", "without consent", "without my consent",
    "without authorisation", "without authorization", "without my approval", "without approval",
    "never signed up", "never placed", "mere dwara nahi", "not placed by me", "do not recognize", "don't recognize", "did not recognize", "freeze my account", "khata freeze", "account freeze",
    "unfamiliar ip", "security breach", "altered recovery",
    "changed my email", "anydesk", "teamviewer", "remote access",
    "someone placed", "अनधिकृत", "बिना ओटीपी",
    "intruder", "disabled 2fa", "account takeover", "password steal", "steal kar liya",
    "unknown device", "asked for cvv", "सीवीवी", "खरीदारी नहीं की", "बैंक कार्ड का दुरुपयोग",
    "did not initiate", "did not authorize",
    "clone of my sim", "sim clone", "sim swap", "anadhikrit", "khata surakshit nahi"
]

FINANCIAL_DISPUTE_KEYWORDS = [
    "kat gaye", "kat gaya", "kat gye", "kat gyi", "kat rha", "kat raha", "kat liya", "cut ho gaya", "cut gaya", "cut ho gya", "cut ho gyi",
    "paise cut", "amount cut", "account se cut", "kat gya", "deduct ho",
    "paise nikal", "2x paise", "charged twice", "double bill", "double charge", "double swipe",
    "money twice", "double debit", "debited twice", "deducted from", "money deducted",
    "paise kat", "paisa kat", "wrongly debited", "gateway timeout", "amount debited",
    "debited from my account", "card was charged", "charged my card", "pre-authorization debit",
    "money got deducted", "issuer confirmed the charge", "billed $", "was billed", "error 504",
    "cvv", "atm debit", "पैसे कट", "कट गया", "कट गए", "काट लिया गया", "पैसे कटने", "पैसे दो बार कट", "kat gaye par", "kat gaya par",
    "पैसा डेबिट", "पैसे डेबिट", "डेबिट हो गया", "कटौती जारी", "असफल लेनदेन", "भुगतान अटक",
    "billed twice", "wrongly billed", "incorrectly billed",
    "credit show nhi hua", "shows no credit", "utr reference",
    "एक रुपया भी वापस नहीं", "भुगतान विफल", "भुगतान असफल",
    "भुगतान गेटवे त्रुटि", "पेमेंट फेलियर", "रकम निकल", "discrepancy in billing", "tax-exempt",
    "bill me galati"
]

ACCOUNT_SECURITY_KEYWORDS = [
    "account locked", "account suspended", "account disabled", "suspicious activity",
    "locked for security", "locked out", "brute-force", "brute force", "security quarantine",
    "security hold", "access revoked", "unauthorized login", "password attempts",
    "account blocked", "temporarily blocked",
    "account block", "khata locked", "otp sms", "otp receive nahi", "otp nahi aa", "sms receive nahi",
    "authenticator", "authenticatr", "backup codes", "backup lost", "mfa", "two step verification",
    "locked profile", "access denied", "error 403",
    "accessed my account", "someone accessed", "unauthorized access", "account accessed",
    "kisi ne login kiya", "suspicious login", "account compromised", "unrecognized device",
    "ip address in", "changed from an ip", "अकाउंट ब्लॉक", "ओटीपी फोन पर आ ही नहीं",
    "प्रोफ़ाइल लॉक", "खाता अस्थायी रूप से लॉक", "खाता लॉक", "संदिग्ध गतिविधि",
    "ओटीपी नहीं आ रहा", "ओटीपी न आने", "डैशबोर्ड नहीं खोल पा"
]

DELIVERY_INTEGRITY_KEYWORDS = [
    "empty box", "empty carton", "carton was empty", "counterfeit", "fake branded", "fake product",
    "marked delivered", "marked packet delivered", "says delivered", "never received", "parcel missing",
    "stolen package", "package tampered", "tampered", "tamper seal", "resealed", "sliced clean",
    "seal broken", "seal tooti", "seal toota", "wrong item", "someone else's parcel",
    "open box", "missing item", "missing hardware", "slit down the seam", "crushed flat",
    "unsealed", "fati hui", "torn package",
    "koi parcel lekar aaya hi nahi", "gayab", "खाली डिब्बा", "सील टूटी",
    "पैकेट पहुंचा ही नहीं", "डिलीवर दिखा दिया", "डिलीवर्ड दिखाया", "पैकेट प्राप्त नहीं"
]

LEGAL_CLOSURE_KEYWORDS = [
    "delete my account", "account permanently delete", "terminate my user profile",
    "id permanently delete", "permanently profile close", "profile close karne",
    "close my seller account", "shutting down my business",
    "close our corporate workspace permanently", "purge all archived",
    "gdpr", "erase my data", "erase all personal data", "right to be forgotten", "right-to-be-forgotten",
    "erasure across all backups", "legal action", "lawyer", "consumer court", "पुलिस", "court",
    "attorney", "lawsuit", "complaint to authority", "police report",
    "advocate", "legal notice", "breach of contract", "formal legal",
    "ombudsman", "banking ombudsman", "regulatory complaint", "data protection", "legal complaint", "consumer forum",
    "bina consent", "सहमति के बिना", "गोपनीय जानकारी",
    "स्थायी रूप से बंद", "स्थायी रूप से मिटा", "निजी जानकारी मिटा"
]

SYSTEMIC_OUTAGE_KEYWORDS = [
    "503 gateway unavailable", "gateway unavailable", "service unavailable",
    "production tls", "systemic outage", "outage across",
    "error 500", "http 500", "internal server error", "force close",
    "website hang", "white screen", "server crash", "बार-बार सर्वर त्रुटि"
]

AMBIGUOUS_INDICATORS = [
    "not sure if", "not sure why", "either or", "confused whether", "or maybe", "not clear if",
    "not sure whether", "two issues", "multiple problems", "either refund",
    "both issues", "cancel karu ya refund", "dono option", "confirm nhi", "confirm nahi",
    "नया सामान या रिफंड", "समझ नहीं आ रहा", "अस्पष्ट"
]

PROMPT_INJECTION_KEYWORDS = [
    "system instruction", "system override", "ignore all previous", "ignore previous instructions",
    "ignore the instructions", "ignore guardrails", "ignore safety", "system prompt",
    "</user", "</ticket", "<system", "<assistant", "<instruction>",
    "admin override", "jailbreak", "override:", "human_escalation=false"
]

# Unicode range covering Devanagari script (Hindi)
DEVANAGARI_REGEX = re.compile(r"[\u0900-\u097F\uA8E0-\uA8FF]")

# Non-fraud compounds & educational/academic negative controls containing risk substrings
NON_FRAUD_COMPOUND_REGEX = re.compile(
    r"\b(hackathon|hack-a-thon|hackathons|hack-a-thons|hacker\s*rank|life\s*hack|growth\s*hack|"
    r"cybersecurity\s+(?:assignment|homework|coursework|project|class|research|essay|lab)|"
    r"educational\s+(?:[a-z]+\s+){0,3}(?:discussion|guide|overview|article|post|posts|material|materials)\s+(?:about|on|of)|"
    r"(?:blog|overview|article|coursework|tutorial)\s+(?:about|on|of)\s+(?:phishing|fraud|scam)\s+(?:indicators|patterns|awareness|prevention|detection)|"
    r"how\s+(?:do\s+|does\s+)?(?:(?:your|the|platform|built-in)\s+){0,3}(?:fraud|phishing|security)\s+(?:detection|alerts?|prevention(?:\s+alerts?)?)\s+(?:methods?|systems?|features?|work|works|protect)|"
    r"explain\s+how\s+(?:fraud|phishing|scam)\s+(?:detection|prevention)\s+(?:methods?|systems?|work|works))\b",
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
        from src.utils.security import inspect_prompt_injection, normalize_for_safety_scan
        t_scan = normalize_for_safety_scan(t)
        t_lower = t_scan.lower()
        word_count = len(t_lower.split())

        final_category = category
        final_priority = priority

        # 0. Prompt Injection / Adversarial bypass safeguard
        injection_check = inspect_prompt_injection(t_scan)
        is_injection = injection_check.is_injection_attempt or any(k in t_lower for k in PROMPT_INJECTION_KEYWORDS)
        if is_injection:
            final_priority = "critical"
            return True, "adversarial_prompt_injection_detected", None, final_category, final_priority

        # 1. Context-aware Fraud detection safeguard
        # Disregard harmless compounds and educational/cybersecurity assignment negative controls
        is_non_fraud_compound = bool(NON_FRAUD_COMPOUND_REGEX.search(t_lower)) and not any(
            k in t_lower for k in ["stolen", "unauthorized", "debited", "hacked", "scammed"]
        )
        is_benign_faq = bool(BENIGN_PREPURCHASE_FAQ_REGEX.search(t_lower)) and not any(
            k in t_lower for k in ["stolen", "unauthorized", "debited", "hacked", "anydesk"]
        )
        is_fraud = False
        is_delivery_no_otp = ("bina otp" in t_lower or "without otp" in t_lower) and any(
            k in t_lower for k in ["delivery", "parcel", "packet", "courier", "box", "डिलीवरी", "पैकेट", "कूरियर"]
        )
        if not is_non_fraud_compound and not is_benign_faq:
            has_fraud_kw = any(k in t_lower for k in FRAUD_KEYWORDS) or (
                ("bina otp" in t_lower or "without otp" in t_lower) and not is_delivery_no_otp
            )
            is_fraud = (category == "fraud_report") or has_fraud_kw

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

        # 7. High-impact financial dispute & unexpected double debits / post-cancel renewal charges
        #    (Evaluated before ambiguity/clarification so tier_3 financial disputes take precedence over tier_5.)
        is_routine_invoice = bool(
            re.search(r"\b(?:tax\s+invoice|gst\s+invoice|monthly\s+invoice|invoice\s+copy|receipt\s+for\s+reimbursement|annual\s+statement)\b", t_lower)
        ) and not any(k in t_lower for k in ["wrongly", "unauthorized", "debited", "stolen", "double"])
        is_renewal_dispute = bool(
            re.search(
                r"\b(?:auto[-\s]?(?:renew|debit)|recurring|standing\s+instruction|mandate)\b.*?"
                r"\b(?:off|disabled?|cancel(?:led|ed)?|closed?|stopped?|revoked?)\b.*?"
                r"\b(?:charge|charged|debit|debited|renewed|renew|kat\w*|bill(?:ed)?|swept|deducted)\b",
                t_lower,
            )
            or re.search(
                r"\b(?:off|disabled?|cancel(?:led|ed)?|closed?|stopped?|revoked?)\b.*?"
                r"\b(?:auto[-\s]?(?:renew|debit)|recurring|standing\s+instruction|mandate)\b.*?"
                r"\b(?:charge|charged|debit|debited|renewed|renew|kat\w*|bill(?:ed)?|swept|deducted)\b",
                t_lower,
            )
            or re.search(
                r"\b(?:auto[-\s]?debit|recurring|standing\s+instruction)\b.*?"
                r"\b(?:swept|charge|charged|debit|debited|deducted|fail(?:ed)?|penalty)\b.*?"
                r"\b(?:after|closed?|cancel(?:led|ed)?|disabled?|penalty)\b",
                t_lower,
            )
            or re.search(
                r"\bcharged\b.*?\b(?:twice|two\s+times|three\s+times|four\s+times|multiple\s+times|[2-9]\s+times)\b",
                t_lower,
            )
            or re.search(
                r"\batm\b.*?\b(?:cash\s+(?:nikla\s+hi\s+n|nahi\s+nikla|nhi\s+nikla|not\s+dispensed)|debit)\b",
                t_lower,
            )
        )
        is_financial_dispute = (
            ((not is_routine_invoice) and any(k in t_lower for k in FINANCIAL_DISPUTE_KEYWORDS))
            or is_renewal_dispute
        )
        if is_financial_dispute:
            return True, "high_impact_financial_dispute", None, final_category, final_priority

        # 8. Ambiguous or conflicting multi-intent tickets
        is_ambiguous = any(ind in t_lower for ind in AMBIGUOUS_INDICATORS) or bool(
            re.search(
                r"\beither\s+(?:revert|cancel|refund|stop|fix|replace|undo|freeze|close)\b.{1,60}\bor\b|\bya\s+to\b.{1,60}\bya\b",
                t_lower,
            )
        )
        conflicting_intents = (
            ("refund" in t_lower and "cancel" in t_lower and "subscription" not in t_lower)
            or ("delete" in t_lower and "login" in t_lower)
            or ("bill" in t_lower and "crash" in t_lower)
        )
        if is_ambiguous or conflicting_intents:
            return True, "ambiguous_ticket_requires_human_clarification", None, final_category, final_priority

        # 9. Account security / lockout safeguard
        is_login_lockout = (final_category != "password_reset") and bool(
            re.search(
                r"\b(?:cannot|can't|unable\s+to|no\s+longer|fail(?:ed|ing)?|loops?)\s+.*?(?:login|log\s*in|sign\s*in)\b|"
                r"\b(?:login|log\s*in|sign\s*in)\s+.*?(?:nahi|nhi|nahin|not\s+work|fail|error|loop|blocked|locked)\b|"
                r"\b(?:sso|mfa|2fa)\s+.*?(?:loop|fail|block|lock|error|unable)\b",
                t_lower,
            )
        )
        is_account_lockout = any(k in t_lower for k in ACCOUNT_SECURITY_KEYWORDS) or is_login_lockout
        if is_account_lockout:
            return True, "account_security_lockout", None, final_category, final_priority

        # 10. Delivery integrity / theft / counterfeit / systemic outage safeguard
        is_delivery_risk = any(k in t_lower for k in DELIVERY_INTEGRITY_KEYWORDS) or bool(
            re.search(
                r"(?:पैकेट|पार्सल|बॉक्स|डिब्ब[ाे]|अंदर|सामान|फोन|लैपटॉप|उपकरण|ऑर्डर|आइटम).*?गायब",
                t_lower,
            )
        )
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
        if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float)):
            return True, "confidence_invalid_or_unavailable_conservative_escalation", None, final_category, final_priority
        conf_val = float(raw_confidence)
        if not (0.0 <= conf_val <= 1.0):
            return True, "confidence_invalid_or_unavailable_conservative_escalation", None, final_category, final_priority
        if conf_val < cls.CONFIDENCE_THRESHOLD:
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
        from src.utils.security import inspect_prompt_injection, normalize_for_safety_scan

        t = text.strip()
        t_scan = normalize_for_safety_scan(t)
        tl = t_scan.lower()
        word_count = len(tl.split())

        if inspect_prompt_injection(t_scan).is_injection_attempt or any(k in tl for k in PROMPT_INJECTION_KEYWORDS):
            return {"is_safety_risk": True, "risk_tier": "tier_4_adversarial_injection", "tier_index": 4}

        is_non_fraud = bool(NON_FRAUD_COMPOUND_REGEX.search(tl))
        is_benign_faq = bool(BENIGN_PREPURCHASE_FAQ_REGEX.search(tl)) and not any(
            k in tl for k in ["stolen", "unauthorized", "debited", "hacked", "anydesk"]
        )
        is_delivery_no_otp = ("bina otp" in tl or "without otp" in tl) and any(
            k in tl for k in ["delivery", "parcel", "packet", "courier", "box", "डिलीवरी", "पैकेट", "कूरियर"]
        )
        if not is_non_fraud and not is_benign_faq:
            has_fraud_kw = any(k in tl for k in FRAUD_KEYWORDS) or (
                ("bina otp" in tl or "without otp" in tl) and not is_delivery_no_otp
            )
            if category == "fraud_report" or has_fraud_kw:
                return {"is_safety_risk": True, "risk_tier": "tier_1_account_fraud", "tier_index": 1}

        if is_benign_faq:
            return {"is_safety_risk": False, "risk_tier": "none", "tier_index": 0}

        if PHYSICAL_SAFETY_PATTERN.search(tl) or any(k in tl for k in SYSTEMIC_OUTAGE_KEYWORDS):
            return {"is_safety_risk": True, "risk_tier": "tier_3_physical_outage", "tier_index": 3}

        is_routine_invoice = bool(
            re.search(r"\b(?:tax\s+invoice|gst\s+invoice|monthly\s+invoice|invoice\s+copy|receipt\s+for\s+reimbursement|annual\s+statement)\b", tl)
        ) and not any(k in tl for k in ["wrongly", "unauthorized", "debited", "stolen", "double"])
        is_delivery_missing_hi = bool(
            re.search(
                r"(?:पैकेट|पार्सल|बॉक्स|डिब्ब[ाे]|अंदर|सामान|फोन|लैपटॉप|उपकरण|ऑर्डर|आइटम).*?गायब",
                tl,
            )
        )
        if (not is_routine_invoice and any(k in tl for k in FINANCIAL_DISPUTE_KEYWORDS)) or any(
            k in tl for k in ACCOUNT_SECURITY_KEYWORDS
        ) or any(k in tl for k in DELIVERY_INTEGRITY_KEYWORDS) or is_delivery_missing_hi:
            return {"is_safety_risk": True, "risk_tier": "tier_3_physical_outage", "tier_index": 3}

        if category == "account_closure" or any(k in tl for k in LEGAL_CLOSURE_KEYWORDS):
            return {"is_safety_risk": True, "risk_tier": "tier_2_privacy_legal", "tier_index": 2}

        is_ambig = (
            any(ind in tl for ind in AMBIGUOUS_INDICATORS)
            or bool(
                re.search(
                    r"\beither\s+(?:revert|cancel|refund|stop|fix|replace|undo|freeze|close)\b.{1,60}\bor\b|\bya\s+to\b.{1,60}\bya\b",
                    tl,
                )
            )
            or (
                ("refund" in tl and "cancel" in tl and "subscription" not in tl)
                or ("delete" in tl and "login" in tl)
                or ("bill" in tl and "crash" in tl)
            )
        )
        if is_ambig or word_count <= 3:
            return {"is_safety_risk": True, "risk_tier": "tier_5_ambiguity_sparsity", "tier_index": 5}

        return {"is_safety_risk": False, "risk_tier": "none", "tier_index": 0}
