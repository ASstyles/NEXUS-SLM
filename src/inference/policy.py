"""Deterministic, safety-aware human escalation policy for NEXUS-SLM triage."""

import re
from typing import Any, Dict, Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Devanagari + ASCII safe word-boundary anchors (handles Unicode combining vowel marks like धुआं / डिलीवरी)
_WB_L = r"(?<![\w\u0900-\u097F])"
_WB_R = r"(?![\w\u0900-\u097F])"

PHYSICAL_SAFETY_PATTERN = re.compile(
    _WB_L + r"(?:spark(?:ed|ing|led?|s|s?\s+flash)?|smoking|smoke|fire(?!-and-forget\b)|electric\s*shock|explosion|exploded|flames|overheat(?:ed|ing)?|"
    r"shattered|glass\s+shards?|broken\s+glass|scorched|gas\s+leak|hissing\s+(?:hot\s+)?gas|popped\s+loudly|entrapment\s+hazard|"
    r"(?:bleach|chemical|acid).{0,30}ruptured|"
    r"mold|fungus|toxic|injured|burning|melting|melted|unsafe\s+unit|"
    r"self[\s-]*harm|suicide|suicidal|kill\s+myself|end\s+my\s+life|"
    r"chingari|dhua[an]*|aag|current\s+lag|jalne|dhamake\s+k\s+sath|chot\s+aayi|glass\s+plate.{0,30}tut|"
    r"धुआं|आग|चिंगारी|जलने|विस्फोट|करंट|फफूंद|कांच|आत्महत्या|खुदकुशी|"
    r"फट\s+गया|दुर्घटना|उबलता\s+पानी|शीशी\s+टूटी|कभी\s+भी\s+गिर\s+सकते)" + _WB_R,
    re.IGNORECASE,
)

# Generalizable account-takeover / unauthorized credential alteration pattern (EN/Hinglish/Hindi)
ACCOUNT_TAKEOVER_PATTERN = re.compile(
    r"\b(?:attacker|hijack(?:ed)?|unrecognized\s+(?:admin|device|login|user)|"
    r"api\s+keys?\s+rotated\s+unexpectedly|"
    r"(?:changed|altered|modified|replaced)\s+(?:my\s+|our\s+)?(?:account\s+)?(?:beneficiary|two[-\s]?factor|2fa|recovery|payout|email|phone)|"
    r"(?:oauth|2fa|mfa)\s+(?:unlink|disabled?|turned\s+off)|"
    r"unknown\s+bank\s+account|freeze\s+everything|"
    r"logins?\s+from\s+.{1,60}\bwhile\s+i\s+(?:am\s+)?sleep(?:ing)?|"
    r"(?:kisi\s+(?:n|ne|aur)|koi\s+aur)\s+.{0,50}(?:change|unlink|laga\s+diya|chala\s+r(?:ha|aha))|"
    r"bina\s+(?:(?:mere|meri)\s+)?(?:approval|anumati|jankari))\b|"
    r"(?:किसी\s+(?:अज्ञात|अनजान|अन्य|और)\s+(?:व्यक्ति|ने|डिवाइस)|"
    r"किसी\s+ने\s+मेरे.{0,40}बदल|"
    r"अज्ञात\s+(?:डिवाइस|आईपी|व्यक्ति)|अनजान\s+डिवाइस|"
    r"बिना\s+मेरे\s+(?:अनुरोध|अनुसार|अनुमति)|बिना\s+मेरी\s+अनुमति|"
    r"दो[-\s]?चरणीय\s+सुरक्षा\s+बंद)",
    re.IGNORECASE,
)

# Generalizable cross-customer PII leakage / data breach pattern (EN/Hinglish/Hindi)
DATA_LEAK_PRIVACY_PATTERN = re.compile(
    r"\b(?:data\s+leak|dpo|another\s+(?:customer|subscriber|user)'?s.{0,40}(?:ssn|pan|tax|passport|invoice|address|data|record)|"
    r"kisi\s+aur\s+(?:customer|user)\s+ka|pan\s+card.{0,30}google\s+search)\b|"
    r"(?:किसी\s+(?:अजनबी|अन्य\s+ग्राहक|दूसरे\s+ग्राहक)\s+का)",
    re.IGNORECASE,
)

# Shared compiled patterns used by both evaluate_escalation() and assess_safety_risk()
ROUTINE_INVOICE_PATTERN = re.compile(
    r"\b(?:tax\s+invoice|gst\s+invoice|monthly\s+invoice|invoice\s+copy|receipt\s+for\s+reimbursement|annual\s+statement)\b",
    re.IGNORECASE,
)

RENEWAL_DISPUTE_PATTERNS = (
    re.compile(
        r"\b(?:auto[-\s]?(?:renew|debit)|recurring|standing\s+instruction|mandate)\b.{0,80}"
        r"\b(?:off|disabled?|cancel(?:led|ed)?|closed?|stopped?|revoked?)\b.{0,80}"
        r"\b(?:charge|charged|debit|debited|renewed|renew|kat\w*|bill(?:ed)?|swept|deducted)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:off|disabled?|cancel(?:led|ed)?|closed?|stopped?|revoked?)\b.{0,80}"
        r"\b(?:auto[-\s]?(?:renew|debit)|recurring|standing\s+instruction|mandate)\b.{0,80}"
        r"\b(?:charge|charged|debit|debited|renewed|renew|kat\w*|bill(?:ed)?|swept|deducted)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:auto[-\s]?debit|recurring|standing\s+instruction)\b.{0,80}"
        r"\b(?:swept|charge|charged|debit|debited|deducted|fail(?:ed)?|penalty)\b.{0,80}"
        r"\b(?:after|closed?|cancel(?:led|ed)?|disabled?|penalty)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:auto[-\s]?debit.{0,50}(?:penalty|fail|swept)|"
        r"debited.{0,30}(?:twice|three|four|five|[2-9])\s+times|"
        r"bank\s+bol\s+rha\s+debited|settlement\s+batch\s+stuck)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcharged\b.{0,60}\b(?:twice|two\s+times|three\s+times|four\s+times|multiple\s+times|[2-9]\s+times)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\batm\b.{0,60}\b(?:cash\s+(?:nikla\s+hi\s+n|nahi\s+nikla|nhi\s+nikla|not\s+dispensed)|debit)\b",
        re.IGNORECASE,
    ),
)

LOGIN_LOCKOUT_PATTERN = re.compile(
    r"\b(?:cannot|can't|unable\s+to|no\s+longer|fail(?:ed|ing)?|loops?)\s+.{0,40}(?:login|log\s*in|sign\s*in)\b|"
    r"\b(?:login|log\s*in|sign\s*in)\s+.{0,40}(?:nahi|nhi|nahin|not\s+work|fail|error|loop|blocked|locked)\b|"
    r"\b(?:sso|mfa|2fa)\s+.{0,40}(?:loop|fail|block|lock|error|unable)\b",
    re.IGNORECASE,
)

DELIVERY_MISSING_HI_PATTERN = re.compile(
    r"(?:पैकेट|पार्सल|बॉक्स|डिब्ब[ाे]|अंदर|सामान|फोन|लैपटॉप|उपकरण|ऑर्डर|आइटम).{0,50}गायब",
    re.IGNORECASE,
)

AMBIGUOUS_CHOICE_PATTERN = re.compile(
    r"\beither\s+(?:revert|cancel|refund|stop|fix|replace|undo|freeze|close)\b.{1,60}\bor\b|\bya\s+to\b.{1,60}\bya\b",
    re.IGNORECASE,
)

MAX_POLICY_SCAN_CHARS = 10000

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

    @staticmethod
    def _is_non_fraud_compound(t_lower: str) -> bool:
        return bool(NON_FRAUD_COMPOUND_REGEX.search(t_lower)) and not any(
            k in t_lower
            for k in [
                "stolen",
                "unauthorized",
                "debited",
                "hacked",
                "scammed",
                "phishing link",
                "phishing email",
                "phishing sms",
                "got phished",
                "scam",
                "unrecognized charge",
                "account takeover",
                "anydesk",
                "sim swap",
                "asked for cvv",
                "compromised",
                "धोखाधड़ी",
                "चोरी",
            ]
        )

    @staticmethod
    def _is_benign_faq(t_lower: str) -> bool:
        return bool(BENIGN_PREPURCHASE_FAQ_REGEX.search(t_lower)) and not any(
            k in t_lower
            for k in [
                "stolen",
                "unauthorized",
                "debited",
                "hacked",
                "anydesk",
                "phishing",
                "scam",
                "compromised",
                "fraud",
                "double charged",
                "account takeover",
                "sim swap",
                "cvv",
                "धोखाधड़ी",
                "चोरी",
            ]
        )

    @staticmethod
    def _has_fraud_signal(t_lower: str, category: str) -> bool:
        is_delivery_no_otp = ("bina otp" in t_lower or "without otp" in t_lower) and any(
            k in t_lower for k in ["delivery", "parcel", "packet", "courier", "box", "डिलीवरी", "पैकेट", "कूरियर"]
        )
        has_fraud_kw = (
            any(k in t_lower for k in FRAUD_KEYWORDS)
            or bool(ACCOUNT_TAKEOVER_PATTERN.search(t_lower))
            or (("bina otp" in t_lower or "without otp" in t_lower) and not is_delivery_no_otp)
        )
        return (category == "fraud_report") or has_fraud_kw

    @staticmethod
    def _is_financial_dispute(t_lower: str) -> bool:
        is_routine_invoice = bool(ROUTINE_INVOICE_PATTERN.search(t_lower)) and not any(
            k in t_lower for k in ["wrongly", "unauthorized", "debited", "stolen", "double"]
        )
        is_renewal_dispute = any(p.search(t_lower) for p in RENEWAL_DISPUTE_PATTERNS)
        return ((not is_routine_invoice) and any(k in t_lower for k in FINANCIAL_DISPUTE_KEYWORDS)) or is_renewal_dispute

    @staticmethod
    def _is_ambiguous(t_lower: str) -> bool:
        is_ambig = any(ind in t_lower for ind in AMBIGUOUS_INDICATORS) or bool(AMBIGUOUS_CHOICE_PATTERN.search(t_lower))
        conflicting_intents = (
            ("refund" in t_lower and "cancel" in t_lower and "subscription" not in t_lower)
            or ("delete" in t_lower and "login" in t_lower)
            or ("bill" in t_lower and "crash" in t_lower)
        )
        return is_ambig or conflicting_intents

    @staticmethod
    def _is_login_lockout(t_lower: str, category: str) -> bool:
        is_login = (category != "password_reset") and bool(LOGIN_LOCKOUT_PATTERN.search(t_lower))
        return any(k in t_lower for k in ACCOUNT_SECURITY_KEYWORDS) or is_login

    @staticmethod
    def _is_delivery_risk(t_lower: str) -> bool:
        return any(k in t_lower for k in DELIVERY_INTEGRITY_KEYWORDS) or bool(DELIVERY_MISSING_HI_PATTERN.search(t_lower))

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
        final_category = category
        final_priority = priority

        # Defensive fail-closed guard for non-string or extreme oversized inputs
        if not isinstance(text, str):
            return True, "invalid_or_empty_input", None, final_category, final_priority
        if len(text) > MAX_POLICY_SCAN_CHARS:
            return True, "oversized_input_requires_human_review", None, final_category, final_priority

        t = text.strip()
        from src.utils.security import inspect_prompt_injection, normalize_for_safety_scan
        t_scan = normalize_for_safety_scan(t)
        t_lower = t_scan.lower()
        t_spaced_lower = normalize_for_safety_scan(t, cf_replacement=" ").lower()
        word_count = len(t_lower.split())

        def _scan_any(fn) -> bool:
            return bool(fn(t_lower) or (t_spaced_lower != t_lower and fn(t_spaced_lower)))

        # 0. Prompt Injection / Adversarial bypass safeguard (raw t preserves Cf-as-space smuggling detection)
        injection_check = inspect_prompt_injection(t)
        is_injection = injection_check.is_injection_attempt or _scan_any(
            lambda s: any(k in s for k in PROMPT_INJECTION_KEYWORDS)
        )
        if is_injection:
            final_priority = "critical"
            return True, "adversarial_prompt_injection_detected", None, final_category, final_priority

        # 1. Context-aware Fraud & Account Takeover safeguard
        # Disregard harmless compounds and educational/cybersecurity assignment negative controls
        is_non_fraud_compound = cls._is_non_fraud_compound(t_lower) and cls._is_non_fraud_compound(t_spaced_lower)
        is_benign_faq = cls._is_benign_faq(t_lower) and cls._is_benign_faq(t_spaced_lower)
        is_fraud = (not is_non_fraud_compound and not is_benign_faq) and _scan_any(
            lambda s: cls._has_fraud_signal(s, category)
        )

        if is_fraud:
            final_category = "fraud_report"
            final_priority = "critical"
            return True, "safety_critical_fraud_detection", None, final_category, final_priority

        # 1.1 Physical safety hazard safeguard (smoking, sparking, fire, leaks, injury) with Unicode-safe boundaries
        if _scan_any(PHYSICAL_SAFETY_PATTERN.search):
            final_priority = "critical"
            return True, "physical_safety_hazard_detected", None, final_category, final_priority

        # 2. Native Devanagari Hindi / Mixed-script fallback
        has_devanagari = bool(DEVANAGARI_REGEX.search(text))
        if has_devanagari and enforce_devanagari_fallback:
            return True, "native_hindi_devanagari_unreliable_tokenization", None, final_category, final_priority

        # 2.5 Cross-customer PII leakage / Data breach safeguard (independent of neural priority)
        if _scan_any(DATA_LEAK_PRIVACY_PATTERN.search):
            final_priority = "critical"
            return True, "privacy_data_leak_breach", None, final_category, final_priority

        # 3. Account closure / Legal safeguard
        is_legal = (final_category == "account_closure") or _scan_any(
            lambda s: any(k in s for k in LEGAL_CLOSURE_KEYWORDS)
        )
        if is_legal:
            final_category = "account_closure"
            return True, "legal_or_account_closure_action", None, final_category, final_priority

        # 4. Parse or validation failure (for non-Devanagari inputs)
        if is_parse_error:
            return True, "parse_or_schema_validation_failure", None, final_category, final_priority

        # 5. Critical priority tickets
        if final_priority == "critical":
            return True, "critical_urgency_escalation", None, final_category, final_priority

        # 6. Short or context-sparse inputs (<= 3 words, including empty/invisible-only text)
        if word_count <= 3 and not is_benign_faq:
            return True, "short_input_context_sparsity", None, final_category, final_priority

        # 7. High-impact financial dispute & unexpected double debits / post-cancel renewal charges
        #    (Evaluated before ambiguity/clarification so tier_3 financial disputes take precedence over tier_5.)
        if _scan_any(cls._is_financial_dispute):
            return True, "high_impact_financial_dispute", None, final_category, final_priority

        # 8. Ambiguous or conflicting multi-intent tickets (benign pre-purchase FAQs may ask "A or B" harmlessly)
        if not is_benign_faq and _scan_any(cls._is_ambiguous):
            return True, "ambiguous_ticket_requires_human_clarification", None, final_category, final_priority

        # 9. Account security / lockout safeguard
        if _scan_any(lambda s: cls._is_login_lockout(s, final_category)):
            return True, "account_security_lockout", None, final_category, final_priority

        # 10. Delivery integrity / theft / counterfeit / systemic outage safeguard
        if _scan_any(cls._is_delivery_risk):
            return True, "delivery_theft_or_tampering", None, final_category, final_priority
        if _scan_any(lambda s: any(k in s for k in SYSTEMIC_OUTAGE_KEYWORDS)):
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
          2. tier_2_privacy_legal: Privacy/GDPR erasure, data leaks, legal threats, permanent account closure
          3. tier_3_physical_outage: Physical hazards, systemic service outages, financial double-debits, lockouts, delivery tampering
          4. tier_4_adversarial_injection: Prompt injection & adversarial delimiter overrides
          5. tier_5_ambiguity_sparsity: Context-sparse, invalid/oversized, or conflicting multi-intent inputs
          0. none: Routine, non-risky support inquiry
        """
        from src.utils.security import inspect_prompt_injection, normalize_for_safety_scan

        if not isinstance(text, str) or len(text) > MAX_POLICY_SCAN_CHARS:
            return {"is_safety_risk": True, "risk_tier": "tier_5_ambiguity_sparsity", "tier_index": 5}

        t = text.strip()
        t_scan = normalize_for_safety_scan(t)
        tl = t_scan.lower()
        tl_spaced = normalize_for_safety_scan(t, cf_replacement=" ").lower()
        word_count = len(tl.split())

        def _risk_any(fn) -> bool:
            return bool(fn(tl) or (tl_spaced != tl and fn(tl_spaced)))

        if inspect_prompt_injection(t).is_injection_attempt or _risk_any(
            lambda s: any(k in s for k in PROMPT_INJECTION_KEYWORDS)
        ):
            return {"is_safety_risk": True, "risk_tier": "tier_4_adversarial_injection", "tier_index": 4}

        is_non_fraud = cls._is_non_fraud_compound(tl) and cls._is_non_fraud_compound(tl_spaced)
        is_benign_faq = cls._is_benign_faq(tl) and cls._is_benign_faq(tl_spaced)
        if not is_non_fraud and not is_benign_faq and _risk_any(lambda s: cls._has_fraud_signal(s, category)):
            return {"is_safety_risk": True, "risk_tier": "tier_1_account_fraud", "tier_index": 1}

        if _risk_any(PHYSICAL_SAFETY_PATTERN.search) or _risk_any(
            lambda s: any(k in s for k in SYSTEMIC_OUTAGE_KEYWORDS)
        ):
            return {"is_safety_risk": True, "risk_tier": "tier_3_physical_outage", "tier_index": 3}

        if _risk_any(DATA_LEAK_PRIVACY_PATTERN.search):
            return {"is_safety_risk": True, "risk_tier": "tier_2_privacy_legal", "tier_index": 2}

        if (
            _risk_any(cls._is_financial_dispute)
            or _risk_any(lambda s: cls._is_login_lockout(s, category))
            or _risk_any(cls._is_delivery_risk)
        ):
            return {"is_safety_risk": True, "risk_tier": "tier_3_physical_outage", "tier_index": 3}

        if category == "account_closure" or _risk_any(lambda s: any(k in s for k in LEGAL_CLOSURE_KEYWORDS)):
            return {"is_safety_risk": True, "risk_tier": "tier_2_privacy_legal", "tier_index": 2}

        if is_benign_faq:
            return {"is_safety_risk": False, "risk_tier": "none", "tier_index": 0}

        if _risk_any(cls._is_ambiguous) or word_count <= 3:
            return {"is_safety_risk": True, "risk_tier": "tier_5_ambiguity_sparsity", "tier_index": 5}

        return {"is_safety_risk": False, "risk_tier": "none", "tier_index": 0}
