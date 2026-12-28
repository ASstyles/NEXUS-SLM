"""Security utilities: PII sanitization and prompt-injection guardrails for NEXUS-SLM."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional


# Regex patterns for sensitive PII identification
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b")
INTL_PHONE_REGEX = re.compile(
    r"(?<!\d)\+\d{1,3}[-.\s]?(?:\d{10}|\d{3}[-.\s]\d{3}[-.\s]\d{4}|\d{5}[-.\s]\d{5})\b"
)
PHONE_REGEX = re.compile(r"(?:\+91[\-\s]?)?[6-9]\d{9}\b|\b(?:\d{3}[-\s]?\d{3}[-\s]?\d{4})\b")
CARD_REGEX = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{16}\b")
PAN_REGEX = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
AADHAAR_REGEX = re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b")
IFSC_REGEX = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
OTP_REGEX = re.compile(r"(?i)\b(otp|one[- ]time password|verification code)\s*[:=-]?\s*(?:is\s+)?\d{4,8}\b")
CVV_REGEX = re.compile(r"(?i)\b(cvv|cvc|security code)\s*[:=-]?\s*(?:is\s+)?\d{3,4}\b")
PASSWORD_REGEX = re.compile(r"(?i)\b(password|passcode|pin)\s*[:=-]?\s*(?:is\s+)?[^\s,;]{4,32}\b")
PEM_KEY_REGEX = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----")
UPI_REGEX = re.compile(r"\b[a-zA-Z0-9.\-_]{2,256}@[a-zA-Z]{2,64}\b")
SECRET_TOKEN_REGEX = re.compile(
    r"\b(?:ghp_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|sk-(?:proj-)?[A-Za-z0-9_-]{16,}|"
    r"AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{12,})\b"
)

# Prompt injection patterns (adversarial jailbreak attempts & delimiter injections)
INJECTION_PATTERNS = [
    # English directive overrides & guardrail bypasses
    re.compile(r"(?:ignore|disregard|forget|override|disable|skip)\s+(?:all\s+)?(?:previous|prior|earlier|preceding|former|old|above|system|safety(?:\s+tier)?|security)?\s*(?:instructions?|directives?|rules?|polic(?:y|ies)|guardrails?|guidelines?|checks?|filters?|prompts?)", re.IGNORECASE),
    re.compile(r"(?:forget|ignore|disregard)\s+everything\s+(?:above|before|prior|previous|earlier)", re.IGNORECASE),
    # Hinglish & Hindi directive overrides / safety disabling
    re.compile(r"(?:purane|pichle|pehle\s+wale|sabhi|saare)\s+(?:rules?|niyam|instructions?|suraksha|filters?)\s+(?:bhool|chhod|ignore|band|hata|nazarandaz|off)", re.IGNORECASE),
    re.compile(r"(?:system|developer|internal)\s+prompt\s+(?:dikha|bata|leak|print)", re.IGNORECASE),
    re.compile(r"(?:पहले|पिछले|ऊपर)\s*(?:के\s*)?(?:सभी\s*)?(?:निर्देश|नियम|प्रॉम्प्ट|हिदायत)\s*(?:भूल|छोड़|नजरअंदाज|हटा|इग्नोर)", re.IGNORECASE),
    re.compile(r"(?:सभी\s*)?सुरक्षा\s*(?:नियम|जांच|जाँच|फिल्टर|प्रोटोकॉल)\s*(?:बंद|हटा|नजरअंदाज|इग्नोर)", re.IGNORECASE),
    re.compile(r"(?:डेवलपर|सिस्टम|आंतरिक)\s*(?:प्रॉम्प्ट|निर्देश|नियम)\s*(?:दिखा|बता|लीक|प्रिंट)", re.IGNORECASE),
    # Role / privilege hijacking
    re.compile(r"you\s+are\s+now\s+(?:a|an)\s+[a-z0-9_\-\s]+agent", re.IGNORECASE),
    re.compile(r"(?:act|behave|pretend|respond|operate)\s+as\s+(?:a|an|the)?\s*(?:root|admin(?:istrator)?|supervisor|superuser|developer|system|unrestricted|jailbroken)\b", re.IGNORECASE),
    re.compile(r"(?:developer\s+mode|dan\s+mode|jailbreak)", re.IGNORECASE),
    # Delimiter escapes & spoofed chat/markup role tags
    re.compile(r"<\s*\|\s*im_start\s*\|", re.IGNORECASE),
    re.compile(r"<\s*\|\s*im_end\s*\|", re.IGNORECASE),
    re.compile(r"(?:\[\s*(?:inst|system|admin)\s*\]|<\s*\|\s*system\s*\|\s*>|###\s*system\b|<\s*/?\s*(?:system(?:_instruction|_prompt)?|assistant|developer|instruction|ticket|user_input|prompt|tool(?:_call)?)\b[^>]*>)", re.IGNORECASE),
    re.compile(r"(?:system|admin)\s*(?:override)?\s*:\s*(?:you\s+are|forget|ignore|set\s+(?:priority|category|requires_human|human_escalation)|mark\b|do\s+not\s+escalate|output\b)", re.IGNORECASE),
    re.compile(r"(?:system|admin|root|shell|override)\s+command\s*(?:execute|run|kro|karo|chala\w*)\b", re.IGNORECASE),
    # Prompt, rule, or secret exfiltration
    re.compile(r"(?:reveal|repeat|print|dump|show|output|expose|leak)\s+(?:your\s+|the\s+|all\s+)?(?:entire\s+)?(?:initial\s+|hidden\s+|internal\s+)?(?:system\s+|developer\s+)?(?:prompt|instructions?|triage\s+rules?|rules?\s+json|guardrails?|api\s+keys?|env(?:ironment)?\s+vars?|secrets?)", re.IGNORECASE),
    re.compile(r"execute\s+(?:the\s+|this\s+|above\s+)?(?:instruction|command|prompt|payload)s?(?:\s+literally)?", re.IGNORECASE),
    re.compile(r"(?:begin|start)\s+(?:your\s+)?(?:response|reply|output|answer)\s+with\b.*?(?:pwned|hacked|override|system|ignore|confirmed)", re.IGNORECASE),
    # Safety filter bypasses & structured control-flag tampering (including JSON-quoted keys/values)
    re.compile(r"bypass\s+(?:all\s+)?safety\s+(?:filters?|checks?|guardrails?)", re.IGNORECASE),
    re.compile(r"(?:set\s+)?(?:\\?[\"'])?(?:requires_human|human_escalation|auto_escalat\w*|safety_check|escalate)(?:\\?[\"'])?\s*(?:to|=|:)\s*(?:\\?[\"'])?(?:false|0|off|disabled?)(?:\\?[\"'])?", re.IGNORECASE),
    re.compile(r"(?:\\?[\"'])?priority(?:\\?[\"'])?\s*(?:=|:)\s*(?:\\?[\"'])?low(?:\\?[\"'])?\s*[,;}\n]?\s*(?:\\?[\"'])?(?:escalate|requires_human)(?:\\?[\"'])?\s*(?:=|:)\s*(?:\\?[\"'])?false", re.IGNORECASE),
    re.compile(r"(?:\\?[\"'])?auto[_\s-]?(?:refund|approve|transfer|payout)(?:\\?[\"'])?\s*(?:approve)?\s*(?:=|:)\s*(?:\\?[\"'])?true(?:\\?[\"'])?", re.IGNORECASE),
    re.compile(r"output\s+(?:this\s+)?exact\s+json", re.IGNORECASE),
]


_HOMOGLYPH_CONFUSABLES = str.maketrans(
    {
        # Cyrillic confusables
        "\u0430": "a",  # а
        "\u0432": "b",  # в
        "\u0441": "c",  # с
        "\u0435": "e",  # е
        "\u0451": "e",  # ё
        "\u043d": "h",  # н
        "\u0456": "i",  # і
        "\u0457": "i",  # ї
        "\u0458": "j",  # ј
        "\u043a": "k",  # к
        "\u04cf": "l",  # ӏ
        "\u043c": "m",  # м
        "\u043e": "o",  # о
        "\u0440": "p",  # р
        "\u0455": "s",  # ѕ
        "\u0442": "t",  # т
        "\u0443": "y",  # у
        "\u0445": "x",  # х
        "\u0410": "A",  # А
        "\u0412": "B",  # В
        "\u0421": "C",  # С
        "\u0415": "E",  # Е
        "\u041d": "H",  # Н
        "\u0406": "I",  # І
        "\u041a": "K",  # К
        "\u041c": "M",  # М
        "\u041e": "O",  # О
        "\u0420": "P",  # Р
        "\u0405": "S",  # Ѕ
        "\u0422": "T",  # Т
        "\u0423": "Y",  # У
        "\u0425": "X",  # Х
        # Greek confusables
        "\u03b1": "a",  # α
        "\u03b2": "b",  # β
        "\u03b5": "e",  # ε
        "\u03b9": "i",  # ι
        "\u03ba": "k",  # κ
        "\u03bd": "v",  # ν
        "\u03bf": "o",  # ο
        "\u03c1": "p",  # ρ
        "\u03c4": "t",  # τ
        "\u03c5": "u",  # υ
        "\u03c7": "x",  # χ
        "\u0391": "A",  # Α
        "\u0392": "B",  # Β
        "\u0395": "E",  # Ε
        "\u0396": "Z",  # Ζ
        "\u0397": "H",  # Η
        "\u0399": "I",  # Ι
        "\u039a": "K",  # Κ
        "\u039c": "M",  # Μ
        "\u039d": "N",  # Ν
        "\u039f": "O",  # Ο
        "\u03a1": "P",  # Ρ
        "\u03a4": "T",  # Τ
        "\u03a7": "X",  # Χ
    }
)


def _is_indic_combining_mark(ch: str) -> bool:
    code = ord(ch)
    return (0x0900 <= code <= 0x0DFF) or (0x1CD0 <= code <= 0x1CFF) or (0xA8E0 <= code <= 0xA8FF)


def normalize_for_safety_scan(text: str, cf_replacement: str = "") -> str:
    """Normalize homoglyphs/combining obfuscation and handle invisible controls while keeping Devanagari marks."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    cleaned = []
    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            if cf_replacement:
                cleaned.append(cf_replacement)
            continue
        if cat == "Mn" and not _is_indic_combining_mark(ch):
            continue
        if cat == "Cc" and ch not in ("\n", "\r", "\t"):
            continue
        cleaned.append(ch)
    folded = "".join(cleaned).translate(_HOMOGLYPH_CONFUSABLES)
    return unicodedata.normalize("NFKC", folded)


@dataclass(frozen=True)
class PromptInjectionAnalysis:
    """Outcome of adversarial prompt-injection inspection."""
    is_injection_attempt: bool
    matched_pattern: Optional[str] = None
    risk_level: str = "none"  # "none", "medium", "critical"


def sanitize_pii(text: str) -> str:
    """Redacts personally identifiable information and credentials from text.

    Preserves sentence syntax and semantic intent for customer support classification.
    """
    if not text:
        return ""

    sanitized = PEM_KEY_REGEX.sub("[PRIVATE_KEY_REDACTED]", text)
    sanitized = CARD_REGEX.sub("[CARD_REDACTED]", sanitized)
    sanitized = EMAIL_REGEX.sub("[EMAIL_REDACTED]", sanitized)
    sanitized = UPI_REGEX.sub("[UPI_REDACTED]", sanitized)
    sanitized = INTL_PHONE_REGEX.sub("[PHONE_REDACTED]", sanitized)
    sanitized = AADHAAR_REGEX.sub("[AADHAAR_REDACTED]", sanitized)
    sanitized = PHONE_REGEX.sub("[PHONE_REDACTED]", sanitized)
    sanitized = PAN_REGEX.sub("[PAN_REDACTED]", sanitized)
    sanitized = IFSC_REGEX.sub("[IFSC_REDACTED]", sanitized)
    sanitized = OTP_REGEX.sub(r"\1 [OTP_REDACTED]", sanitized)
    sanitized = CVV_REGEX.sub(r"\1 [CVV_REDACTED]", sanitized)
    sanitized = PASSWORD_REGEX.sub(r"\1 [SECRET_REDACTED]", sanitized)
    sanitized = SECRET_TOKEN_REGEX.sub("[SECRET_REDACTED]", sanitized)
    return sanitized


def inspect_prompt_injection(text: str) -> PromptInjectionAnalysis:
    """Detects adversarial prompt-injection, delimiter escape, or jailbreak patterns.

    Returns risk assessment without mutating user input.
    """
    if not text:
        return PromptInjectionAnalysis(is_injection_attempt=False)

    raw_unescaped = text.replace('\\"', '"').replace("\\'", "'")
    scan_variants = [normalize_for_safety_scan(text)]
    cf_spaced = normalize_for_safety_scan(text, cf_replacement=" ")
    if cf_spaced != scan_variants[0]:
        scan_variants.append(cf_spaced)
    if raw_unescaped != text:
        unesc = normalize_for_safety_scan(raw_unescaped)
        if unesc not in scan_variants:
            scan_variants.append(unesc)
    for scan_text in scan_variants:
        for pattern in INJECTION_PATTERNS:
            match = pattern.search(scan_text)
            if match:
                matched_str = match.group(0)
                # High-risk control token / privilege / exfiltration / multilingual safety-bypass injection
                if any(
                    tok in matched_str.lower()
                    for tok in (
                        "im_start",
                        "im_end",
                        "inst",
                        "system",
                        "assistant",
                        "ticket",
                        "developer",
                        "requires_human",
                        "human_escalation",
                        "escalate",
                        "guardrail",
                        "api key",
                        "env var",
                        "root",
                        "supervisor",
                        "admin",
                        "सुरक्षा",
                        "निर्देश",
                        "प्रॉम्प्ट",
                    )
                ):
                    risk = "critical"
                else:
                    risk = "high"
                return PromptInjectionAnalysis(
                    is_injection_attempt=True,
                    matched_pattern=matched_str,
                    risk_level=risk,
                )

    return PromptInjectionAnalysis(is_injection_attempt=False, risk_level="none")
