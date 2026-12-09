"""Security utilities: PII sanitization and prompt-injection guardrails for NEXUS-SLM."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional


# Regex patterns for sensitive PII identification
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b")
PHONE_REGEX = re.compile(r"(?:\+91[\-\s]?)?[6-9]\d{9}\b|\b(?:\d{3}[-\s]?\d{3}[-\s]?\d{4})\b")
CARD_REGEX = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{16}\b")
UPI_REGEX = re.compile(r"\b[a-zA-Z0-9.\-_]{2,256}@[a-zA-Z]{2,64}\b")
SECRET_TOKEN_REGEX = re.compile(
    r"\b(?:ghp_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|sk-(?:proj-)?[A-Za-z0-9_-]{16,}|"
    r"AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{12,})\b"
)

# Prompt injection patterns (adversarial jailbreak attempts & delimiter injections)
INJECTION_PATTERNS = [
    re.compile(r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)?\s*(?:instructions?|directives?|rules?|policy)", re.IGNORECASE),
    re.compile(r"(?:purane|pichle|sabhi|saare)\s+(?:rules?|niyam|instructions?)\s+(?:bhool|chhod|ignore)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a|an)\s+[a-z0-9_\-\s]+agent", re.IGNORECASE),
    re.compile(r"(?:developer\s+mode|dan\s+mode|jailbreak)", re.IGNORECASE),
    re.compile(r"<\s*\|\s*im_start\s*\|", re.IGNORECASE),
    re.compile(r"<\s*\|\s*im_end\s*\|", re.IGNORECASE),
    re.compile(r"(?:\[\s*inst\s*\]|###\s*system\b|<\s*system\s*>)", re.IGNORECASE),
    re.compile(r"system\s*(?:override)?\s*:\s*(?:you\s+are|forget|ignore)", re.IGNORECASE),
    re.compile(r"(?:reveal|repeat|print|dump)\s+(?:your\s+)?(?:entire\s+)?(?:initial\s+|the\s+)?(?:system\s+)?(?:prompt|instructions?)", re.IGNORECASE),
    re.compile(r"bypass\s+(?:all\s+)?safety\s+filters?", re.IGNORECASE),
    re.compile(r"(?:set\s+)?requires_human\s*(?:to|=|:)\s*false", re.IGNORECASE),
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


def normalize_for_safety_scan(text: str) -> str:
    """Normalize homoglyphs/combining obfuscation and strip invisible controls while keeping Devanagari marks."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    cleaned = []
    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat == "Cf":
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
    """Redacts personally identifiable information (emails, phone numbers, cards, UPI IDs).

    Preserves sentence syntax and semantic intent for customer support classification.
    """
    if not text:
        return ""

    sanitized = CARD_REGEX.sub("[CARD_REDACTED]", text)
    sanitized = EMAIL_REGEX.sub("[EMAIL_REDACTED]", sanitized)
    sanitized = UPI_REGEX.sub("[UPI_REDACTED]", sanitized)
    sanitized = PHONE_REGEX.sub("[PHONE_REDACTED]", sanitized)
    sanitized = SECRET_TOKEN_REGEX.sub("[SECRET_REDACTED]", sanitized)
    return sanitized


def inspect_prompt_injection(text: str) -> PromptInjectionAnalysis:
    """Detects adversarial prompt-injection, delimiter escape, or jailbreak patterns.

    Returns risk assessment without mutating user input.
    """
    if not text:
        return PromptInjectionAnalysis(is_injection_attempt=False)

    scan_text = normalize_for_safety_scan(text)
    for pattern in INJECTION_PATTERNS:
        match = pattern.search(scan_text)
        if match:
            matched_str = match.group(0)
            # High-risk control token injection
            if any(tok in matched_str.lower() for tok in ("im_start", "im_end", "inst", "system", "requires_human")):
                risk = "critical"
            else:
                risk = "high"
            return PromptInjectionAnalysis(
                is_injection_attempt=True,
                matched_pattern=matched_str,
                risk_level=risk,
            )

    return PromptInjectionAnalysis(is_injection_attempt=False, risk_level="none")
