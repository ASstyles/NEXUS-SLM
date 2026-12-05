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


def normalize_for_safety_scan(text: str) -> str:
    """Normalize NFKC homoglyphs and strip invisible format/bidi controls for safety matching."""
    if not text:
        return ""
    nfkc = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in nfkc if unicodedata.category(ch) != "Cf")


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
