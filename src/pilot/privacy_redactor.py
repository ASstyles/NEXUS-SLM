"""Privacy, PII redaction, and secret sanitization module for NEXUS-SLM."""

import re
from typing import Dict, Tuple

# Compiled regex patterns for sensitive customer identifiers and secrets
CREDIT_CARD_REGEX = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
CVV_REGEX = re.compile(r"\b(cvv|cvc|security code)[:=\s]+(\d{3,4})\b", re.IGNORECASE)
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(r"\b(?:\+?(\d{1,3}))?[-.\s]?(\d{10}|\d{3}[-.\s]\d{3}[-.\s]\d{4})\b")
API_KEY_REGEX = re.compile(
    r"\b(?:bearer|token|api[_-]?key|secret)[:=\s]+([A-Za-z0-9_\-\.]{16,})\b|"
    r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|"
    r"\bgithub_pat_[A-Za-z0-9_]{20,}\b|"
    r"\bhf_[A-Za-z0-9]{20,}\b|"
    r"\bAIza[0-9A-Za-z\-_]{20,}\b|"
    r"\bAKIA[0-9A-Z]{16}\b|"
    r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_\-]{16,}\b|"
    r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b",
    re.IGNORECASE,
)
PRIVATE_KEY_REGEX = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
PASSWORD_REGEX = re.compile(r"\b(?:password|pwd|passcode)\s*(?:[:=]|is\b)\s*([^\s,;]{4,})\b", re.IGNORECASE)
PAN_REGEX = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
IFSC_REGEX = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
AADHAAR_REGEX = re.compile(r"(?<!\d)(?:\d{4}[\s-]\d{4}[\s-]\d{4}|\d{12})(?!\d)")
UPI_REGEX = re.compile(
    r"\b[a-zA-Z0-9._-]{2,}@(?:ok[a-z]+|ybl|ibl|axl|paytm|sbi|icici|hdfcbank|upi|apl)\b",
    re.IGNORECASE,
)
OTP_REGEX = re.compile(
    r"(?i)\b(otp|one[\s-]?time[\s-]?password|verification\s+code|pin)\b(\s*(?:is|:|=)?\s*)(\d{4,8})\b"
)
URL_REGEX = re.compile(r"https?://\S+", re.IGNORECASE)
BEARER_REGEX = re.compile(
    r"(?i)\b(?:bearer|jwt)\s+[a-zA-Z0-9\-._~+/]+=*|"
    r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
)
ACCOUNT_ID_REGEX = re.compile(
    r"\b(?:account|acct|customer|cust|user|member)[_\s-]*(?:id|no|number|#)?\s*[:=#]\s*[A-Za-z0-9_-]{4,32}\b|"
    r"\bbank\s+account(?:\s+number)?\s*(?:is|:|=)?\s*\d{9,18}\b",
    re.IGNORECASE,
)
ADDRESS_REGEX = re.compile(
    r"\b(?:address|shipping\s+address|billing\s+address|addr)\s*[:=]\s*[^.;\n]{8,120}(?:\.\s*(?=\d{5,6}\b)[^.;\n]{0,20})?|"
    r"\b\d{1,5}[A-Za-z]?\s+[A-Z][A-Za-z0-9.\s]{2,40}\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Nagar|Marg|Colony|Sector)\b(?:[,\s]+[A-Za-z\s]{2,30})?(?:\s+\d{5,6})?",
    re.IGNORECASE,
)
NAME_REGEX = re.compile(
    r"\b(?i:customer\s+name|full\s+name|name|signed|regards)\s*[:=]\s*([A-Z][a-z]{1,25}(?:\s+[A-Z][a-z]{1,25}){0,2})\b|"
    r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.)\s+([A-Z][a-z]{1,25}(?:\s+[A-Z][a-z]{1,25})?)\b"
)


class PrivacyRedactor:
    """Sanitizes ticket content by redacting PII, payment credentials, and secrets prior to inference/logging."""

    @classmethod
    def redact_sensitive_data(cls, text: str) -> Tuple[str, Dict[str, int]]:
        """
        Replaces sensitive personal and financial identifiers with safety tokens.
        Returns (sanitized_text, redaction_counts).
        """
        redactions = {
            "credit_card": 0,
            "cvv": 0,
            "email": 0,
            "phone": 0,
            "api_key": 0,
            "private_key": 0,
            "password": 0,
            "pan": 0,
            "ifsc": 0,
            "aadhaar": 0,
            "upi_vpa": 0,
            "otp": 0,
            "url": 0,
            "bearer_token": 0,
            "account_id": 0,
            "address": 0,
            "name": 0,
        }

        # 1. Redact CVV / CVC
        def _cvv_sub(match):
            redactions["cvv"] += 1
            return f"{match.group(1)}: [CVV_REDACTED]"
        sanitized = CVV_REGEX.sub(_cvv_sub, text)

        # 2. Redact Credit / Debit Card Numbers
        def _card_sub(match):
            digits = re.sub(r"\D", "", match.group(0))
            if 13 <= len(digits) <= 16:
                redactions["credit_card"] += 1
                return f"[CARD_REDACTED_ENDING_{digits[-4:]}]"
            return match.group(0)
        sanitized = CREDIT_CARD_REGEX.sub(_card_sub, sanitized)

        # 3. Redact API Keys / Bearer Tokens
        def _key_sub(match):
            redactions["api_key"] += 1
            return "[SECRET_TOKEN_REDACTED]"
        sanitized = API_KEY_REGEX.sub(_key_sub, sanitized)

        def _bearer_sub(match):
            redactions["bearer_token"] += 1
            return "[REDACTED_TOKEN]"
        sanitized = BEARER_REGEX.sub(_bearer_sub, sanitized)

        sanitized, n_pk = PRIVATE_KEY_REGEX.subn("[PRIVATE_KEY_REDACTED]", sanitized)
        redactions["private_key"] = n_pk

        # 4. Redact Passwords & OTPs
        def _pwd_sub(match):
            redactions["password"] += 1
            return "password: [PASSWORD_REDACTED]"
        sanitized = PASSWORD_REGEX.sub(_pwd_sub, sanitized)

        sanitized, n_otp = OTP_REGEX.subn(r"\1\2[REDACTED_OTP]", sanitized)
        redactions["otp"] = n_otp

        # 5. Redact PAN, UPI VPAs, Emails, Aadhaar & Phones (UPI before generic email)
        sanitized, n_pan = PAN_REGEX.subn("[REDACTED_PAN]", sanitized)
        redactions["pan"] = n_pan

        sanitized, n_ifsc = IFSC_REGEX.subn("[REDACTED_IFSC]", sanitized)
        redactions["ifsc"] = n_ifsc

        sanitized, n_upi = UPI_REGEX.subn("[REDACTED_UPI]", sanitized)
        redactions["upi_vpa"] = n_upi

        def _email_sub(match):
            redactions["email"] += 1
            return "[EMAIL_REDACTED]"
        sanitized = EMAIL_REGEX.sub(_email_sub, sanitized)

        sanitized, n_aadhaar = AADHAAR_REGEX.subn("[REDACTED_AADHAAR]", sanitized)
        redactions["aadhaar"] = n_aadhaar

        def _phone_sub(match):
            redactions["phone"] += 1
            return "[PHONE_REDACTED]"
        sanitized = PHONE_REGEX.sub(_phone_sub, sanitized)

        sanitized, n_url = URL_REGEX.subn("[REDACTED_URL]", sanitized)
        redactions["url"] = n_url

        # 6. Redact Explicit Person Names, Account IDs, and Postal Addresses
        sanitized, n_name = NAME_REGEX.subn("[REDACTED_NAME]", sanitized)
        redactions["name"] = n_name

        sanitized, n_acct = ACCOUNT_ID_REGEX.subn("[REDACTED_ACCOUNT_ID]", sanitized)
        redactions["account_id"] = n_acct

        sanitized, n_addr = ADDRESS_REGEX.subn("[REDACTED_ADDRESS]", sanitized)
        redactions["address"] = n_addr

        return sanitized, redactions

    @classmethod
    def sanitize_metadata(cls, metadata: object) -> Dict[str, object]:
        """Recursively redact PII strings inside structured ingestion metadata."""
        if not isinstance(metadata, dict):
            return {}
        out: Dict[str, object] = {}
        for k, v in metadata.items():
            key_str = str(k)[:64]
            if isinstance(v, str):
                cleaned, _ = cls.redact_sensitive_data(v)
                out[key_str] = cleaned[:512]
            elif isinstance(v, dict):
                out[key_str] = cls.sanitize_metadata(v)
            elif isinstance(v, list):
                out[key_str] = [
                    cls.redact_sensitive_data(x)[0][:256] if isinstance(x, str) else x
                    for x in v[:50]
                ]
            else:
                out[key_str] = v
        return out
