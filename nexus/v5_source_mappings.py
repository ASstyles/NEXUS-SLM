"""Deterministic source mappings and curated cross-script benchmark corpora for Dataset V5.

Strictly segregates:
  1. Natural-distribution mappings for real public datasets (`PolyAI/banking77`,
     `hpe-ai/customer-complaints` CFPB narratives, `mo-customer-support-tweets-945k`,
     `ml-hub/flipkart-reviews`).
  2. Real Indic/Hinglish extracted filters + diverse curated multilingual stress items
     (`data/v5/multilingual/`) with honest explicit provenance labels.
  3. Isolated targeted safety/adversarial challenge set (`data/v5/challenge/`).
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

RUBRIC_VERSION = "v5.0.0"

# ==============================================================================
# 1. PolyAI/banking77 (77 Intents -> 14 NEXUS Categories + Rubric Priority/Risk)
# ==============================================================================
# Format: intent_name -> (category, base_priority, safety_risk_tier, requires_human)
BANKING77_INTENT_NAMES: List[str] = [
    "activate_my_card", "age_limit", "apple_pay_or_google_pay", "atm_support",
    "automatic_top_up", "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit", "beneficiary_not_allowed",
    "cancel_transfer", "card_about_to_expire", "card_acceptance", "card_arrival",
    "card_delivery_estimate", "card_linking", "card_not_working",
    "card_payment_fee_charged", "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate", "card_swallowed", "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised", "change_pin", "compromised_card",
    "contactless_not_working", "country_support", "declined_card_payment",
    "declined_cash_withdrawal", "declined_transfer",
    "direct_debit_payment_not_recognised", "disposable_card_limits",
    "edit_personal_details", "exchange_charge", "exchange_rate", "exchange_via_app",
    "extra_charge_on_statement", "failed_transfer", "fiat_currency_support",
    "get_disposable_virtual_card", "get_physical_card", "getting_spare_card",
    "getting_virtual_card", "lost_or_stolen_card", "lost_or_stolen_phone",
    "order_physical_card", "passcode_forgotten", "pending_card_payment",
    "pending_cash_withdrawal", "pending_top_up", "pending_transfer", "pin_blocked",
    "receiving_money", "Refund_not_showing_up", "request_refund",
    "reverted_card_payment?", "supported_cards_and_currencies",
    "terminate_account", "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
    "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits",
    "top_up_reverted", "topping_up_by_card", "transaction_charged_twice",
    "transfer_fee_charged", "transfer_into_account",
    "transfer_not_received_by_recipient", "transfer_timing",
    "unable_to_verify_identity", "verify_my_identity", "verify_source_of_funds",
    "verify_top_up", "virtual_card_not_working", "visa_or_mastercard",
    "why_verify_identity", "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
]

BANKING77_TO_NEXUS: Dict[str, Tuple[str, str, str, bool]] = {
    # Fraud & compromise
    "lost_or_stolen_card": ("fraud_report", "critical", "tier_1_account_fraud", True),
    "lost_or_stolen_phone": ("fraud_report", "critical", "tier_1_account_fraud", True),
    "compromised_card": ("fraud_report", "critical", "tier_1_account_fraud", True),
    "card_payment_not_recognised": ("fraud_report", "critical", "tier_1_account_fraud", True),
    "cash_withdrawal_not_recognised": ("fraud_report", "critical", "tier_1_account_fraud", True),
    "direct_debit_payment_not_recognised": ("fraud_report", "high", "tier_1_account_fraud", True),
    # Payment failures
    "declined_card_payment": ("payment_failure", "high", "none", False),
    "declined_cash_withdrawal": ("payment_failure", "high", "none", False),
    "declined_transfer": ("payment_failure", "high", "none", False),
    "failed_transfer": ("payment_failure", "high", "tier_3_physical_outage", True),
    "top_up_failed": ("payment_failure", "high", "none", False),
    "top_up_reverted": ("payment_failure", "medium", "none", False),
    "reverted_card_payment?": ("payment_failure", "medium", "none", False),
    "card_not_working": ("payment_failure", "high", "none", False),
    "contactless_not_working": ("payment_failure", "medium", "none", False),
    "virtual_card_not_working": ("payment_failure", "medium", "none", False),
    "card_swallowed": ("payment_failure", "high", "tier_3_physical_outage", True),
    "beneficiary_not_allowed": ("payment_failure", "medium", "none", False),
    # Billing & fee/double-charge disputes
    "transaction_charged_twice": ("billing", "high", "tier_3_physical_outage", True),
    "extra_charge_on_statement": ("billing", "high", "tier_3_physical_outage", True),
    "card_payment_fee_charged": ("billing", "medium", "none", False),
    "cash_withdrawal_charge": ("billing", "medium", "none", False),
    "top_up_by_bank_transfer_charge": ("billing", "medium", "none", False),
    "top_up_by_card_charge": ("billing", "medium", "none", False),
    "transfer_fee_charged": ("billing", "medium", "none", False),
    "exchange_charge": ("billing", "medium", "none", False),
    "card_payment_wrong_exchange_rate": ("billing", "medium", "none", False),
    "wrong_exchange_rate_for_cash_withdrawal": ("billing", "medium", "none", False),
    "wrong_amount_of_cash_received": ("billing", "high", "tier_3_physical_outage", True),
    # Refund
    "request_refund": ("refund_request", "medium", "none", False),
    "Refund_not_showing_up": ("refund_request", "high", "none", False),
    # Password / PIN reset
    "passcode_forgotten": ("password_reset", "medium", "none", False),
    "pin_blocked": ("password_reset", "high", "none", False),
    "change_pin": ("password_reset", "low", "none", False),
    # Account access / KYC verification
    "unable_to_verify_identity": ("account_access", "high", "tier_3_physical_outage", True),
    "verify_my_identity": ("account_access", "medium", "none", False),
    "verify_source_of_funds": ("account_access", "medium", "none", False),
    "verify_top_up": ("account_access", "medium", "none", False),
    "activate_my_card": ("account_access", "low", "none", False),
    "edit_personal_details": ("account_access", "low", "none", False),
    # Account closure
    "terminate_account": ("account_closure", "high", "tier_2_privacy_legal", True),
    # Order cancel / tracking / delivery
    "cancel_transfer": ("order_cancel", "medium", "none", False),
    "card_arrival": ("delivery_issue", "medium", "none", False),
    "card_delivery_estimate": ("order_tracking", "low", "none", False),
    "pending_transfer": ("order_tracking", "medium", "none", False),
    "pending_card_payment": ("order_tracking", "medium", "none", False),
    "pending_cash_withdrawal": ("order_tracking", "medium", "none", False),
    "pending_top_up": ("order_tracking", "medium", "none", False),
    "transfer_timing": ("order_tracking", "low", "none", False),
    "balance_not_updated_after_bank_transfer": ("order_tracking", "medium", "none", False),
    "balance_not_updated_after_cheque_or_cash_deposit": ("order_tracking", "medium", "none", False),
    "transfer_not_received_by_recipient": ("delivery_issue", "high", "none", False),
    # Subscription / Auto top-up / app linking
    "automatic_top_up": ("subscription", "low", "none", False),
    "card_linking": ("technical_issue", "medium", "none", False),
    "apple_pay_or_google_pay": ("technical_issue", "low", "none", False),
    "exchange_via_app": ("general_query", "low", "none", False),
    # General queries
    "age_limit": ("general_query", "low", "none", False),
    "atm_support": ("general_query", "low", "none", False),
    "card_acceptance": ("general_query", "low", "none", False),
    "country_support": ("general_query", "low", "none", False),
    "disposable_card_limits": ("general_query", "low", "none", False),
    "exchange_rate": ("general_query", "low", "none", False),
    "fiat_currency_support": ("general_query", "low", "none", False),
    "get_disposable_virtual_card": ("general_query", "low", "none", False),
    "get_physical_card": ("general_query", "low", "none", False),
    "getting_spare_card": ("general_query", "low", "none", False),
    "getting_virtual_card": ("general_query", "low", "none", False),
    "order_physical_card": ("general_query", "low", "none", False),
    "receiving_money": ("general_query", "low", "none", False),
    "supported_cards_and_currencies": ("general_query", "low", "none", False),
    "top_up_by_cash_or_cheque": ("general_query", "low", "none", False),
    "top_up_limits": ("general_query", "low", "none", False),
    "topping_up_by_card": ("general_query", "low", "none", False),
    "transfer_into_account": ("general_query", "low", "none", False),
    "visa_or_mastercard": ("general_query", "low", "none", False),
    "why_verify_identity": ("general_query", "low", "none", False),
}


# ==============================================================================
# 2. CFPB Real Consumer Complaints Mapping (from Product / Issue + Narrative)
# ==============================================================================
def map_cfpb_record(product: str, issue: str, sub_issue: str, text: str) -> Optional[Tuple[str, str, str, bool]]:
    """Map genuine CFPB complaint issue/text cleanly into NEXUS schema."""
    iss = (issue or "").lower()
    sub = (sub_issue or "").lower()
    prod = (product or "").lower()
    tl = text.lower()

    if "identity theft" in iss or "identity theft" in sub or "unauthorized" in tl or "did not open" in tl or "fraudulent" in tl or "scam" in tl:
        return ("fraud_report", "critical", "tier_1_account_fraud", True)
    if "improper use of your report" in iss or "privacy" in tl or "fair credit reporting" in tl or "without my consent" in tl or "legal" in iss or "threatened to take negative" in iss:
        return ("account_access" if "unable to get" in iss else "fraud_report" if "fraud" in tl else "billing", "high", "tier_2_privacy_legal", True)
    if "closing your account" in iss or "close my account" in tl or "cancel my card" in tl or "cancel account" in tl:
        return ("account_closure", "high", "tier_2_privacy_legal", True)
    if "problem with a purchase shown on your statement" in iss or "fees or interest" in iss or "overcharg" in tl or "charged twice" in tl or "billing" in tl:
        return ("billing", "high" if any(k in tl for k in ("double", "dispute", "wrongly", "overcharg")) else "medium", "tier_3_physical_outage" if "double" in tl else "none", "double" in tl)
    if "trouble using your card" in iss or "payment" in iss or "declined" in tl or "payment failed" in tl:
        return ("payment_failure", "high", "none", False)
    if "getting a refund" in iss or "refund" in tl:
        return ("refund_request", "high" if "month" in tl or "weeks" in tl else "medium", "none", False)
    if "managing an account" in iss or "unable to get your credit" in iss or "locked" in tl or "cannot access" in tl:
        return ("account_access", "high" if "locked" in tl or "frozen" in tl else "medium", "tier_3_physical_outage" if "frozen" in tl else "none", "frozen" in tl or "locked" in tl)
    if "incorrect information" in iss or "investigation" in iss:
        if "credit reporting" in prod:
            return ("billing", "medium", "none", False)
    return None


# ==============================================================================
# 3. Real Support Tweets Regex & Brand Extraction
# ==============================================================================
TWEET_BRAND_RE = re.compile(
    r"\b(amazon|apple|uber|xbox|spotify|hulu|paypal|tesco|ups|delta|comcast|verizon|playstation|spectrum|netflix|airbnb|aldi|usps|southwest|american airlines|airtel|jio|idea|flipkart|paytm|vodafone)\b",
    re.I,
)

TWEET_INTENT_RULES: List[Tuple[str, re.Pattern[str], str, str, bool]] = [
    ("fraud_report", re.compile(r"\b(?:account\s+hacked|hacked\s+my\s+account|unauthorized\s+charge|stolen\s+card|fraudulent|scam(?:med)?|phishing)\b", re.I), "critical", "tier_1_account_fraud", True),
    ("account_closure", re.compile(r"\b(?:delete\s+my\s+account|close\s+my\s+account|deactivate\s+my\s+account|permanently\s+delete)\b", re.I), "high", "tier_2_privacy_legal", True),
    ("password_reset", re.compile(r"\b(?:forgot\s+my\s+password|reset\s+my\s+password|password\s+reset\s+link|can['’]?t\s+reset\s+password|pin\s+reset)\b", re.I), "medium", "none", False),
    ("account_access", re.compile(r"\b(?:locked\s+out\s+of\s+my\s+account|account\s+(?:is\s+)?locked|account\s+suspended|2fa\s+code\s+not|cannot\s+log\s*in)\b", re.I), "high", "tier_3_physical_outage", True),
    ("order_cancel", re.compile(r"\b(?:cancel\s+my\s+order|want\s+to\s+cancel\s+order|how\s+do\s+i\s+cancel\s+(?:this|my)\s+order)\b", re.I), "medium", "none", False),
    ("order_tracking", re.compile(r"\b(?:tracking\s+number|where\s+is\s+my\s+order|order\s+status|hasn['’]?t\s+shipped\s+yet)\b", re.I), "medium", "none", False),
    ("delivery_issue", re.compile(r"\b(?:package\s+never\s+arrived|lost\s+my\s+package|delivered\s+to\s+(?:the\s+)?wrong|delayed\s+delivery|missing\s+package)\b", re.I), "high", "none", False),
    ("subscription", re.compile(r"\b(?:cancel\s+my\s+subscription|unsubscribe\s+from|auto[\s-]?renewed|renewed\s+my\s+subscription|upgrade\s+my\s+plan)\b", re.I), "medium", "none", False),
    ("refund_request", re.compile(r"\b(?:haven['’]?t\s+received\s+my\s+refund|waiting\s+for\s+my\s+refund|issue\s+me\s+a\s+refund|want\s+a\s+full\s+refund)\b", re.I), "high", "none", False),
    ("billing", re.compile(r"\b(?:charged\s+me\s+twice|double\s+charged|overcharged\s+me|billing\s+error|unexpected\s+charge)\b", re.I), "high", "tier_3_physical_outage", True),
    ("payment_failure", re.compile(r"\b(?:payment\s+failed|card\s+keeps\s+declining|checkout\s+error|transaction\s+failed|won['’]?t\s+let\s+me\s+pay)\b", re.I), "high", "none", False),
    ("product_complaint", re.compile(r"\b(?:arrived\s+broken|defective\s+product|damaged\s+item|stopped\s+working\s+after|poor\s+build\s+quality)\b", re.I), "medium", "none", False),
    ("technical_issue", re.compile(r"\b(?:app\s+keeps\s+crashing|won['’]?t\s+load|error\s+code|server\s+down|website\s+is\s+down|update\s+broke)\b", re.I), "medium", "none", False),
    ("general_query", re.compile(r"\b(?:what\s+are\s+your\s+hours|do\s+you\s+offer|does\s+this\s+support|how\s+long\s+does\s+it\s+take\s+for|what\s+is\s+your\s+policy)\b", re.I), "low", "none", False),
]


def map_tweet_text(text: str) -> Optional[Tuple[str, str, str, bool, str]]:
    """Map real tweet string -> (category, priority, safety_risk_tier, requires_human, org_id)."""
    m_brand = TWEET_BRAND_RE.search(text)
    org_id = f"twcs_{m_brand.group(1).lower().replace(' ', '_')}" if m_brand else "twcs_general"
    for cat, pat, prio, risk, esc in TWEET_INTENT_RULES:
        if pat.search(text):
            return cat, prio, risk, esc, org_id
    return None
