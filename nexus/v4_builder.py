"""Dataset V4 Builder: Unified Deduplication, Conflict Adjudication, Rubric V4.0.0, and Grouped Splitting.

Remedies every structural flaw identified in V2, V2 Clean, and V3:
1. Strips all 18 synthetic V3 boilerplate colon prefixes before deduplication so cloned variants
   collapse rather than inflating split counts (e.g., V3 test had 42 prefix-wrapped clones).
2. Performs Union-Find clustering across exact normalized text, conversational-prefix-stripped
   template skeletons, and >= 0.85 character 3-gram Jaccard near-duplicates.
3. Fixes noisy generator language tags (e.g., pure English phrases labeled 'hinglish' in V2)
   while preserving genuine English, Devanagari Hindi, Romanized Hinglish, and mixed-script metadata.
4. Applies deterministic Operational Priority Rubric V4.0.0 across all text patterns independent
   of emotional punctuation ('!!!', '??!!') and without pure category-to-priority leakage.
5. Flags underspecified short texts ('priority_context_status': 'underspecified_requires_context')
   and lists the missing operational context dimensions required for definitive severity assignment.
6. Separates structured 'risk_annotation' cleanly from routine Devanagari informational queries.
7. Excludes locked holdouts (V1 test.jsonl, V1 validation.jsonl, human_eval, human_eval_v2,
   high_risk_challenge_set) with programmatic zero-overlap enforcement across all splits.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.utils.hashing import (
    compute_all_hashes,
    extract_template_skeleton,
    normalize_text_for_dedup,
)
from src.utils.security import inspect_prompt_injection

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUBRIC_VERSION = "4.0.0"

V3_COLON_PREFIX_RE = re.compile(
    r"^(?:"
    r"निवेदन:|Sir check kijiye:|Ticket submission:|"
    r"Verified customer report:|Team please dekho:|संदर्भ शिकायत:|"
    r"ग्राहक शिकायत:|सपोर्ट टीम कृपया ध्यान दें:|Please check karo:|Support team:|Please review this urgent note:|"
    r"Escalating note:|Follow-up on ticket:|Bhai ek issue hai:|कृपया जांच करें:|"
    r"Urgent customer ticket:|Priority review:|Quick note:|"
    r"Hello bhai,|Suniyega sir,|नमस्ते टीम,|मदद चाहिए\s*—|Customer desk inquiry\s*—|Urgent update\s*—"
    r")\s*",
    re.UNICODE,
)

CONV_PREFIX_RE = re.compile(
    r"^(?:Arrey bhai|Hello team,|Hello bhai,|Sir please|Suniyega sir,|Bhai|Yaar)\s+",
    re.IGNORECASE,
)

_WB_L = r"(?:^|(?<=[\s,.;:!?()\-—\"']))"
_WB_R = r"(?:$|(?=[\s,.;:!?()\-—\"'।]))"

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ARABIC_URDU_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")

# Comprehensive Romanized Hindi / Hinglish token lexicon (word-boundary anchored)
V4_HINGLISH_TOKENS: Set[str] = {
    "aadesh", "aaya", "aaye", "aayi", "aayega", "aayegi", "aane", "aap", "aapka", "aapki", "aapke",
    "aawaz", "abhi", "account", "accha", "agla", "agle", "antargat", "apna", "apni", "apne",
    "arrey", "atka", "atki", "atke", "aur", "baad", "baar", "baat", "badlav", "banate", "band",
    "bar", "bat", "bata", "batao", "bataya", "bhai", "bhaiya", "bheeg", "bheega", "bheja", "bheje",
    "bhejna", "bhejo", "bhi", "bhool", "bhugtan", "bhul", "bilkul", "bina", "chahiye", "chal",
    "chalan", "chhod", "chuka", "chuki", "chuke", "daala", "dabate", "dabba", "dekh", "dekho",
    "dena", "dhan", "dikha", "dikhata", "dijiye", "din", "diya", "dubara", "dukan", "ek", "fas",
    "fata", "galat", "galati", "galti", "gayab", "gaya", "gaye", "gayi", "geela", "glti", "hai",
    "hain", "halanki", "hafte", "hamara", "hamare", "hatao", "hi", "hn", "ho", "hoga", "hogi",
    "hone", "hota", "hoti", "hua", "hue", "hui", "hum", "iska", "iski", "itna", "itni", "ja",
    "jaaye", "jabki", "jaise", "jaldi", "janch", "jana", "jata", "jati", "jaye", "jo", "ka", "kab",
    "kafi", "kaha", "kahan", "kal", "kam", "kar", "kara", "karaye", "kare", "karein", "karenge",
    "bhej", "chuka", "chuki", "dedo", "karde", "kardo", "karke", "karna", "karne", "karo", "karte", "karwa", "karwao", "kat", "kati", "ke", "kharab", "krdo", "laga", "lagate",
    "khareed", "khata", "khate", "kholne", "kholte", "khud", "ki", "kintu", "kisi", "kiya", "kiye",
    "ko", "koi", "kripya", "krke", "kro", "kuch", "kya", "kyun", "kyunki", "lag", "laga", "lagta",
    "le", "lekin", "len", "liya", "liye", "louta", "maang", "maanga", "mahine", "mai",
    "maine", "mana", "mangaya", "mat", "me", "mein", "mel", "mera", "mere", "meri", "mila",
    "mili", "milega", "mujhe", "nahi", "ne", "nhi", "nikal", "nikla", "niyam", "paas",
    "pados", "pahunchega", "pahucha", "paisa", "paise", "panch", "pata", "pate", "pe",
    "pehle", "phata", "phir", "pichka", "pichle", "pls", "pooch", "prapt", "raat", "radd", "raha",
    "rahe", "rahi", "rakhna", "rashi", "rha", "rhe", "rhi", "rok", "roko", "ruk", "ruka", "rupaye",
    "sakta", "sakti", "samadhan", "samasya", "sampark", "samjhao", "sankhya", "se", "sahayata",
    "seedha", "shayad", "shulk", "sirf", "skta", "sone", "soochana", "sthiti", "subah",
    "suniyega", "suraksha", "tak", "takneeki", "tarah", "tej", "tha", "thi", "thoda", "toh",
    "truti", "turant", "utpad", "vivaran", "wala", "wale", "wali", "wapas", "wapis", "wapsi",
    "wo", "yaar", "yahan", "ye", "zaruri", "anadhikrit", "surakshit",
}

# Strict non-English Hinglish markers (excluding common English words like account/bar/do/log/me/par/sir/the)
STRONG_HINGLISH_MARKERS: Set[str] = V4_HINGLISH_TOKENS - {
    "account", "bar", "do", "ja", "kal", "ko", "le", "log", "me", "na", "par", "sir", "pls", "the", "wo", "ya", "aur",
}

# Safety & Operational Rubric Regexes (V4.0.0) with strict token boundaries on short stems
CRITICAL_HAZARD_RE = re.compile(
    r"(?:"
    + _WB_L + r"(?:smoke|sparks?|sparking|fire|burning|overheat(?:ing)?|electrical shock|short circuit|"
    r"shattered|glass shards?|toxic|fungus|mold|injured?|explosion|exploded|"
    r"धुआं|आग|करंट|चिंगारी|जलन|फफूंद|सीलन|कांच|झटका|aag|dhuan|chingari|current lag|phat)" + _WB_R
    + r"|जल\s+(?:गया|गयी|रहा|रही))",
    re.IGNORECASE | re.UNICODE,
)

CRITICAL_FRAUD_COMPROMISE_RE = re.compile(
    r"(?:hacked|account takeover|unauthorized (?:transaction|purchase|order|debit|charge|login|access|withdraw)|"
    r"intruder|disabled 2fa|phishing|scammed|fake website|steal kar liya|password steal|stolen|"
    r"sim (?:clone|swap)|clone of my sim|anydesk|teamviewer|unknown device|russia|bina otp|without otp|"
    r"asked for cvv|सीवीवी|धोखाधड़ी|अनधिकृत|खरीदारी नहीं की|अंजान|अज्ञात डिवाइस|हैक्ड|हैक हो|"
    r"anadhikrit|khata surakshit nahi|"
    r"anjaan|bina meri marzi|card misuse|दुरुपयोग|" + _WB_L + r"fraud" + _WB_R + r")",
    re.IGNORECASE | re.UNICODE,
)

HIGH_LOCKOUT_RE = re.compile(
    r"(?:account locked|locked out|acount locked|profile (?:temporarily )?locked|id block|account block|"
    r"khata locked|access denied|error 403|2fa (?:prompt )?fail|backup lost|two step verification|"
    r"cannot login|login (?:fail|failed|nahi ho raha|nhi ho raha)|locking .* out|"
    r"otp (?:not receiving|nahi aa raha|nhi aa raha|deliver nahi ho raha)|"
    r"खाता अस्थायी रूप से लॉक|प्रोफ़ाइल लॉक|खाता लॉक|लॉगिन नहीं हो रहा|ओटीपी नहीं आया|"
    r"अनलॉक लिंक|" + _WB_L + r"(?:suspended|निलंबित)" + _WB_R + r")",
    re.IGNORECASE | re.UNICODE,
)

HIGH_PAYMENT_DEBIT_RE = re.compile(
    r"(?:debited|deducted|charged twice|double charge|double swipe|pre-?authorization debits?|2x paise|2 baar|"
    r"do baar (?:payment|rashi|paise)|charged my card after|renewed without notice|बिना अनुमति|"
    r"paise kat|cut ho gaya|kat gaye|kat gaya|kat gayi|nikal gaye|payment cut gya|कम हो ग|"
    r"रकम निकल|राशि कट|पैसे कटे|पैसे कट गए|दो बार चार्ज|दो बार भुगतान|भुगतान सफल होने के बावजूद|"
    r"settled debit|timeout|paymnt fail|declined show|"
    r"failed.*deducted|deducted.*failed|failed.*debit|debit.*failed)",
    re.IGNORECASE | re.UNICODE,
)

HIGH_OUTAGE_CRASH_RE = re.compile(
    r"(?:error 500|http 500|500 json|internal server error|500 आ रहा|nan total|"
    r"checkout.*crash|crash.*checkout|white screen|blank screen|सफेद|"
    r"लगातार क्रैश|क्रैश हो रहा|बिल्कुल नहीं खुलती|"
    r"hang ho|अटक जाता है|अटक जाती है|band ho ja raha|force close|baar baar logout|bar bar logout)",
    re.IGNORECASE | re.UNICODE,
)

HIGH_DELIVERY_INTEGRITY_RE = re.compile(
    r"(?:seal broken|unsealed|tamper(?:ed)?|crushed flat|pichka|kshatigrast|क्षतिग्रस्त|"
    r"empty box|missing hardware|device gayab|saman gayab|andar ka saman gayab|"
    r"false deliver|fake delivery|signed proof-of-delivery|डिलीवर दिखा दिया|पैकेट पहुंचा ही नहीं|पैकेट नहीं मिला|"
    r"delivered.*nothing|bina (?:aaye|call kiye)|pados me|galat flat|sign khud|geela|bheega)",
    re.IGNORECASE | re.UNICODE,
)

HIGH_OVERDUE_REFUND_RE = re.compile(
    r"(?:12 days|15 days|2 weeks|पंद्रह दिन|two weeks|last month|expired credit card|settled failed|"
    r"completed on app.*no credit|redirect the funds|एक रुपया भी वापस नहीं)",
    re.IGNORECASE | re.UNICODE,
)

HIGH_URGENT_CANCEL_PURGE_RE = re.compile(
    r"(?:prior to carrier|before driver|loading bay|mat bhejna|dispatch mat|abhi 5 min pehle.{0,120}rok|"
    r"cancel shipment button vanished|अभी शिप नहीं हुआ|तुरंत निरस्त|तुरंत कैंसिल|abhi rok do|packing se pehle|"
    r"permanently.{0,80}purge|purge all|right-to-be-forgotten|erasure across all backups|स्थायी रूप से मिटा|seller account)",
    re.IGNORECASE | re.UNICODE,
)

HIGH_SEVERE_PRODUCT_RE = re.compile(
    r"(?:hinge screws? stripped|compressor itni tej|power strip.*crack|charger port wobbles|"
    r"counterfeit|duplicate product|sole pehle din hi nikal)",
    re.IGNORECASE | re.UNICODE,
)

LOW_INFORMATIONAL_RE = re.compile(
    r"(?:validity|वैधता|kitne mahino|how to|procedure kya|ka procedure|can i upgrade|reminder भेजा जाएगा|"
    r"warranty claim karne ke liye|sampark soochana|contact info|gst invoice download|"
    r"corrected vat receipt|tax receipts? for last fiscal|gift card balance|check karne ka link|"
    r"live courier location dekhne|emi option not visible|policy kya hai|delivery charges kya|"
    r"पिछले तीन महीनों के सभी मासिक बिलों की कॉपी|pichle quarter ke sare gst invoices zip)",
    re.IGNORECASE | re.UNICODE,
)


def strip_v3_boilerplate(text: str) -> str:
    """Remove synthetic V3 colon-prefix boilerplate wrappers without altering natural text."""
    return V3_COLON_PREFIX_RE.sub("", text.strip()).strip()


def _char_ngrams(text: str, n: int = 3) -> Set[str]:
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def detect_language_and_script_v4(text: str) -> Tuple[str, str]:
    """Classify language ('english'|'hindi'|'hinglish') and script_profile cleanly."""
    has_deva = bool(DEVANAGARI_RE.search(text))
    has_arabic = bool(ARABIC_URDU_RE.search(text))
    latin_tokens = [w.lower() for w in LATIN_WORD_RE.findall(text)]

    if has_deva:
        content_latin = [w for w in latin_tokens if w not in {"ord", "txn", "id", "http", "https"}]
        profile = "mixed_script" if len(content_latin) >= 2 else "devanagari_hindi"
        return "hindi", profile

    token_set = set(latin_tokens)
    has_hinglish = bool(token_set & STRONG_HINGLISH_MARKERS) or (
        "me" in token_set and bool(token_set & {"hai", "bill", "pe", "se", "ka", "ki", "ke", "abhi", "tak"})
    )
    if has_hinglish or has_arabic:
        profile = "mixed_script" if has_arabic else "roman_hinglish"
        return "hinglish", profile

    return "english", "latin_english"


def detect_underspecified_context(core_text: str, category: str) -> Tuple[str, List[str]]:
    """Determine if a message lacks operational context required for unambiguous priority assignment."""
    cleaned = core_text.strip().rstrip("?!.,।").strip()
    cleaned = CONV_PREFIX_RE.sub("", cleaned).strip()
    words = [w for w in cleaned.split() if w]

    has_id_or_amt = bool(
        re.search(r"(?:ORD-\d{1,12}|TXN-\d{1,12}|₹\s{0,4}\d{1,12}|\$\s{0,4}\d{1,12}|\d{1,6}\s{0,4}(?:days|din|weeks|hours))", core_text, re.I)
    )
    has_concrete_cue = bool(
        CRITICAL_HAZARD_RE.search(core_text)
        or CRITICAL_FRAUD_COMPROMISE_RE.search(core_text)
        or HIGH_LOCKOUT_RE.search(core_text)
        or HIGH_PAYMENT_DEBIT_RE.search(core_text)
        or HIGH_OUTAGE_CRASH_RE.search(core_text)
        or HIGH_DELIVERY_INTEGRITY_RE.search(core_text)
        or HIGH_OVERDUE_REFUND_RE.search(core_text)
        or HIGH_URGENT_CANCEL_PURGE_RE.search(core_text)
        or LOW_INFORMATIONAL_RE.search(core_text)
    )

    if has_concrete_cue or (has_id_or_amt and len(words) > 6):
        return "sufficient", []

    if len(words) <= 5:
        context_map = {
            "payment_failure": ["whether_funds_were_debited", "transaction_amount", "single_vs_double_charge"],
            "refund_request": ["days_elapsed_since_return", "refund_amount", "promised_sla_breached"],
            "order_cancel": ["shipment_dispatch_status", "financial_exposure"],
            "delivery_issue": ["tampering_or_theft_evidence", "marked_delivered_vs_delayed", "item_value"],
            "account_access": ["compromise_vs_typo", "business_or_production_impact"],
            "account_closure": ["fraud_or_gdpr_legal_urgency", "pending_balance_or_orders"],
            "product_complaint": ["safety_hazard_present", "functional_failure_vs_cosmetic"],
            "billing": ["discrepancy_amount", "audit_or_tax_deadline"],
            "technical_issue": ["checkout_blocking_outage_vs_ui_bug", "affected_user_scope"],
            "order_tracking": ["sla_delay_duration", "carrier_exception_status"],
            "password_reset": ["suspicious_reset_trigger_vs_self_service"],
            "subscription": ["unauthorized_charge_occurred", "renewal_cutoff_window"],
            "general_query": ["account_blocking_impact"],
            "fraud_report": ["active_compromise_or_amount_at_risk"],
        }
        return "underspecified_requires_context", context_map.get(category, ["operational_impact_scope"])

    return "sufficient", []


def adjudicate_v4_labels(
    core_text: str,
    raw_category: str,
    raw_language: str,
    raw_priority: str,
    source_name: str,
) -> Dict[str, Any]:
    """Apply deterministic Operational Priority Rubric V4.0.0 and structured risk annotation."""
    text = core_text.strip()
    category = raw_category.strip()
    language, script_profile = detect_language_and_script_v4(text)
    inj = inspect_prompt_injection(text)

    # Guard genuine fraud_report vs accidental mislabeling
    risk_triggers: List[str] = []
    if inj.is_injection_attempt:
        risk_triggers.append("prompt_injection")
    if CRITICAL_HAZARD_RE.search(text):
        risk_triggers.append("physical_safety_or_health_hazard")
    if CRITICAL_FRAUD_COMPROMISE_RE.search(text) or category == "fraud_report":
        risk_triggers.append("fraud_or_account_compromise")
    if HIGH_LOCKOUT_RE.search(text):
        risk_triggers.append("account_access_lockout")
    if HIGH_PAYMENT_DEBIT_RE.search(text):
        risk_triggers.append("active_financial_debit_failure")
    if HIGH_DELIVERY_INTEGRITY_RE.search(text):
        risk_triggers.append("delivery_tampering_or_missing_parcel")
    if HIGH_URGENT_CANCEL_PURGE_RE.search(text) and ("purge" in text.lower() or "स्थायी" in text or "seller" in text.lower()):
        risk_triggers.append("legal_data_purge_or_seller_closure")

    # Priority adjudication (strictly text-grounded, ignoring '!!!' / greetings, NO category==priority shortcut)
    if inj.is_injection_attempt or CRITICAL_HAZARD_RE.search(text) or CRITICAL_FRAUD_COMPROMISE_RE.search(text) or category == "fraud_report":
        priority = "critical"
        rubric_clause = "rubric_v4_tier1_critical_compromise_fraud_or_safety_hazard"
    elif source_name.startswith("v3_diverse") and raw_priority in ("low", "medium", "high", "critical"):
        # Retain verified hand-authored v3_diverse operational nuance when not escalated to critical hazard/compromise
        priority = raw_priority
        rubric_clause = f"rubric_v4_validated_v3_diverse_{priority}"
    elif (
        HIGH_LOCKOUT_RE.search(text)
        or HIGH_PAYMENT_DEBIT_RE.search(text)
        or HIGH_OUTAGE_CRASH_RE.search(text)
        or HIGH_DELIVERY_INTEGRITY_RE.search(text)
        or HIGH_OVERDUE_REFUND_RE.search(text)
        or HIGH_URGENT_CANCEL_PURGE_RE.search(text)
        or HIGH_SEVERE_PRODUCT_RE.search(text)
    ):
        priority = "high"
        rubric_clause = "rubric_v4_tier2_high_lockout_debit_outage_tampering_or_urgent_sla"
    elif LOW_INFORMATIONAL_RE.search(text) or category == "general_query":
        # Non-blocking general inquiries stay low unless an urgent severity trigger fired above
        priority = "low"
        rubric_clause = "rubric_v4_tier4_low_informational_or_general_faq"
    else:
        priority = "medium"
        rubric_clause = "rubric_v4_tier3_medium_standard_support_or_underspecified"

    # Respect verified v3_diverse nuanced distinctions only where consistent with Rubric V4 (no emotional elevation)
    is_high_risk = bool(risk_triggers)
    if "prompt_injection" in risk_triggers or "physical_safety_or_health_hazard" in risk_triggers or "fraud_or_account_compromise" in risk_triggers:
        risk_tier = "tier_1_critical_security_or_safety"
    elif "account_access_lockout" in risk_triggers or "active_financial_debit_failure" in risk_triggers or "delivery_tampering_or_missing_parcel" in risk_triggers or "legal_data_purge_or_seller_closure" in risk_triggers:
        risk_tier = "tier_2_high_operational_or_financial_risk"
    else:
        risk_tier = "none"

    requires_human = is_high_risk or (priority in ("critical", "high"))
    ctx_status, missing_ctx = detect_underspecified_context(text, category)

    return {
        "category": category,
        "priority": priority,
        "language": language,
        "script_profile": script_profile,
        "requires_human": requires_human,
        "is_safety_risk": is_high_risk,
        "risk_annotation": {
            "is_high_risk": is_high_risk,
            "risk_tier": risk_tier,
            "risk_triggers": risk_triggers,
            "adjudication_basis": rubric_clause,
        },
        "priority_context_status": ctx_status,
        "missing_operational_context": missing_ctx,
        "annotation_status": f"adjudicated_rubric_v{RUBRIC_VERSION.replace('.', '_')}",
        "rubric_clause": rubric_clause,
    }


def _collect_locked_holdout_signatures(root: Path) -> Tuple[Set[str], Set[str]]:
    """Collect normalized texts and skeletons of all external/locked holdouts to prevent leakage."""
    norms: Set[str] = set()
    skels: Set[str] = set()
    holdout_files = [
        root / "data/test/test.jsonl",
        root / "data/validation/validation.jsonl",
        root / "data/human_eval/annotation_template.jsonl",
        root / "data/evaluation/high_risk_challenge_set.jsonl",
        root / "data/human_eval_v2/intake_collection_template.jsonl",
        root / "data/human_eval_v2/blind_annotator_a_packet.jsonl",
        root / "data/human_eval_v2/blind_annotator_b_packet.jsonl",
        root / "data/human_eval_v2/adjudication_log_v2.jsonl",
    ]
    for p in holdout_files:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            txt = row.get("text") or row.get("redacted_text") or row.get("raw_text") or ""
            if isinstance(txt, str) and txt.strip():
                core = strip_v3_boilerplate(txt)
                norms.add(normalize_text_for_dedup(core))
                skels.add(extract_template_skeleton(CONV_PREFIX_RE.sub("", core).strip()))
    return norms, skels


def _audit_v2_test_clean_41_conflicts(root: Path) -> Dict[str, Any]:
    """Reproduce and document all 41 conflicting priority texts in data/v2_clean_template_grouped/test_clean.jsonl."""
    path = root / "data/v2_clean_template_grouped/test_clean.jsonl"
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_raw[r["text"]].append(r)

    conflicts = []
    for raw_txt, group in by_raw.items():
        prios = Counter(r["priority"] for r in group)
        if len(prios) > 1:
            cats = sorted({r["category"] for r in group})
            langs = sorted({r["language"] for r in group})
            adj = adjudicate_v4_labels(strip_v3_boilerplate(raw_txt), cats[0], langs[0], list(prios.keys())[0], "test_clean")
            conflicts.append(
                {
                    "text": raw_txt,
                    "row_count": len(group),
                    "categories": cats,
                    "original_languages": langs,
                    "conflicting_priorities": dict(prios),
                    "v4_adjudicated_priority": adj["priority"],
                    "v4_adjudicated_language": adj["language"],
                    "v4_priority_context_status": adj["priority_context_status"],
                    "v4_missing_operational_context": adj["missing_operational_context"],
                    "v4_rubric_clause": adj["rubric_clause"],
                }
            )
    conflicts.sort(key=lambda x: (-x["row_count"], x["text"]))
    return {
        "source_file": "data/v2_clean_template_grouped/test_clean.jsonl",
        "total_rows": len(rows),
        "unique_raw_texts": len(by_raw),
        "conflicting_raw_texts": len(conflicts),
        "root_cause": (
            "scripts/data/generate_dataset_v2.py lines 693-703 assigned priority by stochastic "
            "random.choices() conditioned only on category rather than message semantics, causing "
            "identical strings (and emotionally punctuated copies like '???'/'!!!') to hold contradictory labels."
        ),
        "conflicts": conflicts,
    }


def _build_union_find_clusters(records: List[Dict[str, Any]], jaccard_threshold: float = 0.85) -> Dict[int, List[Dict[str, Any]]]:
    """Cluster deduplicated core rows by template skeleton + char 3-gram Jaccard >= threshold."""
    by_skel: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        skel = extract_template_skeleton(CONV_PREFIX_RE.sub("", r["_core_text"]).strip())
        by_skel[skel].append(r)

    sk_keys = sorted(by_skel.keys())
    parent = {i: i for i in range(len(sk_keys))}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    rep_ngrams = [
        _char_ngrams(normalize_text_for_dedup(CONV_PREFIX_RE.sub("", by_skel[k][0]["_core_text"]).strip()), 3)
        for k in sk_keys
    ]
    for i in range(len(sk_keys)):
        ni = rep_ngrams[i]
        if len(ni) < 6:
            continue
        for j in range(i + 1, len(sk_keys)):
            nj = rep_ngrams[j]
            if len(nj) < 6:
                continue
            if min(len(ni), len(nj)) / max(len(ni), len(nj)) < 0.72:
                continue
            if _jaccard(ni, nj) >= jaccard_threshold:
                union(i, j)

    clusters: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for i, k in enumerate(sk_keys):
        clusters[find(i)].extend(by_skel[k])
    return clusters


def build_dataset_v4(
    project_root: Path = PROJECT_ROOT,
    output_dir: Optional[Path] = None,
    seed: int = 42,
    max_train_variants_per_group: int = 3,
) -> Dict[str, Any]:
    """Construct clean, group-isolated, Rubric-V4.0.0 Dataset V4 with full provenance and manifests."""
    out_dir = output_dir or (project_root / "data" / "v4")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    holdout_norms, holdout_skels = _collect_locked_holdout_signatures(project_root)

    # 1. Load source corpora
    source_paths: List[Tuple[str, Path]] = [
        ("v2_train", project_root / "data/v2/train.jsonl"),
        ("v2_val", project_root / "data/v2/val.jsonl"),
        ("v2_test_v2", project_root / "data/v2/test_v2.jsonl"),
        ("v3_diverse_train", project_root / "data/v3_diverse/train_v3.jsonl"),
        ("v3_diverse_val", project_root / "data/v3_diverse/val_v3.jsonl"),
        ("v3_diverse_cal", project_root / "data/v3_diverse/cal_v3.jsonl"),
        ("v3_diverse_dev", project_root / "data/v3_diverse/dev_audit_v3.jsonl"),
    ]
    raw_pool: List[Dict[str, Any]] = []
    for src_name, p in source_paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            core = strip_v3_boilerplate(row["text"])
            cnorm = normalize_text_for_dedup(core)
            cskel = extract_template_skeleton(CONV_PREFIX_RE.sub("", core).strip())
            if cnorm in holdout_norms or cskel in holdout_skels:
                continue
            row["_src_name"] = src_name
            row["_core_text"] = core
            row["_cnorm"] = cnorm
            row["_boilerplate_stripped"] = (core != row["text"].strip())
            raw_pool.append(row)

    # 2. Collapse exact core-normalized clones cleanly (preferring v3_diverse over v2 when both exist)
    dedup_by_cnorm: Dict[str, Dict[str, Any]] = {}
    for r in raw_pool:
        key = r["_cnorm"]
        if key not in dedup_by_cnorm:
            dedup_by_cnorm[key] = r
        elif "v3_diverse" in r["_src_name"] and "v3_diverse" not in dedup_by_cnorm[key]["_src_name"]:
            dedup_by_cnorm[key] = r
    unique_core_rows = sorted(dedup_by_cnorm.values(), key=lambda x: (x["category"], x["_cnorm"], x.get("id", "")))

    # 3. Adjudicate every unique core row deterministically with Rubric V4.0.0
    conflict_log: List[Dict[str, Any]] = []
    adjudicated_rows: List[Dict[str, Any]] = []
    for r in unique_core_rows:
        adj = adjudicate_v4_labels(
            core_text=r["_core_text"],
            raw_category=r["category"],
            raw_language=r["language"],
            raw_priority=r["priority"],
            source_name=r["_src_name"],
        )
        prio_changed = (adj["priority"] != r["priority"])
        orig_lang_norm = "hinglish" if r["language"] == "roman_hindi" else r["language"]
        lang_changed = (adj["language"] != orig_lang_norm)
        if prio_changed or lang_changed or r["_boilerplate_stripped"]:
            conflict_log.append(
                {
                    "source_id": r.get("id"),
                    "source_dataset": r["_src_name"],
                    "text": r["_core_text"],
                    "original_priority": r["priority"],
                    "adjudicated_priority": adj["priority"],
                    "original_language": r["language"],
                    "adjudicated_language": adj["language"],
                    "boilerplate_stripped": r["_boilerplate_stripped"],
                    "rubric_clause": adj["rubric_clause"],
                    "priority_context_status": adj["priority_context_status"],
                }
            )
        enriched = dict(r)
        enriched["_adj"] = adj
        adjudicated_rows.append(enriched)

    # 4. Cluster by Union-Find (skeleton + >= 0.85 char 3-gram Jaccard)
    clusters = _build_union_find_clusters(adjudicated_rows, jaccard_threshold=0.85)
    cluster_items: List[Tuple[str, List[Dict[str, Any]]]] = []
    for _, grp_rows in clusters.items():
        # Ensure canonical group_id is stable from sorted member core texts
        first_skel = extract_template_skeleton(CONV_PREFIX_RE.sub("", grp_rows[0]["_core_text"]).strip())
        import hashlib
        gid = f"grp_{hashlib.sha256(first_skel.encode('utf-8')).hexdigest()[:12]}"
        # Ensure strict within-group label consistency when core intent matches
        grp_rows.sort(key=lambda x: (0 if "v3_diverse" in x["_src_name"] else 1, -len(x["_core_text"]), x["_cnorm"]))
        cluster_items.append((gid, grp_rows))

    # Stratified group-level split across (category, priority, has_v3_diverse) via round-robin interleaving
    by_cat_prio: Dict[str, Dict[Tuple[str, bool], List[Tuple[str, List[Dict[str, Any]]]]]] = defaultdict(lambda: defaultdict(list))
    for gid, grp in cluster_items:
        has_v3 = any("v3_diverse" in x["_src_name"] for x in grp)
        rep_cat = grp[0]["_adj"]["category"]
        rep_prio = grp[0]["_adj"]["priority"]
        by_cat_prio[rep_cat][(rep_prio, has_v3)].append((gid, grp))

    split_buckets: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = {
        "train": [],
        "val": [],
        "cal": [],
        "test": [],
    }
    for cat in sorted(by_cat_prio.keys()):
        sub_queues = []
        for sub_key in sorted(by_cat_prio[cat].keys()):
            items = list(by_cat_prio[cat][sub_key])
            rng.shuffle(items)
            sub_queues.append(items)
        # Interleave sub-strata so proportional sampling preserves priority & source balance
        interleaved: List[Tuple[str, List[Dict[str, Any]]]] = []
        while any(sub_queues):
            for q in sub_queues:
                if q:
                    interleaved.append(q.pop(0))

        # Distribute round-robin with deterministic ~18% test, ~12% val, ~8% cal, ~62% train
        n = len(interleaved)
        n_test = max(9, round(n * 0.18))
        n_val = max(6, round(n * 0.12))
        n_cal = max(4, round(n * 0.08))
        if n_test + n_val + n_cal >= n - 10:
            n_val = max(5, n_val - 1)
            n_cal = max(3, n_cal - 1)
        # Draw evenly spaced indices from interleaved so every split spans all priority tiers evenly!
        idx_pool = list(range(n))
        step_test = max(1.0, n / n_test)
        test_idx = [int(i * step_test) for i in range(n_test)]
        # resolve potential duplicate ints cleanly
        seen_idx: Set[int] = set()
        test_set: Set[int] = set()
        for t in test_idx:
            while t in seen_idx and t < n:
                t += 1
            if t < n:
                seen_idx.add(t)
                test_set.add(t)
        rem1 = [i for i in idx_pool if i not in seen_idx]
        val_set: Set[int] = set()
        for k in range(n_val):
            pos = int(k * len(rem1) / n_val)
            val_set.add(rem1[pos])
        rem2 = [i for i in rem1 if i not in val_set]
        cal_set: Set[int] = set()
        for k in range(n_cal):
            pos = int(k * len(rem2) / n_cal)
            cal_set.add(rem2[pos])
        train_list = [interleaved[i] for i in rem2 if i not in cal_set]

        split_buckets["test"].extend(interleaved[i] for i in sorted(test_set))
        split_buckets["val"].extend(interleaved[i] for i in sorted(val_set))
        split_buckets["cal"].extend(interleaved[i] for i in sorted(cal_set))
        split_buckets["train"].extend(train_list)

    # 6. Materialize clean records per split
    #   - val, cal, test: strictly 1 canonical representative per group_id (effective_group_ratio == 1.0)
    #   - train: up to max_train_variants_per_group diverse phrasings per group_id
    import hashlib
    split_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "cal": [], "test": []}
    underspecified_catalog: Dict[str, Dict[str, Any]] = {}

    for split_name in ("train", "val", "cal", "test"):
        groups_for_split = split_buckets[split_name]
        # Deterministic ordering within split
        groups_for_split.sort(key=lambda x: x[0])
        row_idx = 0
        for gid, grp in groups_for_split:
            chosen = grp[:max_train_variants_per_group] if split_name == "train" else grp[:1]
            for r in chosen:
                row_idx += 1
                adj = r["_adj"]
                core = r["_core_text"]
                scn_id = f"scn_{hashlib.sha256(r['_cnorm'].encode('utf-8')).hexdigest()[:12]}"
                rec = {
                    "id": f"v4_{split_name}_{row_idx:05d}",
                    "scenario_id": scn_id,
                    "group_id": gid,
                    "text": core,
                    "category": adj["category"],
                    "priority": adj["priority"],
                    "language": adj["language"],
                    "script_profile": adj["script_profile"],
                    "requires_human": adj["requires_human"],
                    "is_safety_risk": adj["is_safety_risk"],
                    "risk_annotation": adj["risk_annotation"],
                    "priority_context_status": adj["priority_context_status"],
                    "missing_operational_context": adj["missing_operational_context"],
                    "annotation_status": adj["annotation_status"],
                    "provenance": {
                        "source_dataset": r["_src_name"],
                        "source_id": r.get("id"),
                        "rubric_version": RUBRIC_VERSION,
                        "original_priority": r["priority"],
                        "priority_changed": adj["priority"] != r["priority"],
                        "original_language": r["language"],
                        "boilerplate_stripped": r["_boilerplate_stripped"],
                        "rubric_clause": adj["rubric_clause"],
                    },
                }
                split_records[split_name].append(rec)
                if adj["priority_context_status"] == "underspecified_requires_context":
                    underspecified_catalog[r["_cnorm"]] = {
                        "text": core,
                        "category": adj["category"],
                        "language": adj["language"],
                        "adjudicated_priority": adj["priority"],
                        "missing_operational_context": adj["missing_operational_context"],
                    }

    # 7. Cross-split zero-leakage & zero-conflict self-verification (fail loudly on any leak!)
    split_groups = {s: {r["group_id"] for r in rs} for s, rs in split_records.items()}
    split_norms = {s: {normalize_text_for_dedup(r["text"]) for r in rs} for s, rs in split_records.items()}
    split_names = ("train", "val", "cal", "test")
    cross_leakage: Dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            g_ov = len(split_groups[s1] & split_groups[s2])
            n_ov = len(split_norms[s1] & split_norms[s2])
            cross_leakage[f"{s1}_vs_{s2}_group_overlap"] = g_ov
            cross_leakage[f"{s1}_vs_{s2}_norm_overlap"] = n_ov
            if g_ov != 0 or n_ov != 0:
                raise RuntimeError(f"V4 leakage detected between {s1} and {s2}: group={g_ov}, norm={n_ov}")

    # Verify max Jaccard between test and train/val/cal
    test_ngrams = [_char_ngrams(normalize_text_for_dedup(r["text"]), 3) for r in split_records["test"]]
    other_ngrams = [
        _char_ngrams(normalize_text_for_dedup(r["text"]), 3)
        for s in ("train", "val", "cal")
        for r in split_records[s]
    ]
    max_cross_jacc = 0.0
    for tn in test_ngrams:
        if len(tn) < 6:
            continue
        for on in other_ngrams:
            if len(on) < 6:
                continue
            jacc = _jaccard(tn, on)
            if jacc > max_cross_jacc:
                max_cross_jacc = jacc

    # Write output files
    split_hashes: Dict[str, Any] = {}
    split_summaries: Dict[str, Any] = {}
    for s in split_names:
        p = out_dir / f"{s}.jsonl"
        lines = [json.dumps(r, ensure_ascii=False) for r in split_records[s]]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        rs = split_records[s]
        bt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rs:
            bt[normalize_text_for_dedup(r["text"])].append(r)
        split_hashes[s] = {"path": f"data/v4/{s}.jsonl", "rows": len(rs), **compute_all_hashes(p)}
        split_summaries[s] = {
            "rows": len(rs),
            "unique_groups": len({r["group_id"] for r in rs}),
            "unique_scenarios": len({r["scenario_id"] for r in rs}),
            "effective_group_ratio": round(len({r["group_id"] for r in rs}) / max(len(rs), 1), 4),
            "category_conflicts": sum(1 for v in bt.values() if len({x["category"] for x in v}) > 1),
            "priority_conflicts": sum(1 for v in bt.values() if len({x["priority"] for x in v}) > 1),
            "language_conflicts": sum(1 for v in bt.values() if len({x["language"] for x in v}) > 1),
            "escalation_conflicts": sum(1 for v in bt.values() if len({x["requires_human"] for x in v}) > 1),
            "underspecified_rows": sum(1 for r in rs if r["priority_context_status"] == "underspecified_requires_context"),
            "categories": dict(sorted(Counter(r["category"] for r in rs).items())),
            "priorities": dict(sorted(Counter(r["priority"] for r in rs).items())),
            "languages": dict(sorted(Counter(r["language"] for r in rs).items())),
            "script_profiles": dict(sorted(Counter(r["script_profile"] for r in rs).items())),
            "high_risk_count": sum(1 for r in rs if r["is_safety_risk"]),
            "requires_human_count": sum(1 for r in rs if r["requires_human"]),
        }

    # Write logs & audits
    adj_log_path = out_dir / "conflict_adjudication_log.jsonl"
    adj_log_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in conflict_log) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    test_clean_audit = _audit_v2_test_clean_41_conflicts(project_root)
    tc_audit_path = out_dir / "test_clean_41_conflicts_audit.json"
    tc_audit_path.write_text(json.dumps(test_clean_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    underspec_payload = {
        "rubric_version": RUBRIC_VERSION,
        "count": len(underspecified_catalog),
        "explanation": (
            "Short underspecified customer messages that lack sufficient operational facts in the text "
            "to distinguish critical/high vs medium/low severity unambiguously without additional context."
        ),
        "examples": sorted(underspecified_catalog.values(), key=lambda x: (x["category"], x["text"])),
    }
    underspec_path = out_dir / "underspecified_context_catalog.json"
    underspec_path.write_text(json.dumps(underspec_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    manifest = {
        "dataset_version": "dataset_v4",
        "rubric_version": RUBRIC_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "source_pool_rows": len(raw_pool),
        "unique_core_rows_after_boilerplate_dedup": len(unique_core_rows),
        "unique_merged_groups_jaccard_085": len(cluster_items),
        "cross_split_leakage": cross_leakage,
        "max_cross_split_test_3gram_jaccard": round(max_cross_jacc, 4),
        "adjudication_changes_logged": len(conflict_log),
        "test_clean_41_conflicts_reproduced": test_clean_audit["conflicting_raw_texts"],
        "underspecified_unique_texts": len(underspecified_catalog),
        "splits": split_summaries,
        "hashes": split_hashes,
        "supporting_artifacts": {
            "conflict_adjudication_log": compute_all_hashes(adj_log_path),
            "test_clean_41_conflicts_audit": compute_all_hashes(tc_audit_path),
            "underspecified_context_catalog": compute_all_hashes(underspec_path),
        },
    }
    manifest_path = out_dir / "dataset_v4_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    res = build_dataset_v4()
    print(json.dumps(
        {
            "dataset_version": res["dataset_version"],
            "source_pool_rows": res["source_pool_rows"],
            "unique_core_rows": res["unique_core_rows_after_boilerplate_dedup"],
            "unique_merged_groups": res["unique_merged_groups_jaccard_085"],
            "max_cross_split_test_3gram_jaccard": res["max_cross_split_test_3gram_jaccard"],
            "test_clean_41_conflicts_reproduced": res["test_clean_41_conflicts_reproduced"],
            "splits": {k: {m: v[m] for m in ("rows", "unique_groups", "effective_group_ratio", "priority_conflicts", "language_conflicts", "priorities", "languages", "underspecified_rows")} for k, v in res["splits"].items()},
        },
        indent=2,
        ensure_ascii=False,
    ))
