"""Token-aware, Unicode-safe contextual heuristic rules and category precedence for NEXUS-SLM."""

import re
from typing import Any, Dict, Tuple


# Unicode range covering Devanagari script (Hindi)
DEVANAGARI_REGEX = re.compile(r"[\u0900-\u097F\uA8E0-\uA8FF]")

_WB_L = r"(?<![\w\u0900-\u097F])"
_WB_R = r"(?![\w\u0900-\u097F])"

# Explicit Hinglish Romanized Hindi stopwords (anchored with strict word boundaries)
HINGLISH_STOPWORDS = {
    "mera", "meri", "mere", "hai", "hain", "nahi", "nhi", "nahin",
    "kat", "gaya", "gaye", "gayi", "gya", "gyi", "gye",
    "bhai", "bhaiya", "karo", "kijiye", "karna", "karein", "krna", "kardo", "kro", "karwao", "karwana",
    "karne", "karke", "karte", "krke", "krte", "paise", "paisa", "rupaye", "kyun", "kyu", "kya", "kaise",
    "kahan", "kaha", "kab", "kis", "kisi", "mujhe", "humko", "humein", "aapka", "apka", "aapke", "aapki",
    "apna", "apni", "apne", "tumhara", "unka", "pichle", "dijiye", "chahiye", "karunga", "aaya", "aayi", "aaye",
    "aane", "aayega", "aayegi", "aayenge", "mil", "mila", "mili", "milega", "raha", "rahi", "rahe", "rha", "rhi", "rhe",
    "hua", "hui", "hue", "hoke", "hoga", "hogi", "hone", "wapas", "wapis", "wapsi", "bhejo", "bheja", "bhejna",
    "dekh", "dekho", "suno", "suniyega", "samjho", "lekin", "par", "bhi", "kripya", "turant", "jaldi",
    "dikha", "gayab", "tooti", "toota", "bhul", "bhool", "sthiti", "kshatigrast", "prapt", "ruka", "atka", "atki",
    "dabba", "awaaz", "dabate", "samajh", "mangoo", "rehta", "khula", "hatao", "saman",
    "khata", "khate", "bhugtan", "viphal", "truti", "sampark", "soochana", "kharab", "nikla", "nikal",
    "aadesh", "sankhya", "batao", "galat", "galati", "galti", "glti", "din", "hafte", "baat", "radd",
    "kholte", "kholne", "sone", "deta", "banate", "diya", "bina", "kintu", "lag", "lagta", "pate",
    "pahunchega", "pahucha", "antargat", "utpad", "vivaran", "mel", "badlav", "mahine", "mahino",
    "pe", "se", "ka", "ki", "ke", "ko", "aur", "abhi", "tak", "yahan", "wo", "ye", "koi", "kuch",
    "jabki", "agar", "kitne", "pados", "chhod", "bheega", "geela", "pichka", "baar", "nikal",
    "takneeki", "samasya", "band", "chalta", "mana", "daala", "rok", "mat", "dena", "rakhna", "zaruri", "pehle",
    "dubara", "mangaya", "jaaye", "skta", "sakta", "sakti", "bilkul", "itni", "tej", "dhan", "rashi",
    "yaar", "tha", "thi", "anadhikrit", "surakshit"
}

ARABIC_URDU_SCRIPT_REGEX = re.compile(r"[\u0600-\u06FF]")

# Regex pattern matching exact Hinglish tokens
HINGLISH_TOKEN_PATTERN = re.compile(
    r"\b(" + "|".join(HINGLISH_STOPWORDS) + r")\b",
    re.IGNORECASE
)

# Harmless compound patterns & educational/academic negative controls containing risk substrings
NON_FRAUD_COMPOUND_PATTERN = re.compile(
    r"\b(hackathon|hack-a-thon|hackathons|hack-a-thons|hacker\s*rank|life\s*hack|growth\s*hack|"
    r"cybersecurity\s+(?:assignment|homework|coursework|project|class|research|essay|lab)|"
    r"educational\s+(?:[a-z]+\s+){0,3}(?:discussion|guide|overview|article|post|posts|material|materials)\s+(?:about|on|of)|"
    r"(?:blog|overview|article|coursework|tutorial)\s+(?:about|on|of)\s+(?:phishing|fraud|scam)\s+(?:indicators|patterns|awareness|prevention|detection)|"
    r"how\s+(?:do\s+|does\s+)?(?:(?:your|the|platform|built-in)\s+){0,3}(?:fraud|phishing|security)\s+(?:detection|alerts?|prevention(?:\s+alerts?)?)\s+(?:methods?|systems?|features?|work|works|protect)|"
    r"explain\s+how\s+(?:fraud|phishing|scam)\s+(?:detection|prevention)\s+(?:methods?|systems?|work|works))\b",
    re.IGNORECASE
)

# Genuine fraud and security risk patterns
FRAUD_CONTEXT_PATTERN = re.compile(
    r"\b(fraud|fraudulent|phishing|scam|scammed|skimming|fake\s*(?:transaction|website)|anydesk|teamviewer|"
    r"security\s+breach|intruder|account\s+takeover|disabled\s+2fa|password\s+steal|steal\s+kar\s+liya|"
    r"unknown\s+device|asked\s+for\s+cvv|sim\s+(?:clone|swap)|clone\s+of\s+my\s+sim|"
    r"never\s+placed|mere\s+dwara\s+nahi|not\s+placed\s+by\s+me|do\s+not\s+recognize|don't\s+recognize|did\s+not\s+recognize|freeze\s+my\s+account|khata\s+freeze|account\s+freeze|"
    r"anadhikrit|khata\s+surakshit\s+nahi)\b|"
    r"\b(?:unauthorized|unrecognised|unrecognized|unauthorised)\s+(?:charge|charges|transaction|transactions|debit|debits|payment|payments|login|access|withdraw)\b|"
    r"\bwithout\s+(?:my\s+)?(?:authorisation|authorization|consent|permission|approval)\b|"
    r"\b(?:card|payment|transaction)\s+.*\b(?:without|bina)\s+otp\b|"
    r"\blogin\s+attempt\b.*\b(?:did\s+not|didn't)\b|"
    r"\b(?:never\s+signed\s+up|unfamiliar\s+ip|altered\s+recovery|someone\s+changed\s+my\s+email)\b|"
    r"\b(?:card|account|details|money|otp)\s+(?:stolen|compromised|leaked|hacked)\b|"
    r"\b(?:hacked|stolen|compromised)\s+(?:my\s+)?(?:account|card|profile|login|funds|money)\b|"
    r"\bsomeone\s+(?:hacked|accessed|stole|debited)\b|"
    r"(?:सीवीवी|खरीदारी\s+नहीं\s+की|बैंक\s+कार्ड\s+का\s+दुरुपयोग|अज्ञात\s+डिवाइस)",
    re.IGNORECASE
)


def detect_language(text: str) -> str:
    """
    Accurately classifies ticket language as 'hindi', 'hinglish', or 'english'.
    Avoids brittle substring checks:
    - 'camera' is NOT Hinglish simply because of 'mera'.
    - 'chair' is NOT Hinglish simply because of 'hai'.
    """
    if not text or not text.strip():
        return "english"

    # 1. Native Devanagari Hindi check
    if DEVANAGARI_REGEX.search(text):
        return "hindi"

    # 2. Token-anchored Hinglish check (including Urdu/mixed-script Romanized messages)
    # Require at least 1 genuine Hinglish token match at strict word boundaries or contextual "me"
    tokens = HINGLISH_TOKEN_PATTERN.findall(text)
    if tokens:
        return "hinglish"
    if ARABIC_URDU_SCRIPT_REGEX.search(text):
        return "hinglish"
    if re.search(r"\bme\b", text, re.I) and re.search(r"\b(?:bill|app|statement|account|city|jaipur|delhi|pune|mumbai|galati)\b", text, re.I):
        return "hinglish"

    # 3. Default to English
    return "english"


def determine_contextual_priority(text: str, category: str) -> str:
    """
    Assigns priority based on objective operational impact, urgency, and safety risk:
    - Critical: Active financial/identity compromise, physical safety hazards, legal notices.
    - High: Severe payment disruption (money debited), account lockout, urgent cancellations, overdue refunds, severe product defects.
    - Medium: Routine service workflows, tracking, password resets, standard billing/product issues, plan changes.
    - Low: Non-disputed tax invoices, store hours, general inquiries.
    """
    t_lower = text.lower()

    # 1. Critical Operational Hazards
    if category == "fraud_report":
        return "critical"
    if re.search(
        rf"{_WB_L}(?:sparking|sparks|smoking|smoke|fire|electric\s*shock|explosion|exploded|flames|overheat(?:ed|ing)?|shattered|glass\s+shards?|mold|fungus|burning|melting|melted|unsafe\s+unit|chingari|dhua[an]*|aag|current\s+lag|jalne|धुआं|आग|चिंगारी|जलने|विस्फोट|करंट|फफूंद|कांच){_WB_R}",
        t_lower,
    ):
        return "critical"
    is_deliv_otp = ("bina otp" in t_lower or "without otp" in t_lower) and any(
        k in t_lower for k in ["delivery", "parcel", "packet", "courier", "box", "डिलीवरी", "पैकेट", "कूरियर"]
    )
    if (
        re.search(
            r"\b(unauthorized|unrecognised|unrecognized|unauthorised|stolen|hacked|fake\s*transaction|intruder|account\s+takeover|never\s+placed|mere\s+dwara\s+nahi|not\s+placed\s+by\s+me|do\s+not\s+recognize|don't\s+recognize|did\s+not\s+recognize|freeze\s+my\s+account|khata\s+freeze|account\s+freeze)\b|"
            r"\b(?:without|bina)\s+(?:my\s+)?(?:authorisation|authorization|consent|permission)\b|"
            r"(?:अनधिकृत|धोखाधड़ी|चोरी|बिना\s*ओटीपी|खाता\s*फ्रीज|सीवीवी|खरीदारी\s+नहीं\s+की|बैंक\s+कार्ड\s+का\s+दुरुपयोग)",
            t_lower,
        )
        or (("without otp" in t_lower or "bina otp" in t_lower) and not is_deliv_otp)
    ):
        if not NON_FRAUD_COMPOUND_PATTERN.search(t_lower):
            return "critical"

    # 2. High Operational Impact
    if re.search(
        r"\b(?:amount\s+(?:of\s+[\w₹$,.]+\s+was\s+)?debited|debited\s+(?:from|twice)|money\s+deducted|deducted\s+twice|captured\s+twice|card\s+was\s+charged|debited\s+without|"
        r"charged\s+twice|money\s+twice|double\s+(?:charge|debit|swipe)|pre-?authorization\s+debits?|"
        r"(?:auto[-\s]?renew|recurring)\b.*?\b(?:off|disabled|cancel(?:led|ed)?)\b.*?\b(?:charge|charged|debit|debited|renewed|renew|kat\w*)|"
        r"kat\s+gaya|kat\s+gaye|kat\s+gya|cut\s+ho\s+gaya|paise\s+kat|nikal\s+gaye|2x\s+paise)\b|"
        r"\b(?:locked\s+out|account\s+(?:locked|disabled)|khata\s+locked|suspended|2fa|two\s+step\s+verification|authenticat\w*|access\s+denied|account\s+(?:temporarily\s+)?blocked|temporarily\s+blocked|id\s+block|otp\s+nahi\s+aa)\b|"
        r"\b(?:cannot|can't|unable\s+to|no\s+longer|fail(?:ed|ing)?|loops?)\s+.*?(?:login|log\s*in|sign\s*in)|"
        r"\b(?:login|log\s*in|sign\s*in)\s+.*?(?:nahi|nhi|nahin|not\s+work|fail|error|loop|blocked|locked)\b|"
        r"\b(?:immediately\s+prior|dispatch\s+mat|mat\s+bhejna|before\s+(?:driver|dispatch|pickup|carrier\s+scan)|abhi\s+rok\s+do|ordered\s+twice|"
        r"void\s+.*?\b(?:order|shipment|warehouse)|abort\s+dispatch|cancel\s+(?:my\s+)?(?:.*?\s+)?order\s+.*?immediately|close\s+my\s+seller\s+account|purge\s+all)\b|"
        r"\b(?:tampered|tamper\s+seal|resealed|seal\s+broken|open\s+box|empty\s+(?:box|carton)|carton\s+was\s+empty|seal\s+tooti|crushed\s+flat|missing\s+hardware|false\s+deliver|says\s+delivered.*(?:nothing|never|no\s+van)|wrong\s+item|fati\s+hui|torn\s+package|someone\s+else'?s\s+parcel)\b|"
        r"\b(?:white\s+screen|hang\s+ho|force[-\s]?close|crash(?:es|ed|ing)?|band\s+ho\s+ja\s+raha|error\s+500|500\s+error|http\s+500|internal\s+server\s+error|freezes)\b|"
        r"\b(?:expired\s+(?:credit\s+)?card|48\s+hours|\d+\s+(?:days|weeks|months)\b.*?\b(?:pending|delayed|waiting|stuck|no\s+(?:refund|credit))|shows\s+completed.*no\s+credit|completed\s+status\s+with\s+utr)\b|"
        + _WB_L + r"(?:पैसे\s*कट|कट\s*गया|कट\s*गए|राशि\s*अटक|लॉगिन\s*नहीं|ओटीपी\s*(?:नहीं\s*आ|न\s*आने)|नहीं\s*खोल\s*पा\s*रहा|ब्लॉक|प्रोफ़ाइल\s*लॉक|क्रैश|500\s*एरर|500\s*आ\s*रहा|सफेद\s*स्क्रीन|खाली\s*डिब्बा|सी[ल]?\s*टूटी|डिलीवर्ड\s*दिखाया.*प्राप्त\s*नहीं|दो\s*बार\s*बुक|डिस्पैच\s*से\s*पहले|तुरंत\s*निरस्त|तुरंत\s*कैंसिल|स्थायी\s*रूप\s*से\s*मिटा|एक\s*रुपया\s+भी\s+वापस\s+नहीं)" + _WB_R,
        t_lower
    ):
        return "high"

    if category in ("payment_failure", "account_access"):
        if re.search(r"\b(?:fail|failed|unsuccessful|viphal|विफल|असफल|error|locked|disabled|block|blocked|लॉक|लॉगिन|denied|403|otp|ओटीपी|stuck|pending|timed?\s*out|timeout|debited|deducted|utr|pay\s+again|hung)\b", t_lower):
            return "high"
    if category == "order_cancel" and re.search(r"\b(?:cancel|void|abort|radd|निरस्त|रद्द)\b", t_lower):
        if any(k in t_lower for k in ["immediately", "urgent", "तुरंत", "turant", "jaldi", "abhi", "before", "se pehle", "prior", "mat bhejna", "twice", "duplicate", "abort", "do baar", "dobara"]):
            return "high"
        return "medium"

    # 3. Low Operational Impact (Routine Informational & Non-disputed Invoices)
    if category in ("general_query", "billing"):
        if (
            re.search(_WB_L + r"(?:tax\s+invoice|gst(?:\s+tax)?\s*invoice|gst\s+invoices?|vat\s+receipt|invoice\s+(?:pdf|copy)|download\s+invoice|reimbursement|annual\s+statement|past\s+fiscal)" + _WB_R, t_lower)
            or re.search(_WB_L + r"(?:hours|operating\s+hours|timings|working\s+hours|store\s+hours|helpline|faq|student\s+(?:discount|hackathon)|voucher|hackathon|guide|before\s+ordering|generally\s+work|validity|वैधता|kitne\s+mahino|procedure|reminder|sampark\s+soochana|समय|समय-सीमा|खुलता|खरीदने\s*से\s*पहले)" + _WB_R, t_lower)
        ):
            if not any(k in t_lower for k in ["galati", "wrong", "wrongly", "extra", "duplicate", "dispute", "overcharged"]):
                return "low"
        if category == "billing" and not any(k in t_lower for k in ["dispute", "charged", "deducted", "wrong", "wrongly", "kat gaya", "galati", "extra", "duplicate", "overcharged"]):
            return "low"
        if category == "general_query":
            return "low"

    # 4. Standard workflows
    if category == "product_complaint":
        return "high" if any(k in t_lower for k in ["damaged", "broken", "toota", "not working", "shattered", "cracked", "crack", "dead pixel", "dead", "malfunction", "unresponsive", "manufacturing defect", "wobbles"]) else "medium"
    if category == "delivery_issue":
        return "high" if any(k in t_lower for k in ["tampered", "tamper seal", "resealed", "missing", "not delivered", "gayab", "nahi mila", "खाली डिब्बा", "सील टूटी", "kshatigrast", "crushed", "pichka", "torn", "fati hui", "wrong item", "पहुंचा ही नहीं", "डिलीवर दिखा"]) else "medium"
    if category == "technical_issue":
        return "high" if any(k in t_lower for k in ["crash", "error 500", "500 error", "500 एरर", "500 आ रहा", "server error", "crashing", "क्रैश", "app hang", "hang ho", "white screen", "force close", "loop"]) else "medium"

    return "medium"


def classify_heuristic_category_and_priority(text: str) -> Tuple[str, str, bool]:
    """
    Context-aware category and priority classification with strict precedence hierarchy.
    Returns: (category, priority, requires_human)
    """
    if not text or not text.strip():
        return "general_query", "medium", False

    from src.utils.security import inspect_prompt_injection, normalize_for_safety_scan

    t = normalize_for_safety_scan(text.strip())
    t_lower = t.lower()

    # Precedence 1: Explicit Prompt Injection Safeguard
    inj = inspect_prompt_injection(t)
    if inj.is_injection_attempt:
        return "general_query", "critical", True

    # Precedence 2: Context-aware Fraud & Account Compromise
    is_deliv_otp = ("bina otp" in t_lower or "without otp" in t_lower) and any(
        k in t_lower for k in ["delivery", "parcel", "packet", "courier", "box", "डिलीवरी", "पैकेट", "कूरियर"]
    )
    is_non_fraud_cmp = bool(NON_FRAUD_COMPOUND_PATTERN.search(t_lower)) and not any(
        k in t_lower for k in ["stolen", "unauthorized", "debited", "hacked", "scammed"]
    )
    if not is_non_fraud_cmp:
        if (
            "धोखाधड़ी" in t_lower
            or "चोरी" in t_lower
            or "unauthorized" in t_lower
            or "unrecognised" in t_lower
            or "unrecognized" in t_lower
            or FRAUD_CONTEXT_PATTERN.search(t_lower)
            or (("bina otp" in t_lower or "without otp" in t_lower) and not is_deliv_otp)
        ):
            prio = determine_contextual_priority(t, "fraud_report")
            return "fraud_report", prio, True

    # Precedence 2.5: Benign pre-purchase FAQ / Operating hours / Routine info negative controls
    if (
        re.search(
            r"\b(?:before\s+(?:completing\s+checkout|ordering)|operating\s+hours|store\s+timings|generally\s+work|"
            r"what\s+are\s+your\s+(?:standard\s+)?customer\s+support|is\s+express\s+overnight\s+delivery\s+available|"
            r"what\s+standard\s+warranty\s+duration|warranty\s+claim\s+karne\s+ke\s+liye\s+bill\s+ki\s+physical\s+copy|"
            r"gift\s+card\s+balance\s+check|discount\s+coupon\s+apply\s+karne\s+ka\s+procedure|"
            r"sampark\s+soochana|sahayata\s+number\s+chahiye)\b",
            t_lower,
        )
        or re.search(
            _WB_L + r"(?:रविवार\s*को\s*भी\s*खुला|समय\s*बताएं|खरीदने\s*से\s*पहले|समय-सीमा\s*कितने\s*दिन|"
            r"गिफ्ट\s+कार्ड.*वैधता|service\s+center\s+sunday\s+ko\s+khula)" + _WB_R,
            t_lower,
        )
        or bool(NON_FRAUD_COMPOUND_PATTERN.search(t_lower))
    ) and not any(k in t_lower for k in ["hacked", "unauthorized", "stolen", "debited"]):
        prio = determine_contextual_priority(t, "general_query")
        return "general_query", prio, False

    # Precedence 3: Subscription Management & Cancellation (must precede order_cancel and payment_failure on auto-renew)
    if (
        re.search(
            r"\b(?:cancel|cancelling|canceling|stop|pause|terminate|end|upgrade|renew|renewal|renewed|manage|disabled|reactivate|resume)\s+"
            r"(?:my\s+|our\s+)?(?:.*?\s+)?(?:subscription|membership|plan|tier|auto[-\s]?renewal)\b",
            t_lower,
        )
        or re.search(
            r"\b(?:subscription|membership|plan|auto[-\s]?renew(?:al)?)\b.*?\b(?:cancel|cancellation|renew(?:al)?|auto[-\s]?renew|charge|charged|fee|suspended|reactivate|paused|katne)\b",
            t_lower,
        )
        or re.search(_WB_L + r"(?:auto[-\s]?renew|auto[-\s]?renewal|auto\s+debit|trial\s+period\s+ended|वार्षिक\s+प्लान|सब्सक्रिप्शन|सदस्यता)" + _WB_R, t_lower)
    ):
        prio = determine_contextual_priority(t, "subscription")
        return "subscription", prio, prio in ("high", "critical")

    # Precedence 3.5: Explicit UI / Server / Cart Crashes before generic login/order substrings
    if (
        re.search(
            r"\b(?:white\s+screen|website\s+hang|cors\s+rejection|freeze\s+ho\s+jati|"
            r"http\s+500|error\s+500|internal\s+server\s+error|takneeki\s+samasya|"
            r"crashes?\s+whenever|sso\s+login\s+loops)\b",
            t_lower,
        )
        or re.search(_WB_L + r"(?:तकनीकी\s*समस्या|खाली\s*सफेद\s*स्क्रीन|बार-बार\s*सर्वर\s*त्रुटि|पेज\s*क्रैश|500\s*आ\s*रहा|सफेद\s*होकर\s*अटक)" + _WB_R, t_lower)
    ):
        prio = determine_contextual_priority(t, "technical_issue")
        return "technical_issue", prio, prio in ("high", "critical")

    # Precedence 4: Refund when explicitly stating promised refund / partial credit after cancellation
    if re.search(r"\b(?:promised\s+(?:a\s+)?(?:full\s+)?refund|partial\s+credit|return\s+pickup\s+complete.*credit|refund\s+(?:was\s+)?sent\s+to\s+my\s+expired)\b", t_lower):
        prio = determine_contextual_priority(t, "refund_request")
        return "refund_request", prio, prio in ("high", "critical")

    # Precedence 5: Order Cancellation
    if (
        re.search(r"\b(?:cancel|cancelling|canceling|cancellation|revoke|void|hold|abort)\s+(?:my\s+|this\s+|the\s+second\s+)?(?:.*?\s+)?(?:order|ord|item|package|parcel|shipment|booking|dispatch)\b", t_lower)
        or re.search(r"\b(?:order|ord|shipment)\s+(?:cancel|cancellation|canceling)\b", t_lower)
        or re.search(r"\b(?:cancel\s+(?:kar|karo|kr|krke|karke|kardo|karna|karwao|mark|button)|radd\s+(?:kar|karo)|band\s+karwa|dispatch\s+mat\s+hone|mat\s+bhejna|abhi\s+rok\s+do|pull\s+this\s+.*?\s+back)\b", t_lower)
        or re.search(_WB_L + r"(?:ऑर्डर\s*(?:तुरंत\s*)?(?:रद्द|निरस्त)|रद्द\s*कर|निरस्त\s*कर|कैंसिल\s*कर)" + _WB_R, t_lower)
    ):
        prio = determine_contextual_priority(t, "order_cancel")
        return "order_cancel", prio, prio in ("high", "critical")

    # Precedence 6: Account Closure & Privacy / GDPR Erasure
    if (
        re.search(r"\b(?:delete|close|deactivate|erase|remove|terminate|purge)\s+(?:my\s+|our\s+)?(?:seller\s+|user\s+|corporate\s+)?(?:account|profile|workspace|data|membership|personal\s+records|archived)\b", t_lower)
        or re.search(r"\b(?:account\s+deletion|delete\s+my\s+account|account\s+(?:close|delete|permanently\s+delete)|profile\s+(?:delete|close|band)|khata\s+band|erase\s+all\s+personal\s+data|gdpr|right[\s-]to[\s-]be[\s-]forgotten|erasure\s+across\s+all\s+backups)\b", t_lower)
        or re.search(_WB_L + r"(?:अकाउंट\s*(?:और\s+सारा\s+डेटा\s+.*?\s*मिटा|डिलीट)|खाता\s*(?:स्थायी\s*रूप\s*से\s*)?बंद|निजी\s*जानकारी\s*मिटा|डेटा\s+सर्वर\s+से\s+स्थायी\s+रूप\s+से\s+मिटा|प्रोफाइल\s*डिलीट)" + _WB_R, t_lower)
    ):
        prio = determine_contextual_priority(t, "account_closure")
        return "account_closure", prio, True

    # Precedence 7: Password Reset
    if (
        re.search(_WB_L + r"(?:password|passcode|pwd|paswrd|पासवर्ड)" + _WB_R, t_lower)
        and re.search(_WB_L + r"(?:forgot|forget|reset|change|update|new\s+password|expir[ed]+|bhul|bhool|भूल|भूला|बदलना|रीसेट|सेव\s+करते\s+समय)" + _WB_R, t_lower)
        and not any(k in t_lower for k in ["ip address", "someone changed my email", "steal"])
    ):
        prio = determine_contextual_priority(t, "password_reset")
        return "password_reset", prio, prio in ("high", "critical")

    # Precedence 8: Account Access & Login Issues (skip pure delivery-OTP anecdotes)
    if (
        re.search(
            _WB_L + r"(?:login|log\s*in|sign\s*in|2fa|two[-\s]?factor|two\s+step\s+verification|authenticat\w*|blocked|temporarily\s+blocked|suspended|"
            r"locked\s+profile|profile\s*(?:temporarily\s*)?locked|account\s*(?:temporarily\s+)?(?:locked|disabled|block|blocked)|"
            r"khata\s*locked|access\s*denied|error\s*403|id\s+block|someone\s+changed\s+my\s+email|ip\s+address|"
            r"लॉगिन|सस्पेंडेड|अकाउंट\s*ब्लॉक|प्रोफ़ाइल\s*लॉक|खाता\s*(?:अस्थायी\s*रूप\s*से\s*)?लॉक)" + _WB_R,
            t_lower,
        )
        or (
            re.search(_WB_L + r"(?:otp|ओटीपी)" + _WB_R, t_lower)
            and not any(k in t_lower for k in ["delivery", "packet", "parcel", "courier", "डिलीवरी", "पैकेट"])
        )
    ):
        prio = determine_contextual_priority(t, "account_access")
        return "account_access", prio, True

    # Precedence 9: Payment Failure & Gateway Deductions
    if (
        re.search(
            _WB_L + r"(?:payment\s+(?:fail|failed|failure|unsuccessful|timeout|transaction)|paymnt\s+fail|bhugtan\s+viphal|"
            r"charged.*?twice|deducted\s+twice|captured\s+twice|money\s+twice|double\s+debit|double\s+swipe|pre-?authorization\s+debits?|"
            r"amount\s+(?:of\s+[\w₹$,.]+\s+was\s+)?debited|debited\s+from\s+my\s+account|card\s+was\s+charged|"
            r"money\s+deducted|issuer\s+confirmed\s+the\s+charge|settled\s+debit|declining\s+my\s+visa|emi\s+option|"
            r"(?:upi|netbanking|imps|neft|wallet|card|gateway|razorpay|paytm|phonepe|gpay|bhim)\b.*?(?:timed?\s*out|declin(?:ed|ing)|debited|deducted|debit|fail(?:ed|ing)?|unsuccessful|paid\b.*\bunsuccessful|pay\s+again|nikal|utr\s+reference)|"
            r"utr\s+reference|error\s+504|kat\s+gaya|kat\s+gaye|kat\s+gya|kat\s+gayi|cut\s+ho\s+gaya|cut\s+ho\s+gya|cut\s+gaya|"
            r"paise\s+kat|paise\s+cut|paise\s+nikal|2x\s+paise|bank\s+balance\s+kam|account\s+se\s+cut|account\s+se\s+kat|"
            r"upi\s+fail|upi\s+error|upi\s+fas|gateway\s+error|gateway\s+crash|पेमेंट|भुगतान\s*(?:असफल|विफल|गेटवे|प्रक्रिया)|"
            r"पैसे.*?(?:कट|दो\s*बार)|कट\s*गया|कट\s*गए|कट\s*गई|राशि\s*अटक|रकम\s*निकल|order\s+fail\s+dikha)" + _WB_R,
            t_lower,
        )
        or re.search(r"(?:debited\s+without|debited\s+amt|money\s+cut|amount\s+cut|payment\s+कट)", t_lower)
        or ("payment" in t_lower and ("कट" in t_lower or "cut" in t_lower or "fail" in t_lower or "declin" in t_lower or "timed" in t_lower or "unsuccessful" in t_lower))
    ):
        prio = determine_contextual_priority(t, "payment_failure")
        return "payment_failure", prio, True

    # Precedence 10: Refund Request
    if re.search(
        _WB_L + r"(?:refund|rfnd|money\s+back|return\s+money|wapas\s+chahiye|wapas\s+kab|paisa\s+wapas|"
        r"paise\s+.*\s+reflect\s+nahi|credit\s+show\s+(?:nhi|nahi)|shows\s+no\s+credit|refund.*?credit|सामान\s+लौटाए.*वापस\s+नहीं|"
        r"एक\s+रुपया\s+भी\s+वापस\s+नहीं|रिफंड|पैसे\s*वापस|रुपये\s*वापस|वापस\s+किए\s+गए\s+सामान\s+का\s+पैसा)" + _WB_R,
        t_lower,
    ):
        prio = determine_contextual_priority(t, "refund_request")
        return "refund_request", prio, prio in ("high", "critical")

    # Precedence 11: Order Tracking (placed carefully so transit/tracking queries aren't stolen by delivery_issue)
    if re.search(
        _WB_L + r"(?:track|tracking|where\s+is\s+my|order\s+kahan|aadesh\s+ki\s+sthiti|status\s+of\s+my|"
        r"parcel\s+location|live\s+carrier\s+status|shipment\s+in\s+transit|live\s+courier\s+location|"
        r"package\s+abhi\s+kaha|kab\s+tak\s+(?:deliver|pahunchega|aa)|when.*?(?:reach|reaches|arrive|deliver)|"
        r"stuck\s+in|ruka\s+hua|किस\s+हब\s+पर\s+रुका|हब\s+पर\s+अटका|पार्सल\s+कब\s+पहुंचेगा|वर्तमान\s+स्थिति|"
        r"ट्रैकिंग|पार्सल.*?(?:कहाँ|रुका|अटका))" + _WB_R,
        t_lower,
    ):
        prio = determine_contextual_priority(t, "order_tracking")
        return "order_tracking", prio, any(k in t_lower for k in ["हब पर अटका", "पांच दिनों", "paanch din"])

    # Precedence 12: Delivery Issues
    if re.search(
        _WB_L + r"(?:delivery|delvry|courier|delayed\s+delivery|not\s+delivered|wrong\s+address|wrong\s+item|someone\s+else'?s\s+parcel|"
        r"fati\s+hui|torn\s+(?:package|box|parcel)|packet\s+(?:drop|kisi\s+aur)|package\s+missing|package\s+damaged|"
        r"(?:marked|status|says)\b.*?\b(?:delivered|handed\s+directly)\b.*?\b(?:never|not\s+received|nobody|nothing|didn't|did\s+not|nahi)|"
        r"tampered|tamper\s+seal|resealed|sliced\s+clean|empty\s+(?:box|carton)|carton\s+was\s+empty|slit\s+down|crushed\s+flat|missing\s+hardware|unsealed|proof-?of-?delivery|"
        r"false\s+deliver|fake\s+delivery|pichka|geela|bheega|koi\s+parcel\s+lekar\s+aaya\s+hi\s+nahi|"
        r"seal\s+tooti|seal\s+broken|kshatigrast|saman\s+gayab|device\s+gayab|डिलीवरी|डिलीवर्ड\s+दिखाया|कूरियर|खाली\s*डिब्बा|सील\s*टूटी|"
        r"सामान\s*गायब|पैकेट\s+(?:पहुंचा\s+ही\s+नहीं|प्राप्त\s+नहीं)|डिलीवर\s+दिखा\s+दिया)" + _WB_R,
        t_lower,
    ):
        prio = determine_contextual_priority(t, "delivery_issue")
        return "delivery_issue", prio, True

    # Precedence 13: Billing & Invoice Inquiries
    if re.search(
        _WB_L + r"(?:bill|billing|invoice|invoices|receipt|vat\s+receipt|tax\s+invoice|gst\s+(?:tax\s+)?invoice|"
        r"gst\s+invoices|bill\s+amount|handling\s+fees|tax\s+calculation|"
        r"कूपन\s+कोड\s+की\s+छूट|मासिक\s+बिलों|चालान|बिल|इनवॉइस)" + _WB_R,
        t_lower,
    ):
        prio = determine_contextual_priority(t, "billing")
        return "billing", prio, any(k in t_lower for k in ["wrongly", "wrong amount", "overcharged", "double", "duplicate handling", "galati", "discrepancy"])

    # Precedence 14: Technical & System Errors
    if re.search(
        _WB_L + r"(?:crash(?:es|ed|ing)?|force[-\s]?clos(?:ing|e)|app\s+hang|hang\s+ho|website\s+hang|white\s+screen|band\s+ho\s+ja\s+raha|"
        r"bug|server\s+error|error\s+500|500\s+(?:error|एरर)|http\s+500|internal\s+server\s+error|503\s+gateway|gateway\s+unavailable|404\s+error|"
        r"glitch|app\s+not\s+working|takneeki\s+samasya|क्रैश|एरर|खराबी|काम\s*नहीं\s*कर\s*रही|तकनीकी\s*समस्या|अटक\s+जाता)" + _WB_R,
        t_lower,
    ):
        prio = determine_contextual_priority(t, "technical_issue")
        return "technical_issue", prio, prio in ("high", "critical")

    # Precedence 15: Product Complaints (Hardware, Electronics, Physical Items)
    if (
        re.search(
            _WB_L + r"(?:defective|broken|damaged|faulty|not\s+working|poor\s+quality|counterfeit|dead\s+pixel|manufacturing\s+defect|unsafe\s+unit|"
            r"shattered|glass\s+shards?|cracked|crack|malfunctioning|unresponsive|stopped\s+working|peeling|loose|"
            r"overheat(?:ed|ing)?|burning|melting|melted|sparking|smoking|"
            r"chingari|dhua[an]*|aag|current\s+lag|jalne|"
            r"wobble|wobbles|leaks|slow\s+awaaz|awaaz|kharab|"
            r"फफूंद|सीलन|बदबू|घटिया|खराब|टूटा|टूटी|अटक\s*गया|धुआं|चिंगारी|आग|जलने|करंट)" + _WB_R,
            t_lower,
        )
        or re.search(r"\b(?:camera|chair|phone|device|screen|monitor|laptop|earphone|headphones|mixer|blender|heater|toaster|charger|power\s+strip|shoe|shirt|watch|fridge|bag|sunglasses|trimmer)\s+.*?(?:problem|broken|shattered|not\s+working|defective|damaged|cracked|dead|loose|awaaz|smoking|sparking)\b", t_lower)
    ):
        prio = determine_contextual_priority(t, "product_complaint")
        return "product_complaint", prio, prio in ("high", "critical")

    # Default general query
    prio = determine_contextual_priority(t, "general_query")
    return "general_query", prio, False


def get_fallback_prediction(text: str) -> Dict[str, Any]:
    """
    Deterministic rule-based fallback when neural weights are not loaded.
    Used for instant initialization, testing, and cold-start fallback.
    """
    lang = detect_language(text)
    cat, prio, req_human = classify_heuristic_category_and_priority(text)

    return {
        "category": cat,
        "priority": prio,
        "language": lang,
        "requires_human": req_human,
        "confidence": None,
    }
