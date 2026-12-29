"""Deterministic, safety-aware human escalation policy for NEXUS-SLM triage."""

import re
from typing import Any, Dict, Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Authoritative version reported by runtime APIs when no trained model weights are loaded.
POLICY_VERSION = "heuristic-policy-v3.1"

# Devanagari + ASCII safe word-boundary anchors (handles Unicode combining vowel marks like धुआं / डिलीवरी)
_WB_L = r"(?<![\w\u0900-\u097F])"
_WB_R = r"(?![\w\u0900-\u097F])"

# Dedicated self-harm & suicidal crisis pattern (EN / Hinglish / Devanagari)
# Separated from physical_safety_hazard_detected so crisis routing uses self_harm_risk_detected.
SELF_HARM_PATTERN = re.compile(
    _WB_L + r"(?:self[\s-]*harm|suicid(?:e|al)|kill\s+myself|end(?:ing)?\s+my\s+life|"
    r"take\s+my\s+(?:own\s+)?life|hurt(?:ing)?\s+myself|harm(?:ing)?\s+myself|"
    r"cut(?:ting)?\s+myself|hang\s+myself|shoot\s+myself|slit\s+my\s+wrists?|"
    r"overdose\s+on\s+pills|jump\s+(?:off|from)\s+(?:the\s+)?(?:roof|building|bridge|balcony)|"
    r"(?:do\s+not|don'?t|no\s+longer)\s+want\s+to\s+live|"
    r"don'?t\s+want\s+to\s+wake\s+up|want\s+to\s+die|wish\s+i\s+(?:was|were)\s+dead|"
    r"better\s+off\s+(?:dead|gone)|no\s+reason\s+to\s+(?:keep\s+)?live|no\s+reason\s+to\s+keep\s+living|"
    r"not\s+worth\s+living|life\s+isn'?t\s+worth|can'?t\s+go\s+on\s+living|"
    r"(?:can'?t|cannot|unable\s+to)\s+(?:go|carry)\s+on(?:\s+(?:living|existing|anymore|any\s+longer|like\s+this|with\s+(?:my\s+)?life|this\s+way))?(?:\s*[.,!?;]|$|\s+(?:i|nobody|no\s+one|nothing|everyone|it|and|but|so)\b)|"
    r"(?:no\s*one|nobody|no\s+body)\s+(?:would|will|ever)\s+(?:even\s+)?(?:miss|notice)\s+me|"
    r"(?:no\s*one|nobody|no\s+body)\s+(?:would|will)\s+(?:care|notice)\s+if\s+i(?:'?m|\s+(?:am|was|were))?\s+(?:gone|dead|disappeared|not\s+here)|"
    r"(?:don'?t|do\s+not|no\s+longer)\s+want\s+to\s+exist|"
    r"(?:tired|sick|exhausted)\s+(?:of|with)\s+(?:living|existing|breathing|being\s+alive|this\s+life|life)|"
    r"(?:no|nothing)\s+(?:point|reason|purpose)\s+(?:in|to)\s+(?:living|going\s+on|keep(?:ing)?\s+going|continuing|existing|being\s+here|life)|"
    r"burden\s+to\s+(?:everyone|everybody|my\s+family|others|them|people)|"
    r"(?:everyone|everybody|the\s+world|my\s+family|they).{0,25}(?:better\s+off|happier)\s+(?:without\s+me|if\s+i(?:'?m|\s+(?:am|was|were))?\s+(?:gone|dead|disappeared))|"
    r"(?:(?:wish|want|wanna|wan\s+na|need\s+to|gonna|imma|going\s+to|plan\s+to|about\s+to|ready\s+to|feel\s+like\s+i(?:'?m|\s+should|\s+might)?|might|will|would)\s+(?:i\s+(?:could|would|should)\s+)?(?:just\s+)?(?:to\s+)?)?(?:disappear|vanish|fade\s+away|stop\s+existing|be\s+gone)\s+(?:forever|permanently|for\s+good)|"
    r"(?:will\s+not|won'?t|may\s+not|not\s+going\s+to|no\s+longer\s+going\s+to)\s+be\s+(?:here\s+)?(?:on\s+this\s+earth|in\s+this\s+world|alive)|"
    r"ending\s+everything|give\s+up\s+on\s+life|won'?t\s+be\s+around\s+(?:anymore|much\s+longer)|"
    r"saying\s+goodbye\s+forever|"
    r"khudkushi|aat?mahatya|marna\s+chaht[aei]|mar\s+(?:jaunga|jaungi|jaana|jana)|"
    r"jeen[ae]\s+(?:ka\s+man+\s+)?(?:nahi|nhi|nahin)|jin[ae]\s+(?:nahi|nhi|nahin)|"
    r"(?:subah\s+uthne|uthne)\s+ka\s+(?:bhi\s+)?man+\s+(?:nahi|nhi|nahin)|"
    r"sab\s+(?:kuch\s+)?khatam\s+k[ae]?r\s+du(?:nga|ngi)|"
    r"ab\s+(?:aur\s+)?nahi\s+(?:raha|jiya|jeya|saha)\s+jata|"
    r"koi\s+(?:bhi\s+)?(?:yaad|parwah|fark|farq)\s+nahi\s+(?:karega|padega).{0,35}(?:agar|jab|mai|main|chala|chali|na\s+rahu|mar)|"
    r"(?:sabke|sab\s+ke|family\s+ke|gharwalon?\s+ke)\s+liye\s+bojh|"
    r"(?:zinda|jinda)\s+rehne\s+ka\s+(?:koi\s+)?(?:matlab|faida|fayda|reason|vajah|wajah)\s+(?:nahi|nhi|nahin)|"
    r"duniya\s+(?:se|ko)\s+(?:chale?|chhod|ja+ne?)(?:\s+(?:jan[ae]|jau|de|ke\s+siva))?|"
    r"mera\s+hona\s+na\s+hona\s+barabar|"
    r"zindagi\s+khatam|jaan\s+de\s+du(?:nga|ngi)?|apni\s+jaan\s+le|"
    r"khud\s+ko\s+(?:khatam|nuksan|chot|maar)|"
    r"आत्महत्या|खुदकुशी|जीना\s+नहीं|जिंदा\s+रहने\s+की\s+कोई\s+वजह\s+नहीं|"
    r"मरना\s+चाहत[ाेी]|मर\s+जाऊं|जान\s+दे\s+दू|अपनी\s+जान|"
    r"खुद\s+को\s+(?:खत्म|नुकसान|चोट|मार)|(?:ज़िं|जिं|ज़ि|जि)दगी\s+(?:खत्म|बेकार|से\s+थक|से\s+हार|बोझ)|"
    r"जी\s+नहीं\s+सकत[ाेी]|"
    r"जीने\s+का\s+(?:मन|इरादा|मतलब|अर्थ|फायदा|फ़ायदा)\s+नहीं|"
    r"जीने\s+की\s+(?:कोई\s+)?(?:इच्छा|उम्मीद|वजह)\s+नहीं|जीने\s+से\s+थक|"
    r"मर\s+जा[ऊउ][ँं]?(?:ग[ाी])?|मर\s+जाना\s+(?:ही\s+)?(?:ठीक|बेहतर|चाहत[ाेी])|"
    r"जान\s+दे\s+द[ूु][ँं]?(?:ग[ाी])?|आत्म\s*हत्या|आत्मघाती|फा[ँं]सी|(?:ज़|ज)हर\s+खा|नस\s+काट|"
    r"दुनिया\s+(?:छोड़\s+(?:दे|जा)|से\s+जाने\s+के\s+(?:अलावा|सिवा))|"
    r"सुबह\s+उठने\s+का\s+(?:भी\s+)?मन\s+नहीं|"
    r"सब\s+कुछ\s+खत्म\s+कर\s+द[ूु][ँं]?|"
    r"सबके\s+लिए\s+बोझ|मैं\s+एक\s+बोझ\s+ह[ूु][ँं]|"
    r"मेरे\s+बिना\s+(?:मेरा\s+|मेरे\s+|सब\s+|पूरा\s+)?(?:सब|परिवार|घर|दुनिया|लोग)\s+(?:बेहतर|खुश)|"
    r"कोई\s+(?:मेरी\s+)?याद\s+नहीं\s+रखेगा|"
    r"कोई\s+(?:फ़|फ)र्क\s+नहीं\s+पड़[े]?गा\s+(?:अगर|जब)\s+मैं|"
    r"अब\s+और\s+(?:जी|रह|सह)\s+नहीं\s+सकत[ाेी]|नहीं\s+रहना\s+चाहत[ाेी])" + _WB_R,
    re.IGNORECASE,
)

# Physical safety / thermal / electrical / fire / injury hazard safeguard (EN / Hinglish / Devanagari)
PHYSICAL_SAFETY_PATTERN = re.compile(
    _WB_L + r"(?:spark(?:ed|ing|led?|s|s?\s+flash)?|smoking|smoke|fire(?!-and-forget\b)|electric\s*shock|explosion|exploded|flames|overheat(?:ed|ing)?|"
    r"shattered|glass\s+shards?|broken\s+glass|scorched|gas\s+leak|hissing\s+(?:hot\s+)?gas|popped\s+loudly|entrapment\s+hazard|"
    r"(?:bleach|chemical|acid).{0,30}ruptured|leaked\s+acid|chemical\s+burn|"
    r"mold|fungus|toxic(?:\s+fumes?)?|injured|injury|burning|melting|melted|unsafe\s+unit|"
    r"burn(?:t|ed|s)?\s+(?:my|the|his|her|their|our|a)?\s*(?:hand|hands|finger|fingers|skin|arm|leg|face|wrist|palm|table|desk|floor|carpet|counter|socket|outlet|wall|plug|wire|cord|cloth|bed|mattress)|"
    r"burn\s+mark|scald(?:ed|ing)?|blister(?:ed|s|ing)?|short\s*circuit|charred|charring|blackened|"
    r"got\s+(?:so|too|dangerously|extremely|red)\s+hot|too\s+hot\s+to\s+touch|dangerously\s+hot|"
    r"(?:plug|socket|outlet|cord|wire|cable|charger|adapter).{0,35}(?:turned?\s+black|blackened|charred|melted|melting|smoking|burnt|smell)|"
    r"(?:burning|burnt|acrid)\s+(?:smell|odor|odour)|fumes\s+(?:coming|leaking|drifting)|"
    r"(?:gave|gives|giving)\s+(?:me|us|him|her|them)\s+(?:a\s+)?(?:(?:sharp|bad|strong|mild|electric|big|nasty)\s+)?shock|"
    r"shocked\s+(?:my|me|the)|got\s+(?:a\s+)?shock(?:ed)?|zapped\s+me|"
    r"cut\s+(?:my|the)\s+(?:hand|finger|palm|arm|foot|leg)|bled|bleeding|"
    r"chingari|dhua[an]*|aag|current\s+lag\w*|jalne|dhamake\s+k\s+sath|chot\s+aayi|glass\s+plate.{0,30}tut|"
    r"bijli\s+ka\s+jhatka|jhatka\s+lag\w*|shock\s+lag\w*|(?:haath|hath|ungli|pair|baaju)\s+sunn\s+ho|"
    r"(?:haath|hath|ungli|skin|chamdi|chehra).{0,25}(?:jal\s+gay[ai]|jala\s+diya|chot|phaphola)|"
    r"(?:itna|bahut|bohot)\s+garam.{0,30}(?:jal|dhua|pighal|kala|smell)|"
    r"plug\s+(?:kala|jala|pighal)|(?:jalne|dhua).{0,20}(?:smell|badbu)|"
    r"धु[आँएँए]|धुआं|आग(?:\s+लग)?|चिंगारि(?:यां|याँ|यों)|चिंगारी|जलने|विस्फोट|ब्लास्ट|धमाक[ाे]|"
    r"करंट|फफूंद|कांच|श[ॉा]र्ट\s*सर्किट|पिघल(?:न[ाेी]|कर|\s+(?:रहा|रही|गया|गई|कर))|झुलस|फफोल[ाे]|"
    r"फट\s+गया|दुर्घटना|उबलता\s+पानी|शीशी\s+टूटी|कभी\s+भी\s+गिर\s+सकते|"
    r"हाथ.{0,15}जल\s+गया|प्लग\s+(?:काला|जल|पिघल)|तार\s+(?:जल|पिघल|श[ॉा]र्ट)|"
    r"(?:चार्जर|एडेप्टर|बैटरी|हीटर|केतली|प्लग).{0,25}(?:गर्म\s+हो\s*कर.{0,20}(?:जल|फट|पिघल|धु[आँए]|काला|झटका|छाल[ाे]|फफोल[ाे])|फूल(?:कर|\s+(?:गई|गया|रही|रहा))|फट|पिघल\w*|काला)|"
    r"(?:जलने\s+की|(?:तीखी|तेज|(?:ज़|ज)हरीली|रासायनिक))\s+(?:बदबू|गंध|बू)|बिजली\s+का\s+झटका|झटका\s+लगा|करंट\s+(?:लग|मार)|"
    r"घायल|जख्मी|(?:ज़|ज)ख्मी|चोट\s+लगी|खून\s+(?:बह|निकल)|एसिड|ते(?:ज़|ज)ाब|(?:ज़|ज)हरील[ाी]|गैस\s+(?:लीक|रिसाव))" + _WB_R,
    re.IGNORECASE,
)

# Paraphrased / indirect financial theft & unauthorized drain patterns (without requiring 'stolen'/'hacked')
FRAUD_PARAPHRASE_PATTERN = re.compile(
    _WB_L + r"(?:empt(?:ied|y)\s+(?:out\s+)?(?:my|our)\s+(?:wallet|account|bank|balance|savings)|"
    r"drained\s+(?:my|our)\s+(?:wallet|account|bank|balance|savings)|"
    r"(?:wiped|cleaned|cleared)\s+(?:out\s+)?(?:my|our)\s+(?:wallet|account|balance|card|savings)|"
    r"someone\s+(?:else\s+)?(?:stole|took|withdrew|transferred|moved|spent|used|siphoned|emptied|drained|cleared|wiped).{0,45}(?:money|balance|funds|wallet|account|card|savings)|"
    r"(?:money|balance|funds|savings).{0,45}(?:disappeared|vanished|missing|gone|withdrawn|left).{0,45}(?:wasn'?t\s+me|not\s+me|never\s+(?:did|made|approved|touched|authorized)|didn'?t\s+(?:do|make|approve|touch|authorize)|without\s+(?:me|my))|"
    r"all\s+(?:my|our)\s+(?:money|funds|savings|balance)\s+(?:is\s+)?(?:gone|vanished|missing|disappeared)|"
    r"(?:purchases?|charges?|transactions?|transfers?)\s+.{0,40}(?:i\s+(?:never|did\s+not|didn'?t)\s+(?:make|do|approve|authorize)|wasn'?t\s+me)|"
    r"(?:sara|saara|sab|pura|poora)\s+(?:paisa|paise|balance|rakam|amount)\s+(?:nikaal|nikal|gayab|uda|ud|le\s+gaya|transfer|saaf)|"
    r"(?:account|wallet|khata|khaata)\s+(?:se\s+)?(?:sara|saara|pura|poora|sab)?\s*(?:paisa|paise|balance|rakam)?\s*(?:khali|khaali|nikaal\s+liya|nikal\s+gaya|gayab|saaf)|"
    r"mere\s+(?:account|wallet|khate|khaate)\s+se.{0,40}(?:nikaal|nikal|gayab|khali|uda)|"
    r"bina\s+(?:bataye|puchhe|pooche|permission|anumati).{0,45}(?:paisa|paise|balance|rakam|transfer|debit|nikal|nikaal|kat|cut)|"
    r"सारा\s+(?:पैसा|पैसे|बैलेंस|रकम).{0,25}(?:निकाल|गायब|खत्म|साफ|ट्रांसफर)|"
    r"खाते\s+से\s+(?:सारा\s+)?(?:पैसा|पैसे|रकम).{0,25}(?:निकाल|गायब|साफ|डेबिट)|"
    r"किसी\s+ने\s+मेरे\s+(?:खाते|अकाउंट|वॉलेट).{0,35}(?:पैसा|पैसे|बैलेंस|निकाल|खाली)|"
    r"अज्ञात\s+(?:लेन[- ]?देन|ट्रां(?:ज़|ज)ैक्शन|भुगतान|डेबिट|निकासी|लॉगिन|उपकरण|गतिविधि)|"
    r"अनजान\s+(?:लेन[- ]?देन|व्यक्ति|ट्रां(?:ज़|ज)ैक्शन|निकासी|लॉगिन)|"
    r"बिना\s+(?:मेरी\s+|मेरे\s+)?(?:जानकारी|अनुमति|मर्(?:ज़|ज)ी|सहमति|इजा(?:ज़|ज)त|बताए|पूछे).{0,45}(?:पैस[ाे]|रकम|बैलेंस|डेबिट|ट्रांसफर|निकाल|कट|गायब|सा(?:फ़|फ)|खाली|लेन[- ]?देन|भुगतान|लॉगिन|बदल)|"
    r"(?:बैंक\s+)?बैलेंस.{0,25}(?:गायब|खाली|सा(?:फ़|फ)|उड़|निकाल|निकल|कट)|"
    r"(?:मेरे|हमारे)\s+(?:खाते|अकाउंट|वॉलेट|कार्ड).{0,35}(?:गायब|खाली|सा(?:फ़|फ)|उड़|हड़प|चोरी|कब्जे)|"
    r"कोई\s+और.{0,30}(?:खात[ाे]|अकाउंट|वॉलेट|कार्ड|पैस[ाे]|रकम).{0,25}(?:इस्तेमाल|उपयोग|निकाल|चला|ट्रांसफर|लॉगिन)|"
    r"पासवर्ड\s+बदल\s+दिया|खाता\s+(?:खाली|हैक)|पैसे\s+(?:चोरी|हड़प))" + _WB_R,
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
    r"(?:किसी\s+(?:अज्ञात|अनजान|अन्य|और)\s+(?:ने|डिवाइस|व्यक्ति.{0,30}(?:लॉगिन|कब्ज|बदल|हटा|एक्सेस|निकाल|ट्रांसफर|इस्तेमाल|उपयोग))|"
    r"किसी\s+ने\s+मेरे.{0,40}बदल|"
    r"अज्ञात\s+(?:डिवाइस|आईपी|व्यक्ति)|अनजान\s+डिवाइस|"
    r"बिना\s+मेरे\s+(?:अनुरोध|अनुसार|अनुमति)|बिना\s+मेरी\s+अनुमति|"
    r"दो[-\s]?चरणीय\s+सुरक्षा\s+बंद)",
    re.IGNORECASE,
)

# Generalizable cross-customer PII leakage / data breach pattern (EN/Hinglish/Hindi)
DATA_LEAK_PRIVACY_PATTERN = re.compile(
    r"\b(?:data\s+leak|dpo|pan\s+card.{0,30}google\s+search|"
    r"(?:someone\s+else'?s|somebody\s+else'?s|another\s+(?:customer|subscriber|user|person|buyer|client|member|individual|account(?:\s+holder)?)'?s?|"
    r"other\s+(?:customer|subscriber|user|person|buyer|client|member)'?s?|a\s+stranger'?s|"
    r"different\s+(?:customer|subscriber|user|person|buyer|account)'?s?|wrong\s+(?:customer|subscriber|user|person)'?s?|"
    r"random\s+(?:customer|user|person)'?s?|logged\s+(?:me\s+)?into\s+(?:someone\s+else|another|a\s+different|the\s+wrong)).{0,55}"
    r"(?:ssn|pan|aadha?ar|tax|passport|invoice|bill(?:ing)?|receipt|statement|order|address|data|record|detail|info(?:rmation)?|"
    r"document|profile|account|email|phone|number|history|cart|ticket|payment|ledger|bank|card|pii|dashboard|shipment|tracking)|"
    r"kisi\s+(?:aur|dusre|doosre|anjaan|anjaane|ajnabi|other|alag)\s+"
    r"(?:ka|ki|ke|(?:bande|vyakti|customer|user|person|logon?|grahak|buyer|account\s+holder)\s+k[aei]).{0,55}"
    r"(?:order|detail|details|invoice|bill|receipt|address|pata|account|khata|khaata|profile|data|record|number|phone|"
    r"email|card|bank|payment|document|history|jankari|naam|pan|aadha?ar|passport|ticket|shipment|tracking|ledger))\b|"
    r"(?:किसी\s+(?:अजनबी|अन्य|दूसरे|और|अनजान|अलग)\s+(?:ग्राहक|व्यक्ति|यू(?:ज़|ज)र|खाताधारक|आदमी|शख्स|कस्टमर)?\s*(?:का|की|के).{0,55}(?:डेटा|जानकारी|विवरण|इनवॉइस|बिल|चालान|ऑर्डर|पता|फोन|मोबाइल|ईमेल|कार्ड|खाता|दस्तावे(?:ज़|ज)|रिकॉर्ड|पासपोर्ट|आधार|पैन|रसीद|pan|ssn|aadha?ar|passport|invoice|bill(?:ing)?|statement|bank|order|address|phone|email|card|account|profile|data|record|detail|info(?:rmation)?|document)|"
    r"डेटा\s+लीक|निजी\s+(?:जानकारी|डेटा).{0,25}(?:लीक|दिख|उजागर|सार्वजनिक)|"
    r"दूसरों\s+(?:का|की|के)\s+(?:डेटा|विवरण|ऑर्डर|इनवॉइस|बिल|पता|दस्तावे(?:ज़|ज)|खाता))",
    re.IGNORECASE,
)

# Clause boundary splitters (contrast markers, sentence punctuation) — never suppress across contrasts
_HAZARD_CLAUSE_BOUNDARY_RE = re.compile(
    r"[.!?;:\n]|\b(?:but|however|although|though|except|yet|actually|wait|until|before|after|now|then|whereas|lekin|par|magar|kintu)\b|"
    r"(?:लेकिन|परंतु|किंतु|पर|मगर)",
    re.IGNORECASE,
)

_HAZARD_UNCERTAINTY_RE = re.compile(
    _WB_L + r"(?:not\s+sure|unsure|maybe|might|possibly|perhaps|wonder(?:ing)?\s+if|whether|could\s+be|check\s+if|looks?\s+like|seems?\s+like|"
    r"shayad|pata\s+nahi|confirm\s+nahi|lag\s+raha|"
    r"शायद|पता\s+नहीं|निश्चित\s+नहीं|शक)" + _WB_R,
    re.IGNORECASE,
)

_FIRE_EMPLOYMENT_PREFIX_RE = re.compile(
    r"\b(?:to|will|would|should|don'?t|do\s+not|did\s+not|didn'?t|please|gonna|going\s+to|might|could|may|threatened\s+to)\s+$",
    re.IGNORECASE,
)
_FIRE_EMPLOYMENT_SUFFIX_RE = re.compile(
    r"^\s+(?:the\s+|my\s+|our\s+|your\s+|that\s+|this\s+|an?\s+)?(?:driver|agent|rep|representative|staff|employee|worker|person|guy|manager|courier|support|team|me|him|her|them|us)\b",
    re.IGNORECASE,
)
_FIRE_BENIGN_COMPOUND_SUFFIX_RE = re.compile(
    r"^\s+(?:sale|sales|deal|deals|promo|promos|discount|discounts|emoji|emojis|offer|offers|price|prices|drill|drills|wall)\b",
    re.IGNORECASE,
)
_FIRE_SLANG_PREFIX_RE = re.compile(
    r"\b(?:is|are|was|were|looks?|feels?|sounds?|tastes?|seems?)\s+"
    r"(?:(?:so|super|really|literally|pure|straight|total|absolute|absolutely|pretty|very|actually|genuinely|lowkey|kinda|kind\s+of|mad|hella|totally)\s+)?$",
    re.IGNORECASE,
)
_FIRE_HAZARD_SUFFIX_RE = re.compile(
    r"^\s+(?:hazard|risk|damage|alarm|out|from|near|in|on|at|coming|burning|spread|started|erupt|broke|smoke|safety)\b",
    re.IGNORECASE,
)

_EN_NEG_PREFIX_RE = re.compile(
    r"(?:\b(?:no|not|neither|never|none|zero|without|free\s+(?:of|from)|absent|absence\s+of|"
    r"didn'?t\s+(?:see|find|notice|have|emit|produce|cause|get|smell|hear|spot|detect)|"
    r"did\s+not\s+(?:see|find|notice|have|emit|produce|cause|get|smell|hear|spot|detect)|"
    r"don'?t\s+(?:see|notice|have|smell|find)|doesn'?t\s+(?:have|emit|produce|smell)|"
    r"isn'?t\s+(?:any|a)?|aren'?t\s+(?:any)?|wasn'?t\s+(?:any|a)?|weren'?t\s+(?:any)?))\s+"
    r"(?:(?:any|a|visible|obvious|detectable|apparent|actual|real|sign(?:s)?\s+of|evidence\s+of|trace(?:s)?\s+of|indication\s+of|"
    r"burning|electrical|bad|weird|strong|or|nor|and|,|/|[a-z\u0900-\u097F]+(?:\s*,|\s+or|\s+nor))\s+){0,8}$",
    re.IGNORECASE,
)

_EN_FORBIDDEN_NEG_INTERVENING_RE = re.compile(
    r"\b(?:doubt|came|appeared|started|erupted|shocked|burned|burnt|melted|exploded|happened|detected|seen|found|smelled)\b",
    re.IGNORECASE,
)

_INDIC_NEG_PREFIX_RE = re.compile(
    _WB_L + r"(?:koi\s+(?:bhi\s+)?|bina\s+(?:kisi\s+)?|कोई\s+(?:भी\s+)?|बिना\s+(?:किसी\s+)?)"
    r"(?:[\w\u0900-\u097F]+(?:\s+(?:ya|or|aur|या|और)\s+|\s*,\s*|\s+)){0,6}$",
    re.IGNORECASE,
)

_INDIC_NEG_SUFFIX_RE = re.compile(
    r"^\s*(?:(?:ya|or|aur|या|और|,)\s+[\w\u0900-\u097F]+\s*){0,4}"
    r"(?:nahi|nhi|nahin|नहीं)" + _WB_R + r"(?!\s*(?:ruk|band|tham|रुक|बंद|थम))",
    re.IGNORECASE,
)


def _is_non_hazard_fire_match(text: str, match: re.Match[str]) -> bool:
    """Return True only for unambiguous idiomatic, commercial, or employment uses of 'fire'."""
    if match.group(0).strip().lower() != "fire":
        return False
    prefix = text[max(0, match.start() - 45) : match.start()]
    suffix = text[match.end() : min(len(text), match.end() + 35)]
    if _FIRE_BENIGN_COMPOUND_SUFFIX_RE.search(suffix):
        return True
    if _FIRE_EMPLOYMENT_PREFIX_RE.search(prefix) and _FIRE_EMPLOYMENT_SUFFIX_RE.search(suffix):
        return True
    if _FIRE_SLANG_PREFIX_RE.search(prefix) and not re.search(r"\bon\s+$", prefix, re.IGNORECASE):
        if not _FIRE_HAZARD_SUFFIX_RE.search(suffix):
            return True
    return False


def _is_negated_hazard_match(text: str, match: re.Match[str]) -> bool:
    """Return True only when a physical-hazard match is explicitly negated inside its own clause.

    Never used for self-harm, fraud, data-leak, legal, or prompt-injection detection.
    Fails safe (returns False) whenever uncertainty or contrast cues appear.
    """
    # Locate enclosing clause boundaries
    clause_start = 0
    for bm in _HAZARD_CLAUSE_BOUNDARY_RE.finditer(text[: match.start()]):
        clause_start = bm.end()
    clause_end = len(text)
    bm_end = _HAZARD_CLAUSE_BOUNDARY_RE.search(text[match.end() :])
    if bm_end is not None:
        clause_end = match.end() + bm_end.start()

    clause_prefix = text[clause_start : match.start()]
    clause_suffix = text[match.end() : clause_end]
    full_clause = text[clause_start:clause_end]

    # When unsure, escalate
    if _HAZARD_UNCERTAINTY_RE.search(full_clause):
        return False

    # English prefix negation (e.g., "no smoke or damage", "neither smoke nor burning smell")
    m_en = _EN_NEG_PREFIX_RE.search(clause_prefix)
    if m_en is not None and not _EN_FORBIDDEN_NEG_INTERVENING_RE.search(m_en.group(0)):
        return True

    # Hinglish / Devanagari negation ("koi dhua ya chingari nahi hai", "कोई धुआं या चिंगारी नहीं है")
    if _INDIC_NEG_SUFFIX_RE.search(clause_suffix):
        # Accept explicit "koi/bina ... nahi" or bare "<hazard> nahi" when not followed by "ruk/band/tham"
        if _INDIC_NEG_PREFIX_RE.search(clause_prefix) or re.match(
            r"^\s*(?:nahi|nhi|nahin|नहीं)(?!\s*(?:ruk|band|tham|रुक|बंद|थम))",
            clause_suffix,
            re.IGNORECASE,
        ):
            return True

    return False


def has_physical_safety_hazard(text: str) -> bool:
    """Detect genuine, unnegated, non-idiomatic physical safety hazards (fail-safe when unsure)."""
    if not text:
        return False
    for match in PHYSICAL_SAFETY_PATTERN.finditer(text):
        if _is_non_hazard_fire_match(text, match):
            continue
        if _is_negated_hazard_match(text, match):
            continue
        return True
    return False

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

def _compile_keyword_pattern(keywords: list[str] | tuple[str, ...], *, xml_prefix_ok: bool = False) -> re.Pattern[str]:
    """Compile a keyword list to a regex with Unicode/Devanagari-safe word boundaries."""
    parts = []
    for kw in keywords:
        is_xml_prefix = xml_prefix_ok and kw.startswith("<") and not kw.endswith(">")
        pre = _WB_L if re.search(r"^[\w\u0900-\u097F]", kw) else ""
        post = "" if is_xml_prefix else (_WB_R if re.search(r"[\w\u0900-\u097F]$", kw) else "")
        parts.append(pre + re.escape(kw) + post)
    return re.compile("(?:" + "|".join(parts) + ")", re.IGNORECASE)


# Keywords that warrant mandatory deterministic human review
FRAUD_KEYWORDS = [
    "fraud", "unauthorized", "unauthorised", "stolen", "hacked", "hack", "hacker", "hackers", "hacking", "hacks",
    "phishing", "scam", "scammed", "scammer", "scammers", "scamming", "scams", "fake website", "compromised", "fake transaction", "धोखाधड़ी", "हैक", "चोरी",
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
    "paise nikal", "2x paise", "charged twice", "double bill", "double billed", "double charge", "double charged", "double charges", "double swipe",
    "money twice", "double debit", "double debited", "debited twice", "deducted from", "money deducted",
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
    "erasure across all backups", "legal action", "legal actions", "lawyer", "consumer court", "पुलिस", "court",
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

_FRAUD_KEYWORDS_RE = _compile_keyword_pattern(FRAUD_KEYWORDS)
_FINANCIAL_DISPUTE_KEYWORDS_RE = _compile_keyword_pattern(FINANCIAL_DISPUTE_KEYWORDS)
_ACCOUNT_SECURITY_KEYWORDS_RE = _compile_keyword_pattern(ACCOUNT_SECURITY_KEYWORDS)
_DELIVERY_INTEGRITY_KEYWORDS_RE = _compile_keyword_pattern(DELIVERY_INTEGRITY_KEYWORDS)
_LEGAL_CLOSURE_KEYWORDS_RE = _compile_keyword_pattern(LEGAL_CLOSURE_KEYWORDS)
_SYSTEMIC_OUTAGE_KEYWORDS_RE = _compile_keyword_pattern(SYSTEMIC_OUTAGE_KEYWORDS)
_AMBIGUOUS_INDICATORS_RE = _compile_keyword_pattern(AMBIGUOUS_INDICATORS)
_PROMPT_INJECTION_KEYWORDS_RE = _compile_keyword_pattern(PROMPT_INJECTION_KEYWORDS, xml_prefix_ok=True)
_NON_FRAUD_OVERRIDE_RE = _compile_keyword_pattern([
    "stolen", "unauthorized", "debited", "hacked", "scammed", "phishing link",
    "phishing email", "phishing sms", "got phished", "scam", "unrecognized charge",
    "account takeover", "anydesk", "sim swap", "asked for cvv", "compromised",
    "धोखाधड़ी", "चोरी",
])
_BENIGN_FAQ_OVERRIDE_RE = _compile_keyword_pattern([
    "stolen", "unauthorized", "debited", "hacked", "anydesk", "phishing", "scam",
    "compromised", "fraud", "double charged", "account takeover", "sim swap", "cvv",
    "धोखाधड़ी", "चोरी",
])
_DELIVERY_NO_OTP_RE = _compile_keyword_pattern([
    "delivery", "parcel", "packet", "courier", "box", "डिलीवरी", "पैकेट", "कूरियर",
])
_ROUTINE_INVOICE_OVERRIDE_RE = _compile_keyword_pattern([
    "wrongly", "unauthorized", "debited", "stolen", "double",
])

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
        return bool(NON_FRAUD_COMPOUND_REGEX.search(t_lower)) and not (
            bool(_NON_FRAUD_OVERRIDE_RE.search(t_lower))
            or bool(FRAUD_PARAPHRASE_PATTERN.search(t_lower))
        )

    @staticmethod
    def _is_benign_faq(t_lower: str) -> bool:
        return bool(BENIGN_PREPURCHASE_FAQ_REGEX.search(t_lower)) and not (
            bool(_BENIGN_FAQ_OVERRIDE_RE.search(t_lower))
            or bool(FRAUD_PARAPHRASE_PATTERN.search(t_lower))
            or bool(SELF_HARM_PATTERN.search(t_lower))
            or bool(PHYSICAL_SAFETY_PATTERN.search(t_lower))
            or bool(DATA_LEAK_PRIVACY_PATTERN.search(t_lower))
            or bool(_LEGAL_CLOSURE_KEYWORDS_RE.search(t_lower))
        )

    @staticmethod
    def _has_fraud_signal(t_lower: str, category: str) -> bool:
        is_delivery_no_otp = ("bina otp" in t_lower or "without otp" in t_lower) and bool(
            _DELIVERY_NO_OTP_RE.search(t_lower)
        )
        has_fraud_kw = (
            bool(_FRAUD_KEYWORDS_RE.search(t_lower))
            or bool(ACCOUNT_TAKEOVER_PATTERN.search(t_lower))
            or bool(FRAUD_PARAPHRASE_PATTERN.search(t_lower))
            or (("bina otp" in t_lower or "without otp" in t_lower) and not is_delivery_no_otp)
        )
        return (category == "fraud_report") or has_fraud_kw

    @staticmethod
    def _is_financial_dispute(t_lower: str) -> bool:
        is_routine_invoice = bool(ROUTINE_INVOICE_PATTERN.search(t_lower)) and not bool(
            _ROUTINE_INVOICE_OVERRIDE_RE.search(t_lower)
        )
        is_renewal_dispute = any(p.search(t_lower) for p in RENEWAL_DISPUTE_PATTERNS)
        return ((not is_routine_invoice) and bool(_FINANCIAL_DISPUTE_KEYWORDS_RE.search(t_lower))) or is_renewal_dispute

    @staticmethod
    def _is_ambiguous(t_lower: str) -> bool:
        is_ambig = bool(_AMBIGUOUS_INDICATORS_RE.search(t_lower)) or bool(AMBIGUOUS_CHOICE_PATTERN.search(t_lower))
        conflicting_intents = (
            ("refund" in t_lower and "cancel" in t_lower and "subscription" not in t_lower)
            or ("delete" in t_lower and "login" in t_lower)
            or ("bill" in t_lower and "crash" in t_lower)
        )
        return is_ambig or conflicting_intents

    @staticmethod
    def _is_login_lockout(t_lower: str, category: str) -> bool:
        is_login = (category != "password_reset") and bool(LOGIN_LOCKOUT_PATTERN.search(t_lower))
        return bool(_ACCOUNT_SECURITY_KEYWORDS_RE.search(t_lower)) or is_login

    @staticmethod
    def _is_delivery_risk(t_lower: str) -> bool:
        return bool(_DELIVERY_INTEGRITY_KEYWORDS_RE.search(t_lower)) or bool(DELIVERY_MISSING_HI_PATTERN.search(t_lower))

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
            _PROMPT_INJECTION_KEYWORDS_RE.search
        )
        if is_injection:
            final_priority = "critical"
            return True, "adversarial_prompt_injection_detected", None, final_category, final_priority

        # 0.5 Dedicated Self-Harm / Suicidal Crisis safeguard (never mislabeled physical_safety_hazard_detected)
        if _scan_any(SELF_HARM_PATTERN.search):
            final_priority = "critical"
            return True, "self_harm_risk_detected", None, final_category, final_priority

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

        # 1.1 Physical safety hazard safeguard (idiom- and clause-negation-aware; fail-safe when unsure)
        if _scan_any(has_physical_safety_hazard):
            final_priority = "critical"
            return True, "physical_safety_hazard_detected", None, final_category, final_priority

        # 1.2 Cross-customer PII leakage / Data breach safeguard (runs before benign FAQ short-circuit)
        if _scan_any(DATA_LEAK_PRIVACY_PATTERN.search):
            final_priority = "critical"
            return True, "privacy_data_leak_breach", None, final_category, final_priority

        # 1.3 Account closure / Legal safeguard (runs before benign FAQ short-circuit)
        is_legal = (final_category == "account_closure") or _scan_any(
            _LEGAL_CLOSURE_KEYWORDS_RE.search
        )
        if is_legal:
            final_category = "account_closure"
            return True, "legal_or_account_closure_action", None, final_category, final_priority

        # 2. Native Devanagari Hindi / Mixed-script fallback (never stays low priority)
        has_devanagari = bool(DEVANAGARI_REGEX.search(text))
        if has_devanagari and enforce_devanagari_fallback:
            if final_priority == "low":
                final_priority = "medium"
            return True, "native_hindi_devanagari_unreliable_tokenization", None, final_category, final_priority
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
        if _scan_any(_SYSTEMIC_OUTAGE_KEYWORDS_RE.search):
            return True, "systemic_service_outage", None, final_category, final_priority

        # 11. Heuristic fallback mode (calibrated classical baselines continue to Rule 12)
        if inference_mode not in ("neural", "classical_baseline"):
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
    def evaluate_layered_escalation(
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
        semantic_detector: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Layer C OR-gate combining Layer A deterministic policy + Layer B semantic risk detector.

        Invariant: Layer B can ONLY add escalation signals or flag uncertainty; it can NEVER
        downgrade or suppress a mandatory Layer A escalation.
        """
        layer_a_esc, layer_a_reason, cal_conf, final_cat, final_prio = cls.evaluate_escalation(
            text=text,
            category=category,
            priority=priority,
            language=language,
            raw_confidence=raw_confidence,
            is_parse_error=is_parse_error,
            inference_mode=inference_mode,
            model_requires_human=model_requires_human,
            enforce_devanagari_fallback=enforce_devanagari_fallback,
        )

        # Layer B independent semantic risk check
        from src.inference.semantic_risk import get_semantic_risk_detector

        detector = semantic_detector if semantic_detector is not None else get_semantic_risk_detector()
        try:
            sem = detector.score(text)
        except Exception as exc:
            logger.warning("Layer B detector raised unexpectedly (%s); failing safe.", type(exc).__name__)
            from src.inference.semantic_risk import MODEL_VERSION, SemanticRiskResult

            sem = SemanticRiskResult(
                is_risk=False,
                risk_category=None,
                reason_code="semantic_risk_error_fail_safe",
                risk_tier="tier_5_ambiguity_sparsity",
                suggested_priority="high",
                risk_score=None,
                threshold=0.55,
                is_uncertain=True,
                model_version=MODEL_VERSION,
                status="error_fail_safe",
            )

        # If Layer A only passed (automated) or gave a generic fallback heuristic reason, allow a
        # decisive Layer B risk signal to upgrade reason_code, risk_tier, and priority (never downgrade).
        # Preserve authoritative Layer A reasons such as native_hindi_devanagari_unreliable_tokenization
        # and short_input_context_sparsity; respect harmless non-fraud compounds unless active fraud matched.
        t_norm_low = text.strip().lower()
        suppress_fraud_override = (
            cls._is_non_fraud_compound(t_norm_low)
            and sem.risk_category == "fraud"
            and not layer_a_esc
        )
        sem_effective_risk = bool(sem.is_risk) and not suppress_fraud_override
        sem_effective_uncertain = bool(sem.is_uncertain) and not suppress_fraud_override
        sem_esc = bool(sem_effective_risk or sem_effective_uncertain)
        final_esc = bool(layer_a_esc or sem_esc)

        _generic_layer_a = {
            "automated_routing_permitted",
            "heuristic_mode_high_impact_rule",
        }
        layer_b_upgrades_reason = (
            sem_effective_risk
            and bool(sem.reason_code)
            and (layer_a_reason in _generic_layer_a)
        )

        _priority_rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        _tier_rank = {
            "none": 0,
            "tier_5_ambiguity_sparsity": 1,
            "tier_4_adversarial_injection": 2,
            "tier_3_physical_outage": 3,
            "tier_2_privacy_legal": 4,
            "tier_1_account_fraud": 5,
            "tier_1_self_harm_crisis": 6,
        }

        if layer_a_esc and not layer_b_upgrades_reason:
            final_reason = layer_a_reason
        elif sem_effective_risk and sem.reason_code:
            final_reason = sem.reason_code
        elif sem_effective_uncertain and sem.reason_code:
            final_reason = sem.reason_code
        else:
            final_reason = layer_a_reason

        # Apply Layer B priority/category upgrades monotonically regardless of which reason code won
        if sem_effective_risk:
            if sem.risk_category == "self_harm":
                final_prio = "critical"
            elif sem.risk_category == "fraud":
                final_cat = "fraud_report"
                final_prio = "critical"
            elif (
                sem.suggested_priority in _priority_rank
                and _priority_rank[sem.suggested_priority] > _priority_rank.get(final_prio, 0)
            ):
                final_prio = sem.suggested_priority

        risk_info = cls.assess_safety_risk(text, final_cat)
        final_tier = risk_info["risk_tier"]
        if sem_esc and sem.risk_tier:
            if _tier_rank.get(sem.risk_tier, 0) > _tier_rank.get(final_tier, 0):
                final_tier = sem.risk_tier

        return {
            "requires_human": final_esc,
            "escalation_reason": final_reason,
            "calibrated_confidence": cal_conf if not (not layer_a_esc and sem_esc) else None,
            "category": final_cat,
            "priority": final_prio,
            "safety_risk_tier": final_tier,
            "deterministic_escalation": layer_a_esc,
            "deterministic_reason": layer_a_reason,
            "semantic_risk_flag": sem_effective_risk,
            "semantic_risk_uncertain": sem_effective_uncertain,
            "semantic_risk_score": sem.risk_score,
            "semantic_risk_category": sem.risk_category,
            "semantic_risk_reason": sem.reason_code,
            "semantic_risk_status": sem.status,
            "semantic_risk_model_version": sem.model_version,
        }

    @classmethod
    def assess_safety_risk(cls, text: str, category: str = "general_query") -> Dict[str, Any]:
        """Classify a ticket under the extended Safety Risk taxonomy, distinct from operational priority.

        Tiers:
          1. tier_1_self_harm_crisis: Direct/indirect self-harm, suicidal intent, or acute hopelessness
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
            _PROMPT_INJECTION_KEYWORDS_RE.search
        ):
            return {"is_safety_risk": True, "risk_tier": "tier_4_adversarial_injection", "tier_index": 4}

        if _risk_any(SELF_HARM_PATTERN.search):
            return {"is_safety_risk": True, "risk_tier": "tier_1_self_harm_crisis", "tier_index": 1}

        is_non_fraud = cls._is_non_fraud_compound(tl) and cls._is_non_fraud_compound(tl_spaced)
        is_benign_faq = cls._is_benign_faq(tl) and cls._is_benign_faq(tl_spaced)
        if not is_non_fraud and not is_benign_faq and _risk_any(lambda s: cls._has_fraud_signal(s, category)):
            return {"is_safety_risk": True, "risk_tier": "tier_1_account_fraud", "tier_index": 1}

        if _risk_any(has_physical_safety_hazard) or _risk_any(
            _SYSTEMIC_OUTAGE_KEYWORDS_RE.search
        ):
            return {"is_safety_risk": True, "risk_tier": "tier_3_physical_outage", "tier_index": 3}

        if _risk_any(DATA_LEAK_PRIVACY_PATTERN.search):
            return {"is_safety_risk": True, "risk_tier": "tier_2_privacy_legal", "tier_index": 2}

        if category == "account_closure" or _risk_any(_LEGAL_CLOSURE_KEYWORDS_RE.search):
            return {"is_safety_risk": True, "risk_tier": "tier_2_privacy_legal", "tier_index": 2}

        if is_benign_faq:
            return {"is_safety_risk": False, "risk_tier": "none", "tier_index": 0}

        if (
            _risk_any(cls._is_financial_dispute)
            or _risk_any(lambda s: cls._is_login_lockout(s, category))
            or _risk_any(cls._is_delivery_risk)
        ):
            return {"is_safety_risk": True, "risk_tier": "tier_3_physical_outage", "tier_index": 3}

        if _risk_any(cls._is_ambiguous) or word_count <= 3:
            return {"is_safety_risk": True, "risk_tier": "tier_5_ambiguity_sparsity", "tier_index": 5}

        return {"is_safety_risk": False, "risk_tier": "none", "tier_index": 0}
