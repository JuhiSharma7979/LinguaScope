"""
Scam Shield for LinguaScope.

An explainable, rule-based checker for suspicious messages and links
(SMS, WhatsApp, email). Every point added to the risk score comes with
a plain-language reason, so users learn what to look for.

This is a screening aid, not a guarantee. When in doubt, contact the
organisation using the official app, website or phone number.
"""

import re
from urllib.parse import urlparse

# ============================================================
# MESSAGE RULES: (id, regex, weight, reason)
# ============================================================

MESSAGE_RULES = [
    (
        "secret_request",
        r"\b(?:share|send|tell|enter|provide|confirm|verify)\b.{0,40}\b(?:otp|pin|cvv|password|passcode|card number|upi pin)\b|"
        r"\b(?:otp|pin|cvv|password)\b.{0,30}\b(?:share|send|tell|give)\b",
        40,
        "Asks you to share an OTP, PIN, CVV or password. Genuine banks never ask for these.",
    ),
    (
        "account_threat",
        r"\b(?:account|card|sim|number|wallet|upi|khata)\b.{0,40}\b(?:blocked|suspended|deactivated|closed|freeze|frozen|band ho|expire)",
        25,
        "Threatens that an account, card or SIM will be blocked or suspended.",
    ),
    (
        "kyc_update",
        r"\bkyc\b|\bupdate (?:your )?(?:pan|aadhaar|aadhar|details)\b",
        20,
        "Mentions urgent KYC or document updates, a very common scam hook.",
    ),
    (
        "prize",
        r"\b(?:you (?:have )?won|lottery|lucky draw|prize|jackpot|congratulations|cashback of|reward points?|free gift|winner)\b",
        25,
        "Claims you won a prize, lottery or reward you never applied for.",
    ),
    (
        "pressure",
        r"\b(?:urgent|immediately|within \d+ (?:hours?|minutes?)|last chance|final notice|act now|today only|turant|jaldi)\b",
        15,
        "Uses time pressure to stop you from thinking or verifying.",
    ),
    (
        "legal_threat",
        r"\b(?:arrest|legal action|police|court|fir|warrant|cyber crime|customs|penalty|fine)\b",
        20,
        "Uses fear of police, court or penalties. Scammers often impersonate authorities.",
    ),
    (
        "payment_ask",
        r"\b(?:pay|send|transfer|deposit)\b.{0,40}(?:₹|rs\.?|inr|\$|fee|charges?|processing|registration|advance)|"
        r"\b(?:gift card|bitcoin|crypto|usdt|western union)\b",
        25,
        "Asks for an upfront fee, advance, gift card or crypto payment.",
    ),
    (
        "remote_access",
        r"\b(?:anydesk|teamviewer|quicksupport|screen share|remote access)\b",
        35,
        "Asks you to install a remote-access app. This lets scammers control your phone.",
    ),
    (
        "refund_lure",
        r"\b(?:refund|reversal|claim your|tax refund|excess amount)\b",
        15,
        "Offers a refund or money back, a common bait.",
    ),
    (
        "job_offer",
        r"\b(?:work from home|part[- ]time job|earn (?:₹|rs\.?)?\s?\d|daily income|like and earn|task based)\b",
        25,
        "Offers easy money for simple tasks, a known fake-job pattern.",
    ),
    (
        "secrecy",
        r"\b(?:do not tell|don't tell|keep (?:this )?secret|confidential|dont share with anyone)\b",
        15,
        "Asks you to keep it secret from family, friends or the bank.",
    ),
    (
        "click_action",
        r"\b(?:click|tap|open|visit|login|log in)\b.{0,30}\b(?:link|below|here|now)\b",
        10,
        "Pushes you to click a link immediately.",
    ),
]

# ============================================================
# EXTRA PATTERNS: Hinglish (Roman Hindi) and Hindi (Devanagari)
# Appended to the English rule of the same id. Devanagari patterns avoid \b because
# combining vowel signs are not "word" characters in Python regex.
# ============================================================
EXTRA_PATTERNS = {
    "secret_request": (
        r"\b(?:otp|pin|cvv|password)\b.{0,30}\b(?:batao|bata do|bataiye|batayen|bhejo|bhej do|bhejiye|share karo|de do|dijiye)\b|"
        r"\b(?:batao|bataiye|batayen|bhejo|bhejiye|share karo)\b.{0,30}\b(?:otp|pin|cvv|password)\b|"
        r"(?:ओटीपी|पिन|सीवीवी|पासवर्ड).{0,30}(?:बताएं|बताइए|बताओ|बता दें|भेजें|भेजो|शेयर|दीजिए|दें)|"
        r"(?:बताएं|बताइए|बताओ|भेजें|शेयर करें).{0,30}(?:ओटीपी|पिन|सीवीवी|पासवर्ड)"
    ),
    "account_threat": (
        r"\b(?:account|khata|card|sim|connection|bijli|electricity|gas|number|wallet|upi)\b.{0,40}\b(?:kat jayega|kat jaayega|kat diya jayega|"
        r"kat jaye|band ho jayega|band ho jaayega|band kar diya jayega|block ho jayega|block ho jaayega|suspend ho jayega|disconnect(?:ed)?)\b|"
        r"(?:खाता|अकाउंट|कार्ड|सिम|कनेक्शन|बिजली|वॉलेट).{0,40}(?:बंद|ब्लॉक|सस्पेंड|कट जाएगा|कट जायेगा|निलंबित)"
    ),
    "kyc_update": (
        r"\b(?:bill|connection)\b.{0,30}\bupdate\b|\bupdate\b.{0,30}\b(?:bill|connection)\b|"
        r"केवाईसी|केवाइसी|केवायसी|आधार.{0,20}अपडेट|पैन.{0,20}अपडेट"
    ),
    "prize": (
        r"\b(?:lottery jeet|jeeti hai|jeete hain|jeet gaye|jeet liya|inaam|inam)\b|"
        r"लॉटरी|इनाम|जीत(?:ा|ी|े) है|जीत लिया|बधाई|लकी ड्रा"
    ),
    "pressure": r"\b(?:abhi|aaj hi|fauran|foran|jaldi se)\b|तुरंत|जल्दी|फौरन|अभी|आज ही|तत्काल",
    "legal_threat": r"गिरफ्तार|पुलिस|कोर्ट|जुर्माना|वारंट|साइबर क्राइम",
    "payment_ask": (
        r"\b(?:rupaye|rupiye|rupees?|rs)\b.{0,30}\b(?:bhej|bhejo|bhejein|bhejiye|jama|transfer)\w*|"
        r"\b(?:bhej|bhejo|bhejein|bhejiye|jama)\w*\b.{0,30}\b(?:rupaye|rupiye|fee|charges?|processing|registration|advance)\b|"
        r"(?:फीस|शुल्क|चार्ज|रुपये|रुपए|₹).{0,30}(?:भेजें|भेजो|जमा|ट्रांसफर|दें)|"
        r"(?:भेजें|भेजो|जमा करें|ट्रांसफर).{0,30}(?:फीस|शुल्क|चार्ज|रुपये|रुपए|₹)"
    ),
    "remote_access": r"एनीडेस्क|टीमव्यूअर",
    "refund_lure": r"रिफंड|पैसे वापस",
    "job_offer": r"घर बैठे कमाएं|वर्क फ्रॉम होम|रोज कमाएं",
    "click_action": r"(?:क्लिक|लिंक).{0,20}(?:करें|पर)",
}
MESSAGE_RULES = [
    (rid, pat + ("|" + EXTRA_PATTERNS[rid] if rid in EXTRA_PATTERNS else ""), w, why)
    for rid, pat, w, why in MESSAGE_RULES
]
MESSAGE_RULES.append((
    "call_number",
    r"\b(?:call|contact|whatsapp|sampark)\b.{0,25}(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)|"
    r"(?<!\d)[6-9]\d{9}(?!\d).{0,15}\b(?:par|pe|per|on)\b.{0,10}\b(?:call|contact|whatsapp)",
    15,
    "Asks you to call or WhatsApp an unknown mobile number instead of an official helpline.",
))

# A warning such as "Do not share your OTP" is NOT a request for the OTP, so such clauses are
# removed before the secret_request rule is tested.
NEGATED_SHARE = re.compile(
    r"\b(?:do not|don't|dont|never|should not|shouldn't|must not)\s+(?:\w+\s+){0,2}?"
    r"(?:share|send|tell|give|reveal|disclose|provide)\b[^.!?,;\n]*|"
    r"\b(?:mat|na|nahi|nahin)\s+(?:\w+\s+){0,2}?(?:batao|bataiye|batayen|bhejo|bhejiye|share karo|share karein|do|dena|dijiye)\b|"
    r"(?:न|नहीं|मत)\s*(?:\S+\s+){0,2}?(?:बताएं|बताइए|बताओ|भेजें|शेयर करें|दें)",
    re.IGNORECASE,
)


# ============================================================
# LINK RULES
# ============================================================

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "cutt.ly", "rb.gy",
    "is.gd", "shorturl.at", "tiny.cc", "ow.ly", "t.ly", "rebrand.ly",
}
RISKY_TLDS = {
    "xyz", "top", "click", "club", "work", "loan", "tk", "ml", "ga",
    "cf", "gq", "icu", "buzz", "monster", "rest", "support", "zip",
}
BRANDS = {
    "sbi": {"sbi.co.in", "onlinesbi.sbi", "sbi.bank.in"},
    "hdfc": {"hdfcbank.com", "hdfc.com"},
    "icici": {"icicibank.com"},
    "axis": {"axisbank.com"},
    "paytm": {"paytm.com"},
    "phonepe": {"phonepe.com"},
    "amazon": {"amazon.in", "amazon.com"},
    "flipkart": {"flipkart.com"},
    "paypal": {"paypal.com"},
    "google": {"google.com"},
    "irctc": {"irctc.co.in"},
    "whatsapp": {"whatsapp.com"},
    "netflix": {"netflix.com"},
    "instagram": {"instagram.com"},
}
TWO_PART_SUFFIXES = {"co.in", "gov.in", "co.uk", "org.in", "ac.in", "nic.in", "net.in"}


def _registered_domain(host):
    parts = host.lower().strip(".").split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in TWO_PART_SUFFIXES:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host.lower()


def analyze_link(url):
    """Return {"url", "host", "points", "flags": [str]} for one link."""
    raw = url.strip()
    parsed = urlparse(raw if "://" in raw else "http://" + raw)
    host = (parsed.hostname or "").lower()
    flags, points = [], 0

    if not host:
        return {"url": raw, "host": "", "points": 0, "flags": []}

    registered = _registered_domain(host)
    tld = host.rsplit(".", 1)[-1]

    if registered in SHORTENERS:
        flags.append("Shortened link hides the real destination.")
        points += 15
    if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host):
        flags.append("Uses a raw IP address instead of a website name.")
        points += 25
    if raw.lower().startswith("http://"):
        flags.append("Not secured with HTTPS.")
        points += 5
    if tld in RISKY_TLDS:
        flags.append(f"Uses the .{tld} ending, often seen in throwaway scam sites.")
        points += 15
    if "@" in parsed.netloc:
        flags.append("Contains '@' which can disguise the real address.")
        points += 20
    if host.count("-") >= 2 or sum(ch.isdigit() for ch in host) >= 4:
        flags.append("Domain has many hyphens or digits, typical of fake lookalikes.")
        points += 10
    if host.count(".") >= 4:
        flags.append("Has an unusually long chain of subdomains.")
        points += 10

    for brand, official in BRANDS.items():
        if brand in host.replace("-", "") and registered not in official:
            flags.append(
                f"Mentions '{brand}' but is not the official {brand} website."
            )
            points += 30
            break

    return {"url": raw, "host": host, "points": points, "flags": flags}


# ============================================================
# MAIN CHECK
# ============================================================

URL_FINDER = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']+|"
    r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|in|org|net|co|io|xyz|top|click|club|"
    r"info|me|ly|gl|link|app|support|zip)\b(?:/[^\s<>\"']*)?",
    re.IGNORECASE,
)
EMAIL_FINDER = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

BASE_ADVICE = [
    "Never share OTP, PIN, CVV or passwords with anyone, even bank staff.",
    "Do not click unknown links. Open the official app or type the website yourself.",
    "If unsure, call the number printed on your card or the official website.",
]


def risk_level(score):
    if score >= 50:
        return "Likely scam"
    if score >= 20:
        return "Suspicious"
    return "Looks safe"


def check_message(text):
    """
    Score a message from 0 to 100 and explain why.

    Returns {"score", "level", "reasons", "links", "advice"}.
    """
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if not text.strip():
        raise ValueError("Please paste a message first.")

    lowered = text.lower()
    reasons, score = [], 0

    for rule_id, pattern, weight, reason in MESSAGE_RULES:
        subject = NEGATED_SHARE.sub(" ", lowered) if rule_id == "secret_request" else lowered
        if re.search(pattern, subject, re.IGNORECASE | re.DOTALL):
            score += weight
            reasons.append({"rule": rule_id, "points": weight, "reason": reason})

    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 20 and sum(c.isupper() for c in letters) / len(letters) > 0.5:
        score += 8
        reasons.append(
            {"rule": "shouting", "points": 8, "reason": "Written mostly in CAPITAL letters to create panic."}
        )
    if text.count("!") >= 3:
        score += 5
        reasons.append(
            {"rule": "exclamation", "points": 5, "reason": "Excessive exclamation marks."}
        )

    cleaned = EMAIL_FINDER.sub(" ", text)
    links = [analyze_link(u.rstrip(".,;)")) for u in URL_FINDER.findall(cleaned)]
    link_points = min(sum(link["points"] for link in links), 40)
    score += link_points

    score = min(score, 100)
    level = risk_level(score)

    advice = list(BASE_ADVICE)
    if any(r["rule"] == "remote_access" for r in reasons):
        advice.insert(0, "Do not install any app they suggest. Hang up and block the sender.")
    if any(r["rule"] in ("prize", "job_offer", "payment_ask") for r in reasons):
        advice.append("Real prizes and jobs never ask you to pay a fee first.")
    if score >= 50:
        advice.append("Report it: call 1930 or visit cybercrime.gov.in (India).")

    return {
        "score": score,
        "level": level,
        "reasons": reasons,
        "links": links,
        "advice": advice,
    }