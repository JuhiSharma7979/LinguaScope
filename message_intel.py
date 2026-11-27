"""
Message Intelligence for LinguaScope.

Turns any message (WhatsApp text, email, college notice, bill reminder)
into structured, useful information:

- language (including Hinglish: Hindi written in Latin script)
- key facts: dates, times, amounts, phone numbers, emails, links, codes
- urgency level
- intent (meeting, payment, deadline, question, ...)
- action items with their due date or time
- ready-to-send reply suggestions

Everything runs offline with rules and the project's own models.
"""

import re

from utils import detect_script

# ============================================================
# LANGUAGE DETECTION (script-aware, Hinglish-aware)
# ============================================================

SCRIPT_TO_LANGUAGE = {
    "Devanagari": "Hindi",
    "Bengali": "Bengali",
    "Tamil": "Tamil",
    "Telugu": "Telugu",
    "Arabic": "Arabic",
    "Cyrillic": "Russian",
    "Greek": "Greek",
    "Thai": "Thai",
    "Hangul": "Korean",
    "Hiragana": "Japanese",
    "Katakana": "Japanese",
    "Han": "Chinese",
}

LANGDETECT_NAMES = {
    "en": "English", "fr": "French", "es": "Spanish", "de": "German",
    "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "hi": "Hindi",
    "ru": "Russian", "ja": "Japanese", "ko": "Korean", "ar": "Arabic",
    "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "tr": "Turkish",
    "id": "Indonesian", "sv": "Swedish", "pl": "Polish",
}

HINGLISH_WORDS = {
    "kya", "hai", "hain", "nahi", "nahin", "mera", "meri", "tera", "teri",
    "aap", "tum", "main", "mujhe", "hum", "kal", "aaj", "abhi", "bhai",
    "yaar", "kripya", "kripaya", "jaldi", "turant", "paisa", "paise",
    "kab", "kahan", "kaise", "kyun", "kyunki", "lekin", "aur", "ya",
    "bahut", "accha", "acha", "theek", "thik", "chalo", "karo", "kar",
    "karna", "bhej", "bhejo", "dena", "milna", "ghar", "khata", "band",
    "jayega", "jaayega", "hoga", "hogi", "raha", "rahi", "wala", "wali",
    "ko", "se", "ka", "ki", "ke", "ho", "mat", "sab", "kuch", "ek",
}


def detect_message_language(text):
    """
    Return {"language": str, "method": str}.

    Order: non-Latin script, Hinglish word clues, langdetect (if
    installed), then the project's trained classifier.
    """
    if not isinstance(text, str) or not text.strip():
        return {"language": "Unknown", "method": "No text"}

    script = detect_script(text)
    if script in SCRIPT_TO_LANGUAGE:
        return {
            "language": SCRIPT_TO_LANGUAGE[script],
            "method": f"{script} script",
        }

    words = re.findall(r"[a-zA-Z']+", text.lower())
    if words:
        hits = sum(1 for word in words if word in HINGLISH_WORDS)
        distinct = len({word for word in words if word in HINGLISH_WORDS})
        if distinct >= 2 and hits / len(words) >= 0.25:
            return {
                "language": "Hinglish (Hindi in Latin script)",
                "method": "Hindi word clues",
            }

    try:
        from langdetect import DetectorFactory, detect

        DetectorFactory.seed = 42
        code = detect(text)
        return {
            "language": LANGDETECT_NAMES.get(code, code),
            "method": "langdetect",
        }
    except Exception:
        pass

    try:
        from linguascope import detect_language

        return {
            "language": detect_language(text)["language"],
            "method": "LinguaScope classifier",
        }
    except Exception:
        return {"language": "Unknown", "method": "Unavailable"}


# ============================================================
# ENTITY EXTRACTION
# ============================================================

MONTHS = (
    "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    "aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
WEEKDAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']+|"
    r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|in|org|net|co|io|xyz|top|click|club|"
    r"info|me|ly|gl|link|app)(?:/[^\s<>\"']*)?",
    re.IGNORECASE,
)
PHONE_RE = re.compile(r"(?<![\w/])(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)|\+\d{1,3}[\s-]?\d{6,12}")   # (old, kept for reference)

# A phone number may be written with spaces, dashes, dots or brackets, so we first collect
# "number-like" candidates and then validate each one by its digits.
PHONE_CANDIDATE_RE = re.compile(r"(?<![\w/])(?:\+\s?)?(?:\(\s?)?\d[\d\s().\-]{5,22}\d(?![\w/])")


def _valid_phone(chunk):
    """True if the text looks like a real phone number (digits are checked, not just the layout)."""
    chunk = chunk.strip()
    digits = re.sub(r"\D", "", chunk)
    if chunk.startswith("+"):                                   # international: +91 98765 43210, +44 20 7946 0958
        return 8 <= len(digits) <= 15
    if re.fullmatch(r"(?:0|91|091)?[6-9]\d{9}", digits):        # Indian mobile (optionally 0 / 91 in front)
        return True
    if re.fullmatch(r"0\d{9,11}", digits):                      # landline with STD code: 011-23456789
        return True
    if re.fullmatch(r"1(?:800|860)\d{6,8}", digits):            # toll-free: 1800-123-4567
        return True
    if re.fullmatch(r"\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}", chunk):   # US style: (555) 123-4567
        return True
    return False


def extract_phones(text):
    """All phone numbers in ``text``; dates, amounts and OTP codes are not treated as phones."""
    found = []
    for m in PHONE_CANDIDATE_RE.finditer(text):
        tokens = m.group(0).split()
        best = None
        for i in range(len(tokens)):                            # if neighbouring numbers got glued together,
            for j in range(len(tokens), i, -1):                 # find the longest valid piece inside
                chunk = " ".join(tokens[i:j])
                if _valid_phone(chunk):
                    if best is None or len(chunk) > len(best):
                        best = chunk
                    break
        if best:
            found.append(best.strip(" .-"))
    return found
AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr|\$|€|£|usd)\s?\d[\d,]*(?:\.\d+)?(?:\s?/-)?|"
    r"\b\d[\d,]*(?:\.\d+)?\s?(?:/-|(?:rupees?|rupaye|rupaiye|rupiye|rupay|rupya|rupaya|rupiya|"
    r"rs\.?|inr|dollars?|euros?|usd)\b)|"
    r"\b\d[\d,]*(?:\.\d+)?\s?(?:रुपये|रुपए|रुपया|रूपये|रूपए|रू)",
    re.IGNORECASE,
)
CODE_RE = re.compile(r"\b(?:otp|code|pin|cvv)\D{0,15}(\d{3,8})\b", re.IGNORECASE)

DATE_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})\b(?:,?\s+\d{{4}})?",
    rf"\b(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?",
    r"\b(?:today|tonight|tomorrow|day after tomorrow|this weekend|"
    r"next week|end of the day|eod)\b",
    rf"\b(?:next |this )?(?:{WEEKDAYS})\b",
    r"\b(?:aaj|kal|parso)\b",
    r"आज|कल|परसों|सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार",
]
TIME_PATTERNS = [
    r"\b\d{1,2}(?::\d{2})?\s?(?:am|pm|a\.m\.|p\.m\.)",
    r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b",
    r"\b\d{1,2}\s?(?:o'clock|baje)\b",
]


def _unique(items):
    seen, result = set(), []
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            result.append(item.strip())
    return result


def _drop_contained(items):
    """Remove an item that is just a shorter piece of another item (e.g. '10:30' inside '10:30 am')."""
    cleaned = [i for i in items if i and i.strip()]
    return [i for i in cleaned
            if not any(i != o and i.strip().lower() in o.strip().lower() for o in cleaned)]


def extract_entities(text):
    """Return the key facts found in a message."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    emails = EMAIL_RE.findall(text)
    without_emails = EMAIL_RE.sub(" ", text)

    urls = [u.rstrip(".,;)") for u in URL_RE.findall(without_emails)]
    without_urls = URL_RE.sub(" ", without_emails)

    phones = extract_phones(without_urls)
    dates, times = [], []
    for pattern in DATE_PATTERNS:
        dates += [m.group(0) for m in re.finditer(pattern, without_urls, re.IGNORECASE)]
    for pattern in TIME_PATTERNS:
        times += [m.group(0) for m in re.finditer(pattern, without_urls, re.IGNORECASE)]

    return {
        "dates": _unique(_drop_contained(dates)),
        "times": _unique(_drop_contained(times)),
        "amounts": _unique(AMOUNT_RE.findall(without_urls)),
        "phones": _unique(phones),
        "emails": _unique(emails),
        "links": _unique(urls),
        "codes": _unique(CODE_RE.findall(without_urls)),
    }


# ============================================================
# URGENCY, INTENT, ACTION ITEMS
# ============================================================

URGENT_WORDS = {
    "urgent": 3, "asap": 3, "immediately": 3, "right now": 3, "turant": 3,
    "emergency": 3, "final notice": 3, "last date": 2, "last chance": 2,
    "deadline": 2, "due": 2, "expires": 2, "expiring": 2, "overdue": 3,
    "today": 1, "tonight": 1, "tomorrow": 1, "by eod": 2, "jaldi": 2,
    "abhi": 1, "hurry": 2, "must": 1, "important": 1, "reminder": 1,
    "तुरंत": 3, "जल्दी": 2, "अभी": 1, "आज": 1, "कल": 1, "अंतिम": 2,
}


def _has_word(word, lowered):
    """Whole-word match for ASCII words, substring match for other scripts."""
    if word.isascii():
        return re.search(rf"\b{re.escape(word)}\b", lowered) is not None
    return word in lowered


def detect_urgency(text):
    """Return {"level": Low|Medium|High, "score": int, "signals": [..]}."""
    lowered = str(text).lower()
    score, signals = 0, []
    for word, weight in URGENT_WORDS.items():
        if _has_word(word, lowered):
            score += weight
            signals.append(word)

    if "!" in text:
        score += min(text.count("!"), 2)

    level = "High" if score >= 5 else "Medium" if score >= 2 else "Low"
    return {"level": level, "score": score, "signals": signals}


INTENT_RULES = {
    "Payment or bill": ["pay", "payment", "invoice", "bill", "fees", "fee", "due", "rent", "emi", "paise", "paisa", "फीस", "शुल्क", "भुगतान", "बिल"],
    "Meeting or appointment": ["meeting", "meet", "milna", "milte", "milo", "call", "appointment", "schedule", "reschedule", "interview", "class", "lecture", "बैठक", "मीटिंग"],
    "Deadline or submission": ["submit", "submission", "deadline", "assignment", "project", "report", "last date", "जमा"],
    "Invitation": ["invite", "invitation", "party", "join us", "celebrate", "function", "wedding"],
    "Thanks": ["thank", "thanks", "grateful", "appreciate"],
    "Apology": ["sorry", "apologize", "apologise", "my bad"],
    "Delivery or travel": ["delivery", "delivered", "order", "parcel", "package", "ticket", "flight", "train", "pnr"],
}


def classify_intent(text):
    """Return the most likely purpose of the message (ties go to the earliest mention)."""
    lowered = str(text).lower()
    best, best_key = None, None
    for intent, words in INTENT_RULES.items():
        positions = []
        for word in words:
            if _has_word(word, lowered):
                match = re.search(re.escape(word), lowered)
                positions.append(match.start() if match else len(lowered))
        if positions:
            key = (len(positions), -min(positions))
            if best_key is None or key > best_key:
                best, best_key = intent, key

    if best:
        return best
    if "?" in text:
        return "Question"
    return "General message"


ACTION_CUES = re.compile(
    r"\b(please|kindly|need to|needs to|must|should|have to|remember to|"
    r"don't forget|do not forget|make sure|ensure|submit|send|share|pay|"
    r"call|reply|confirm|complete|bring|book|schedule|reminder|fill|"
    r"upload|attend|carry|karo|bhejo|bhej do|bhejna|batao|dena|karna|kripya|"
    # Hinglish requests: milna (meet), aana (come), le aana (bring), lena, jana, rakhna, yaad rakhna, mat <verb> (don't)
    r"milna|milo|aana|aao|le aana|le aao|lena|lao|jana|jao|dekhna|rakhna|yaad rakhna|"
    r"pahunchna|pahuchna|zaroor|zarur|mat\s+\w+|bhool\s+mat)\b|"
    r"कृपया|करें|करो|जमा|भेजें|भेजो|ज़रूर|जरूर|मिलना|आना|लाना|लेना|जाना|देना|करना|रखना|मत\s+\w+",
    re.IGNORECASE,
)


def _sentences(text):
    parts = re.split(r"(?<=[.!?।])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def extract_action_items(text):
    """Return sentences that ask the reader to do something, with due hints."""
    items = []
    for sentence in _sentences(str(text)):
        if not ACTION_CUES.search(sentence):
            continue
        facts = extract_entities(sentence)
        due = ", ".join((facts["dates"] + facts["times"])[:2]) or "Not specified"
        items.append({"task": sentence.rstrip(), "due": due})
    return items


# ============================================================
# REPLY SUGGESTIONS
# ============================================================

REPLY_TEMPLATES = {
    "Meeting or appointment": [
        ("Confirm", "Thank you for the update. I can attend at the proposed time. See you then."),
        ("Ask to reschedule", "Thanks for letting me know. Could we shift this to another time? I am free later in the day or tomorrow."),
        ("Ask for details", "Thanks. Could you please share the venue or link and the agenda?"),
    ],
    "Payment or bill": [
        ("Acknowledge", "Noted, thank you. I will complete the payment before the due date."),
        ("Ask for details", "Could you please share the exact amount and the payment details again?"),
        ("Request time", "Thanks for the reminder. May I have a couple of extra days to complete this payment?"),
    ],
    "Deadline or submission": [
        ("Acknowledge", "Understood. I will submit it before the deadline."),
        ("Ask for clarity", "Thanks. Could you please confirm the format and where I should submit it?"),
        ("Request extension", "Thank you for the reminder. Would it be possible to get a short extension?"),
    ],
    "Invitation": [
        ("Accept", "Thank you so much for the invitation. I would love to come!"),
        ("Decline politely", "Thank you for inviting me. Unfortunately I cannot make it, but I hope it goes wonderfully."),
        ("Maybe", "Thanks for the invite! I will confirm as soon as I check my schedule."),
    ],
    "Thanks": [
        ("Warm", "You are most welcome! Happy to help anytime."),
        ("Short", "No problem at all!"),
    ],
    "Apology": [
        ("Reassure", "No worries at all, it happens. Thanks for letting me know."),
        ("Move on", "It is okay. Let us sort it out together."),
    ],
    "Delivery or travel": [
        ("Acknowledge", "Thanks for the update. I will keep an eye out."),
        ("Ask for status", "Could you please share the latest status or tracking details?"),
    ],
    "Question": [
        ("Will check", "Good question. Let me check and get back to you shortly."),
        ("Ask for details", "Could you share a little more detail so I can answer properly?"),
    ],
    "General message": [
        ("Acknowledge", "Thanks for your message. I have noted it."),
        ("Ask for details", "Thanks for reaching out. Could you share a bit more detail?"),
    ],
}


def suggest_replies(intent, sentiment=None):
    """Return a list of {"label", "reply"} suggestions for the intent."""
    templates = REPLY_TEMPLATES.get(intent, REPLY_TEMPLATES["General message"])
    replies = [{"label": label, "reply": reply} for label, reply in templates]

    if sentiment == "Negative":
        replies.insert(
            0,
            {
                "label": "Empathetic",
                "reply": "I am sorry for the trouble. Thank you for telling me, and I will do my best to sort this out quickly.",
            },
        )
    return replies


# ============================================================
# FULL ANALYSIS
# ============================================================

def analyze_message(text):
    """Run the complete analysis and return one dictionary."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if not text.strip():
        raise ValueError("Please paste a message first.")

    language = detect_message_language(text)
    facts = extract_entities(text)
    urgency = detect_urgency(text)
    intent = classify_intent(text)
    actions = extract_action_items(text)

    sentiment = None
    if language["language"] == "English":
        try:
            from sentiment_utils import analyze_sentiment

            result = analyze_sentiment(text)
            sentiment = result["sentiment"]
            # The sentiment model is binary and small, so uncertain
            # predictions are reported as Neutral instead of guessing.
            if result["method"] != "Rule-based pattern" and result["confidence"] < 0.75:
                sentiment = "Neutral"
        except Exception:
            sentiment = None

    words = len(re.findall(r"\w+", text))

    return {
        "language": language,
        "facts": facts,
        "urgency": urgency,
        "intent": intent,
        "actions": actions,
        "sentiment": sentiment,
        "replies": suggest_replies(intent, sentiment),
        "word_count": words,
        "reading_seconds": max(1, round(words / 200 * 60)),
    }