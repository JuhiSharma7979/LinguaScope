"""
LinguaScope Sentiment Analysis

A lightweight rule-based + machine-learning sentiment system.

The ML model is cached so it is not retrained unnecessarily.
"""

import re

from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# ============================================================
# TRAINING DATA
# ============================================================

POSITIVE_EXAMPLES = [
    "I love this",
    "I really like this",
    "This is amazing",
    "This is wonderful",
    "This is excellent",
    "This is fantastic",
    "I am happy",
    "I feel great",
    "I enjoyed this",
    "This is very good",
    "What a beautiful experience",
    "I am satisfied",
    "I really enjoyed the project",
    "The result is excellent",
    "This works perfectly",
    "I like this application",
    "This is helpful",
    "I am pleased",
    "Great job",
    "Well done",
    "This is impressive",
    "I am excited",
    "I appreciate this",
    "This made me happy",
    "I love learning this",
    "The experience was good",
    "Everything is working well",
    "I am very satisfied",
    "This is useful",
    "I feel positive",
    "I am grateful",
    "The project is great",
    "The solution is perfect",
    "This is enjoyable",
    "I like the result",
]


NEGATIVE_EXAMPLES = [
    "I hate this",
    "I really dislike this",
    "This is terrible",
    "This is awful",
    "This is bad",
    "This is horrible",
    "I am unhappy",
    "I feel terrible",
    "I did not enjoy this",
    "This is disappointing",
    "I am dissatisfied",
    "This does not work",
    "This is useless",
    "I am frustrated",
    "I am angry",
    "This is annoying",
    "I regret this",
    "The result is poor",
    "This experience was bad",
    "I don't like this",
    "I does not like this",
    "I dislike this",
    "This is boring",
    "This is confusing",
    "I am disappointed",
    "Nothing works",
    "This failed",
    "The project is bad",
    "The solution is terrible",
    "I feel negative",
    "This is not helpful",
    "I don't want this",
    "I am not satisfied",
    "The result is disappointing",
    "This experience is awful",
]


# ============================================================
# EXPLICIT PATTERNS
# ============================================================

NEGATIVE_PATTERNS = [
    r"\bi hate\b",
    r"\bi dislike\b",
    r"\bi don't like\b",
    r"\bi do not like\b",
    r"\bi does not like\b",
    r"\bterrible\b",
    r"\bawful\b",
    r"\bhorrible\b",
    r"\bdisappointing\b",
    r"\bfrustrated\b",
    r"\bangry\b",
    r"\bannoying\b",
    r"\buseless\b",
    r"\bpoor\b",
    r"\bfailed\b",
    r"\bnot (?:very )?(?:happy|good|satisfied|great|helpful|worth)\b",
    r"\b(?:do not|don't|dont|does not|doesn't) (?:recommend|enjoy|like|love)\b",
    r"\bwaste of (?:time|money)\b",
    r"\bnever again\b",
]

POSITIVE_PATTERNS = [
    r"\bi love\b",
    r"\bi like\b",
    r"\bamazing\b",
    r"\bwonderful\b",
    r"\bexcellent\b",
    r"\bfantastic\b",
    r"\bgreat\b",
    r"\bhappy\b",
    r"\bhelpful\b",
    r"\bperfect\b",
    r"\benjoy\b",
    r"\bsatisfied\b",
    r"\bimpressive\b",
    r"\bdelicious\b",
    r"\bwonderful\b",
    r"\bhighly recommend\b",
    r"\bworth it\b",
]


# ============================================================
# BUILD MODEL
# ============================================================

@lru_cache(maxsize=1)
def build_sentiment_model():

    texts = (
        POSITIVE_EXAMPLES +
        NEGATIVE_EXAMPLES
    )

    labels = (
        ["positive"] * len(POSITIVE_EXAMPLES) +
        ["negative"] * len(NEGATIVE_EXAMPLES)
    )

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(texts, labels)

    return model


# ============================================================
# EXPLICIT SENTIMENT
# ============================================================

def detect_explicit_sentiment(text):

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    cleaned = text.lower().strip()

    for pattern in NEGATIVE_PATTERNS:

        if re.search(pattern, cleaned):

            return "Negative"

    for pattern in POSITIVE_PATTERNS:

        if re.search(pattern, cleaned):

            return "Positive"

    return None


# ============================================================
# MAIN SENTIMENT FUNCTION
# ============================================================

def analyze_sentiment(text, model=None):
    """
    Return {"sentiment": "Positive"|"Negative", "confidence": 0-1, "method": str}.

    Explicit phrases (including negations such as "do not recommend") are
    checked first; otherwise the TF-IDF + Logistic Regression model decides.
    """
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if not text.strip():
        raise ValueError("Please enter some text.")

    explicit = detect_explicit_sentiment(text)

    if explicit:
        return {
            "sentiment": explicit,
            "confidence": 0.95,
            "method": "Rule-based pattern",
        }

    model = model or build_sentiment_model()
    prediction = model.predict([text])[0]
    confidence = float(max(model.predict_proba([text])[0]))

    return {
        "sentiment": str(prediction).capitalize(),
        "confidence": confidence,
        "method": "TF-IDF + Logistic Regression",
    }
