"""SQuAD-style exact match and token F1, with independent maxima over references."""

from collections import Counter
import re
import string

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = str.maketrans("", "", string.punctuation)


def normalize(answer):
    return " ".join(_ARTICLES.sub(" ", answer.lower().translate(_PUNCTUATION)).split())


def token_f1(prediction, reference):
    predicted = prediction.split()
    expected = reference.split()
    if not predicted or not expected:
        return float(predicted == expected)
    shared = sum((Counter(predicted) & Counter(expected)).values())
    return 2 * shared / (len(predicted) + len(expected))


def score_answer(prediction, references):
    prediction = normalize(prediction)
    normalized = [normalize(reference) for reference in references]
    return {
        "exact_match": max(float(prediction == reference) for reference in normalized),
        "f1": max(token_f1(prediction, reference) for reference in normalized),
    }
