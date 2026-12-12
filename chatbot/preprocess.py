"""Text normalisation shared by training and inference (must stay identical)."""
import re

_CONTRACTIONS = {
    "i'm": "i am", "can't": "can not", "won't": "will not", "don't": "do not",
    "it's": "it is", "that's": "that is", "what's": "what is", "where's": "where is",
    "i'd": "i would", "i've": "i have", "you've": "you have", "isn't": "is not",
    "hasn't": "has not", "haven't": "have not", "doesn't": "does not", "didn't": "did not",
    "i'll": "i will", "we'll": "we will", "wasn't": "was not", "there's": "there is",
}
_SLANG = {"thx": "thanks", "u": "you", "pls": "please", "plz": "please", "ur": "your", "cod": "cash on delivery"}


def normalize(text: str) -> str:
    """Lowercase, expand contractions/slang, strip punctuation and extra spaces."""
    text = text.lower().strip().replace("\u2019", "'")
    for k, v in _CONTRACTIONS.items():
        text = text.replace(k, v)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [_SLANG.get(t, t) for t in text.split()]
    return " ".join(tokens)
