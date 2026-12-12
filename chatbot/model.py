"""Pipeline construction + persistence for the intent classifier."""
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB

from .preprocess import normalize

ROOT = Path(__file__).resolve().parent.parent
INTENTS_PATH = ROOT / "data" / "intents.json"
MODEL_PATH = ROOT / "models" / "intent_model.joblib"


def load_intents(path: Path = INTENTS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_xy(path: Path = INTENTS_PATH):
    data = load_intents(path)
    X, y = [], []
    for intent in data["intents"]:
        for p in intent["patterns"]:
            X.append(p)
            y.append(intent["tag"])
    return X, y


def _features():
    # word n-grams capture phrases; char n-grams make it robust to typos
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])


def candidate_models() -> dict:
    return {
        "naive_bayes": Pipeline([("feat", _features()), ("clf", MultinomialNB(alpha=0.1))]),
        "linear_svc_calibrated": Pipeline([("feat", _features()),
                                           ("clf", CalibratedClassifierCV(LinearSVC(C=1.0), cv=3))]),
        "logistic_regression": Pipeline([("feat", _features()),
                                         ("clf", LogisticRegression(C=20, max_iter=2000))]),
    }


def save_model(model, path: Path = MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path = MODEL_PATH):
    return joblib.load(path)
