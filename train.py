"""Train + compare intent classifiers, save the best one, write metrics and plots.

Usage:  python train.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from chatbot.model import ROOT, candidate_models, load_xy, save_model

REPORTS = ROOT / "reports"
SEED = 42


def main():
    REPORTS.mkdir(exist_ok=True)
    X, y = load_xy()
    print(f"Loaded {len(X)} utterances across {len(set(y))} intents")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results = {}
    for name, pipe in candidate_models().items():
        scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="accuracy")
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        results[name] = {
            "cv_accuracy_mean": round(float(scores.mean()), 4),
            "cv_accuracy_std": round(float(scores.std()), 4),
            "test_accuracy": round(accuracy_score(y_te, pred), 4),
            "test_macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
        }
        print(f"{name:24s} CV={scores.mean():.3f}±{scores.std():.3f}  test_acc={results[name]['test_accuracy']:.3f}")

    best_name = max(results, key=lambda k: (results[k]["cv_accuracy_mean"], results[k]["test_macro_f1"]))
    print(f"\nBest model: {best_name}")

    # evaluate best on hold-out with full report + confusion matrix
    best = candidate_models()[best_name].fit(X_tr, y_tr)
    pred = best.predict(X_te)
    report = classification_report(y_te, pred, output_dict=True, zero_division=0)
    print(classification_report(y_te, pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, xticks_rotation=60, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion matrix - {best_name} (hold-out set)")
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(results)
    ax.bar(np.arange(len(names)) - 0.2, [results[n]["cv_accuracy_mean"] for n in names], 0.4, label="5-fold CV acc")
    ax.bar(np.arange(len(names)) + 0.2, [results[n]["test_accuracy"] for n in names], 0.4, label="Hold-out acc")
    ax.set_xticks(range(len(names)), names, rotation=15)
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Model comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "model_comparison.png", dpi=130)
    plt.close(fig)

    # final model: refit on ALL data for deployment
    final = candidate_models()[best_name].fit(X, y)
    save_model(final)

    with open(REPORTS / "metrics.json", "w") as f:
        json.dump({"best_model": best_name, "comparison": results,
                   "holdout_report": report, "n_train": len(X_tr), "n_test": len(X_te)}, f, indent=2)
    print("Saved models/intent_model.joblib and reports/")


if __name__ == "__main__":
    main()
