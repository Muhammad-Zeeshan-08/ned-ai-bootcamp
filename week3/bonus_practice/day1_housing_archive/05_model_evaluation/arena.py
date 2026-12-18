"""Compare BudgetCheck and a decision tree on exactly the same homes."""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).parent / "data/homes.csv"
SCORES = ["accuracy", "precision", "recall", "f1"]


def load():
    homes = pd.read_csv(DATA)
    homes["fits"] = (homes.price_m <= 20).astype(int)
    return homes


def features(rows):
    # Reuse Chapter 03's scale. Price is only for making labels.
    return (rows[["sqft"]] - 1200) / 200


def train(homes):
    rows = homes[homes.split == "train"]
    models = {
        "Logistic regression": LogisticRegression(tol=1e-10),
        "Decision tree": DecisionTreeClassifier(max_depth=2, random_state=42),
    }
    for model in models.values():
        model.fit(features(rows), rows.fits)
    return models


def metrics(actual, predicted):
    # Put Yes first on BOTH axes, just like the playground.
    matrix = confusion_matrix(actual, predicted, labels=[1, 0])
    (tp, fn), (fp, tn) = matrix.tolist()
    # None means there was no relevant group to measure.
    def ratio(top, bottom):
        return top / bottom if bottom else None

    return {
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "accuracy": ratio(tp + tn, tp + fp + fn + tn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def evaluate(model, homes, split, cutoff):
    if split not in ("validation", "test") or not 0 <= cutoff <= 1:
        raise ValueError("Use validation or test and a cutoff from 0 to 1.")
    rows = homes[homes.split == split].copy()
    # Round away tiny numerical differences at the 50% boundary.
    rows["chance"] = model.predict_proba(features(rows))[:, 1].round(10)
    rows["call"] = (rows.chance >= cutoff).astype(int)
    rows["result"] = [
        ("T" if truth == call else "F") + ("P" if call else "N")
        for truth, call in zip(rows.fits, rows.call)
    ]
    return metrics(rows.fits, rows.call), rows
