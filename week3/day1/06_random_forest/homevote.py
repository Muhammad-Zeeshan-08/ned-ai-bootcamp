"""HomeVote compares an individual tree and a forest on fictional homes."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).parent / "data/homes.csv"
FEATURES = ["sqft", "distance_km", "age_years"]
DEPTH = 3
SEED = 42
MAX_TREES = 15


def load():
    homes = pd.read_csv(DATA)
    homes["fits"] = (homes.price_m <= 20).astype(int)
    return homes


def train(homes, count):
    if not 1 <= count <= MAX_TREES:
        raise ValueError("Choose between 1 and 15 trees.")
    rows = homes[homes.split == "train"]
    # Keep the same depth, inputs and training pool for a fair comparison.
    single = DecisionTreeClassifier(max_depth=DEPTH, random_state=SEED)
    forest = RandomForestClassifier(
        n_estimators=count, max_depth=DEPTH, bootstrap=True,
        max_features=1, random_state=SEED,
    )
    for model in (single, forest):
        model.fit(rows[FEATURES], rows.fits)
    return single, forest


def votes(forest, home):
    # Pass the same three clues in the same order to every tree.
    inputs = home[FEATURES].to_numpy()
    details = []
    for number, tree in enumerate(forest.estimators_, start=1):
        chance = tree.predict_proba(inputs)[0, 1]
        root = tree.tree_.feature[0]
        question = (f"{FEATURES[root]} ≤ {tree.tree_.threshold[0]:g}"
                    if root >= 0 else "No split")
        details.append((number, question, chance, "Call" if chance > .5 else "Skip"))
    return pd.DataFrame(details, columns=["tree", "first_question", "yes_share", "label"])


def evaluate(model, homes, split):
    if split not in ("validation", "test"):
        raise ValueError("Choose validation or test.")
    rows = homes[homes.split == split].copy()
    rows["yes_share"] = model.predict_proba(rows[FEATURES])[:, 1]
    # Keep sklearn's default rule. An exact tie goes to class 0 (Skip).
    rows["call"] = model.predict(rows[FEATURES])
    rows["correct"] = rows.call == rows.fits
    scores = {
        "Accuracy": accuracy_score(rows.fits, rows.call),
        "Precision": precision_score(rows.fits, rows.call, zero_division=float("nan")),
        "Recall": recall_score(rows.fits, rows.call),
        "F1": f1_score(rows.fits, rows.call),
    }
    return scores, rows
