"""
Week 3, Day 1, Class 2C: Random Forests, Fair Model Arena & Cross-Validation Preview
====================================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day1/04_trees_and_random_forest/02_random_forest_and_model_arena.py

WHAT WE ARE TRYING TO DO HERE:
- Understand how scikit-learn's `RandomForestClassifier` lowers variance: it trains many
  diverse trees (`n_estimators=100`, each seeing a random sample of rows and features)
  and AVERAGES their predicted class probabilities before picking the winning class.
- Swap 4 classifiers cleanly inside ONE unified comparison loop on the exact same split:
    1. DummyClassifier (baseline)
    2. LogisticRegression (linear probability model)
    3. DecisionTreeClassifier (single flowchart)
    4. RandomForestClassifier (100-tree ensemble)
- Preview 5-fold Cross-Validation (`cross_val_score`) on `X_pool, y_pool` to see why
  one small validation split can fluctuate (full tuning & pipelines come on Sunday!).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).parent / "data" / "delivery_late.csv"
SAFE_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]
TARGET_COL = "is_late"


def load_splits():
    """Return X_pool, y_pool (240 rows) and stratified 180 train / 60 val splits (60 test sealed)."""
    orders = pd.read_csv(DATA_PATH)
    X, y = orders[SAFE_FEATURES], orders[TARGET_COL]
    X_pool, _, y_pool, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool
    )
    return X_pool, y_pool, X_train, X_val, y_train, y_val


def demo_1_random_forest_probability_averaging() -> None:
    """Show how RandomForestClassifier averages individual tree probabilities on one validation order."""
    print("=== Demo 1: Inside a Random Forest (Averaging 100 Trees' Probabilities) ===")
    _, _, X_train, X_val, y_train, y_val = load_splits()

    # n_estimators=100 is a hyperparameter controlling how many trees the forest builds.
    forest = RandomForestClassifier(n_estimators=100, random_state=42)
    forest.fit(X_train, y_train)

    # Pick one validation order that actually arrived late so we can see how the 100 trees score it.
    late_val_idx = y_val[y_val == 1].index[0]
    one_order = X_val.loc[[late_val_idx]]

    # Collect P(late) from every single tree inside forest.estimators_ and average them.
    tree_probs = [tree.predict_proba(one_order.to_numpy())[0, 1] for tree in forest.estimators_]
    forest_prob = forest.predict_proba(one_order)[0, 1]

    print(f"Inspecting 1 late validation order -> {one_order.iloc[0].to_dict()}")
    print(f"First 10 individual trees' P(late): {[round(p, 2) for p in tree_probs[:10]]}")
    print(f"Average across all 100 trees:       {np.mean(tree_probs):.4f}")
    print(f"forest.predict_proba(one_order):    {forest_prob:.4f} (exact match!)")


def demo_2_model_arena_fair_comparison() -> None:
    """Swap 4 classifiers cleanly inside ONE loop on the exact same stratified split."""
    print("=== Demo 2: Fair Head-to-Head Model Arena (Default .predict() Rule) ===")
    _, _, X_train, X_val, y_train, y_val = load_splits()

    # Notice how every scikit-learn estimator shares the exact same .fit() / .predict() interface!
    candidates = [
        ("DummyClassifier (baseline)", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=1000)),
        ("DecisionTree (max_depth=3)", DecisionTreeClassifier(max_depth=3, random_state=42)),
        ("RandomForest (100 trees)", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]

    rows = []
    for name, model in candidates:
        model.fit(X_train, y_train)
        train_f1 = f1_score(y_train, model.predict(X_train), zero_division=0)
        val_f1 = f1_score(y_val, model.predict(X_val), zero_division=0)
        rows.append({
            "Model": name,
            "Train F1": round(train_f1, 2),
            "Val F1": round(val_f1, 2),
        })

    print(pd.DataFrame(rows).to_string(index=False))
    print("\nNotice: LogisticRegression leads on this validation split (0.50 F1), while the")
    print("uncapped RandomForest scores 1.00 on training rows (signs of overfitting!).")


def demo_3_cross_validation_preview() -> None:
    """Preview 5-fold stratified cross-validation on X_pool (leaving the 60 test rows sealed)."""
    print("=== Demo 3: 5-Fold Cross-Validation Preview (Why One Split Can Fluctuate) ===")
    X_pool, y_pool, _, _, _, _ = load_splits()

    # Rotate 5 validation folds inside the 240-row pool (test set stays completely sealed!).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = [
        ("LogisticRegression", LogisticRegression(max_iter=1000)),
        ("DecisionTree (max_depth=3)", DecisionTreeClassifier(max_depth=3, random_state=42)),
        ("RandomForest (100 trees)", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]

    for name, model in models:
        fold_scores = cross_val_score(model, X_pool, y_pool, cv=cv, scoring="f1")
        print(
            f"{name:<28} -> folds={np.round(fold_scores, 2).tolist()} | "
            f"mean F1={fold_scores.mean():.2f} (+/- {fold_scores.std():.2f})"
        )

    print("\nTakeaway: Individual folds vary! Tomorrow (Sunday) we use CV + Pipelines to tune models reliably.")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_random_forest_probability_averaging()
    # demo_2_model_arena_fair_comparison()
    # demo_3_cross_validation_preview()


if __name__ == "__main__":
    main()
