"""
Week 3, Day 1, Class 2C: Decision Trees, Hyperparameters & Overfitting
======================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day1/04_trees_and_random_forest/01_decision_tree_basics.py

WHAT WE ARE TRYING TO DO HERE:
- Reuse the EXACT SAME QuickBite classification task (`delivery_late.csv`, stratified
  180 train / 60 validation / 60 sealed test split) so we can compare models fairly.
- See how a Decision Tree learns a flowchart of yes/no split questions from training data,
  and inspect those learned rules with `export_text()`.
- Clearly separate TWO kinds of values:
    * Model hyperparameter (chosen BEFORE .fit()): `max_depth=3`
    * Learned parameters (found BY .fit()): split features, split thresholds, leaf answers
- Run a controlled depth experiment (`max_depth=1`, `3`, `None`) and record BOTH
  training F1 and validation F1 to diagnose underfitting vs overfitting.
"""

from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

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
    """Return the exact same stratified 180/60/60 split used in Section 03."""
    orders = pd.read_csv(DATA_PATH)
    X, y = orders[SAFE_FEATURES], orders[TARGET_COL]
    X_pool, _, y_pool, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool
    )
    return X_train, X_val, y_train, y_val


def demo_1_fit_tree_and_export_text() -> None:
    """Fit a shallow Decision Tree and print its learned yes/no dispatch rules with export_text()."""
    print("=== Demo 1: Fit a Decision Tree & Read Its Learned Rules ===")
    X_train, X_val, y_train, y_val = load_splits()

    # max_depth=3 is a MODEL HYPERPARAMETER (a setting we choose before calling .fit()).
    # random_state=42 breaks ties reproducibly.
    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    # Inside .fit(): the tree searches training rows to learn WHICH feature and threshold
    # best separate late orders from on-time orders at each branch.
    tree.fit(X_train, y_train)

    train_f1 = f1_score(y_train, tree.predict(X_train), zero_division=0)
    val_f1 = f1_score(y_val, tree.predict(X_val), zero_division=0)
    print(f"DecisionTreeClassifier(max_depth=3) -> train F1 = {train_f1:.2f} | val F1 = {val_f1:.2f}\n")

    # export_text() turns the learned split features, thresholds, and leaf classes into plain English.
    print("Learned yes/no flowchart rules (export_text):")
    print(export_text(tree, feature_names=SAFE_FEATURES))


def demo_2_depth_experiment_train_vs_val() -> None:
    """Compare max_depth=1, 3, and None on fixed rows to spot underfitting and overfitting."""
    print("=== Demo 2: Depth Experiment (Underfitting vs Generalization vs Overfitting) ===")
    X_train, X_val, y_train, y_val = load_splits()

    # Treat every depth choice as an experiment and ALWAYS record BOTH train and validation scores!
    rows = []
    for depth in [1, 3, None]:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
        tree.fit(X_train, y_train)
        train_f1 = f1_score(y_train, tree.predict(X_train), zero_division=0)
        val_f1 = f1_score(y_val, tree.predict(X_val), zero_division=0)
        label = "None (unlimited)" if depth is None else str(depth)
        rows.append({
            "max_depth": label,
            "Train F1": round(train_f1, 2),
            "Val F1": round(val_f1, 2),
            "Gap (Train - Val)": round(train_f1 - val_f1, 2),
        })

    print(pd.DataFrame(rows).to_string(index=False))
    print("\nHow to read this table:")
    print("  - max_depth=1:    too simple (train 0.00, val 0.00) -> UNDERFITTING")
    print("  - max_depth=3:    best validation F1 (0.46) of the three depths")
    print("  - max_depth=None: memorizes every training row (train 1.00) while val drops to 0.42 -> OVERFITTING")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_fit_tree_and_export_text()
    # demo_2_depth_experiment_train_vs_val()


if __name__ == "__main__":
    main()
