"""
Week 3, Day 1, Class 2C Mini Application: DecisionLab Model Arena CLI
=====================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run interactively:
  python week3/day1/04_trees_and_random_forest/03_mini_decision_lab.py

Run quick non-interactive demo:
  python week3/day1/04_trees_and_random_forest/03_mini_decision_lab.py --demo

REAL-WORLD PROBLEM STATEMENT:
- Before deploying QuickBite's late-delivery classifier, the team must pick an algorithm
  honestly using ONE shared validation split.
- DecisionLab runs the depth experiment (`max_depth=1, 3, None`), pits all 4 classifiers
  head-to-head on identical validation rows, and checks where the top two models disagree.
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
    """Load delivery_late.csv and make the stratified 180 train / 60 val / 60 sealed test split."""
    orders = pd.read_csv(DATA_PATH)
    X, y = orders[SAFE_FEATURES], orders[TARGET_COL]
    X_pool, X_test, y_pool, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool
    )
    return X_train, X_val, y_train, y_val, len(X_test)


def evaluate_models(X_train, X_val, y_train, y_val, tree_depth: int = 3):
    """Train all 4 arena models and return a scoreboard plus fitted models."""
    models = {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(max_iter=1000),
        f"DecisionTree(depth={tree_depth})": DecisionTreeClassifier(max_depth=tree_depth, random_state=42),
        "RandomForest(100)": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        rows.append({
            "Model": name,
            "Train F1": round(f1_score(y_train, model.predict(X_train), zero_division=0), 2),
            "Val F1": round(f1_score(y_val, model.predict(X_val), zero_division=0), 2),
        })
    return pd.DataFrame(rows), models


def run_demo() -> None:
    """Run the depth experiment, 4-model arena comparison, and show disagreements."""
    X_train, X_val, y_train, y_val, sealed_count = load_splits()
    print("=== DecisionLab Model Arena ===")
    print(f"Stratified split: {len(X_train)} train / {len(X_val)} validation / {sealed_count} sealed test\n")

    print("1) Tree Depth Experiment:")
    depth_rows = []
    for depth in [1, 3, None]:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
        depth_rows.append({
            "max_depth": "None" if depth is None else depth,
            "Train F1": round(f1_score(y_train, tree.predict(X_train), zero_division=0), 2),
            "Val F1": round(f1_score(y_val, tree.predict(X_val), zero_division=0), 2),
        })
    print(pd.DataFrame(depth_rows).to_string(index=False))

    print("\n2) Head-to-Head Model Arena (default .predict() rule):")
    scoreboard, models = evaluate_models(X_train, X_val, y_train, y_val, tree_depth=3)
    print(scoreboard.to_string(index=False))

    logistic_preds = models["LogisticRegression"].predict(X_val)
    tree_preds = models["DecisionTree(depth=3)"].predict(X_val)
    disagree = X_val.assign(actual=y_val.values, logistic=logistic_preds, tree_d3=tree_preds)
    disagree = disagree[disagree["logistic"] != disagree["tree_d3"]]
    print(f"\n3) Orders where LogisticRegression and DecisionTree(depth=3) disagree ({len(disagree)} rows):")
    print(disagree.to_string(index=False))


def main() -> None:
    if "--demo" in sys.argv:
        run_demo()
        return

    X_train, X_val, y_train, y_val, sealed_count = load_splits()
    print(f"DecisionLab ready ({len(X_train)} train / {len(X_val)} val / {sealed_count} sealed test).")

    while True:
        print("\n--- DecisionLab Arena ---")
        print("1. Run Full 4-Model Arena (default depth=3)")
        print("2. Test a Custom Decision Tree Depth & Print Its Rules")
        print("3. Exit")
        choice = input("Choose an option (1-3): ").strip()
        if choice == "1":
            scoreboard, _ = evaluate_models(X_train, X_val, y_train, y_val, tree_depth=3)
            print("\n" + scoreboard.to_string(index=False))
        elif choice == "2":
            raw = input("  Enter max_depth (integer like 2, 4, 6 or blank for None): ").strip()
            depth = None if raw == "" else int(raw)
            tree = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
            tr_f1 = f1_score(y_train, tree.predict(X_train), zero_division=0)
            va_f1 = f1_score(y_val, tree.predict(X_val), zero_division=0)
            print(f"\nmax_depth={depth} -> Train F1={tr_f1:.2f} | Val F1={va_f1:.2f}\n")
            print(export_text(tree, feature_names=SAFE_FEATURES))
        elif choice == "3":
            print("Goodbye!")
            break
        else:
            print("Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
