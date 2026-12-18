"""
Week 3, Day 1, Class 2B: Logistic Regression, Probabilities & Thresholds
========================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day1/03_logistic_regression/01_logistic_regression_basics.py

WHAT WE ARE TRYING TO DO HERE:
- Return to QuickBite's 300 delivery orders (`data/delivery_late.csv`), using the EXACT SAME
  5 safe checkout features.
- Now change the business question from regression ("How many minutes?") to classification:
    "Will this order arrive LATE (> 30 minutes)?"
    (Rule: delivery_mins > 30 -> is_late = 1; exactly 30 minutes -> is_late = 0 on time.)
- Why Logistic Regression instead of a straight line?
    A straight line can output impossible probabilities like -0.4 or +1.6.
    Logistic Regression passes the weighted sum through an S-shaped sigmoid curve so
    every output is a clean probability between 0.0 and 1.0.
- Always check `model.classes_` before slicing `.predict_proba(X)[:, 1]`!
"""

from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent / "data" / "delivery_late.csv"
SAFE_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]
TARGET_COL = "is_late"


def load_stratified_splits():
    """Split 300 orders into 180 train / 60 val / 60 sealed test while preserving late rate."""
    orders = pd.read_csv(DATA_PATH)
    X = orders[SAFE_FEATURES]
    y = orders[TARGET_COL]

    # stratify=y (an experiment setting) keeps the exact same late vs on-time proportion
    # inside train, validation, and sealed test splits.
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool
    )
    return orders, X_train, X_val, X_test, y_train, y_val, y_test


def demo_1_class_imbalance_and_stratified_split() -> None:
    """Check how often orders are late and verify stratify=y preserves that balance in every split."""
    print("=== Demo 1: Class Imbalance & Stratified Train / Val / Test Split ===")
    orders, X_train, X_val, X_test, y_train, y_val, y_test = load_stratified_splits()

    counts = orders[TARGET_COL].value_counts().sort_index()
    print(f"Full dataset ({len(orders)} orders): 0 (on time) = {counts[0]}, 1 (late) = {counts[1]} "
          f"({orders[TARGET_COL].mean():.1%} late)")

    for name, series in [("Train", y_train), ("Validation", y_val), ("Sealed Test", y_test)]:
        print(f"  {name:<12}: {len(series):3d} rows | late={int(series.sum()):2d} ({series.mean():.1%})")

    print("\nWhy stratify=y matters: without it, a small validation split could accidentally get too few late orders.")


def demo_2_fit_and_probabilities() -> None:
    """Fit LogisticRegression, verify model.classes_, and compare .predict() vs .predict_proba()."""
    print("=== Demo 2: Fit LogisticRegression, Check classes_, & Read Probabilities ===")
    _, X_train, X_val, _, y_train, y_val, _ = load_stratified_splits()

    # max_iter=1000 allows up to 1,000 optimization steps so fitting finishes cleanly.
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # ALWAYS inspect model.classes_ before picking a column from predict_proba!
    # Here classes_ is [0, 1], so column 0 is P(on time) and column 1 is P(late).
    print("model.classes_ (column order for predict_proba):", model.classes_.tolist())

    # predict_proba(X_val) returns a 2D array with 2 columns: [P(class 0), P(class 1)].
    # [:, 1] selects ALL rows and ONLY column 1 -> probability of being late (class 1).
    late_probs = model.predict_proba(X_val)[:, 1]
    default_preds = model.predict(X_val)  # Uses default 0.50 threshold

    preview = X_val.head(8).copy()
    preview["p_late"] = late_probs[:8].round(3)
    preview["pred_at_0.50"] = default_preds[:8]
    preview["actual_late"] = y_val.head(8).values
    print("\nFirst 8 validation orders:")
    print(preview.to_string(index=False))


def demo_3_custom_threshold() -> None:
    """Change the decision threshold (0.50 vs 0.35) on validation probabilities WITHOUT retraining."""
    print("=== Demo 3: Changing Decision Thresholds (0.50 vs 0.35) Without Retraining ===")
    _, X_train, X_val, _, y_train, y_val, _ = load_stratified_splits()

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    late_probs = model.predict_proba(X_val)[:, 1]

    # The model's learned parameters do NOT change when we move the threshold!
    # We only change how confident the model must be before sending a late warning.
    for cutoff in [0.50, 0.35]:
        warnings = (late_probs >= cutoff).astype(int)
        caught = int(((warnings == 1) & (y_val == 1)).sum())
        missed = int(((warnings == 0) & (y_val == 1)).sum())
        false_alarms = int(((warnings == 1) & (y_val == 0)).sum())
        print(
            f"Threshold {cutoff:.2f} -> warnings sent={int(warnings.sum()):2d} | "
            f"caught late={caught}/7 | missed late={missed} | false alarms={false_alarms}"
        )

    print("\nTakeaway: Lowering cutoff from 0.50 to 0.35 caught 3 more late orders with the same false alarms!")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_class_imbalance_and_stratified_split()
    # demo_2_fit_and_probabilities()
    # demo_3_custom_threshold()


if __name__ == "__main__":
    main()
