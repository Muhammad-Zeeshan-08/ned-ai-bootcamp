"""
Week 3, Day 1, Class 2B Mini Application: DeliveryCheck Late-Warning CLI
========================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run interactively:
  python week3/day1/03_logistic_regression/03_mini_delivery_check.py

Run quick non-interactive demo:
  python week3/day1/03_logistic_regression/03_mini_delivery_check.py --demo

REAL-WORLD PROBLEM STATEMENT:
- QuickBite operations wants an early warning system at checkout for orders likely to
  arrive over 30 minutes late (`is_late == 1`).
- Missing a late order leaves an angry customer with cold food (FN).
- Sending too many false alarms wastes support vouchers (FP).
- This CLI compares DummyClassifier against LogisticRegression across validation cutoffs
  and lets ops score any single checkout order live.
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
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


def train_deliverycheck():
    """Fit DummyClassifier and LogisticRegression on the stratified 180/60/60 split."""
    orders = pd.read_csv(DATA_PATH)
    X, y = orders[SAFE_FEATURES], orders[TARGET_COL]
    X_pool, X_test, y_pool, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool
    )

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    logistic = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    val_probs = logistic.predict_proba(X_val)[:, 1]
    return dummy, logistic, X_val, y_val, val_probs, (len(X_train), len(X_val), len(X_test))


def evaluate_cutoff(y_val: pd.Series, val_probs, cutoff: float) -> dict:
    """Compute confusion matrix counts and precision/recall/F1 for one validation threshold."""
    warnings = (val_probs >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, warnings, labels=[0, 1]).ravel()
    return {
        "Threshold": cutoff,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Precision": round(precision_score(y_val, warnings, zero_division=0), 2),
        "Recall": round(recall_score(y_val, warnings, zero_division=0), 2),
        "F1": round(f1_score(y_val, warnings, zero_division=0), 2),
    }


def run_demo() -> None:
    """Print baseline vs LogisticRegression threshold comparison and one sample order score."""
    dummy, logistic, X_val, y_val, val_probs, counts = train_deliverycheck()
    dummy_preds = dummy.predict(X_val)

    print("=== DeliveryCheck Validation Report ===")
    print(f"Stratified split: {counts[0]} train / {counts[1]} validation / {counts[2]} sealed test")
    print(f"model.classes_: {logistic.classes_.tolist()} (column 1 = late)")
    print(
        f"DummyClassifier baseline -> accuracy={(dummy_preds == y_val).mean():.1%}, "
        f"recall={recall_score(y_val, dummy_preds, zero_division=0):.2f}, "
        f"F1={f1_score(y_val, dummy_preds, zero_division=0):.2f}\n"
    )

    table = pd.DataFrame([evaluate_cutoff(y_val, val_probs, c) for c in [0.35, 0.50, 0.70]])
    print(table.to_string(index=False))

    sample = pd.DataFrame([{
        "distance_km": 7.2,
        "item_count": 3,
        "estimated_prep_mins": 11,
        "is_rainy": 1,
        "is_peak_hour": 1,
    }])
    risk = float(logistic.predict_proba(sample)[0, 1])
    status = "SEND LATE WARNING" if risk >= 0.35 else "On time (no warning)"
    print(f"\nSample rainy peak order (7.2 km, 3 items, 11 min est prep): P(late) = {risk:.1%} -> {status}")


def main() -> None:
    if "--demo" in sys.argv:
        run_demo()
        return

    _, logistic, _, y_val, val_probs, counts = train_deliverycheck()
    print(f"DeliveryCheck ready ({counts[0]} train / {counts[1]} val / {counts[2]} sealed test).")

    while True:
        print("\n--- DeliveryCheck Late-Warning CLI ---")
        print("1. Compare Validation Thresholds (0.35, 0.50, 0.70)")
        print("2. Test a Custom Validation Threshold")
        print("3. Score One Checkout Order")
        print("4. Exit")
        choice = input("Choose an option (1-4): ").strip()
        if choice == "1":
            table = pd.DataFrame([evaluate_cutoff(y_val, val_probs, c) for c in [0.35, 0.50, 0.70]])
            print("\n" + table.to_string(index=False))
        elif choice == "2":
            cutoff = float(input("  Enter threshold between 0.05 and 0.95 (e.g. 0.40): ").strip())
            print("\n" + pd.DataFrame([evaluate_cutoff(y_val, val_probs, cutoff)]).to_string(index=False))
        elif choice == "3":
            distance_km = float(input("  Distance in km (e.g. 6.5): ").strip())
            item_count = int(input("  Item count (e.g. 2): ").strip())
            est_prep = float(input("  Estimated prep mins (e.g. 10): ").strip())
            is_rainy = int(input("  Rainy? (1/0): ").strip())
            is_peak = int(input("  Peak hour? (1/0): ").strip())
            cutoff = float(input("  Warning cutoff (e.g. 0.35): ").strip())
            row = pd.DataFrame([{
                "distance_km": distance_km,
                "item_count": item_count,
                "estimated_prep_mins": est_prep,
                "is_rainy": is_rainy,
                "is_peak_hour": is_peak,
            }])
            risk = float(logistic.predict_proba(row)[0, 1])
            label = "SEND LATE WARNING" if risk >= cutoff else "On time"
            print(f"\nLate probability: {risk:.1%} (cutoff {cutoff:.2f}) -> {label}")
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Please enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()
