"""
Week 3, Day 1, Class 2B: Classification Metrics, Accuracy Trap & Threshold Trade-Offs
=====================================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day1/03_logistic_regression/02_metrics_and_thresholds.py

WHAT WE ARE TRYING TO DO HERE:
- Expose the ACCURACY TRAP: when ~88% of orders are on time, a lazy DummyClassifier that
  predicts "On Time" for EVERY customer scores 88.3% accuracy while catching 0 late orders!
- Read ONE 2x2 confusion matrix (`labels=[0, 1]` -> [[TN, FP], [FN, TP]]) and compute:
    * Precision = TP / (TP + FP) -> of warnings sent, how many were truly late?
    * Recall    = TP / (TP + FN) -> of actual late orders, how many did we catch?
    * F1 score  = balance of Precision and Recall (punishes ignoring either one)
- Compare thresholds `0.50` vs `0.35` on validation and inspect the exact FP and FN orders.
"""

from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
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


def load_splits():
    """Return stratified 180 train / 60 validation / 60 sealed test splits."""
    orders = pd.read_csv(DATA_PATH)
    X, y = orders[SAFE_FEATURES], orders[TARGET_COL]
    X_pool, _, y_pool, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool
    )
    return X_train, X_val, y_train, y_val


def demo_1_accuracy_trap() -> None:
    """Prove why accuracy alone lies on imbalanced classes using DummyClassifier."""
    print("=== Demo 1: The Accuracy Trap (DummyClassifier Always Guesses On Time) ===")
    X_train, X_val, y_train, y_val = load_splits()

    # strategy="most_frequent" always predicts class 0 (On Time) for every order.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_preds = dummy.predict(X_val)

    acc = accuracy_score(y_val, dummy_preds)
    rec = recall_score(y_val, dummy_preds, zero_division=0)
    f1 = f1_score(y_val, dummy_preds, zero_division=0)

    print(f"DummyClassifier validation accuracy: {acc:.1%}  (looks high!)")
    print(f"DummyClassifier late orders caught:  {int(((dummy_preds == 1) & (y_val == 1)).sum())} out of {int(y_val.sum())}")
    print(f"DummyClassifier Recall:              {rec:.2f}")
    print(f"DummyClassifier F1 score:            {f1:.2f}")
    print("\nTakeaway: Never trust accuracy alone when one class is rare.")


def demo_2_confusion_matrix_precision_recall_f1() -> None:
    """Inspect [[TN, FP], [FN, TP]] at threshold 0.50 and compute Precision, Recall, and F1."""
    print("=== Demo 2: Confusion Matrix, Precision, Recall & F1 (Threshold = 0.50) ===")
    X_train, X_val, y_train, y_val = load_splits()

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    preds = model.predict(X_val)

    # labels=[0, 1] locks row/column order to [[TN, FP], [FN, TP]].
    matrix = confusion_matrix(y_val, preds, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    print("Confusion Matrix (rows = Actual, cols = Predicted):")
    print(f"  Actual On Time (0): TN = {tn:2d} (correct)    | FP = {fp:2d} (false alarm -> extra voucher)")
    print(f"  Actual Late    (1): FN = {fn:2d} (missed late) | TP = {tp:2d} (caught late -> warning sent)")

    # Verify Precision, Recall, and F1 against scikit-learn metrics:
    prec = precision_score(y_val, preds, zero_division=0)
    rec = recall_score(y_val, preds, zero_division=0)
    f1 = f1_score(y_val, preds, zero_division=0)
    print(f"\nPrecision = TP / (TP + FP) = {tp} / ({tp} + {fp}) = {prec:.2f}")
    print(f"Recall    = TP / (TP + FN) = {tp} / ({tp} + {fn}) = {rec:.2f}")
    print(f"F1 score  (balance of both)              = {f1:.2f}")


def demo_3_threshold_sweep_and_error_rows() -> None:
    """Compare cutoffs 0.35 vs 0.50 vs 0.70 on validation and inspect the exact FP and FN orders."""
    print("=== Demo 3: Threshold Trade-Offs & Inspecting False Alarms (FP) / Misses (FN) ===")
    X_train, X_val, y_train, y_val = load_splits()

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]

    summary_rows = []
    for cutoff in [0.35, 0.50, 0.70]:
        warnings = (probs >= cutoff).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, warnings, labels=[0, 1]).ravel()
        summary_rows.append({
            "Threshold": cutoff,
            "TN": tn,
            "FP (False Alarm)": fp,
            "FN (Missed Late)": fn,
            "TP (Caught Late)": tp,
            "Precision": round(precision_score(y_val, warnings, zero_division=0), 2),
            "Recall": round(recall_score(y_val, warnings, zero_division=0), 2),
            "F1": round(f1_score(y_val, warnings, zero_division=0), 2),
        })
    print(pd.DataFrame(summary_rows).to_string(index=False))

    # Inspect the exact validation rows where threshold 0.35 made a mistake.
    warnings_035 = (probs >= 0.35).astype(int)
    audit = X_val.assign(
        p_late=probs.round(3),
        actual_late=y_val.values,
        warning_035=warnings_035,
    )
    mistakes = audit[audit["actual_late"] != audit["warning_035"]]
    print("\nExact validation mistakes at threshold 0.35 (FP = actual 0/warn 1; FN = actual 1/warn 0):")
    print(mistakes.to_string(index=False))


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_accuracy_trap()
    # demo_2_confusion_matrix_precision_recall_f1()
    # demo_3_threshold_sweep_and_error_rows()


if __name__ == "__main__":
    main()
