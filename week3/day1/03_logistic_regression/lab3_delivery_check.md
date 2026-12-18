# Lab 3: DeliveryCheck Thresholds & Error Inspection (Class 2B)

## Problem Statement
> QuickBite wants to warn customers when an order is likely to arrive over 30 minutes late. Using `delivery_late.csv`, compare a `DummyClassifier` baseline against `LogisticRegression`, test two validation thresholds (`0.50` and `0.35`), and inspect one false alarm (FP) and one missed late order (FN).

**Goal:** Practice stratified splitting, probability extraction (`predict_proba(X)[:, 1]`), confusion matrices, and threshold trade-offs on validation rows only.
**Time Box:** 20 minutes.
**Starting Point:** Run `01_logistic_regression_basics.py` and `02_metrics_and_thresholds.py` (one demo at a time) first.

---

## Step-by-Step Tasks

1. Create `my_labs/lab3_delivery_check.py` (or start from `03_mini_delivery_check.py`).
2. Load `week3/day1/03_logistic_regression/data/delivery_late.csv`, check `y.value_counts()`, and make a **stratified** 180 / 60 / 60 split (`stratify=y`, `random_state=42`).
3. Fit `DummyClassifier(strategy="most_frequent")` and print its accuracy, recall, and F1 on validation rows. Write one sentence explaining the accuracy trap.
4. Fit `LogisticRegression(max_iter=1000)` on `X_train, y_train`.
5. Print `model.classes_` first, then extract `late_probs = model.predict_proba(X_val)[:, 1]`.
6. Compare cutoffs **0.50** and **0.35** on validation rows:
   - Print the confusion matrix with `labels=[0, 1]` (`[[TN, FP], [FN, TP]]`).
   - Print Precision, Recall, and F1 for both cutoffs.
7. Filter `X_val` to show the exact rows where threshold `0.35` was wrong (`actual_late != warning`). Explain **one FP** (false alarm) and **one FN** (missed late order) in customer language.

---

## Check Your Work
- At cutoff **0.50**: `TN=51, FP=2, FN=4, TP=3`.
- At cutoff **0.35**: `TN=51, FP=2, FN=1, TP=6`.
- Which cutoff would you recommend to QuickBite ops, and why? (Keep test rows sealed!)
