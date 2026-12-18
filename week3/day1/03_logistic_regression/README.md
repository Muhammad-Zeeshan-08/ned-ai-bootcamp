# Section 03: Logistic Regression & Classification Metrics (DeliveryCheck)

**Domain:** QuickBite late-delivery warnings (`delivery_mins > 30` is late `1`; `<= 30` is on time `0`)
**Mini-Project:** DeliveryCheck CLI

## Learning Objectives
1. Explain why a straight line fails for yes/no targets and how Logistic Regression outputs probabilities in `[0, 1]`.
2. Use `stratify=y` so imbalanced classes stay balanced across train, validation, and test splits.
3. Verify `model.classes_` before slicing `.predict_proba(X)[:, 1]`.
4. Spot the **accuracy trap** with `DummyClassifier`, read a 2x2 confusion matrix (`TN, FP, FN, TP`), compute **Precision / Recall / F1**, and tune decision thresholds on validation rows only.

## Files in This Folder
- `01_logistic_regression_basics.py`: 3 demos (class imbalance & `stratify=y`, `.classes_` & `.predict_proba()`, custom thresholds).
- `02_metrics_and_thresholds.py`: 3 demos (accuracy trap, confusion matrix + P/R/F1, threshold sweep & FP/FN row audit).
- `03_mini_delivery_check.py`: Interactive + `--demo` DeliveryCheck CLI.
- `lab3_delivery_check.md`: 20-minute hands-on lab.
- `data/delivery_late.csv`: 300 fictional QuickBite orders (exact match to Saturday slides).

## Quick Run Commands (from repo root)
```bash
# First-time setup (install Week 3 packages into your active .venv)
pip install -r week3/requirements.txt

# Uncomment one demo at a time inside main()
python week3/day1/03_logistic_regression/01_logistic_regression_basics.py
python week3/day1/03_logistic_regression/02_metrics_and_thresholds.py

# Run the DeliveryCheck CLI
python week3/day1/03_logistic_regression/03_mini_delivery_check.py --demo
python week3/day1/03_logistic_regression/03_mini_delivery_check.py
```

**Next:** Compare Logistic Regression head-to-head against Decision Trees and Random Forests in [Section 04: DecisionLab](../04_trees_and_random_forest/README.md).
