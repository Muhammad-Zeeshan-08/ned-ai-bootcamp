# Section 01: ML Foundations, Parameters, Splits & Leakage

**Domain:** QuickBite (Karachi food delivery)
**Mini-Project:** Leakage Detective

## Learning Objectives
1. Explain the difference between a human-written rule (`PKR 50/km`) and a learned model (`y_hat = w * x + b`).
2. Define **feature**, **input (`x`)**, **parameter (`w`, `b`)**, **prediction (`y_hat`)**, and **target value (`y`)**.
3. Fit your first `LinearRegression` model in Python and inspect `.coef_` and `.intercept_`.
4. Follow the Universal 5-Step ML Template (inspect -> split -> baseline -> fit -> validate) and catch checkout data leakage.

## Files in This Folder
- `01_first_model_and_parameters.py`: 3 step-by-step demos (written rule vs pizza orders, 2D `X` shape & `.fit()`, noisy rainy orders).
- `02_splits_baselines_and_leakage.py`: 4 step-by-step demos (schema check, train/val/test split, median baseline vs linear model, `actual_prep_mins` leakage trap).
- `03_mini_leakage_detective.py`: Interactive + `--demo` CLI comparing baseline, honest, and leaky models on QuickBite orders.
- `lab1_leakage_and_baseline.md`: 30-minute hands-on lab.
- `data/delivery_late.csv`: 300 fictional QuickBite completed orders (exact match to Saturday slides).
- `data/print_jobs.csv`: 100 fictional print-shop jobs for the end-of-day blank-file check.

## Quick Run Commands (from repo root)
```bash
# First-time setup (install Week 3 packages into your active .venv)
pip install -r week3/requirements.txt

# Uncomment one demo at a time inside main()
python week3/day1/01_ml_foundations/01_first_model_and_parameters.py
python week3/day1/01_ml_foundations/02_splits_baselines_and_leakage.py

# Run the Leakage Detective CLI
python week3/day1/01_ml_foundations/03_mini_leakage_detective.py --demo
python week3/day1/01_ml_foundations/03_mini_leakage_detective.py
```

**Next:** Transfer Linear Regression to a brand-new domain (Pakistani used cars) in [Section 02: CarPrice](../02_linear_regression/README.md).
