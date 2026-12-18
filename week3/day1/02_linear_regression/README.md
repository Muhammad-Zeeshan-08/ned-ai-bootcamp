# Section 02: Multi-Feature Linear Regression & Metrics (CarPrice)

**Domain:** Pakistani used cars (domain transfer from QuickBite)
**Mini-Project:** CarPrice CLI + Signature Streamlit Web App

## Learning Objectives
1. Transfer the Universal 5-Step ML Template to a brand-new dataset (`cars.csv`).
2. Scale from 2 parameters (`w*x + b`) to 4 parameters (`w1*x1 + w2*x2 + w3*x3 + b`).
3. Compute and interpret **MAE**, **MSE**, **RMSE**, and **R^2** on validation rows.
4. Inspect signed residuals (`prediction - actual`) to diagnose overestimates and underestimates.

## Files in This Folder
- `01_linear_regression_basics.py`: 3 demos (inspect & split, multi-feature weights, predict a new car).
- `02_regression_metrics_and_errors.py`: 3 demos (MAE/MSE/RMSE by hand, baseline vs 2 vs 3 features, signed residuals).
- `03_mini_car_price.py`: Interactive + `--demo` CarPrice CLI.
- `web/app.py`: Signature Streamlit web app for CarPrice.
- `lab2_car_price.md`: 20-minute hands-on lab.
- `data/cars.csv`: 150 fictional Pakistani used-car sales (exact match to Saturday slides).

## Quick Run Commands (from repo root)
```bash
# First-time setup (install Week 3 packages into your active .venv)
pip install -r week3/requirements.txt

# Uncomment one demo at a time inside main()
python week3/day1/02_linear_regression/01_linear_regression_basics.py
python week3/day1/02_linear_regression/02_regression_metrics_and_errors.py

# Run the CarPrice CLI or Streamlit UI
python week3/day1/02_linear_regression/03_mini_car_price.py --demo
streamlit run week3/day1/02_linear_regression/web/app.py
```

**Next:** Switch from predicting a number to predicting a Yes/No warning in [Section 03: DeliveryCheck](../03_logistic_regression/README.md).
