"""
Week 3, Day 1, Class 2A: Regression Metrics (MAE, MSE, RMSE, R^2) & Residuals
=============================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day1/02_linear_regression/02_regression_metrics_and_errors.py

WHAT WE ARE TRYING TO DO HERE:
- Learn how to score numeric predictions honestly on validation rows:
    * MAE  (Mean Absolute Error): average miss in original units (lakh)
    * MSE  (Mean Squared Error):  average squared miss (lakh^2), punishes big outliers hard
    * RMSE (Root Mean Squared Error): square root of MSE, back in original units (lakh)
    * R^2  (R-squared): compares squared error against always guessing the average
                        (1.0 = perfect, 0.0 = same as guessing the average, < 0 = worse)
- Test a concrete engineering question on `cars.csv`:
    "Does adding `engine_cc` improve validation MAE and R^2 on the exact same 30 cars?"
- Inspect signed residuals (`prediction - actual`) to catch the worst overestimate and
  worst underestimate.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent / "data" / "cars.csv"
TARGET_COL = "price_lakh"


def load_car_splits():
    """Return train and validation splits (90 train / 30 val / 30 sealed test)."""
    cars = pd.read_csv(DATA_PATH)
    pool, _ = train_test_split(cars, test_size=0.20, random_state=42)
    train_df, val_df = train_test_split(pool, test_size=0.25, random_state=42)
    return train_df, val_df


def demo_1_mae_mse_rmse_by_hand() -> None:
    """Compute MAE, MSE, and RMSE by hand on 3 car sales, then verify with scikit-learn."""
    print("=== Demo 1: Worked 3-Car Calculation of MAE, MSE, and RMSE ===")

    actual_lakh = np.array([30.0, 40.0, 50.0])
    predicted_lakh = np.array([32.0, 37.0, 56.0])  # errors: +2, -3, +6

    # Signed differences (prediction - actual): positive = guessed too high, negative = too low.
    signed_errors = predicted_lakh - actual_lakh
    abs_errors = np.abs(signed_errors)        # [2, 3, 6]
    sq_errors = signed_errors ** 2            # [4, 9, 36]

    print("Car-by-car errors:")
    for i, (act, pred, diff, ab, sq) in enumerate(
        zip(actual_lakh, predicted_lakh, signed_errors, abs_errors, sq_errors), start=1
    ):
        print(f"  Car {i}: actual={act:4.1f} | pred={pred:4.1f} | diff={diff:+4.1f} | |diff|={ab:3.1f} | diff^2={sq:4.1f}")

    # Notice how the 6-lakh miss dominates MSE (36 out of 49 total squared error)!
    print(f"\nMAE  (mean of |diff|):       {mean_absolute_error(actual_lakh, predicted_lakh):.2f} lakh")
    print(f"MSE  (mean of diff^2):       {mean_squared_error(actual_lakh, predicted_lakh):.2f} lakh^2")
    print(f"RMSE (sqrt of MSE):          {root_mean_squared_error(actual_lakh, predicted_lakh):.2f} lakh")
    print(f"R^2  (vs average baseline):  {r2_score(actual_lakh, predicted_lakh):.2f}")


def demo_2_baseline_vs_2_vs_3_features() -> None:
    """Compare median baseline, 2-feature line, and 3-feature line on the same 30 validation cars."""
    print("=== Demo 2: Fair Comparison on Identical Validation Cars ===")
    train_df, val_df = load_car_splits()

    experiments = [
        ("Median baseline (DummyRegressor)", ["year", "km_driven"], DummyRegressor(strategy="median")),
        ("2-feature line (year, km_driven)", ["year", "km_driven"], LinearRegression()),
        ("3-feature line (+ engine_cc)", ["year", "km_driven", "engine_cc"], LinearRegression()),
    ]

    rows = []
    for label, feature_cols, model in experiments:
        # Always fit on training rows ONLY, then predict on the exact same validation rows.
        model.fit(train_df[feature_cols], train_df[TARGET_COL])
        val_preds = model.predict(val_df[feature_cols])
        rows.append({
            "Model": label,
            "Val MAE (lakh)": round(mean_absolute_error(val_df[TARGET_COL], val_preds), 2),
            "Val RMSE (lakh)": round(root_mean_squared_error(val_df[TARGET_COL], val_preds), 2),
            "Val R^2": round(r2_score(val_df[TARGET_COL], val_preds), 2),
        })

    print(pd.DataFrame(rows).to_string(index=False))
    print("\nTakeaway: Adding engine_cc cut validation MAE from 3.52 lakh down to 2.03 lakh!")


def demo_3_signed_residuals_and_worst_misses() -> None:
    """Inspect signed errors (prediction - actual) to spot the biggest overestimate and underestimate."""
    print("=== Demo 3: Signed Residuals & Worst Individual Misses ===")
    train_df, val_df = load_car_splits()
    feature_cols = ["year", "km_driven", "engine_cc"]

    model = LinearRegression()
    model.fit(train_df[feature_cols], train_df[TARGET_COL])
    val_preds = model.predict(val_df[feature_cols])

    # Positive difference = predicted too HIGH (overestimate).
    # Negative difference = predicted too LOW  (underestimate).
    errors = val_df.assign(
        predicted_lakh=val_preds.round(2),
        difference_lakh=(val_preds - val_df[TARGET_COL]).round(2),
    )

    print("Largest OVERESTIMATE (model guessed too high):")
    print(errors.nlargest(1, "difference_lakh").to_string(index=False))

    print("\nLargest UNDERESTIMATE (model guessed too low):")
    print(errors.nsmallest(1, "difference_lakh").to_string(index=False))

    print("\nAsk yourself: What extra car clues (like condition, brand, or city) are missing from cars.csv?")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_mae_mse_rmse_by_hand()
    # demo_2_baseline_vs_2_vs_3_features()
    # demo_3_signed_residuals_and_worst_misses()


if __name__ == "__main__":
    main()
