"""
Week 3, Day 1, Class 2A Mini Application: CarPrice Used-Car Estimator CLI
=========================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run interactively:
  python week3/day1/02_linear_regression/03_mini_car_price.py

Run quick non-interactive demo:
  python week3/day1/02_linear_regression/03_mini_car_price.py --demo

REAL-WORLD PROBLEM STATEMENT:
- A Pakistani used-car marketplace (like PakWheels) wants an instant price guide when a
  seller lists a car's year, mileage (`km_driven`), and engine size (`engine_cc`).
- We compare a median baseline against 2-feature and 3-feature LinearRegression models on
  identical validation cars, show the learned weights, and flag the top 3 misses.
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent / "data" / "cars.csv"
FEATURE_COLS = ["year", "km_driven", "engine_cc"]
TARGET_COL = "price_lakh"


def train_carprice_models():
    """Load cars.csv, split into 90/30/30, and compare baseline vs 2-feature vs 3-feature models."""
    cars = pd.read_csv(DATA_PATH)
    pool, test_df = train_test_split(cars, test_size=0.20, random_state=42)
    train_df, val_df = train_test_split(pool, test_size=0.25, random_state=42)

    candidates = [
        ("Median baseline", ["year", "km_driven"], DummyRegressor(strategy="median")),
        ("Linear (year + km)", ["year", "km_driven"], LinearRegression()),
        ("Linear (+ engine_cc)", FEATURE_COLS, LinearRegression()),
    ]
    scoreboard = []
    best_model = None
    best_preds = None

    for name, cols, model in candidates:
        model.fit(train_df[cols], train_df[TARGET_COL])
        preds = model.predict(val_df[cols])
        scoreboard.append({
            "Model": name,
            "Val MAE (lakh)": round(mean_absolute_error(val_df[TARGET_COL], preds), 2),
            "Val RMSE (lakh)": round(root_mean_squared_error(val_df[TARGET_COL], preds), 2),
            "Val R^2": round(r2_score(val_df[TARGET_COL], preds), 2),
        })
        if cols == FEATURE_COLS:
            best_model = model
            best_preds = preds

    val_errors = val_df.assign(
        predicted_lakh=best_preds.round(2),
        diff_lakh=(best_preds - val_df[TARGET_COL]).round(2),
        abs_error_lakh=abs(best_preds - val_df[TARGET_COL]).round(2),
    )
    return pd.DataFrame(scoreboard), best_model, val_errors, (len(train_df), len(val_df), len(test_df))


def run_demo() -> None:
    """Print the CarPrice scoreboard, learned weights, top 3 misses, and one sample quote."""
    scoreboard, model, val_errors, split_counts = train_carprice_models()
    print("=== CarPrice Validation Scoreboard ===")
    print(f"Split: {split_counts[0]} train / {split_counts[1]} validation / {split_counts[2]} sealed test\n")
    print(scoreboard.to_string(index=False))

    print("\nLearned weights (3 weights + 1 bias = 4 parameters):")
    for col_name, weight in zip(FEATURE_COLS, model.coef_):
        print(f"  {col_name:<12}: {weight:+.6f} lakh per unit")
    print(f"  {'bias':<12}: {model.intercept_:+.2f} lakh")

    print("\nTop 3 largest validation misses:")
    print(val_errors.nlargest(3, "abs_error_lakh").to_string(index=False))

    sample_car = pd.DataFrame([{"year": 2021, "km_driven": 45000, "engine_cc": 1500}])
    quote = model.predict(sample_car)[0]
    print(f"\nSample quote (2021, 45,000 km, 1500 cc): {quote:.2f} lakh (PKR {quote * 100_000:,.0f})")


def main() -> None:
    if "--demo" in sys.argv:
        run_demo()
        return

    scoreboard, model, val_errors, split_counts = train_carprice_models()
    print(f"CarPrice ready ({split_counts[0]} train / {split_counts[1]} val / {split_counts[2]} sealed test).")

    while True:
        print("\n--- CarPrice Estimator ---")
        print("1. View Validation Scoreboard")
        print("2. Inspect Top 3 Validation Misses")
        print("3. Estimate Price for a Used Car")
        print("4. Exit")
        choice = input("Choose an option (1-4): ").strip()
        if choice == "1":
            print("\n" + scoreboard.to_string(index=False))
        elif choice == "2":
            print("\n" + val_errors.nlargest(3, "abs_error_lakh").to_string(index=False))
        elif choice == "3":
            year = int(input("  Model year (e.g. 2021): ").strip())
            km_driven = int(input("  Kilometres driven (e.g. 45000): ").strip())
            engine_cc = int(input("  Engine size in cc (e.g. 1300): ").strip())
            row = pd.DataFrame([{"year": year, "km_driven": km_driven, "engine_cc": engine_cc}])
            quote = model.predict(row)[0]
            print(f"\nEstimated price: {quote:.2f} lakh (PKR {quote * 100_000:,.0f})")
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Please enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()
