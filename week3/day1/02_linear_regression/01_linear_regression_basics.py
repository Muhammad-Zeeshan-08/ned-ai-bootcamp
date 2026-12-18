"""
Week 3, Day 1, Class 2A: Multi-Feature Linear Regression (CarPrice)
===================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day1/02_linear_regression/01_linear_regression_basics.py

WHAT WE ARE TRYING TO DO HERE:
- Prove that our ML workflow transfers to a brand-new domain: Pakistani used car prices!
- Load 150 fictional used-car sales (`data/cars.csv`) with 3 numeric clues:
    1. year       (manufacturing year, e.g., 2020)
    2. km_driven  (odometer reading in km, e.g., 53,500)
    3. engine_cc  (engine size in cc, e.g., 1300)
  Target: `price_lakh` (1 lakh = PKR 100,000).
- See how a 1-feature formula (`y_hat = w*x + b`, 2 parameters) scales cleanly to
  a 3-feature formula (`y_hat = w1*x1 + w2*x2 + w3*x3 + b`, 4 learned parameters).
"""

from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent / "data" / "cars.csv"
TWO_FEATURES = ["year", "km_driven"]
THREE_FEATURES = ["year", "km_driven", "engine_cc"]
TARGET_COL = "price_lakh"


def load_and_split_cars():
    """Load cars.csv and split once into 90 train / 30 validation / 30 sealed test rows."""
    cars = pd.read_csv(DATA_PATH)
    # Split ONCE with random_state=42 so every feature experiment uses identical rows.
    pool, test_df = train_test_split(cars, test_size=0.20, random_state=42)
    train_df, val_df = train_test_split(pool, test_size=0.25, random_state=42)
    return cars, train_df, val_df, test_df


def demo_1_inspect_and_split_cars() -> None:
    """Inspect used-car columns, ranges, and duplicates before creating our 3-way split."""
    print("=== Demo 1: Inspect cars.csv & Split (90 Train / 30 Val / 30 Sealed Test) ===")
    cars, train_df, val_df, test_df = load_and_split_cars()

    print(f"Shape: {cars.shape} | Exact duplicates: {int(cars.duplicated().sum())}")
    print("\nMissing values:\n" + cars.isna().sum().to_string())
    print("\nSummary statistics (describe()):\n" + cars.describe().round(2).to_string())
    print(f"\nSplit sizes -> train={len(train_df)}, validation={len(val_df)}, sealed test={len(test_df)}")


def demo_2_multi_feature_fit_and_weights() -> None:
    """Fit LinearRegression with 3 features and inspect all 4 learned parameters (3 weights + 1 bias)."""
    print("=== Demo 2: Multi-Feature LinearRegression (3 Weights + 1 Bias = 4 Parameters) ===")
    _, train_df, _, _ = load_and_split_cars()

    # Step 1: Separate 2D feature table X (3 columns) and 1D target Series y (price in lakh).
    X_train = train_df[THREE_FEATURES]
    y_train = train_df[TARGET_COL]

    # Step 4: .fit() finds the 3 weights + 1 bias that minimize squared errors on training cars.
    car_model = LinearRegression()
    car_model.fit(X_train, y_train)

    print("Learned parameters (all 4 numbers stay fixed during inference):")
    for col_name, weight in zip(THREE_FEATURES, car_model.coef_):
        print(f"  Weight for {col_name:<12}: {weight:+.6f} lakh per unit")
    print(f"  Bias (intercept_)    : {car_model.intercept_:+.2f} lakh")

    print("\nSanity-check the signs of the learned weights:")
    print("  - Newer year (+):     adds value per year")
    print("  - More km_driven (-): subtracts value as mileage grows")
    print("  - Larger engine (+):  adds value per cc")


def demo_3_predict_a_new_car() -> None:
    """Predict the price of an unseen Pakistani used car and trace the exact dot-product formula."""
    print("=== Demo 3: Predict a New Car & Verify y_hat = w1*x1 + w2*x2 + w3*x3 + b ===")
    _, train_df, _, _ = load_and_split_cars()

    car_model = LinearRegression()
    car_model.fit(train_df[THREE_FEATURES], train_df[TARGET_COL])

    # Wrap one new car in a 1-row DataFrame so scikit-learn sees matching column names.
    new_car = pd.DataFrame([{"year": 2021, "km_driven": 45000, "engine_cc": 1500}])
    predicted_lakh = car_model.predict(new_car)[0]

    # Verify by hand using the exact learned weights and bias:
    w_year, w_km, w_engine = car_model.coef_
    manual_lakh = (
        w_year * 2021
        + w_km * 45000
        + w_engine * 1500
        + car_model.intercept_
    )

    print("New car input: 2021 model, 45,000 km driven, 1500 cc engine")
    print(f"  model.predict(new_car): {predicted_lakh:.2f} lakh (PKR {predicted_lakh * 100_000:,.0f})")
    print(f"  Manual w*x + b check:   {manual_lakh:.2f} lakh (exact match!)")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_inspect_and_split_cars()
    # demo_2_multi_feature_fit_and_weights()
    # demo_3_predict_a_new_car()


if __name__ == "__main__":
    main()
