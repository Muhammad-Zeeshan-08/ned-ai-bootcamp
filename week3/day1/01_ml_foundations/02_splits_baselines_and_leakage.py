"""
Week 3, Day 1, Class 1: ML Workflow, Splits, Baselines & Checkout Leakage
=========================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day1/01_ml_foundations/02_splits_baselines_and_leakage.py

WHAT WE ARE TRYING TO DO HERE:
- Scale up from 3 pizza orders to 300 realistic QuickBite orders (`data/delivery_late.csv`).
- Fix the exact PREDICTION MOMENT: immediately after checkout.
- Follow the Universal 5-Step ML Template:
    1. Frame the problem, inspect schema/duplicates, separate safe features (X) from target (y)
    2. Split into train, validation, and reserved test rows BEFORE fitting anything
    3. Define a simple baseline (DummyRegressor) and a candidate model (LinearRegression)
    4. Fit on training rows only -> model.fit(X_train, y_train)
    5. Compare on validation rows -> model.predict(X_val), leaving test sealed
- Expose DATA LEAKAGE by seeing what happens if `actual_prep_mins` (known only AFTER
  cooking finishes) accidentally slips into the model.
"""

from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent / "data" / "delivery_late.csv"

# Safe checkout features: all 5 columns are known the moment the customer clicks "Place Order".
SAFE_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]
TARGET_COL = "delivery_mins"


def load_and_split_orders():
    """Load orders and split once into 180 train / 60 validation / 60 sealed test rows."""
    orders = pd.read_csv(DATA_PATH)
    # Experiment settings (control how we evaluate, NOT learned by the model):
    # - test_size=0.20 holds out 20% (60 rows) as a sealed final test set.
    # - random_state=42 fixes the shuffle so everyone gets the exact same split.
    pool, test_df = train_test_split(orders, test_size=0.20, random_state=42)
    # Split the remaining 240 rows: 25% of 240 = 60 validation rows, 180 training rows.
    train_df, val_df = train_test_split(pool, test_size=0.25, random_state=42)
    return orders, train_df, val_df, test_df


def demo_1_inspect_and_separate_x_y() -> None:
    """Inspect schema, missing values, and duplicates BEFORE splitting, then build X and y."""
    print("=== Demo 1: Inspect Data & Separate Safe Features (X) from Target (y) ===")
    orders = pd.read_csv(DATA_PATH)

    # Schema inspection and exact duplicate checks are safe to do before splitting.
    print(f"Dataset shape (rows, cols): {orders.shape}")
    print(f"Exact duplicate rows:       {int(orders.duplicated().sum())}")
    print("\nMissing values per column:\n" + orders.isna().sum().to_string())
    print("\nFirst 2 orders (transposed so every column name is easy to read):")
    print(orders.head(2).T.to_string())

    # Double brackets / list of columns keeps X as a 2D DataFrame (required by scikit-learn).
    # Single brackets gives y as a 1D Series (one numeric answer per order).
    X = orders[SAFE_FEATURES]
    y = orders[TARGET_COL]
    print(f"\nX shape (2D table):  {X.shape} -> columns: {X.columns.tolist()}")
    print(f"y shape (1D column): {y.shape} -> target:  {TARGET_COL}")
    print("\nColumns deliberately EXCLUDED from X:")
    print("  - order_id:         record key / identifier (not a delivery pattern)")
    print("  - actual_prep_mins: FUTURE LEAKAGE (only known after the kitchen finishes cooking)")
    print("  - is_late:          FUTURE LEAKAGE (computed from the answer delivery_mins > 30)")


def demo_2_train_val_test_split() -> None:
    """Verify the 3-way split (train / validation / reserved test) and confirm zero overlap."""
    print("=== Demo 2: Train / Validation / Reserved Test Split ===")
    orders, train_df, val_df, test_df = load_and_split_orders()

    print(f"Total orders:      {len(orders)}")
    print(f"  Training rows:   {len(train_df)} (60% -> teaches model parameters)")
    print(f"  Validation rows: {len(val_df)}  (20% -> compares baseline vs candidate models)")
    print(f"  Test rows:       {len(test_df)}  (20% -> SEALED until all decisions are locked)")

    # Double-check that no order_id appears in more than one split.
    train_ids = set(train_df["order_id"])
    val_ids = set(val_df["order_id"])
    test_ids = set(test_df["order_id"])
    print(f"\nOverlap train & val:  {len(train_ids & val_ids)}")
    print(f"Overlap train & test: {len(train_ids & test_ids)}")
    print(f"Overlap val & test:   {len(val_ids & test_ids)}")


def demo_3_dummy_baseline_vs_linear() -> None:
    """Compare a no-features median baseline against a 5-feature LinearRegression on validation."""
    print("=== Demo 3: Meaningful Baseline (DummyRegressor) vs LinearRegression ===")
    _, train_df, val_df, _ = load_and_split_orders()

    X_train, y_train = train_df[SAFE_FEATURES], train_df[TARGET_COL]
    X_val, y_val = val_df[SAFE_FEATURES], val_df[TARGET_COL]

    # Step 3 & 4 (Baseline): DummyRegressor(strategy="median") ignores every feature and
    # predicts the exact middle (median) training wait time for every order.
    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)
    baseline_preds = baseline.predict(X_val)
    baseline_mae = mean_absolute_error(y_val, baseline_preds)

    # Step 3 & 4 (Candidate): LinearRegression learns 5 weights + 1 bias = 6 parameters.
    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)
    linear_preds = linear_model.predict(X_val)
    linear_mae = mean_absolute_error(y_val, linear_preds)

    # Step 5: Compare both on identical validation rows using Mean Absolute Error (MAE in minutes).
    print(f"Median baseline always guesses: {baseline_preds[0]:.1f} min -> Validation MAE = {baseline_mae:.2f} min")
    print(f"5-feature LinearRegression      -> Validation MAE = {linear_mae:.2f} min")
    print(f"Improvement over baseline:      {baseline_mae - linear_mae:.2f} minutes closer on average")

    print("\nLearned parameters inside LinearRegression (5 weights + 1 bias = 6 parameters):")
    for feature_name, weight in zip(SAFE_FEATURES, linear_model.coef_):
        print(f"  {feature_name:<22}: {weight:+.2f} min per unit")
    print(f"  {'bias (intercept_)':<22}: {linear_model.intercept_:+.2f} min")


def demo_4_checkout_leakage_trap() -> None:
    """Show how including a post-checkout column (`actual_prep_mins`) creates a dishonest score."""
    print("=== Demo 4: The Checkout Leakage Trap (`actual_prep_mins`) ===")
    _, train_df, val_df, _ = load_and_split_orders()

    # Honest features (all available at checkout).
    honest_model = LinearRegression()
    honest_model.fit(train_df[SAFE_FEATURES], train_df[TARGET_COL])
    honest_mae = mean_absolute_error(val_df[TARGET_COL], honest_model.predict(val_df[SAFE_FEATURES]))

    # Leaky features: accidentally include `actual_prep_mins`, which is only recorded
    # AFTER the pizza leaves the kitchen (too late for checkout!).
    leaky_features = SAFE_FEATURES + ["actual_prep_mins"]
    leaky_model = LinearRegression()
    leaky_model.fit(train_df[leaky_features], train_df[TARGET_COL])
    leaky_mae = mean_absolute_error(val_df[TARGET_COL], leaky_model.predict(val_df[leaky_features]))

    print(f"Honest checkout model MAE: {honest_mae:.2f} min (works live at checkout)")
    print(f"Leaky model MAE:           {leaky_mae:.2f} min (looks better ONLY because it peeked ahead!)")
    print("\nWhy the leaky model fails in production:")
    print("  At checkout time, `actual_prep_mins` does not exist yet.")
    print("  A model that relies on a future column crashes or guesses garbage on live orders.")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_inspect_and_separate_x_y()
    # demo_2_train_val_test_split()
    # demo_3_dummy_baseline_vs_linear()
    # demo_4_checkout_leakage_trap()


if __name__ == "__main__":
    main()
