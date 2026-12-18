r"""
Week 3, Day 1, Class 1: Your First ML Model & Learned Parameters
================================================================
First-time setup (install Week 3 packages once before running):
  # If you already have an active .venv (from Week 1 or Week 2):
  pip install -r week3/requirements.txt

  # Or create a fresh Week 3 environment (from repo root):
  python3 -m venv week3/.venv
  source week3/.venv/bin/activate        # Windows PowerShell: week3\.venv\Scripts\Activate.ps1
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day1/01_ml_foundations/01_first_model_and_parameters.py

WHAT WE ARE TRYING TO DO HERE:
- QuickBite is a Karachi food-delivery app (like Foodpanda). We start with ONE partner
  pizza shop so every single number is small enough to check by hand.
- A delivery CHARGE (PKR 50 per km) is a written rule set by shop policy.
- A delivery WAIT TIME (minutes from checkout to arrival) cannot be set by policy;
  we learn a pattern from completed orders instead.
- You will see how Python learns TWO parameters (weight w = 2 min/km and bias b = 10 min)
  from 3 completed orders, and then what happens when real-world rain adds noise.

KEY TERMS INTRODUCED HERE:
- Feature: a measurable column we choose (delivery distance in km)
- Input (x): the value supplied for one specific order (e.g., 4 km)
- Parameter (w, b): a number inside the model learned from data and kept fixed at prediction time
- Output / Prediction (y-hat): the model's estimated wait time at checkout
- Target value (y): the true wait time recorded after the rider arrives
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


def demo_1_written_rule_vs_pizza_orders() -> None:
    """Compare a human-written fee rule against a pattern learned from 3 completed pizza orders."""
    print("=== Demo 1: Written Rule (Delivery Fee) vs Learned Pattern (Wait Time) ===")

    # Part A: A human-written rule works for delivery charges because the shop sets the policy.
    distance_km = 4
    delivery_rate_pkr_per_km = 50
    charge_pkr = distance_km * delivery_rate_pkr_per_km
    print(f"Written rule -> {distance_km} km x PKR {delivery_rate_pkr_per_km}/km = PKR {charge_pkr}")

    # Part B: Wait time comes from completed orders (distance_km, total_wait_minutes).
    completed_orders = [
        ("Order A", 1, 12),
        ("Order B", 3, 16),
        ("Order C", 5, 20),
    ]
    print("\nCompleted pizza orders:")
    for order_name, km, wait_mins in completed_orders:
        print(f"  {order_name}: {km} km -> {wait_mins} minutes")

    # Recover BOTH numbers straight from the data (no assumed kitchen time):
    #   From Order A (1 km, 12 min) to Order B (3 km, 16 min):
    #   +2 extra km added +4 extra minutes -> travel rate = 4 / 2 = 2.0 min/km.
    travel_rate_min_per_km = (16 - 12) / (3 - 1)
    #   On Order A (1 km took 12 min), subtract 1 * 2 = 2 min of travel -> 10.0 min fixed wait.
    fixed_wait_mins = 12 - (1 * travel_rate_min_per_km)

    print(f"\nParameter 1 - travel rate (weight w): {travel_rate_min_per_km:.1f} min/km")
    print(f"Parameter 2 - fixed wait  (bias b):   {fixed_wait_mins:.1f} min")

    # Use y_hat = w * x + b to predict New Order D (4 km):
    new_distance_km = 4
    predicted_wait_mins = travel_rate_min_per_km * new_distance_km + fixed_wait_mins
    print(f"Prediction for Order D ({new_distance_km} km): {predicted_wait_mins:.1f} minutes")


def demo_2_2d_shape_and_first_fit() -> None:
    """Let scikit-learn's LinearRegression learn the same two parameters (w and b) from data."""
    print("=== Demo 2: 2D Input Shape (X) & Your First .fit() in Python ===")

    # What goes in?
    # - X MUST be a 2D table (list of rows, where each inner list is one order's features).
    #   Here we have 3 rows x 1 column (distance_km only).
    # - y is a 1D list with one recorded target value (actual wait in minutes) per row.
    X = [[1], [3], [5]]   # 3 orders, 1 feature (distance in km)
    y = [12, 16, 20]      # 3 recorded wait times (in minutes)

    # Create an untrained straight-line model.
    model = LinearRegression()

    # What happens inside .fit(X, y)?
    # scikit-learn searches the paired rows (X, y) to find the weight and bias
    # that minimize squared prediction errors on these training orders.
    model.fit(X, y)

    # What comes out?
    # Trailing underscores (_) mark learned parameters stored inside the fitted model:
    # - model.coef_[0] is the learned weight for our first (and only) feature (distance_km).
    # - model.intercept_ is the learned bias (predicted wait at 0 km).
    learned_weight = model.coef_[0]
    learned_bias = model.intercept_
    print(f"Parameter 1 - weight w (model.coef_[0]):   {learned_weight:.2f} min/km")
    print(f"Parameter 2 - bias b   (model.intercept_): {learned_bias:.2f} minutes")

    # Inference (.predict): the two learned parameters stay fixed while new inputs vary.
    # Each inner list is one brand-new order: 0 km (pickup), 4 km, 6 km, 8 km.
    new_orders = [[0], [4], [6], [8]]
    predictions = model.predict(new_orders)

    print("\nPredictions on new distances (6 km and 8 km are extrapolation beyond 5 km):")
    for row, pred_mins in zip(new_orders, predictions):
        print(f"  {row[0]} km -> {pred_mins:.2f} minutes")


def demo_3_break_with_rainy_orders() -> None:
    """Add noisy orders at 3 km and 5 km so no straight line can hit every point perfectly."""
    print("=== Demo 3: When Real-World Noise Breaks the Perfect Line ===")

    # Original 3 quiet orders + 2 realistic noisy orders (e.g., rain at 3 km, quiet road at 5 km).
    # Notice: at 3 km we now have BOTH 16 min and 19 min. No single straight line can hit both!
    X_noisy = [[1], [3], [5], [3], [5]]
    y_noisy = [12, 16, 20, 19, 18]

    # Check how our original rule (2x + 10) scores on all 5 orders using Mean Squared Error (MSE).
    original_preds = [2 * row[0] + 10 for row in X_noisy]
    original_mse = mean_squared_error(y_noisy, original_preds)

    # Now let LinearRegression find the compromise line with the smallest possible MSE.
    compromise_model = LinearRegression()
    compromise_model.fit(X_noisy, y_noisy)
    fitted_preds = compromise_model.predict(X_noisy)
    fitted_mse = mean_squared_error(y_noisy, fitted_preds)

    print(f"Original rule (2.00x + 10.00) -> MSE = {original_mse:.2f} min^2")
    print(
        f"Fitted line   ({compromise_model.coef_[0]:.2f}x + {compromise_model.intercept_:.2f})"
        f" -> MSE = {fitted_mse:.2f} min^2"
    )
    print(f"New 4 km prediction: {compromise_model.predict([[4]])[0]:.2f} minutes")

    # Inspect individual errors (prediction - actual) to see why extra features (rain, kitchen load) help.
    print("\nOrder-by-order errors with the fitted line:")
    for row, actual, pred in zip(X_noisy, y_noisy, fitted_preds):
        diff = pred - actual
        print(f"  {row[0]} km | actual={actual:2d} min | pred={pred:5.2f} min | diff={diff:+.2f} min")

    # Important ML lesson: on noisy data, intercept_ estimates the wait at 0 km,
    # but a fitted number alone cannot prove the exact real-world kitchen cooking time.
    print("\nTakeaway: Distance alone cannot tell two 3 km orders apart. We need more checkout clues!")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    # demo_1_written_rule_vs_pizza_orders()
    # demo_2_2d_shape_and_first_fit()
    demo_3_break_with_rainy_orders()


if __name__ == "__main__":
    main()
