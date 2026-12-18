# Lab 2: CarPrice Feature Comparison & Residual Audit (Class 2A)

## Problem Statement
> A Pakistani used-car marketplace wants to know if adding engine size (`engine_cc`) makes price predictions meaningfully more accurate than using `year` and `km_driven` alone.

**Goal:** Practice multi-feature Linear Regression, compare validation MAE / RMSE / R^2 against a median baseline, and explain signed prediction errors.
**Time Box:** 20 minutes.
**Starting Point:** Run `01_linear_regression_basics.py` and `02_regression_metrics_and_errors.py` (one demo at a time) first.

---

## Step-by-Step Tasks

1. Create `my_labs/lab2_car_price.py` (or start from `03_mini_car_price.py`).
2. Load `week3/day1/02_linear_regression/data/cars.csv` and split once into 90 train / 30 validation / 30 sealed test rows (`random_state=42`).
3. Fit and score all three models on the **exact same validation rows**:
   - `DummyRegressor(strategy="median")`
   - `LinearRegression()` on `["year", "km_driven"]`
   - `LinearRegression()` on `["year", "km_driven", "engine_cc"]`
4. Print validation **MAE**, **RMSE**, and **R^2** for all three models.
5. Inspect the learned parameters (`coef_` and `intercept_`) of the winning 3-feature model. Confirm whether each weight's sign (`+` or `-`) makes real-world sense.
6. Compute signed errors (`prediction - actual`) on validation rows and print both:
   - the single worst overestimate (`nlargest(1, ...)`)
   - the single worst underestimate (`nsmallest(1, ...)`)
7. **Stretch:** Launch the Streamlit app (`streamlit run week3/day1/02_linear_regression/web/app.py`) and test a 2012 car with 180,000 km vs a 2024 car with 10,000 km.

---

## Check Your Work
- Validation MAE should drop from **5.89 lakh** (median baseline) -> **3.52 lakh** (2 features) -> **2.03 lakh** (3 features).
- Does your winning model have **4 learned parameters** (3 weights + 1 bias)?
- Can you explain one real-world reason (missing from the CSV) why the worst miss occurred?
