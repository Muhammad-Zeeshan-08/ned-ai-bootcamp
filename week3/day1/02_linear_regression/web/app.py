"""
Week 3, Day 1, Class 2A Signature Web App: CarPrice Estimator (Streamlit)
=========================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run from repo root:
  streamlit run week3/day1/02_linear_regression/web/app.py

REAL-WORLD PROBLEM STATEMENT:
- Give Pakistani used-car buyers and sellers an instant price estimate from year,
  kilometres driven, and engine size while transparently showing the validation baseline
  comparison, learned weights, and worst prediction misses.
"""

from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "cars.csv"
FEATURE_COLS = ["year", "km_driven", "engine_cc"]
TARGET_COL = "price_lakh"

st.set_page_config(page_title="CarPrice Estimator", layout="wide")
st.title("CarPrice: Pakistani Used-Car Price Estimator")
st.caption("Linear Regression on 150 fictional used-car sales (90 train / 30 validation / 30 sealed test).")


@st.cache_resource
def fit_models():
    """Load data, split cleanly, and fit baseline + 2-feature + 3-feature models once."""
    cars = pd.read_csv(DATA_PATH)
    pool, _ = train_test_split(cars, test_size=0.20, random_state=42)
    train_df, val_df = train_test_split(pool, test_size=0.25, random_state=42)

    baseline = DummyRegressor(strategy="median").fit(train_df[["year", "km_driven"]], train_df[TARGET_COL])
    model_2f = LinearRegression().fit(train_df[["year", "km_driven"]], train_df[TARGET_COL])
    model_3f = LinearRegression().fit(train_df[FEATURE_COLS], train_df[TARGET_COL])

    val_preds = model_3f.predict(val_df[FEATURE_COLS])
    scoreboard = pd.DataFrame([
        {
            "Model": "Median baseline",
            "Val MAE (lakh)": round(mean_absolute_error(val_df[TARGET_COL], baseline.predict(val_df[["year", "km_driven"]])), 2),
            "Val RMSE (lakh)": round(root_mean_squared_error(val_df[TARGET_COL], baseline.predict(val_df[["year", "km_driven"]])), 2),
            "Val R^2": round(r2_score(val_df[TARGET_COL], baseline.predict(val_df[["year", "km_driven"]])), 2),
        },
        {
            "Model": "Linear (year + km)",
            "Val MAE (lakh)": round(mean_absolute_error(val_df[TARGET_COL], model_2f.predict(val_df[["year", "km_driven"]])), 2),
            "Val RMSE (lakh)": round(root_mean_squared_error(val_df[TARGET_COL], model_2f.predict(val_df[["year", "km_driven"]])), 2),
            "Val R^2": round(r2_score(val_df[TARGET_COL], model_2f.predict(val_df[["year", "km_driven"]])), 2),
        },
        {
            "Model": "Linear (+ engine_cc)",
            "Val MAE (lakh)": round(mean_absolute_error(val_df[TARGET_COL], val_preds), 2),
            "Val RMSE (lakh)": round(root_mean_squared_error(val_df[TARGET_COL], val_preds), 2),
            "Val R^2": round(r2_score(val_df[TARGET_COL], val_preds), 2),
        },
    ])
    val_errors = val_df.assign(
        predicted_lakh=val_preds.round(2),
        diff_lakh=(val_preds - val_df[TARGET_COL]).round(2),
        abs_error_lakh=abs(val_preds - val_df[TARGET_COL]).round(2),
    )
    return model_3f, scoreboard, val_errors


model, scoreboard, val_errors = fit_models()

col1, col2, col3 = st.columns(3)
with col1:
    year = st.slider("Model year", min_value=2010, max_value=2025, value=2021)
with col2:
    km_driven = st.number_input("Kilometres driven", min_value=0, max_value=300_000, value=45_000, step=5_000)
with col3:
    engine_cc = st.selectbox("Engine size (cc)", options=[660, 1000, 1300, 1500, 1600, 1800, 2000], index=3)

# Predict using a 1-row DataFrame so column names match training.
quote_lakh = float(model.predict(pd.DataFrame([{"year": year, "km_driven": km_driven, "engine_cc": engine_cc}]))[0])
st.metric("Estimated Used-Car Price", f"{quote_lakh:.2f} lakh", delta=f"PKR {quote_lakh * 100_000:,.0f}")

st.subheader("Validation Comparison (30 Held-Out Cars)")
st.dataframe(scoreboard, width="stretch", hide_index=True)

st.subheader("Top 3 Validation Misses (Positive Diff = Guessed Too High)")
st.dataframe(val_errors.nlargest(3, "abs_error_lakh"), width="stretch", hide_index=True)
