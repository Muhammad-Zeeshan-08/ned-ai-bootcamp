"""
Week 3, Day 2, Chapter 5: Imputing, Encoding & Scaling (10-Row Messy Table)
===========================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day2/05_features_pipelines_and_tuning/01_imputing_encoding_scaling.py

WHAT WE ARE TRYING TO DO HERE:
- Real datasets have missing numbers (`None`/`NaN`), text categories (`city`), and mixed
  scales (`age` ~30 vs `salary_pkr` ~150,000).
- See what `.fit()` learns inside a TRANSFORMER (fitted preprocessing statistics):
    * SimpleImputer   -> learns training medians (`statistics_`)
    * OneHotEncoder   -> learns training categories (`categories_`)
    * StandardScaler  -> learns training mean (`mean_`) and std (`scale_`)
- Always `.fit()` transformers on TRAINING rows only, then `.transform()` new rows!
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# Small 10-row messy employee dataset you can read at a glance:
EMPLOYEES = pd.DataFrame([
    {"age": 24,   "salary_pkr": 80_000,  "city": "Karachi"},
    {"age": 28,   "salary_pkr": 120_000, "city": "Lahore"},
    {"age": None, "salary_pkr": 150_000, "city": "Karachi"},  # missing age
    {"age": 35,   "salary_pkr": None,    "city": "Islamabad"},  # missing salary
    {"age": 42,   "salary_pkr": 260_000, "city": "Lahore"},
    {"age": 31,   "salary_pkr": 140_000, "city": "Karachi"},
    {"age": 26,   "salary_pkr": 95_000,  "city": "Islamabad"},
    {"age": 38,   "salary_pkr": 210_000, "city": "Lahore"},
])


def demo_1_impute_and_encode() -> None:
    """Fill missing numeric values with SimpleImputer and turn text cities into 0/1 columns."""
    print("=== Demo 1: SimpleImputer & OneHotEncoder ===")

    # 1) SimpleImputer learns the median of each numeric column from training rows.
    # medians = X_train.median() no change in X_train just to calculation [find median of X_train and return val]
    # X_train = X_train.fillna(medians) do action[by using that median val it fill those missing values of X_train], so it clean X_train
    imputer = SimpleImputer(strategy="median")# this is just a Blueprint
    clean_nums = imputer.fit_transform(EMPLOYEES[["age", "salary_pkr"]]) # actual action done here
    print("Learned medians (imputer.statistics_):", imputer.statistics_) # shows the memory of imputer what it learn[median]
    print("First 4 rows after imputing:\n", np.round(clean_nums[:4], 0))

    # 2) OneHotEncoder turns each category into its own 0/1 column.
    # sparse_output=False make output readable numpy table
    # handle_unknown="ignore" is a Safety Lock which prevents crashing if a brand-new city (e.g. "Quetta") arrives later!
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded = encoder.fit_transform(EMPLOYEES[["city"]])
    print("\nLearned categories (encoder.categories_):", encoder.categories_[0].tolist())
    print("First 3 rows encoded:\n", encoded[:3])

    unseen_city = pd.DataFrame([{"city": "Quetta"}])
    print("Unseen city ('Quetta') safely becomes:", encoder.transform(unseen_city)[0].tolist())


def demo_2_scaling_and_model_families() -> None:
    """Compare StandardScaler (mean=0, std=1) vs MinMaxScaler (0..1) on age and salary_pkr."""
    print("=== Demo 2: StandardScaler vs MinMaxScaler ===")
    clean = SimpleImputer(strategy="median").fit_transform(EMPLOYEES[["age", "salary_pkr"]])

    std_scaler = StandardScaler().fit(clean) # transform actual val in such a way that avg mean b/c 0 & std b/c 1
    mm_scaler = MinMaxScaler().fit(clean) # make smallest val as 0 & biggest val as 1. other values lies in the range

    print("StandardScaler mean_:", np.round(std_scaler.mean_, 1), "| scale_:", np.round(std_scaler.scale_, 1))
    print("First 3 rows (StandardScaler):\n", np.round(std_scaler.transform(clean)[:3], 2))
    print("\nFirst 3 rows (MinMaxScaler 0..1):\n", np.round(mm_scaler.transform(clean)[:3], 2))
    print("\nWhen scaling matters:")
    print("  - K-Means / KNN:       VERY important (distance-based)")
    print("  - Logistic Regression: Often important (regularization & solver speed)")
    print("  - Decision Trees / RF: Not needed (trees split on thresholds, not distances)")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_impute_and_encode()
    # demo_2_scaling_and_model_families()


if __name__ == "__main__":
    main()
