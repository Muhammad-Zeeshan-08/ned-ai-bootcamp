# <!-- # Lab 5: Build a Leak-Free Pipeline & Tune a Model (Class 3A)

# **Time Box:** 20 minutes.
# **Starting Point:** Run `01_imputing_encoding_scaling.py` and `02_pipeline_and_tuning.py` (one demo at a time) first.

# ## Tasks
# 1. Copy `02_pipeline_and_tuning.py` to `my_labs/lab5_pipeline.py`.
# 2. Add one domain-informed feature to `LOANS`: `income_per_credit = income_k / credit` (compute safely after filling or inside a helper).
# 3. Swap `DecisionTreeClassifier` in `demo_2_gridsearch_tuning()` for `RandomForestClassifier(random_state=42)` and tune:
#    - `model__n_estimators`: `[20, 50]`
#    - `model__max_depth`: `[2, 4, None]`
# 4. Record the best hyperparameters and best 4-fold CV F1 score. Did tuning beat the default `LogisticRegression` pipeline? -->



"""
Lab 5: Build a Leak-Free Pipeline & Tune a Model (Class 3A)
===========================================================
Run:
  python my_labs/lab5_pipeline.py
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

LOANS = pd.DataFrame([
    {"income_k": 45,  "credit": 540,  "city": "Karachi",   "approved": 0},
    {"income_k": 50,  "credit": None, "city": "Lahore",    "approved": 0},
    {"income_k": 55,  "credit": 570,  "city": "Karachi",   "approved": 0},
    {"income_k": 60,  "credit": 590,  "city": "Islamabad", "approved": 0},
    {"income_k": 65,  "credit": 600,  "city": "Lahore",    "approved": 0},
    {"income_k": 70,  "credit": 580,  "city": "Karachi",   "approved": 0},
    {"income_k": 75,  "credit": 610,  "city": "Lahore",    "approved": 0},
    {"income_k": 48,  "credit": 620,  "city": "Islamabad", "approved": 0},
    {"income_k": 82,  "credit": 595,  "city": "Karachi",   "approved": 0},
    {"income_k": 58,  "credit": 605,  "city": None,        "approved": 0},
    {"income_k": 85,  "credit": 680,  "city": "Karachi",   "approved": 1},
    {"income_k": 90,  "credit": 700,  "city": "Lahore",    "approved": 1},
    {"income_k": 95,  "credit": 710,  "city": "Islamabad", "approved": 1},
    {"income_k": 100, "credit": None, "city": "Karachi",   "approved": 1},
    {"income_k": 110, "credit": 730,  "city": "Lahore",    "approved": 1},
    {"income_k": 120, "credit": 750,  "city": "Islamabad", "approved": 1},
    {"income_k": 130, "credit": 770,  "city": "Karachi",   "approved": 1},
    {"income_k": 88,  "credit": 695,  "city": "Lahore",    "approved": 1},
    {"income_k": 105, "credit": 720,  "city": "Karachi",   "approved": 1},
    {"income_k": 115, "credit": 740,  "city": "Islamabad", "approved": 1},
])
NUM_COLS = ["income_k", "credit"]
CAT_COLS = ["city"]


# Task 2 Helper: Safely compute income_per_credit AFTER median imputation inside the pipeline
def add_income_per_credit(X_num: np.ndarray) -> np.ndarray:
    """Append column 2 = income_k (col 0) / credit (col 1) on imputed numeric array."""
    # Table_name[row, col] . So below we are saying that pick all rows of just column 0
    income_k = X_num[:, 0]
    credit = X_num[:, 1]
    # cvt ratio which is 1D into 2D as X_num is also 2D. so -1 means count all rows by yourself and 1 means just 1 column
    ratio = (income_k / credit).reshape(-1, 1)
    return np.hstack([X_num, ratio])


def make_preprocessor() -> ColumnTransformer:
    """Build a reusable ColumnTransformer with leak-free feature engineering."""
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        # here no para pass in add_income_per_credit , its called Passing a Function by Reference (Callback). the out which SimpleImp gave will be pass as para in add_income_per_credit  
        ("ratio", FunctionTransformer(add_income_per_credit)),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])


def demo_1_columntransformer_and_pipeline() -> None:
    """Run leak-free 4-fold cross-validation with LogisticRegression."""
    print("=== Demo 1: LogisticRegression Baseline Pipeline (with income_per_credit) ===")
    X = LOANS[NUM_COLS + CAT_COLS]
    y = LOANS["approved"]

    pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1")
    print("4-fold CV F1 scores:", np.round(scores, 2).tolist(), "| mean:", round(scores.mean(), 2))


def demo_2_gridsearch_tuning() -> None:
    """Task 3: Tune RandomForestClassifier hyperparameters inside the Pipeline."""
    print("\n=== Demo 2: GridSearchCV Tuning (RandomForestClassifier) ===")
    X = LOANS[NUM_COLS + CAT_COLS]
    y = LOANS["approved"]

    pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", RandomForestClassifier(random_state=42)),
    ])
    param_grid = {
        "model__n_estimators":[20, 50],
        "model__max_depth": [2, 4, None],
    }
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    search = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring="f1")
    search.fit(X, y)

    print(f"Total combinations tested: {len(search.cv_results_['params'])} (x 4 folds = {len(search.cv_results_['params']) * 4} fits)")
    print("Best hyperparameters:", search.best_params_)
    print("Best CV F1 score:    ", round(search.best_score_, 2))


def main() -> None:
    demo_1_columntransformer_and_pipeline()
    demo_2_gridsearch_tuning()


if __name__ == "__main__":
    main()