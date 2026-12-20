"""
Week 3, Day 2, Chapter 5: ColumnTransformer, Pipeline & GridSearchCV
====================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day2/05_features_pipelines_and_tuning/02_pipeline_and_tuning.py

WHAT WE ARE TRYING TO DO HERE:
- Chain numeric prep (impute + scale) and categorical prep (impute + one-hot encode)
  with a classifier inside ONE leak-free scikit-learn `Pipeline`.
- Demo 1: Build a `ColumnTransformer` + `Pipeline` on a small 20-row loan table and run 4-fold CV.
- Demo 2: Tune hyperparameters cleanly with `GridSearchCV` using `"model__max_depth"` syntax.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 20 fictional loan applicants with mixed numeric + text columns and missing values.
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

# ColumnTransformer Just like a Traffic policer which sends table col on 1 of the 2 paths:
def make_preprocessor() -> ColumnTransformer:
    """Build a reusable ColumnTransformer for numeric and categorical columns."""
    # for the numeric col. as median can be found out for numeric val
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    # for the text/str col. as hot-encoding used for them
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])


def demo_1_columntransformer_and_pipeline() -> None:
    """Run leak-free 4-fold cross-validation where preprocessing fits separately inside each fold."""
    print("=== Demo 1: Leak-Free ColumnTransformer + Pipeline + 4-Fold CV ===")
    X = LOANS[NUM_COLS + CAT_COLS]
    y = LOANS["approved"]
    # Pipeline[] is a chain which feeds output of 1st step as inp to 2nd step & so on
    # This one is Master Pipeline
    pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    # Due to n_splits=4, entire dataset / by 4. so 4 packet. now each time 25%[means 1 packet] use for validation other 3 for training. and this done for all combo[total 4]
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    # entire pipeline is in cross_val_score which we prevent it from Data Leakage.
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1")
    # will got values of n-packets[made by n-splits] in a List form
    print("4-fold CV F1 scores:", np.round(scores, 2).tolist(), "| mean:", round(scores.mean(), 2))

# Automatic Hyperparameter Tuning: DecTreeClass applied instead of LogReg which will auto pick hyperpara[max_depth aur min_samples_leaf] to see which will give best F1-score
def demo_2_gridsearch_tuning() -> None:
    """Tune DecisionTreeClassifier hyperparameters inside a Pipeline using GridSearchCV."""
    print("=== Demo 2: GridSearchCV Tuning (`model__max_depth`) ===")
    X = LOANS[NUM_COLS + CAT_COLS]
    y = LOANS["approved"]

    pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", DecisionTreeClassifier(random_state=42)),
    ])
    # Double underscore (`step__hyperparameter`) targets the hyperparameter inside `model`.
    param_grid = {
        # 4 x 2 => 8 options
        # syntax: step_name__parameter_name
        # this just not 2 hyperpara of DecTree, it have 15+ hyperparameters. these 2 are most common and famous
        "model__max_depth": [1, 2, 3, None], # 4 options
        "model__min_samples_leaf": [1, 2], # 2 options
    }
    # 8 x 4[folds] => 32 fits/options in entire pipeline
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    search = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring="f1")
    search.fit(X, y)

    print(f"Total combinations tested: {len(search.cv_results_['params'])} (x 4 folds = {len(search.cv_results_['params']) * 4} fits)")
    print("Best hyperparameters:", search.best_params_)
    print("Best CV F1 score:    ", round(search.best_score_, 2))
    print("\nTip: For large grids, swap GridSearchCV for RandomizedSearchCV(n_iter=10, random_state=42).")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_columntransformer_and_pipeline()
    demo_2_gridsearch_tuning()


if __name__ == "__main__":
    main()
