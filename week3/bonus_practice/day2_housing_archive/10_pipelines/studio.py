"""Build an inspectable price pipeline. All examples are fictional."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

DATA = Path(__file__).parent / "data"
FEATURES = ["sqft", "bedrooms", "area"]


def build(numbers=("sqft", "bedrooms"), fill="median", scale="Min-Max", neighbours=3):
    # Each branch has its own sequence of operations.
    numeric = Pipeline([
        ("fill", SimpleImputer(strategy=fill)),
        ("scale", {"Min-Max": MinMaxScaler(), "Standard": StandardScaler()}[scale]),
    ])
    names = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    # Select by column name and join the two outputs side by side.
    prepare = ColumnTransformer([
        ("numbers", numeric, list(numbers)),
        ("names", names, ["area"]),
    ])
    # The outer pipeline passes that table to the price estimator.
    return Pipeline([
        ("prepare", prepare),
        ("price", KNeighborsRegressor(n_neighbors=neighbours, algorithm="brute")),
    ])


def clean_inputs(rows):
    """Check the prediction file before passing raw values to the fitted model."""
    missing = [name for name in FEATURES if name not in rows]
    if missing:
        raise ValueError("Missing columns · " + ", ".join(missing))
    if rows.empty:
        raise ValueError("Add at least one listing.")
    frame = rows[FEATURES].copy()
    for name in FEATURES:
        blank = frame[name].astype("string").str.strip().eq("").fillna(False)
        frame.loc[blank, name] = np.nan
    for name in FEATURES[:2]:
        values = pd.to_numeric(frame[name], errors="coerce")
        if (frame[name].notna() & ~np.isfinite(values)).any():
            raise ValueError(f"Use numbers or blanks in {name}.")
        if name == "sqft" and (values <= 0).any():
            raise ValueError("Size must be positive.")
        if name == "bedrooms" and ((values < 0) | (values % 1 > 0)).any():
            raise ValueError("Use whole, nonnegative bedroom counts.")
        frame[name] = values
    frame["area"] = frame.area.map(lambda v: str(v).strip() if pd.notna(v) else np.nan).astype(object)
    if frame.isna().all(axis=1).any():
        raise ValueError("Provide at least one clue for each home.")
    return frame


def fit_and_check(homes, fill, scale, neighbours):
    X, y = homes[FEATURES], homes.price_m
    model = build(fill=fill, scale=scale, neighbours=neighbours)
    # cross_validate clones and fits the whole pipeline on each training fold.
    folds = KFold(3, shuffle=True, random_state=42)
    result = cross_validate(model, X, y, cv=folds, scoring="neg_mean_absolute_error",
                            return_estimator=True, error_score="raise")
    report = pd.DataFrame({
        "fold": [1, 2, 3],
        "sqft_fill": [m["prepare"].named_transformers_["numbers"]["fill"].statistics_[0]
                      for m in result["estimator"]],
        "mae_m": -result["test_score"],
    })
    # Fit the working version only after evaluation, using all known prices.
    model.fit(X, y)
    return model, report


def inspect(model, rows):
    """Read the fitted steps. Never learn replacements from incoming homes."""
    prep = model["prepare"]
    numbers = prep.named_transformers_["numbers"]
    names = prep.named_transformers_["names"]
    filled = pd.DataFrame(numbers["fill"].transform(rows[FEATURES[:2]]),
                          columns=FEATURES[:2], index=rows.index)
    filled["area"] = names["fill"].transform(rows[["area"]])[:, 0]
    matrix = pd.DataFrame(prep.transform(rows), columns=prep.get_feature_names_out(),
                          index=rows.index)
    report = rows.copy()
    report["filled_fields"] = rows.isna().sum(axis=1)
    report["unseen_area"] = ~filled.area.isin(names["encode"].categories_[0])
    report["estimate_m"] = model.predict(rows)
    return filled, matrix, report
