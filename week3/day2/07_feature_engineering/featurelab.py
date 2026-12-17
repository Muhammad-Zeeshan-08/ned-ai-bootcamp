"""FeatureLab compares ways to represent the same rows for a price estimator."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

DATA = Path(__file__).parent / "data/homes.csv"
METHODS = ("Original units", "Min-Max", "Standardization")


def derive(frame, left, operation, right):
    """Use only the current row. Undefined ratios are imputed after splitting."""
    if operation == "Difference":
        return frame[left] - frame[right]
    if operation == "Ratio":
        return frame[left] / frame[right].replace(0, np.nan)
    raise ValueError("Choose Difference or Ratio.")


def prepare(frame, method, fill="median"):
    # Build the recipe now. Only fit it on the training rows later.
    numbers = frame.select_dtypes(include="number").columns.tolist()
    categories = [name for name in frame if name not in numbers]
    scalers = {"Original units": "passthrough", "Min-Max": MinMaxScaler(),
               "Standardization": StandardScaler()}
    numeric = make_pipeline(SimpleImputer(strategy=fill), scalers[method])
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer([("num", numeric, numbers), ("cat", categorical, categories)])


def compare(frame, target, inputs, method, fill="median", derived=None, replace_sources=False):
    if target in inputs or not inputs:
        raise ValueError("Choose at least one input and keep the target separate.")
    if not pd.api.types.is_numeric_dtype(frame[target]):
        raise ValueError("Choose a numeric target.")
    rows = frame.dropna(subset=[target]).reset_index(drop=True)
    if len(rows) < 8:
        raise ValueError("Use at least eight rows with known target values.")
    rows = rows.replace([np.inf, -np.inf], np.nan)
    if rows[target].isna().any():
        raise ValueError("Target values must be finite.")
    base = rows[inputs].copy()
    for key in base.select_dtypes(exclude="number"):
        base[key] = base[key].map(lambda x: str(x) if pd.notna(x) else np.nan)
    engineered = base.copy()
    if derived:
        left, op, right = derived
        if not {left, right}.issubset(base.select_dtypes(include="number").columns):
            raise ValueError("Use two numeric inputs for the new feature.")
        if "derived_value" in base:
            raise ValueError("Rename the existing derived_value column first.")
        engineered["derived_value"] = derive(base, left, op, right)
        if replace_sources:
            engineered = engineered.drop(columns=[left, right])
    train, valid = train_test_split(rows.index, test_size=.25, random_state=42)
    missing = base.loc[train].columns[base.loc[train].isna().all()].tolist()
    if derived and engineered.loc[train, "derived_value"].isna().all():
        missing.append("derived_value")
    if len(missing):
        raise ValueError("No training values for " + ", ".join(missing))
    scores = {}
    predictions = pd.DataFrame({"actual": rows.loc[valid, target]})
    # Always compare on the same homes. Only the representation changes.
    for name, data, scale in [
        ("Original inputs", base, METHODS[0]),
        ("With feature", engineered, METHODS[0]),
        ("Selected recipe", engineered, method),
    ]:
        if name == "With feature" and not derived:
            continue
        recipe = prepare(data, scale, fill)
        X_train = recipe.fit_transform(data.loc[train])
        X_valid = recipe.transform(data.loc[valid])
        model = KNeighborsRegressor(n_neighbors=3, algorithm="brute")
        model.fit(X_train, rows.loc[train, target])
        predictions[name] = model.predict(X_valid)
        scores[name] = mean_absolute_error(predictions.actual, predictions[name])
    # Keep original row order, with a split flag for anyone reusing this file.
    output = pd.DataFrame(recipe.transform(engineered), columns=recipe.get_feature_names_out())
    output.insert(0, "split", np.where(rows.index.isin(train), "train", "validation"))
    output["target"] = rows[target].to_numpy()
    return scores, predictions, output, recipe
