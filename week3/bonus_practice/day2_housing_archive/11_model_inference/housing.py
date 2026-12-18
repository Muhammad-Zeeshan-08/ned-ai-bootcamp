"""Two versions of Chapter 10's pipeline. Only the training scripts need this file."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"


def train(practice=False):
    # The tiny browser example uses two clues. The API also uses bedrooms.
    homes = pd.read_csv(DATA / ("practice.csv" if practice else "homes.csv"))
    numbers = ["sqft"] if practice else ["sqft", "bedrooms"]
    numeric = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler()),
    ])
    areas = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    prepare = ColumnTransformer([
        ("numbers", numeric, numbers),
        ("names", areas, ["area"]),
    ])
    model = Pipeline([
        ("prepare", prepare),
        ("price", KNeighborsRegressor(n_neighbors=1 if practice else 3, algorithm="brute")),
    ])
    X = homes[numbers + ["area"]]
    return model.fit(X, homes["price_m"])


def save_api_model(destination=ARTIFACTS / "homes-v1.joblib"):
    pipeline = train()
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, destination)
    return destination
