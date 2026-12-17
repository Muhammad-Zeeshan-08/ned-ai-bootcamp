"""BudgetCheck. Prices are fictional and measured in millions of PKR."""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

DATA = Path(__file__).parent / "data/homes.csv"
BUDGET = 20


def load():
    homes = pd.read_csv(DATA)
    # Use historical prices only to make the answer column.
    homes["within_budget"] = (homes["price_m"] <= BUDGET).astype(int)
    return homes


def feature(sizes):
    # Count 200 sq ft steps from 1,200. This keeps input numbers small.
    return pd.DataFrame({"steps": (pd.Series(sizes) - 1200) / 200})


def train_model(homes):
    train = homes[homes.split == "train"]
    model = LogisticRegression(tol=1e-10)
    model.fit(feature(train.sqft), train.within_budget)
    return model


def chance(model, sizes):
    inputs = feature(sizes)
    if not inputs.steps.between(-3, 3).all():
        raise ValueError("Choose sizes from 600 to 1,800 sq ft.")
    # The two columns correspond to classes 0 and 1. We want class 1.
    return model.predict_proba(inputs)[:, 1].round(10)


def report(model, homes, split, threshold):
    if split not in ("validation", "test") or not 0 <= threshold <= 1:
        raise ValueError("Use validation or test and a threshold between 0 and 1.")
    rows = homes[homes.split == split].copy()
    rows["chance"] = chance(model, rows.sqft)
    rows["shortlist"] = (rows.chance >= threshold).astype(int)
    rows["result"] = "Correct"
    rows.loc[rows.shortlist > rows.within_budget, "result"] = "False alarm"
    rows.loc[rows.shortlist < rows.within_budget, "result"] = "Miss"
    return rows.drop(columns="split")
