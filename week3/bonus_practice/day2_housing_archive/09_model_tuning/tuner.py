"""Use the same folds to compare neighbour models. Keep final answers separate."""
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "data"
FEATURES = ["sqft", "distance_km", "age_years"]
TARGET = "price_m"


def load_pool():
    return pd.read_csv(DATA / "development.csv")


def search(pool, neighbours, weights, folds=3, budget=None, seed=12):
    """Fit preprocessing separately within each fold to prevent leakage."""
    if not 2 <= folds <= len(pool):
        raise ValueError("Choose at least two folds and at most one per row.")
    cv = KFold(n_splits=folds, shuffle=True, random_state=42)
    X, y = pool[FEATURES], pool[TARGET]
    splits = list(cv.split(X))
    smallest = min(len(train) for train, valid in splits)
    if not neighbours or not weights or min(neighbours) < 1 or max(neighbours) > smallest:
        raise ValueError("Choose a valid neighbour count and at least one weighting rule.")
    # Every candidate uses the same training and validation rows in each round.
    pipeline = make_pipeline(StandardScaler(), KNeighborsRegressor(algorithm="brute"))
    grid = {"kneighborsregressor__n_neighbors": neighbours,
            "kneighborsregressor__weights": weights}
    scoring = "neg_mean_absolute_error"
    options = dict(scoring=scoring, cv=splits, refit=True, return_train_score=True)
    if budget is None:
        experiment = GridSearchCV(pipeline, grid, **options)
    else:
        if not 1 <= budget <= len(neighbours) * len(weights):
            raise ValueError("Sample between one and all candidate combinations.")
        # Change the sample of settings while keeping the validation homes fixed.
        experiment = RandomizedSearchCV(pipeline, grid, n_iter=budget, random_state=seed, **options)
    experiment.fit(X, y)
    # sklearn maximizes scores. Reverse the sign to display positive errors.
    results = experiment.cv_results_
    report = pd.DataFrame({
        "Neighbours": results["param_kneighborsregressor__n_neighbors"],
        "Weights": results["param_kneighborsregressor__weights"],
    })
    for i in range(folds):
        report[f"Fold {i+1}"] = -results[f"split{i}_test_score"]
    report["Training MAE"] = -results["mean_train_score"]
    report["Mean MAE"] = -results["mean_test_score"]
    report["Spread"] = results["std_test_score"]
    report["Rank"] = results["rank_test_score"]
    baseline = DummyRegressor(strategy="median")
    baseline_mae = -cross_val_score(baseline, X, y, cv=splits, scoring=scoring).mean()
    return experiment, report.sort_values("Rank", kind="stable"), baseline_mae, splits


def final_check(experiment):
    # The search already refitted the chosen pipeline on the entire pool.
    held = pd.read_csv(DATA / "test.csv")
    held["estimate"] = experiment.predict(held[FEATURES])
    held["absolute_error"] = (held.estimate - held.price_m).abs()
    return mean_absolute_error(held.price_m, held.estimate), held
