"""PlotPrice uses fictional asking prices in millions of PKR."""
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

DATA = Path(__file__).parent / "data/karachi.csv"


def learn(homes):
    train = homes[homes["split"] == "train"]
    validation = homes[homes["split"] == "validation"]
    models = {
        "Middle price": DummyRegressor(strategy="median"),
        "Size line": LinearRegression(),
    }
    scores = {}
    for name, model in models.items():
        # fit learns from examples. Double brackets keep the input a table.
        model.fit(train[["sqft"]], train["price_m"])
        # Compare on fresh homes. Never use these answers to fit the line.
        scores[name] = report(model, validation)["absolute_error"].mean()
    winner = min(scores, key=scores.get)
    return models, scores, winner


def report(model, rows):
    result = rows[["listing_id", "area_name", "sqft", "price_m"]].copy()
    result["prediction"] = model.predict(rows[["sqft"]])
    result["absolute_error"] = (result["prediction"] - result["price_m"]).abs()
    return result.sort_values("absolute_error", ascending=False)


def estimate(model, homes, size):
    sizes = homes.loc[homes["split"] == "train", "sqft"]
    if not sizes.min() <= size <= sizes.max():
        raise ValueError("Choose a size within the training range.")
    return float(model.predict(pd.DataFrame({"sqft": [size]}))[0])

def metrics(rows):
    """Score the same predictions four ways. R² needs variation in the answers."""
    mse = mean_squared_error(rows.price_m, rows.prediction)
    return {"MAE": rows.absolute_error.mean(), "MSE": mse, "RMSE": mse ** 0.5,
            "R²": r2_score(rows.price_m, rows.prediction) if rows.price_m.nunique() > 1 else None}
