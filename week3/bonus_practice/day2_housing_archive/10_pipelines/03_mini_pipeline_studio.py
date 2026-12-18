"""Check three folds before processing a new batch of raw listings."""
import pandas as pd
from studio import DATA, clean_inputs, fit_and_check, inspect

homes = pd.read_csv(DATA / "homes.csv")
model, folds = fit_and_check(homes, "median", "Min-Max", 3)
print(folds.round(3).to_string(index=False))
print("Mean validation MAE in millions:", round(folds.mae_m.mean(), 3))

incoming = clean_inputs(pd.read_csv(DATA / "new_homes.csv"))
filled, matrix, predictions = inspect(model, incoming)
print("After filling blanks:\n", filled.to_string(index=False))
print("After joining:\n", matrix.round(3).to_string(index=False))
print("Batch predictions:\n", predictions.round(3).to_string(index=False))
