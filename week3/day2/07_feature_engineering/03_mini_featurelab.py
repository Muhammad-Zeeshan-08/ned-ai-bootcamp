"""Keep the homes and the model fixed. Change how the clues are represented."""
import pandas as pd
from featurelab import DATA, METHODS, compare

homes = pd.read_csv(DATA)
inputs = ["sqft", "bedrooms", "area", "built_year", "listed_year"]
age = ("listed_year", "Difference", "built_year")
for method in METHODS:
    scores, predictions, matrix, recipe = compare(homes, "price_m", inputs, method, derived=age)
    print(method, "· validation MAE in millions of PKR")
    for name, error in scores.items():
        print(name, round(error, 3))
print("First five transformed rows:")
print(matrix.head().round(3).to_string(index=False))
