"""Change one clue at a time while keeping the same nine validation homes."""
import pandas as pd

from featurelab import DATA, compare

homes = pd.read_csv(DATA)
homes["size_copy"] = homes.sqft
# Row order is an arbitrary spreadsheet detail. Use it only as a counterexample.
homes["row_number"] = range(1, len(homes) + 1)
recipes = [
    ["sqft"],
    ["sqft", "area"],
    ["sqft", "area", "size_copy"],
    ["sqft", "area", "row_number"],
]

for clues in recipes:
    scores, predictions, _, _ = compare(homes, "price_m", clues, "Standardization")
    print(" + ".join(clues), "· validation MAE", round(scores["Selected recipe"], 3))
