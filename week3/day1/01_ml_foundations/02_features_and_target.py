"""Think back to the Week 2 housing table. This time price is the mystery."""
from pathlib import Path
import pandas as pd

homes = pd.read_csv(Path(__file__).parent / "data/practice_homes.csv")
# The new practice table includes variation. Even similar homes can differ.
train = homes[homes["split"] == "train"]
X = train[["sqft", "bedrooms"]]  # a table of clues known before pricing
y = train["price_m"]              # one answer per row
print("Features for learning:\n", X)
print("Known answers in millions:\n", y)
print("Fresh inputs for checking our choices:\n",
      homes.loc[homes["split"] == "validation", ["sqft", "bedrooms"]])
print("Leave the test rows untouched until a rule has been chosen.")
