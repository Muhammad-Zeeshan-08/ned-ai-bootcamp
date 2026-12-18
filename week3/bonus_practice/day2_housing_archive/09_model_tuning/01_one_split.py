"""Three different checks of the same one-neighbour rule."""
from pathlib import Path

import pandas as pd

homes = pd.read_csv(Path(__file__).parent / "data/practice.csv")
for letters in ["ABC", "DEF", "GHI"]:
    check = homes.home.isin(list(letters))
    train = homes[~check]
    errors = []
    print("Checking", letters)
    for row in homes[check].itertuples():
        # Predict from the closest size among training homes only.
        gaps = (train.sqft - row.sqft).abs()
        closest = train.loc[gaps.idxmin()]
        error = abs(row.price_m - closest.price_m)
        print(row.home, "uses", closest.home, "→ miss", error)
        errors.append(error)
    print("Average miss in millions of PKR:", round(sum(errors) / len(errors), 3))
