"""Small, testable rules for the Leakage Detective app."""
from pathlib import Path
from statistics import median
import pandas as pd

DATA = Path(__file__).parent / "data/practice_homes.csv"
# True means the clue exists before a new seller sets an asking price.
CLUES = {
    "Floor area": (True, "You can measure the home before setting the price."),
    "Bedrooms": (True, "You can count rooms during a visit."),
    "Price per sq ft": (False, "It was calculated from the very price we want to predict."),
    "Fee at 2% of price": (False, "Dividing the fee by 0.02 gives the answer."),
}


def audit(selected):
    return [name for name in selected if not CLUES[name][0]]


def compare(homes, split="validation"):
    """Fit a constant baseline and a size rule using training rows alone."""
    if split not in ("validation", "test"):
        raise ValueError("Choose validation or test.")
    train = homes[homes["split"] == "train"]
    check = homes[homes["split"] == split].copy()
    # Sort the training prices. The median is the middle of the sorted list.
    check["baseline"] = median(train["price_m"])
    # Each training home gives us one rate. Average the rates.
    rate = (train["price_m"] / train["sqft"]).mean()
    check["size_rule"] = check["sqft"] * rate
    return check[["id", "sqft", "price_m", "baseline", "size_rule"]]


def mae(rows, column):
    # Absolute value stops an overestimate cancelling an underestimate.
    return (rows[column] - rows["price_m"]).abs().mean()


def leak_demo(rows):
    # A deliberately invalid shortcut. This cannot run on an unpriced home.
    price_per_sqft = rows["price_m"] / rows["sqft"]
    return price_per_sqft * rows["sqft"]
