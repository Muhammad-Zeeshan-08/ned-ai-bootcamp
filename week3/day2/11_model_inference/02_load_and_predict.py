"""Run in a fresh process. No training CSV or fit call is needed here."""
from pathlib import Path

import joblib
import pandas as pd

path = Path(__file__).resolve().parent / "artifacts/practice.joblib"
if not path.exists():
    raise SystemExit("Run python 01_train_and_save.py first.")
# Load only the trusted file created by our own training script.
pipeline = joblib.load(path)
homes = pd.DataFrame([
    {"sqft": 1050, "area": "Clifton"},
    {"sqft": 1200, "area": "Gulshan"},
])
for home, price in zip(homes.to_dict("records"), pipeline.predict(homes)):
    print(home, "→", price, "million PKR")
