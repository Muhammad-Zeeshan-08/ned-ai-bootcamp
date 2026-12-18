"""Run once. Use the five practice homes from Chapter 10."""
import joblib
import pandas as pd
from housing import ARTIFACTS, train

pipeline = train(practice=True)
home = pd.DataFrame([{"sqft": 1050, "area": "Clifton"}])
print("Prepared row:", pipeline["prepare"].transform(home))
print("Before saving:", pipeline.predict(home)[0], "million PKR")

# Keep the fitted preparation AND the neighbour model in one file.
ARTIFACTS.mkdir(exist_ok=True)
joblib.dump(pipeline, ARTIFACTS / "practice.joblib")
print("Saved. Exit this process and run 02_load_and_predict.py.")
