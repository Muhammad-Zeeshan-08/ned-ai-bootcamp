"""First run · see the training rows and why a straight line can mislead."""
import pandas as pd
from sklearn.linear_model import LinearRegression

from train import DATA, split

train, val, _ = split(pd.read_csv(DATA))
print("Training examples")
print(train.head(4).to_string(index=False))
print("Missing fees", train.monthly_pkr.isna().sum())
print("Leakage check · why would this look perfect?")
print(pd.crosstab(train.closure_reason, train.churn))
print("Always predict stay · accuracy", (train.churn == 0).mean(), "· cancellations caught 0")

# A line can approximate a trend, but nothing keeps its output between 0 and 1.
fields = ["tenure_months", "tickets", "previous_gb", "current_gb"]
line = LinearRegression().fit(train[fields], train.churn)
scores = line.predict(val[fields])
print("Validation line range", scores.min(), scores.max())
print("Scores outside 0 to 1", ((scores < 0) | (scores > 1)).sum())
