"""Use the same steps on the cleaned Karachi listings."""
import pandas as pd
from plotprice import DATA, estimate, learn, report

homes = pd.read_csv(DATA)
models, scores, winner = learn(homes)
for name, score in scores.items():
    print(name, "validation MAE:", round(score, 2), "million PKR")
print("Chosen rule:", winner)
model = models[winner]
print("1,200 sq ft estimate:", round(estimate(model, homes, 1200), 2), "million PKR")
# Only now open the final five answers.
results = report(model, homes[homes["split"] == "test"])
print(results.round(2).to_string(index=False))
print("Test MAE:", round(results["absolute_error"].mean(), 2), "million PKR")
