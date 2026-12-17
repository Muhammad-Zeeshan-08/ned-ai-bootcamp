"""Trace the playground's five-row example through real scikit-learn objects."""
import pandas as pd
from studio import DATA, build

homes = pd.read_csv(DATA / "practice.csv")
X = homes[["sqft", "area"]]
y = homes.price_m
model = build(numbers=["sqft"], neighbours=1)
model.fit(X, y)

new = pd.DataFrame({"sqft": [1050], "area": ["Clifton"]})
prep = model["prepare"]
print("Numeric sequence:", prep.named_transformers_["numbers"])
print("Category sequence:", prep.named_transformers_["names"])
print("Joined column order:", prep.get_feature_names_out())
print("Joined row:", prep.transform(new))
print("Estimate in millions:", model.predict(new)[0])
# Try an unknown area, then a blank. Why are the encoded rows different?
