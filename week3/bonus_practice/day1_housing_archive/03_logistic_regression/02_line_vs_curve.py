"""Use identical clues and answers so the two models get a fair comparison."""
from math import exp
from sklearn.linear_model import LinearRegression, LogisticRegression
from budget import feature, load

homes = load()
train = homes[homes.split == "train"]
X = feature(train.sqft)  # Each step is 200 sq ft from 1,200.
y = train.within_budget  # 1 means Yes, 0 means No.

line = LinearRegression().fit(X, y)
curve = LogisticRegression(tol=1e-10).fit(X, y)
print("Square feet | Straight line | Logistic chance")
for size in [600, 1000, 1200, 1800]:
    # Both models get a table with one home. No price is supplied.
    home = feature([size])
    guess = line.predict(home)[0]
    score = curve.decision_function(home)[0]  # The line inside the model
    chance = 1 / (1 + exp(-score))  # Sigmoid keeps the answer between 0 and 1.
    print(f"{size:11} | {guess:13.1%} | {chance:15.1%}")

# predict_proba does that conversion for us. Column 0 is No, column 1 is Yes.
print("Chances for 1,100 sq ft [No, Yes]:", curve.predict_proba(feature([1100]))[0])
