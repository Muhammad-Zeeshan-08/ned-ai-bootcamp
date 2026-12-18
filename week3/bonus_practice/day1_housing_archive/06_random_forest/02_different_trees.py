"""Build five tiny trees before using the forest library."""
from random import Random
from statistics import mean

from sklearn.tree import DecisionTreeClassifier

# Each home gives (square feet, kilometres to the centre, fits budget).
homes = {"A": (600, 14, 1), "B": (800, 10, 1), "C": (1000, 12, 1),
         "D": (1200, 4, 0), "E": (1400, 6, 0), "F": (1600, 8, 0)}
new_home = [1050, 6]
rng = Random(8)  # Repeat the same experiment on every run.
shares = []
for number in range(1, 6):
    # Each draw comes from the full list again. Repeats are allowed.
    letters = rng.choices(list(homes), k=len(homes))
    clue = rng.choice([0, 1])  # Only one possible question level here.
    X = [[homes[key][clue]] for key in letters]
    y = [homes[key][2] for key in letters]
    tree = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X, y)
    # Even if a sample has just one class, its Yes share is well defined.
    probabilities = dict(zip(tree.classes_, tree.predict_proba([[new_home[clue]]])[0]))
    shares.append(probabilities.get(1, 0))
    print(number, "".join(letters), ["Size", "Distance"][clue], shares[-1])

print("Call votes:", sum(p > .5 for p in shares), "of 5")
print("Average Yes share:", mean(shares))
# Mixed leaves can disagree with the majority of labels.
mixed = [.6, .6, 0]
print("Hard vote:", sum(p > .5 for p in mixed), "Call votes out of 3")
print("Average:", round(mean(mixed), 2), "→ Skip")
