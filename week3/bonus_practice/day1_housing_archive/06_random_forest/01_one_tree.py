"""The same home can get a different answer when the training rows change."""
from sklearn.tree import DecisionTreeClassifier

sizes = [600, 800, 1000, 1200, 1400, 1600]
fits = [1, 1, 1, 0, 0, 0]  # Price at most PKR 20 million
for sample in ["ABCDEF", "ABDEF"]:
    indices = ["ABCDEF".index(letter) for letter in sample]
    # A single input column and at most one question.
    X = [[sizes[i]] for i in indices]
    y = [fits[i] for i in indices]
    tree = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X, y)
    print(sample, "· size cutoff", tree.tree_.threshold[0])
    print("1,050 sq ft →", "Call" if tree.predict([[1050]])[0] else "Skip")
# Try removing D instead of C. What changes?
