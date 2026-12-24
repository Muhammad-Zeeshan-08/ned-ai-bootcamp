"""
Lesson 2 · Underfitting and overfitting
=======================================
Run from the repository root:
    python week4/chapter-02-training-and-generalization/lessons/02_overfitting_demo.py

A decision tree is used here because its depth is easy to change.
A shallow tree may underfit (miss useful patterns); a very deep tree may
memorise training examples and perform worse on unseen validation examples.
"""
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Create a small two-class dataset with a curved decision boundary.
features, labels = make_moons(n_samples=500, noise=0.30, random_state=7)

# Keep the validation examples out of model fitting.
train_x, validation_x, train_y, validation_y = train_test_split(
    features, labels, test_size=0.30, random_state=42, stratify=labels
)

print("Depth | Training accuracy | Validation accuracy")
print("------|-------------------|--------------------")

# None allows the tree to keep splitting until its stopping rules are met.
for depth in [1, 2, 4, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(train_x, train_y)

    train_predictions = model.predict(train_x)
    validation_predictions = model.predict(validation_x)
    train_score = accuracy_score(train_y, train_predictions)
    validation_score = accuracy_score(validation_y, validation_predictions)

    print(
        f"{str(depth):>5} | {train_score:>17.3f} | {validation_score:>18.3f}"
    )

# Interpretation:
# - Low training and validation scores can indicate underfitting.
# - High training but noticeably lower validation score can indicate overfitting.
# - Choose model settings using validation data, not the held-out test set.
