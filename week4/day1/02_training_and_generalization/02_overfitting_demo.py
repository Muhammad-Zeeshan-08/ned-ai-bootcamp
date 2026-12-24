"""
Lesson 2 · Underfitting and overfitting
=======================================
Run from the repository root:
    python week4/day1/02_training_and_generalization/02_overfitting_demo.py

A decision tree is used here because its depth is easy to change:
- Low training and validation scores indicate underfitting (too simple).
- High training score but noticeably lower validation score indicates
  overfitting (memorising training noise instead of general patterns).
- Always choose model settings using validation data, not the held-out test set.
"""
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Create 500 synthetic 2D points shaped like two interlocking half-moons (classes 0 and 1).
# noise=0.30 adds realistic overlap so memorising every training point hurts validation.
features, labels = make_moons(n_samples=500, noise=0.30, random_state=7)

# Hold out 30% (150 rows) for validation before fitting any model.
train_x, validation_x, train_y, validation_y = train_test_split(
    features, labels, test_size=0.30, random_state=42, stratify=labels
)

print("Depth | Training accuracy | Validation accuracy")
print("------|-------------------|--------------------")

# Compare shallow trees (max_depth=1, 2) vs medium (4) vs unlimited (None).
# max_depth=None lets the tree keep splitting until it memorises almost every training row.
for depth in [1, 2, 4, None]:
    # Build a fresh tree with this max_depth and train it on training rows ONLY.
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(train_x, train_y)

    # Generate predicted class labels (0 or 1) for both training and validation rows.
    train_predictions = model.predict(train_x)
    validation_predictions = model.predict(validation_x)

    # accuracy_score(actual, predicted) = fraction of rows predicted correctly (0.0 to 1.0).
    # Compare train_score vs validation_score to spot underfitting or overfitting.
    train_score = accuracy_score(train_y, train_predictions)
    validation_score = accuracy_score(validation_y, validation_predictions)

    # Format as aligned table columns (e.g., :>17.3f right-aligns to 17 chars, 3 decimals).
    print(
        f"{str(depth):>5} | {train_score:>17.3f} | {validation_score:>18.3f}"
    )
