"""
Lesson 1 · Training and validation data
========================================
Run from the repository root:
    python week4/chapter-02-training-and-generalization/lessons/01_train_validation.py

Why split the data?
- Training examples are used to fit model parameters.
- Validation examples are kept separate and help us compare model settings.
- Stratification keeps approximately the same class proportions in both splits.

This small example uses the Iris dataset so the split can be inspected quickly.
It does not train a neural network.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# X contains four measured flower features; y contains the flower class IDs.
features, labels = load_iris(return_X_y=True)

# Keep 20% of the examples for validation.
# random_state fixes the split so the demonstration is repeatable.
# stratify=labels preserves the class balance in both subsets.
train_features, validation_features, train_labels, validation_labels = (
    train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )
)

print("Training feature shape:", train_features.shape)
print("Validation feature shape:", validation_features.shape)
print("Training examples:", len(train_labels))
print("Validation examples:", len(validation_labels))
print("Training class counts:", __import__("numpy").bincount(train_labels).tolist())
print("Validation class counts:", __import__("numpy").bincount(validation_labels).tolist())

# Do not use the validation labels to update model weights.
# Use validation results to compare settings; keep a separate test set for
# the final evaluation after those choices have been made.
