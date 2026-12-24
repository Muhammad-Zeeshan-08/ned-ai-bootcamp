"""
Lesson 1 · Training and validation data
========================================
Run from the repository root:
    python week4/day1/02_training_and_generalization/01_train_validation.py

Why split the data?
- Training examples are used to fit model parameters.
- Validation examples are kept separate and help us compare model settings.
  Never use validation labels to update model weights, and keep a separate
  test set for the final evaluation after all choices are locked.
- Stratification keeps approximately the same class proportions in both splits.

This small example uses the Iris dataset so the split can be inspected quickly.
It does not train a neural network.
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# load_iris(return_X_y=True) returns:
# - features: 2D array of shape (150, 4) -> 150 flowers, 4 measurements each
# - labels:   1D array of shape (150,)   -> class ID (0, 1, or 2) for each flower
features, labels = load_iris(return_X_y=True)

# Split into 80% training rows and 20% validation rows before fitting anything:
# - test_size=0.20:  hold out 20% (30 flowers) for validation
# - random_state=42: fix the shuffle seed so every student gets the exact same split
# - stratify=labels: keep the same class ratio (equal 0/1/2 counts) in both splits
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
# np.bincount counts how many rows belong to class 0, class 1, and class 2.
print("Training class counts:", np.bincount(train_labels).tolist())
print("Validation class counts:", np.bincount(validation_labels).tolist())
