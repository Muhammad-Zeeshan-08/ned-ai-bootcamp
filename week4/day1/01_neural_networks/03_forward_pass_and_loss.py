"""
Week 4, Chapter 1, Lesson 3: Forward Pass, Logits and Loss
=========================================================
Run from the repository root:
  python week4/day1/01_neural_networks/03_forward_pass_and_loss.py

WHAT ARE LOGITS, SOFTMAX, AND LOSS?
- Forward pass: feeding an input through the network to get raw class scores.
- Logits: those raw, unscaled output scores (can be negative or positive).
- Softmax: converts raw logits into probabilities between 0 and 1 that sum to 1.0.
- Loss (CrossEntropyLoss): a single error number measuring how wrong the
  model's prediction is compared to the true label. Lower loss = better fit.
"""

import torch
from torch import nn


def demo_1_class_scores() -> None:
    """Inspect ten scores produced for one handwritten digit."""
    print("=== Demo 1: Ten output scores ===")
    # Each row is one image. Each column is a digit class from 0 through 9.
    logits = torch.tensor([[0.1, 0.2, 1.8, -0.3, 0.4, 0.0, 0.1, 0.3, 0.2, -0.1]])

    # argmax returns the position of the largest score.
    predicted_digit = logits.argmax(dim=1).item()
    print("score shape:", logits.shape)
    print("predicted digit:", predicted_digit)


def demo_2_probabilities() -> None:
    """Turn class scores into probabilities that add up to one."""
    print("\n=== Demo 2: Softmax probabilities ===")
    # What goes in: 4 raw class scores for 1 example -> shape [1, 4].
    logits = torch.tensor([[0.1, 0.2, 1.8, -0.3]])
    # softmax(dim=1) converts each row into probabilities summing to 1.0.
    probabilities = torch.softmax(logits, dim=1)

    print("logits:", logits)
    print("probabilities:", probabilities)
    print("sum:", probabilities.sum().item())


def demo_3_cross_entropy_loss() -> None:
    """Calculate loss when the correct answer is known."""
    print("\n=== Demo 3: Cross-entropy loss ===")
    logits = torch.tensor([[2.0, 0.5, -1.0]])
    correct_class = torch.tensor([0])

    # CrossEntropyLoss expects raw class scores (logits), not softmax values.
    # The target is a one-dimensional tensor containing the correct class ID.
    loss_function = nn.CrossEntropyLoss()
    loss = loss_function(logits, correct_class)

    print("correct class:", correct_class.item())
    print("predicted class:", logits.argmax(dim=1).item())
    print("loss:", round(loss.item(), 4))


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_class_scores()
    # demo_2_probabilities()
    # demo_3_cross_entropy_loss()


main()
