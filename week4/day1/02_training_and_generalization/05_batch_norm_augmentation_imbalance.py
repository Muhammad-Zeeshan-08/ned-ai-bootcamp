"""
Week 4, Chapter 2, Lesson 5: Batch Norm, Augmentation and Class Imbalance
===========================================================================
Run:
  python week4/day1/02_training_and_generalization/05_batch_norm_augmentation_imbalance.py

These short demonstrations show what each tool changes. They do not claim
that every dataset needs every technique.
"""
import torch
from torch import nn
from torch.utils.data import WeightedRandomSampler
from torchvision import transforms


def demo_1_batch_normalization() -> None:
    """Show that batch normalization keeps the feature shape unchanged."""
    print("=== Demo 1: Batch normalization ===")
    # What goes in: a mini-batch of 8 examples, each with 16 numeric features -> shape [8, 16].
    features = torch.randn(8, 16)
    # BatchNorm1d rescales each of the 16 feature columns to ~mean 0, std 1 so training stays stable.
    normalizer = nn.BatchNorm1d(num_features=16)
    # In train() mode it uses this mini-batch's mean/std; in eval() mode it reuses running averages.
    normalizer.train()
    normalized = normalizer(features)
    print("input shape:", features.shape)
    print("output shape:", normalized.shape)
    print("first feature mean (approx):", round(normalized[:, 0].mean().item(), 3))


def demo_2_image_augmentation() -> None:
    """Flip an image to create a varied training example."""
    print("\n=== Demo 2: Image augmentation ===")
    # One fake RGB image: 3 color channels (R, G, B), 32 pixels tall, 32 pixels wide.
    image = torch.rand(3, 32, 32)
    # RandomHorizontalFlip(p=1.0) flips left-to-right 100% of the time here so you can see the effect.
    # In real training you usually use p=0.5 (50% chance) and apply it to training images only.
    augment = transforms.RandomHorizontalFlip(p=1.0)
    flipped = augment(image)
    print("original shape:", image.shape)
    print("augmented shape:", flipped.shape)
    print("same pixel arrangement:", torch.equal(image, flipped))


def demo_3_weighted_sampler() -> None:
    """Give a rare class more chances to appear in sampled training rows."""
    print("\n=== Demo 3: Class imbalance ===")
    # Imbalanced dataset: 9 examples of class 0, only 1 example of class 1.
    labels = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    # Count how many examples belong to each class -> [9, 1].
    class_counts = torch.bincount(labels)
    # Give rarer classes a larger sampling weight (1/9 vs 1/1).
    class_weights = 1.0 / class_counts.float()
    # Map each example's label to its corresponding class weight.
    example_weights = class_weights[labels]
    # WeightedRandomSampler draws 10 indices with replacement so class 1 appears much more often.
    sampler = WeightedRandomSampler(
        weights=example_weights, num_samples=10, replacement=True
    )
    sampled_labels = labels[list(sampler)]
    print("original class counts:", class_counts.tolist())
    print("one sampled batch:", torch.bincount(sampled_labels, minlength=2).tolist())


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_batch_normalization()
    # demo_2_image_augmentation()
    # demo_3_weighted_sampler()


main()
