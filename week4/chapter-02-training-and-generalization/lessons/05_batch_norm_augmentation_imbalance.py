"""
Week 4, Chapter 2, Lesson 5: Batch Norm, Augmentation and Class Imbalance
===========================================================================
Run:
  python week4/chapter-02-training-and-generalization/lessons/05_batch_norm_augmentation_imbalance.py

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
    features = torch.randn(8, 16)  # eight examples, sixteen features each
    normalizer = nn.BatchNorm1d(num_features=16)
    normalizer.train()  # training mode uses statistics from this mini-batch
    normalized = normalizer(features)
    print("input shape:", features.shape)
    print("output shape:", normalized.shape)
    print("first feature mean (approx):", round(normalized[:, 0].mean().item(), 3))


def demo_2_image_augmentation() -> None:
    """Flip an image to create a varied training example."""
    print("\n=== Demo 2: Image augmentation ===")
    image = torch.rand(3, 32, 32)  # one RGB image
    augment = transforms.RandomHorizontalFlip(p=1.0)
    flipped = augment(image)
    print("original shape:", image.shape)
    print("augmented shape:", flipped.shape)
    print("same pixel arrangement:", torch.equal(image, flipped))


def demo_3_weighted_sampler() -> None:
    """Give a rare class more chances to appear in sampled training rows."""
    print("\n=== Demo 3: Class imbalance ===")
    labels = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    class_counts = torch.bincount(labels)
    class_weights = 1.0 / class_counts.float()
    example_weights = class_weights[labels]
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


if __name__ == "__main__":
    main()
