"""
Week 4, Chapter 3, Lesson 3: Feature Maps and Pooling
====================================================
Run:
  python week4/chapter-03-cnns/lessons/03_feature_maps.py

A feature map shows where a convolution filter responds. Pooling reduces
the height and width so later layers process fewer spatial values.
"""
import torch
from torch import nn


def demo_1_feature_map_shapes() -> None:
    """Print the image shape after each layer in a small CNN."""
    print("=== Demo 1: Follow the shapes ===")
    image_batch = torch.rand(1, 3, 32, 32)
    layers = [
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
    ]
    values = image_batch
    print("input:", values.shape)
    for layer in layers:
        values = layer(values)
        print(layer.__class__.__name__, "->", values.shape)


def demo_2_max_pooling() -> None:
    """Find the largest value in each two-by-two image patch."""
    print("\n=== Demo 2: Max pooling ===")
    feature_map = torch.tensor(
        [[[[1.0, 3.0, 2.0, 4.0],
           [5.0, 2.0, 1.0, 0.0],
           [2.0, 8.0, 3.0, 1.0],
           [1.0, 4.0, 6.0, 2.0]]]]
    )
    pooling = nn.MaxPool2d(kernel_size=2)
    print("before pooling:\n", feature_map[0, 0])
    print("after pooling:\n", pooling(feature_map)[0, 0])


def demo_3_flatten_for_classifier() -> None:
    """Convert the final feature maps into one vector per image."""
    print("\n=== Demo 3: Flatten feature maps ===")
    feature_maps = torch.rand(8, 16, 8, 8)
    flatten = nn.Flatten()
    vectors = flatten(feature_maps)
    print("feature maps:", feature_maps.shape)
    print("vectors:", vectors.shape)


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_feature_map_shapes()
    # demo_2_max_pooling()
    # demo_3_flatten_for_classifier()


if __name__ == "__main__":
    main()
