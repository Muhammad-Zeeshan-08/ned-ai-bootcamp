"""
Week 4, Chapter 3, Lesson 3: Feature Maps and Pooling
====================================================
Run from the repository root:
  python week4/day1/03_cnns/03_feature_maps.py

WHAT ARE FEATURE MAPS AND POOLING?
- When a convolution filter scans an image, its output grid is called a
  feature map: bright values show WHERE that filter's pattern was detected.
  If a Conv2d layer has 8 filters, it produces 8 feature maps (channels).
- Pooling (such as MaxPool2d) shrinks each feature map by keeping only the
  strongest value in each 2x2 patch. That reduces memory/compute and makes
  the CNN less sensitive to tiny pixel shifts.
- At the end of a CNN, Flatten turns the small feature maps into a 1D vector
  so a standard nn.Linear layer can output class scores.
"""
import torch
from torch import nn


def demo_1_feature_map_shapes() -> None:
    """Print the image shape after each layer in a small CNN."""
    print("=== Demo 1: Follow the shapes ===")
    # Start with 1 RGB image of size 32x32 -> shape [1, 3, 32, 32].
    image_batch = torch.rand(1, 3, 32, 32)
    layers = [
        nn.Conv2d(3, 8, kernel_size=3, padding=1),   # 3 RGB channels -> 8 feature maps, still 32x32
        nn.ReLU(),                                   # Keep positive responses, zero out negatives
        nn.MaxPool2d(kernel_size=2),                 # Halve height and width: 32x32 -> 16x16
        nn.Conv2d(8, 16, kernel_size=3, padding=1),  # 8 -> 16 deeper feature maps, still 16x16
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),                 # Halve again: 16x16 -> 8x8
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
    # MaxPool2d(kernel_size=2) splits the 4x4 grid into four 2x2 quadrants
    # and keeps ONLY the largest number from each quadrant -> 2x2 output.
    pooling = nn.MaxPool2d(kernel_size=2)
    print("before pooling:\n", feature_map[0, 0])
    print("after pooling:\n", pooling(feature_map)[0, 0])


def demo_3_flatten_for_classifier() -> None:
    """Convert the final feature maps into one vector per image."""
    print("\n=== Demo 3: Flatten feature maps ===")
    # 8 images, each with 16 feature maps of size 8x8 -> 16 * 8 * 8 = 1,024 numbers per image.
    feature_maps = torch.rand(8, 16, 8, 8)
    # Flatten keeps the batch size (8) and squashes [16, 8, 8] into a 1D row of 1,024 numbers
    # so a final nn.Linear classifier layer can score each image.
    flatten = nn.Flatten()
    vectors = flatten(feature_maps)
    print("feature maps:", feature_maps.shape)
    print("vectors:", vectors.shape)


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_feature_map_shapes()
    # demo_2_max_pooling()
    # demo_3_flatten_for_classifier()


main()
