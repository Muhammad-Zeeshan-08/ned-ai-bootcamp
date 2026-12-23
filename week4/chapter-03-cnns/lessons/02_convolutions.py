"""
Week 4, Chapter 3, Lesson 2: Convolution Filters
================================================
Run:
  python week4/chapter-03-cnns/lessons/02_convolutions.py

A convolution filter is a small grid of learned numbers. It moves over
an image patch and calculates a new value at each location.
"""
import torch
from torch import nn


def demo_1_convolution_shape() -> None:
    """Apply two 3-by-3 filters to a batch of grayscale images."""
    print("=== Demo 1: Convolution output shape ===")
    images = torch.rand(4, 1, 8, 8)
    convolution = nn.Conv2d(
        in_channels=1,
        out_channels=2,
        kernel_size=3,
        padding=1,
        stride=1,
    )
    feature_maps = convolution(images)
    print("input shape:", images.shape)
    print("number of filters:", convolution.out_channels)
    print("filter shape:", convolution.weight.shape)
    print("output shape:", feature_maps.shape)


def demo_2_stride_and_padding() -> None:
    """Compare how stride and padding change the output dimensions."""
    print("\n=== Demo 2: Stride and padding ===")
    images = torch.rand(1, 1, 8, 8)
    normal_stride = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=0)
    larger_stride = nn.Conv2d(1, 1, kernel_size=3, stride=2, padding=0)
    same_padding = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1)

    print("input:", images.shape)
    print("stride 1, no padding:", normal_stride(images).shape)
    print("stride 2, no padding:", larger_stride(images).shape)
    print("stride 1, padding 1:", same_padding(images).shape)


def demo_3_activation() -> None:
    """Apply ReLU to the feature map produced by a convolution."""
    print("\n=== Demo 3: ReLU after convolution ===")
    images = torch.randn(1, 1, 5, 5)
    convolution = nn.Conv2d(1, 2, kernel_size=3, padding=1)
    raw_features = convolution(images)
    activated_features = torch.relu(raw_features)
    print("raw feature range:", raw_features.min().item(), raw_features.max().item())
    print("after ReLU range:", activated_features.min().item(), activated_features.max().item())


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_convolution_shape()
    # demo_2_stride_and_padding()
    # demo_3_activation()


if __name__ == "__main__":
    main()
