"""
Week 4, Chapter 3, Lesson 2: Convolution Filters
================================================
Run from the repository root:
  python week4/day1/03_cnns/02_convolutions.py

WHAT IS A CONVOLUTION?
- A convolution slides a tiny grid of learned weights (a filter / kernel,
  such as 3x3) across an image one patch at a time.
- At every stop, it multiplies overlapping pixels by the filter weights and
  adds them up to produce one output number.
- Early CNN filters learn simple edges and corners; deeper filters combine
  those into shapes like wheels, eyes, or wings.

KEY TERMS IN THIS FILE:
- kernel_size=3: each filter is a 3x3 grid of weights.
- stride: how many pixels the filter jumps each step (stride=2 shrinks size).
- padding=1: adds a 1-pixel zero border so edges are not lost and size stays the same.
"""
import torch
from torch import nn


def demo_1_convolution_shape() -> None:
    """Apply two 3-by-3 filters to a batch of grayscale images."""
    print("=== Demo 1: Convolution output shape ===")
    # What goes in: 4 grayscale images (1 channel), each 8x8 pixels -> shape [4, 1, 8, 8].
    images = torch.rand(4, 1, 8, 8)
    # Conv2d slides 2 learned 3x3 filters across the image.
    # padding=1 adds a 1-pixel zero border so the 8x8 height and width stay 8x8.
    convolution = nn.Conv2d(
        in_channels=1,
        out_channels=2,
        kernel_size=3,
        padding=1,
        stride=1,
    )
    # What comes out: [4, 2, 8, 8] -> 4 images, 2 feature maps (one per filter), 8x8 each.
    feature_maps = convolution(images)
    print("input shape:", images.shape)
    print("number of filters:", convolution.out_channels)
    print("filter shape:", convolution.weight.shape)
    print("output shape:", feature_maps.shape)


def demo_2_stride_and_padding() -> None:
    """Compare how stride and padding change the output dimensions."""
    print("\n=== Demo 2: Stride and padding ===")
    images = torch.rand(1, 1, 8, 8)
    # Compare how step size (stride) and zero border (padding) control output height/width:
    # - stride=1, padding=0 shrinks 8x8 -> 6x6
    # - stride=2, padding=0 jumps 2 pixels at a time -> 3x3
    # - stride=1, padding=1 preserves 8x8 -> 8x8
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
    # torch.randn creates a 1-image, 1-channel, 5x5 grid with BOTH negative and positive numbers.
    images = torch.randn(1, 1, 5, 5)
    # Conv2d applies 2 learned 3x3 filters -> raw_features can be negative or positive.
    convolution = nn.Conv2d(1, 2, kernel_size=3, padding=1)
    raw_features = convolution(images)
    # torch.relu replaces every negative number with 0.0 and keeps positive numbers unchanged.
    # This non-linearity lets stacked CNN layers learn complex shapes instead of flat lines.
    activated_features = torch.relu(raw_features)
    # .min().item() and .max().item() pull out plain Python floats so we can compare ranges.
    print("raw feature range:", raw_features.min().item(), raw_features.max().item())
    print("after ReLU range:", activated_features.min().item(), activated_features.max().item())


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_convolution_shape()
    # demo_2_stride_and_padding()
    # demo_3_activation()


main()
