"""
Week 4, Chapter 3, Lesson 1: Image Tensors, Channels and Normalization
======================================================================
Run from the repository root:
  python week4/day1/03_cnns/01_image_tensors.py

WHAT IS A CNN (Convolutional Neural Network)?
- In Chapter 1, an MLP flattened a 28x28 image into one long 1D list of 784
  pixels. Flattening throws away 2D spatial layout (which pixels sit next to
  each other to form an edge, corner, or ear).
- A CNN keeps the image as a 2D grid (height x width) with colour channels
  (3 for RGB: Red, Green, Blue) and slides small learned filters across the
  image to detect visual patterns regardless of where they appear.

WHAT WE ARE TRYING TO DO HERE:
- Inspect PyTorch's 4D image batch shape: [batch_size, channels, height, width].
- See how channel normalization shifts pixel values to a consistent scale.
- See how unsqueeze(0) wraps a single image into a 1-image batch for inference.
"""
import torch
from torchvision import transforms


def demo_1_rgb_shape() -> None:
    """Create a batch of RGB images and inspect each dimension."""
    print("=== Demo 1: Image batch shape ===")
    # Create 8 fake RGB images, each 32x32 pixels, with random pixel values in [0.0, 1.0).
    # PyTorch image batch order is always [batch_size, channels, height, width].
    images = torch.rand(8, 3, 32, 32)
    print("batch shape:", images.shape)
    print("batch size:", images.shape[0])
    print("colour channels:", images.shape[1])
    print("height:", images.shape[2])
    print("width:", images.shape[3])
    print("one image shape:", images[0].shape)


def demo_2_normalization() -> None:
    """Apply the same channel normalization used by many pretrained models."""
    print("\n=== Demo 2: Normalize image channels ===")
    # One RGB image with pixel values in [0.0, 1.0).
    image = torch.rand(3, 32, 32)
    # Normalize applies (pixel - mean) / std separately to each of the 3 RGB channels.
    # With mean=0.5 and std=0.5, values in [0.0, 1.0] shift into [-1.0, +1.0].
    normalize = transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    normalized_image = normalize(image)
    print("before: min", round(image.min().item(), 3), "max", round(image.max().item(), 3))
    print("after:  min", round(normalized_image.min().item(), 3))
    print("after:  max", round(normalized_image.max().item(), 3))


def demo_3_batching() -> None:
    """Show that batching adds a dimension without changing one image."""
    print("\n=== Demo 3: Add a batch dimension ===")
    # A single image has 3 dimensions: [channels, height, width].
    one_image = torch.rand(3, 32, 32)
    # Models expect a 4D batch [batch, C, H, W], so unsqueeze(0) inserts a batch size of 1 at axis 0.
    one_image_batch = one_image.unsqueeze(0)
    print("one image:", one_image.shape)
    print("batch with one image:", one_image_batch.shape)


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_rgb_shape()
    # demo_2_normalization()
    # demo_3_batching()


main()
