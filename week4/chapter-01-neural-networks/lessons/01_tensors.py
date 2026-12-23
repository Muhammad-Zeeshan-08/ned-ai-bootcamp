"""
Week 4, Chapter 1, Lesson 1: Tensors, Shapes, Dtypes and Devices
================================================================
Run from the repository root:
  python week4/chapter-01-neural-networks/lessons/01_tensors.py

A tensor is a container for numbers arranged in one or more dimensions.
We use an image because students have already seen rows and columns in
NumPy and Pandas. A batch simply adds one more dimension in front.
"""

import torch


def demo_1_image_shape() -> None:
    """Create one grayscale image and read every dimension."""
    print("=== Demo 1: One grayscale image ===")
    # A 28 x 28 image has 28 rows and 28 columns of pixel values.
    # The leading 1 represents the grayscale colour channel.
    image = torch.zeros(1, 28, 28, dtype=torch.float32)

    # shape tells us the number of values along each dimension.
    print("image shape:", image.shape)
    print("channels:", image.shape[0])
    print("height:", image.shape[1])
    print("width:", image.shape[2])
    print("data type:", image.dtype)
    print("device:", image.device)


def demo_2_batch_shape() -> None:
    """Add a batch dimension so a model can process several images."""
    print("\n=== Demo 2: A batch of images ===")
    # The first number is the number of images in this batch.
    # Each image has 1 channel, 28 rows and 28 columns.
    images = torch.zeros(32, 1, 28, 28)

    print("batch shape:", images.shape)
    print("number of images:", images.shape[0])
    print("one image shape:", images[0].shape)


def demo_3_pixel_values() -> None:
    """Convert integer-like pixel values to a 0-to-1 float range."""
    print("\n=== Demo 3: Pixel values ===")
    pixel_values = torch.tensor([[0, 128, 255], [20, 80, 160]])
    print("original values:\n", pixel_values)
    print("original dtype:", pixel_values.dtype)

    # Neural-network calculations usually use floating-point numbers.
    pixels_float = pixel_values.to(torch.float32)

    # MNIST pixels are in the 0-to-255 range. Divide by 255 to scale to 0..1.
    pixels_scaled = pixels_float / 255.0
    print("scaled values:\n", pixels_scaled)
    print("scaled dtype:", pixels_scaled.dtype)


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_image_shape()
    # demo_2_batch_shape()
    # demo_3_pixel_values()


if __name__ == "__main__":
    main()
