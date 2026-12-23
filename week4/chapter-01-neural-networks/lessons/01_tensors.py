"""
Week 4, Chapter 1, Lesson 1: Tensors, Shapes, Dtypes and Devices
=================================================================
Run from the repository root:
  python week4/chapter-01-neural-networks/lessons/01_tensors.py

Run ONE focused demo at a time (uncomment the next demo inside main()).

WHAT WE ARE TRYING TO DO HERE:
- Imagine we want to teach a computer to recognise handwritten digits.
- A small grayscale image is made of rows and columns of pixel values.
- Before a neural network can work with those pixels, we must store them in
  a format PyTorch understands and know how their data is organised.
- We will create one image, inspect its dimensions, group images into a batch,
  convert pixel values to a useful numeric type, and see where the data lives
  (CPU or GPU).

WHY THIS MATTERS:
- A tensor is PyTorch's main data structure. It holds numbers for images,
  labels, weights, predictions and many other things.
- The shape tells us how those numbers are arranged. A wrong shape can stop
  a model from working or make it interpret the data incorrectly.
- The dtype tells PyTorch what kind of numbers are stored.
- The device tells PyTorch whether the data is stored on the CPU or a GPU.
- PyTorch operations generally require tensors involved in the same
  calculation to use compatible devices and data types.

A useful image convention for this lesson:
  [channels, height, width]       one image
  [batch, channels, height, width] a group of images

For a grayscale 28 x 28 image:
  [1, 28, 28] means 1 colour channel, 28 rows, 28 columns.
For 32 such images:
  [32, 1, 28, 28] means 32 images, each with 1 channel, 28 rows, 28 columns.

CUDA note:
- CUDA is NVIDIA's technology that PyTorch can use to run tensor calculations
  on a supported NVIDIA GPU.
- Not every computer has a supported NVIDIA GPU or the required drivers.
- This lesson checks whether CUDA is available and safely falls back to CPU.
"""

import torch


def demo_1_image_shape() -> None:
    """Create one grayscale image and understand its shape."""
    print("=== Demo 1: What does one image look like to PyTorch? ===")

    # Think of a grayscale image as a table with 28 rows and 28 columns.
    # Each cell in that table stores one pixel brightness value.
    #
    # torch.zeros(...) creates a tensor filled with zeros.
    # The three dimensions below mean:
    #   1  = number of colour channels (1 means grayscale)
    #   28 = image height (number of rows)
    #   28 = image width (number of columns)
    #
    # dtype=torch.float32 tells PyTorch to store decimal-capable 32-bit
    # floating-point numbers. Neural-network calculations commonly use this.
    image = torch.zeros(1, 28, 28, dtype=torch.float32)

    # .shape reports the size of every dimension. It does not show pixel values.
    print("Image shape [channels, height, width]:", image.shape)

    # Tensor dimensions are numbered starting at zero:
    # shape[0] is the first dimension, shape[1] the second, and so on.
    print("Number of channels:", image.shape[0])
    print("Image height (rows):", image.shape[1])
    print("Image width (columns):", image.shape[2])

    # .dtype tells us what kind of values are stored in the tensor.
    print("Data type:", image.dtype)

    # .device tells us where this tensor is currently stored.
    # A newly created tensor is normally on the CPU unless we ask otherwise.
    print("Device:", image.device)

    # .numel() means 'number of elements'. Here it is the total number of pixels.
    print("Total values in this image:", image.numel())


def demo_2_batch_shape() -> None:
    """Create a batch and see why the batch dimension comes first."""
    print("\n=== Demo 2: Why do we need a batch dimension? ===")

    # Training a model one image at a time is often inefficient.
    # Instead, we usually send a small group of images together. That group
    # is called a batch.
    #
    # Here we create 32 blank grayscale images. The dimensions are:
    #   32 = number of images in the batch
    #    1 = channels per image (grayscale)
    #   28 = rows per image
    #   28 = columns per image
    images = torch.zeros(32, 1, 28, 28)

    print("Batch shape [batch, channels, height, width]:", images.shape)
    print("Number of images in this batch:", images.shape[0])

    # images[0] selects the first image from the batch.
    # It removes the batch dimension, so its shape is [1, 28, 28].
    print("Shape of the first image:", images[0].shape)

    # images[0, 0] selects the first image and its first (grayscale) channel.
    # What remains is a 28-row by 28-column table.
    print("Shape of its pixel grid:", images[0, 0].shape)

    # A batch is just a tensor with one extra leading dimension.
    # It does not mean that the images have been merged into one large image.


def demo_3_pixel_values_and_dtype() -> None:
    """Convert pixel integers to floating-point values and scale them."""
    print("\n=== Demo 3: Why do we change pixel data types and values? ===")

    # Imagine these are pixel brightness values read from an image.
    # For a typical 8-bit grayscale image, values range from 0 to 255:
    #   0   = black
    #   255 = white
    #   128 = a middle shade of grey
    #
    # torch.tensor(...) creates a tensor using the values we provide.
    # Because these values are whole numbers, PyTorch infers an integer dtype.
    pixel_values = torch.tensor([[0, 128, 255], [20, 80, 160]])

    print("Original pixel values:\n", pixel_values)
    print("Original dtype:", pixel_values.dtype)

    # .to(torch.float32) creates a floating-point version of the tensor.
    # We do this because neural-network layers and many training operations
    # expect or work best with floating-point values.
    pixels_float = pixel_values.to(torch.float32)
    print("After converting to float32:\n", pixels_float)
    print("New dtype:", pixels_float.dtype)

    # Divide each pixel by 255 so values are in the 0-to-1 range.
    # PyTorch applies this operation to every element in the tensor.
    # This is a common, simple normalisation step for image inputs.
    pixels_scaled = pixels_float / 255.0

    print("After scaling to the 0-to-1 range:\n", pixels_scaled)
    print("Scaled dtype:", pixels_scaled.dtype)

    # Notice that the shape did not change. We changed the values and dtype,
    # not the way the values are arranged.
    print("Shape is still:", pixels_scaled.shape)


def demo_4_cpu_and_cuda_devices() -> None:
    """Check for a supported NVIDIA GPU and move a tensor safely."""
    print("\n=== Demo 4: CPU, GPU and CUDA ===")

    # The CPU is the general-purpose processor in your computer.
    # A GPU can perform many similar calculations in parallel, which is
    # useful for neural networks. PyTorch can use supported NVIDIA GPUs
    # through CUDA.
    #
    # torch.cuda.is_available() returns True only when PyTorch can currently
    # access a CUDA-capable NVIDIA GPU with a working compatible setup.
    cuda_available = torch.cuda.is_available()
    print("Is CUDA available to PyTorch?", cuda_available)

    # torch.device is PyTorch's way of describing where a tensor should live.
    # We choose CUDA when it is available; otherwise we choose the CPU.
    # This makes the same lesson run on laptops without an NVIDIA GPU.
    device = torch.device("cuda" if cuda_available else "cpu")
    print("We will use this device:", device)

    # Create a small tensor directly on the selected device.
    # device=device means the tensor is created on the CPU or GPU we selected.
    numbers = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=device)
    print("Tensor:", numbers)
    print("Tensor device:", numbers.device)

    # .to(device) is commonly used to move an existing tensor to a device.
    # For example, image batches must be moved to the same device as the model
    # before the model can process them.
    #
    # This tensor is already on 'device', so this call may not need to copy it.
    numbers_on_device = numbers.to(device)
    print("Device after .to(device):", numbers_on_device.device)

    # Important: moving a model to the GPU does not automatically move the
    # input data. You normally move BOTH model and data to the same device.
    # If no supported CUDA GPU is available, this demo simply runs on the CPU.


def main() -> None:
    # Uncomment ONE demo at a time during class.
    # Start with Demo 1, then move to Demo 2, Demo 3 and Demo 4.
    demo_1_image_shape()
    # demo_2_batch_shape()
    # demo_3_pixel_values_and_dtype()
    # demo_4_cpu_and_cuda_devices()


if __name__ == "__main__":
    main()
