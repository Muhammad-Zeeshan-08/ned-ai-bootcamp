"""
Week 4, Chapter 1, Lesson 1: Understanding Tensors
==================================================
First-time setup from the repository root (create venv, activate, install packages):
  macOS / Linux:
    python3 -m venv week4/.venv
    source week4/.venv/bin/activate
    python -m pip install -r week4/requirements.txt

  Windows PowerShell:
    py -3.12 -m venv week4/.venv
    week4\\.venv\\Scripts\\Activate.ps1
    python -m pip install -r week4/requirements.txt

Run from the repository root (with week4/.venv active):
  python week4/chapter-01-neural-networks/lessons/01_tensors.py

Run ONE focused demo at a time (uncomment the next demo inside main()).

WHAT WE ARE TRYING TO DO HERE:
- Imagine a teacher wants to store marks for students in different subjects.
- At first, we have one mark, then a list of marks for one student, and then
  a table containing marks for several students.
- PyTorch needs a flexible way to store numbers arranged like this. That
  structure is called a tensor.
- We will start with familiar marks data, understand dimensions and shape,
  compare tensors with NumPy arrays and Pandas DataFrames, and then connect
  tensors to images and neural networks.

WHY THIS MATTERS:
- A tensor is PyTorch's main data structure for storing and calculating with
  numbers. Inputs, labels, model weights and predictions are all tensors.
- The shape tells us how the numbers are organised.
- The dtype tells PyTorch what kind of numbers are stored (whole numbers or
  decimal-capable numbers, for example).
- The device tells PyTorch where the tensor is stored: CPU or GPU.
- NumPy is excellent for general numerical computing, and Pandas is excellent
  for labelled tables and data preparation. PyTorch tensors are useful here
  because they work with neural-network layers, GPU execution and autograd
  (automatic gradient calculation used during training).

A simple way to think about dimensions:
  scalar: one value                         85
  vector: a list of values                  [85, 90, 78, 92]
  matrix: rows and columns                  a marks table
  3D tensor: a collection of matrices       several marks tables

Only after these familiar examples, we introduce image tensors:
  [channels, height, width]                  one image
  [batch, channels, height, width]          a group of images

CUDA note:
- CUDA is NVIDIA's technology that PyTorch can use to run tensor calculations
  on a supported NVIDIA GPU.
- Not every computer has a supported NVIDIA GPU or the required drivers.
- The device demo checks whether CUDA is available and safely falls back to CPU.
"""

import torch


def demo_1_from_one_number_to_a_table() -> None:
    """Build the idea of a tensor using students' marks."""
    print("=== Demo 1: From one number to a table of marks ===")

    # Start with just ONE mark: 85.
    # This is a scalar: a single number, with no rows or columns.
    one_mark = torch.tensor(85)
    print("One student's mark:", one_mark)
    print("Scalar shape:", one_mark.shape)
    print("Number of dimensions:", one_mark.ndim)

    # Now store four subject marks for Student 1.
    # The order of subjects in every row is:
    #   Mathematics, Physics, Programming, English
    #
    # A list of values is called a vector (a 1-dimensional tensor).
    student_1_marks = torch.tensor([85, 90, 78, 92])
    print("\nStudent 1 marks [Math, Physics, Programming, English]:")
    print(student_1_marks)
    print("Vector shape:", student_1_marks.shape)
    print("Number of dimensions:", student_1_marks.ndim)

    # Now store marks for THREE students.
    # Each row represents one student.
    # Each column represents one subject, in the same order:
    # Mathematics, Physics, Programming, English.
    #
    # So the first value in every row is Mathematics, the second is Physics,
    # the third is Programming, and the fourth is English.
    marks = torch.tensor([
        [85, 90, 78, 92],  # Student 1: Math=85, Physics=90, Programming=78, English=92
        [70, 88, 80, 75],  # Student 2: Math=70, Physics=88, Programming=80, English=75
        [95, 91, 89, 96]   # Student 3: Math=95, Physics=91, Programming=89, English=96
    ])

    # This is a matrix: a 2-dimensional tensor with rows and columns.
    print("\nMarks table [students, subjects]:")
    print(marks)
    print("Matrix shape:", marks.shape)
    print("Number of dimensions:", marks.ndim)

    # Read the shape as [3, 4]:
    #   3 = three students (three rows)
    #   4 = four subjects (four columns)
    print("Number of students (rows):", marks.shape[0])
    print("Number of subjects (columns):", marks.shape[1])

    # Tensor indexing starts at zero, not one.
    # marks[0] means the first row, so it gives Student 1's marks.
    print("\nAll marks for Student 1:", marks[0])

    # marks[0, 0] means first row, first column:
    # Student 1's Mathematics mark.
    print("Student 1's Mathematics mark:", marks[0, 0])

    # marks[1, 2] means second row, third column:
    # Student 2's Programming mark.
    print("Student 2's Programming mark:", marks[1, 2])



def demo_2_tensor_vs_numpy_vs_pandas() -> None:
    """Compare three familiar ways to represent the same student marks."""
    print("\n=== Demo 2: Tensor vs NumPy Array vs Pandas DataFrame ===")

    # We will represent exactly the same student marks in three libraries.
    # Install these libraries in your Python environment if they are missing:
    #   pip install numpy pandas torch
    #
    # NumPy provides the array structure used for general numerical work.
    import numpy as np

    # Pandas provides DataFrame tables with labelled rows and columns.
    import pandas as pd

    data = [
        [85, 90, 78, 92],  # Student 1: Math, Physics, Programming, English
        [70, 88, 80, 75],  # Student 2: Math, Physics, Programming, English
        [95, 91, 89, 96]   # Student 3: Math, Physics, Programming, English
    ]

    # NumPy array: a general-purpose structure for numerical computing.
    # It can store one-dimensional, two-dimensional and higher-dimensional data.
    numpy_marks = np.array(data)

    # Pandas DataFrame: a table designed for working with datasets.
    # It gives columns meaningful names, which makes tabular data easier to read.
    pandas_marks = pd.DataFrame(
        data,
        columns=["Math", "Physics", "Programming", "English"]
    )

    # PyTorch tensor: a multi-dimensional numerical structure designed to work
    # naturally with neural networks, supported GPUs and automatic gradients.
    torch_marks = torch.tensor(data)

    print("\nNumPy array:")
    print(numpy_marks)
    print("Shape:", numpy_marks.shape, "| Dimensions:", numpy_marks.ndim)

    print("\nPandas DataFrame:")
    print(pandas_marks)
    print("Shape:", pandas_marks.shape)
    print("Column names:", list(pandas_marks.columns))

    print("\nPyTorch tensor:")
    print(torch_marks)
    print("Shape:", torch_marks.shape, "| Dimensions:", torch_marks.ndim)
    print("Data type:", torch_marks.dtype)
    print("Device:", torch_marks.device)

    # NumPy: axis=1 means calculate across each row (each student's subjects).
    print("\nNumPy - average mark for each student:")
    print(numpy_marks.mean(axis=1))

    # Pandas: select a subject by its column name.
    print("\nPandas - Programming marks for all students:")
    print(pandas_marks["Programming"])

    # PyTorch: dim=1 means calculate across each row.
    # .float() converts whole-number marks to decimal-capable values first.
    print("\nPyTorch - average mark for each student:")
    print(torch_marks.float().mean(dim=1))

    # WHY USE A TENSOR FOR DEEP LEARNING?
    # Neural networks learn by adjusting internal numbers called parameters.
    # PyTorch can track how calculations depend on those parameters and
    # calculate gradients (how each parameter affected the error).
    # NumPy and Pandas do not provide this PyTorch autograd workflow.
    #
    # This tiny example is not a complete neural network. It only demonstrates
    # that PyTorch can track a calculation and calculate its gradient.
    predicted_mark = torch.tensor(80.0, requires_grad=True)
    target_mark = torch.tensor(90.0)
    error = (predicted_mark - target_mark) ** 2
    error.backward()

    print("\nPyTorch automatic differentiation example:")
    print("Prediction:", predicted_mark.item())
    print("Target:", target_mark.item())
    print("Error:", error.item())
    print("Gradient:", predicted_mark.grad.item())

    # During neural-network training, PyTorch calculates gradients for model
    # parameters, and an optimizer uses those gradients to update parameters.

    # A simple rule of thumb:
    #   Pandas  -> organise, inspect, clean and analyse tabular datasets.
    #   NumPy   -> perform general-purpose numerical calculations.
    #   PyTorch -> represent data and train neural networks using tensors.
    #
    # These tools work together; we do not have to choose only one.
    # For example, a DataFrame can be converted to NumPy and then to a tensor.
    tensor_from_dataframe = torch.tensor(
        pandas_marks.to_numpy(),
        dtype=torch.float32
    )
    print("\nTensor converted from the Pandas table:")
    print(tensor_from_dataframe)
    print("Converted tensor dtype:", tensor_from_dataframe.dtype)


def demo_3_a_collection_of_tables() -> None:
    """Understand a 3D tensor by storing more than one marks table."""
    print("\n=== Demo 3: A collection of marks tables ===")

    # Imagine the teacher records marks in two exams:
    #   Exam 1 has a table of marks for 3 students and 4 subjects.
    #   Exam 2 has another table with the same students and subjects.
    #
    # Each inner table has shape [3, 4].
    # Stacking two tables gives a 3D tensor with shape [2, 3, 4]:
    #   2 = exams
    #   3 = students in each exam
    #   4 = subjects for each student
    exam_marks = torch.tensor([
        [
            [85, 90, 78, 92],  # Exam 1, Student 1: Math, Physics, Programming, English
            [70, 88, 80, 75],  # Exam 1, Student 2: Math, Physics, Programming, English
            [95, 91, 89, 96]   # Exam 1, Student 3: Math, Physics, Programming, English
        ],
        [
            [88, 93, 82, 90],  # Exam 2, Student 1: Math, Physics, Programming, English
            [74, 85, 84, 79],  # Exam 2, Student 2: Math, Physics, Programming, English
            [92, 94, 91, 97]   # Exam 2, Student 3: Math, Physics, Programming, English
        ]
    ])

    print("All exam marks:")
    print(exam_marks)
    print("Shape [exams, students, subjects]:", exam_marks.shape)
    print("Number of dimensions:", exam_marks.ndim)

    # Select the first exam. The result is a 2D marks table with shape [3, 4].
    print("\nExam 1 marks table:")
    print(exam_marks[0])
    print("Exam 1 shape:", exam_marks[0].shape)

    # Select Exam 2, Student 3, English:
    #   [1] selects the second exam
    #   [2] selects the third student
    #   [3] selects the fourth subject (English)
    print("Exam 2, Student 3, English mark:", exam_marks[1, 2, 3])


def demo_4_image_shape() -> None:
    """Connect the familiar tensor idea to the shape of an image."""
    print("\n=== Demo 4: How does an image become a tensor? ===")

    # An image is also just numbers arranged in a tensor.
    # A tiny grayscale image can be thought of as a table of pixel brightness:
    #   0   = black
    #   255 = white
    #   values between them = shades of grey
    #
    # For PyTorch image data, we commonly put the channel dimension first:
    #   1  = one channel (grayscale: one brightness value per pixel)
    #   28 = 28 pixel rows (height)
    #   28 = 28 pixel columns (width)
    #
    # This creates a blank image tensor. It does not load an actual photograph.
    image = torch.zeros(1, 28, 28, dtype=torch.float32)

    print("Image shape [channels, height, width]:", image.shape)
    print("Number of channels:", image.shape[0])
    print("Image height (rows):", image.shape[1])
    print("Image width (columns):", image.shape[2])
    print("Number of dimensions:", image.ndim)

    # A colour image commonly has 3 channels: Red, Green and Blue (RGB).
    # Each channel stores one intensity value per pixel.
    # So a 28 x 28 RGB image would have shape [3, 28, 28].
    rgb_image = torch.zeros(3, 28, 28)
    print("RGB image shape [channels, height, width]:", rgb_image.shape)

    # A batch is a group of images processed together.
    # Here: 32 images, 1 channel per image, 28 rows and 28 columns.
    image_batch = torch.zeros(32, 1, 28, 28)
    print("Batch shape [images, channels, height, width]:", image_batch.shape)


def demo_5_dtype_and_pixel_values() -> None:
    """Explain integer values, floating-point values and simple scaling."""
    print("\n=== Demo 5: What is a tensor's data type? ===")

    # These are example pixel brightness values from a grayscale image.
    # Whole-number pixel data is often stored as integers from 0 to 255.
    pixel_values = torch.tensor([[0, 128, 255], [20, 80, 160]])

    print("Original pixel values:\n", pixel_values)
    print("Original data type:", pixel_values.dtype)

    # dtype means 'data type': it tells PyTorch what kind of values are stored.
    # This tensor contains whole numbers, so PyTorch inferred an integer type.
    #
    # Neural-network calculations commonly use floating-point values.
    # .to(torch.float32) converts each value to a 32-bit floating-point number.
    pixels_float = pixel_values.to(torch.float32)
    print("\nAfter converting to float32:\n", pixels_float)
    print("New data type:", pixels_float.dtype)

    # Scale values from 0..255 into 0..1 by dividing every value by 255.
    # For example, 255 becomes 1.0, 128 becomes approximately 0.502.
    pixels_scaled = pixels_float / 255.0
    print("\nAfter scaling to the 0-to-1 range:\n", pixels_scaled)

    # Changing the dtype or values does not change the arrangement of the data.
    print("Shape before conversion:", pixel_values.shape)
    print("Shape after scaling:", pixels_scaled.shape)


def demo_6_cpu_and_cuda_devices() -> None:
    """Check for a supported NVIDIA GPU and move a tensor safely."""
    print("\n=== Demo 6: Where does a tensor live? CPU or GPU ===")

    # The CPU is the general-purpose processor in your computer.
    # A GPU can perform many similar calculations in parallel, which is
    # useful for neural networks. PyTorch can use supported NVIDIA GPUs
    # through CUDA.
    #
    # torch.cuda.is_available() returns True only when PyTorch can access
    # a CUDA-capable NVIDIA GPU with a working compatible setup.
    cuda_available = torch.cuda.is_available()
    print("Is CUDA available to PyTorch?", cuda_available)

    # torch.device describes where a tensor should live.
    # Use CUDA if available; otherwise use the CPU so this example works
    # on ordinary laptops too.
    device = torch.device("cuda" if cuda_available else "cpu")
    print("We will use this device:", device)

    # Create three example numbers directly on the selected device.
    numbers = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=device)
    print("Tensor:", numbers)
    print("Tensor device:", numbers.device)

    # .to(device) is commonly used to move an existing tensor to a device.
    # Inputs and the model must be on the same device when we use the model.
    numbers_on_device = numbers.to(device)
    print("Device after .to(device):", numbers_on_device.device)

    # Moving a model to the GPU does not automatically move its input data.
    # In a training script, we normally move BOTH model and data to the same
    # device. If CUDA is unavailable, this demo simply uses the CPU.


def main() -> None:
    # Uncomment ONE demo at a time during class.
    # Recommended teaching order:
    #   Demo 1: scalar, vector, matrix, shape and indexing
    #   Demo 2: compare Tensor, NumPy Array and Pandas DataFrame
    #   Demo 3: a 3D tensor (a collection of tables)
    #   Demo 4: image channels and batches
    #   Demo 5: data types and pixel scaling
    #   Demo 6: CPU, GPU and CUDA
    demo_1_from_one_number_to_a_table()
    # demo_2_tensor_vs_numpy_vs_pandas()
    # demo_3_a_collection_of_tables()
    # demo_4_image_shape()
    # demo_5_dtype_and_pixel_values()
    # demo_6_cpu_and_cuda_devices()


if __name__ == "__main__":
    main()
