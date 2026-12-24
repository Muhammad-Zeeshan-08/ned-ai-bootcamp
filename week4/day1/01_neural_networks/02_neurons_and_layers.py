"""
Week 4, Chapter 1, Lesson 2: Neurons, Layers, Weights and Bias
==============================================================
Run from the repository root:
  python week4/day1/01_neural_networks/02_neurons_and_layers.py

WHAT IS A NEURON AND A LAYER?
- A neuron takes several input numbers, multiplies each by a learned weight,
  adds a learned bias, and passes the total through an activation function
  (like ReLU, which turns negative numbers into 0).
- A layer (nn.Linear) is simply a group of neurons running side by side on
  the same inputs. Stacking layers lets a neural network learn curved,
  complex patterns that a single straight line cannot represent.
"""

import torch
from torch import nn


def demo_1_one_neuron_by_hand() -> None:
    """Calculate one neuron's weighted sum before using PyTorch."""
    print("=== Demo 1: One neuron by hand ===")
    # These are three input values from a made-up example.
    inputs = [1.0, 2.0, 0.0]

    # Each input has one weight. The neuron also has one bias.
    weights = [0.5, -0.25, 1.0]
    bias = 0.1

    # Multiply each input by its matching weight, then add the results.
    weighted_total = (
        inputs[0] * weights[0]
        + inputs[1] * weights[1]
        + inputs[2] * weights[2]
    )
    result_before_activation = weighted_total + bias

    # ReLU is an activation function: negative values become zero.
    result_after_relu = max(0.0, result_before_activation)

    print("weighted total:", weighted_total)
    print("after adding bias:", result_before_activation)
    print("after ReLU:", result_after_relu)


def demo_2_pytorch_linear_layer() -> None:
    """Use the same numbers in a PyTorch layer that we calculated by hand."""
    print("\n=== Demo 2: The same neuron in PyTorch ===")
    layer = nn.Linear(in_features=3, out_features=1)

    # Set the layer's learned values to match Demo 1 exactly.
    # This lets us compare the hand calculation with PyTorch's result.
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.5, -0.25, 1.0]]))
        layer.bias.copy_(torch.tensor([0.1]))

    # One row with three input features, matching the worked example.
    inputs = torch.tensor([[1.0, 2.0, 0.0]])
    weighted_output = layer(inputs)
    activated_output = nn.ReLU()(weighted_output)

    print("input shape:", inputs.shape)
    print("weight tensor:", layer.weight)
    print("bias tensor:", layer.bias)
    print("value before activation:", weighted_output.item())
    print("value after ReLU:", activated_output.item())


def demo_3_activation_function() -> None:
    """Compare raw layer scores with values after ReLU."""
    print("\n=== Demo 3: ReLU activation ===")
    scores = torch.tensor([[-2.0, -0.5, 0.0, 1.5, 3.0]])
    relu = nn.ReLU()
    print("before ReLU:", scores)
    print("after ReLU:", relu(scores))


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_one_neuron_by_hand()
    # demo_2_pytorch_linear_layer()
    # demo_3_activation_function()


main()
