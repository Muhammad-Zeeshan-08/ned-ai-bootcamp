"""
Lesson 3 · Dropout and training/evaluation mode
===============================================
Run from the repository root:
    python week4/day1/02_training_and_generalization/03_regularization.py

Dropout is a regularization technique. During training it randomly sets some
activations to zero, which discourages the network from relying too heavily
on one path. During evaluation it is switched off so predictions are stable.

Note: this short script demonstrates how Dropout behaves in train() vs eval()
mode. It does not train the network (no loss.backward() or optimizer.step()).
"""
import torch
from torch import nn

# Fix random seed so the initial weights and sample inputs are reproducible.
torch.manual_seed(7)

# Build a tiny 2-layer network with Dropout between the hidden and output layers.
model = nn.Sequential(
    nn.Linear(8, 32),   # 8 input features -> 32 hidden neurons
    nn.ReLU(),          # Zero out negative values so the network can learn curves
    nn.Dropout(p=0.30), # Randomly zero out 30% of hidden values during model.train()
    nn.Linear(32, 2),   # 32 hidden features -> 2 raw class scores (logits)
)
# Four fake examples, each with 8 numeric features -> shape [4, 8].
inputs = torch.randn(4, 8)

# train() turns Dropout ON: repeated calls can produce slightly different outputs.
model.train()
training_output = model(inputs)
print("Training mode output:")
print(training_output)

# eval() turns Dropout OFF: repeated calls on the same input give identical outputs.
model.eval()
evaluation_output_1 = model(inputs)
evaluation_output_2 = model(inputs)
print("\nEvaluation mode output:")
print(evaluation_output_1)
# torch.allclose checks whether two tensors have identical numbers (within float rounding).
print("Repeated evaluation gives the same output:",
      torch.allclose(evaluation_output_1, evaluation_output_2))
