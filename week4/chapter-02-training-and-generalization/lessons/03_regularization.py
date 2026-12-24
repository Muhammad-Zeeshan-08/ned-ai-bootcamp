"""
Lesson 3 · Dropout and training/evaluation mode
===============================================
Run from the repository root:
    python week4/chapter-02-training-and-generalization/lessons/03_regularization.py

Dropout is a regularization technique. During training it randomly sets some
activations to zero, which discourages the network from relying too heavily
on one path. During evaluation it is switched off so predictions are stable.
"""
import torch
from torch import nn

torch.manual_seed(7)

# Four examples, each represented by eight input features.
model = nn.Sequential(
    nn.Linear(8, 32),  # map eight input values to 32 learned features
    nn.ReLU(),         # introduce a non-linear transformation
    nn.Dropout(p=0.30),# randomly zero 30% of activations during training
    nn.Linear(32, 2),  # produce two class scores for each example
)
inputs = torch.randn(4, 8)

# train() enables dropout. The printed values may differ between runs
# because different activations are randomly switched off.
model.train()
training_output = model(inputs)
print("Training mode output:")
print(training_output)

# eval() disables dropout. Repeated predictions for the same input are stable.
model.eval()
evaluation_output_1 = model(inputs)
evaluation_output_2 = model(inputs)
print("\nEvaluation mode output:")
print(evaluation_output_1)
print("Repeated evaluation gives the same output:",
      torch.allclose(evaluation_output_1, evaluation_output_2))

# This example demonstrates the behaviour of Dropout; it does not train
# the network because no loss.backward() or optimizer.step() is called.
