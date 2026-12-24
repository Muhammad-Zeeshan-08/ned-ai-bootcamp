"""
Lesson 4 · Save and restore a model checkpoint
==============================================
Run from the repository root:
    python week4/chapter-02-training-and-generalization/lessons/04_checkpointing.py

A checkpoint is a saved snapshot of model parameters and useful configuration.
Saving state_dict() is the recommended PyTorch pattern for this example.
To restore it, recreate the same model architecture before loading the values.
"""
from pathlib import Path

import torch
from torch import nn

# Keep the output beside this chapter rather than in an unknown working folder.
ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
checkpoint_path = ARTIFACTS / "checkpoint_demo.pt"

# This small linear model expects four input features and returns two class scores.
model = nn.Linear(in_features=4, out_features=2)

# Save the learned parameter values plus the information needed to rebuild
# this exact layer later. In a real training loop, save when validation
# performance improves rather than automatically saving the last epoch.
torch.save(
    {
        "state_dict": model.state_dict(),
        "input_features": 4,
        "number_of_classes": 2,
        "epoch": 3,
        "validation_accuracy": 0.82,
    },
    checkpoint_path,
)
print("Saved checkpoint:", checkpoint_path)

# map_location="cpu" allows the file to be loaded on a machine without a GPU.
# weights_only=True restricts loading to tensors and simple data types.
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True,
)

# Recreate the same architecture using the configuration saved above.
restored_model = nn.Linear(
    in_features=checkpoint["input_features"],
    out_features=checkpoint["number_of_classes"],
)
restored_model.load_state_dict(checkpoint["state_dict"])
restored_model.eval()

print("Restored model:", restored_model)
print("Saved epoch:", checkpoint["epoch"])
print("Saved validation accuracy:", checkpoint["validation_accuracy"])
