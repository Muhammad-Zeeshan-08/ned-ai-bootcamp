"""
Lesson 4 · Save and restore a model checkpoint
==============================================
Run from the repository root:
    python week4/day1/02_training_and_generalization/04_checkpointing.py

A checkpoint is a saved snapshot of model parameters and useful configuration.
Saving state_dict() is the recommended PyTorch pattern for this example.
To restore it, recreate the same model architecture before loading the values.
"""
from pathlib import Path

import torch
from torch import nn

# Save checkpoints in an ignored artifacts/ folder right beside this script.
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
checkpoint_path = ARTIFACTS / "checkpoint_demo.pt"

# This small linear model expects 4 input features and returns 2 class scores.
model = nn.Linear(in_features=4, out_features=2)

# Save model.state_dict() (a dict of learned weight and bias tensors) plus metadata
# needed to rebuild this exact layer later. In a real training loop, save only when
# validation performance improves rather than automatically saving the last epoch.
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

# map_location="cpu" lets a GPU-trained checkpoint load cleanly on a CPU laptop.
# weights_only=True restricts loading to safe tensors and basic Python values.
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True,
)

# Step 1: Recreate the exact same model architecture from the saved config.
restored_model = nn.Linear(
    in_features=checkpoint["input_features"],
    out_features=checkpoint["number_of_classes"],
)
# Step 2: Copy the saved weight and bias tensors back into the layer.
restored_model.load_state_dict(checkpoint["state_dict"])
# Step 3: Switch to eval() mode before making predictions.
restored_model.eval()

print("Restored model:", restored_model)
print("Saved epoch:", checkpoint["epoch"])
print("Saved validation accuracy:", checkpoint["validation_accuracy"])
