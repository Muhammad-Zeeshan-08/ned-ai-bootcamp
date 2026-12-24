"""
Class 5 · Image inference helper
================================
This file connects the trained Chapter 3 checkpoint to the Streamlit app.

Follow the three inference stages in order:
1. Recreate the same ResNet18 architecture and ten-class output layer.
2. Load the saved state_dict and return the model, matching transforms and labels.
3. Convert one uploaded image into a batch, run inference and return top predictions.

The checkpoint is created by:
    python week4/chapter-03-cnns/mini-project/train.py
"""
from pathlib import Path

import torch
from torch import nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = (
    ROOT / "week4/chapter-03-cnns/mini-project/artifacts/resnet18_cifar10_best.pt"
)
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def validate_image_upload(image: Image.Image) -> bool:
    """Return True only for a readable PIL image with reasonable dimensions."""
    return (
        isinstance(image, Image.Image)
        and image.width > 0
        and image.height > 0
        and image.width <= 2048
        and image.height <= 2048
    )


def load_vision_model():
    """
    Rebuild the trained model and load its saved parameter values.

    Step 1:
    - Create ResNet18 with weights=None. We load our fine-tuned checkpoint,
      so do not download and overwrite it with the original pretrained weights.
    - Replace model.fc with nn.Linear(model.fc.in_features, 10), because the
      saved classifier predicts the ten CIFAR-10 labels rather than 1,000 labels.

    Step 2:
    - Load CHECKPOINT_PATH with map_location="cpu" and weights_only=True.
    - Load checkpoint["state_dict"] into the recreated model.
    - Call model.eval() and move it to DEVICE.
    - Get the matching image transform from ResNet18_Weights.DEFAULT.transforms().
      These transforms resize/crop and normalize images as the pretrained
      ResNet18 expects. Use the same transform for every prediction.
    - Return (model, image_transform, class_names).
    """
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}. Train Chapter 3 first."
        )

    # Step 1: Recreate the ResNet18 architecture and its ten-class output layer.
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

    # Step 2: Restore the trained parameter values and matching class labels.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["state_dict"])
    class_names = checkpoint.get("class_names", CLASS_NAMES)

    model = model.to(DEVICE)
    model.eval()
    image_transform = ResNet18_Weights.DEFAULT.transforms()
    return model, image_transform, class_names


def predict_image(image, model, image_transform, class_names):
    """
    Return the three most likely classes for one uploaded image.

    Step 3:
    - Reject invalid images before running the model.
    - Convert the image to RGB so it has the three channels ResNet18 expects.
    - Apply image_transform. It returns a [channels, height, width] tensor.
    - Add a batch dimension with unsqueeze(0), giving [1, channels, height, width].
    - Move the batch to DEVICE.
    - Use torch.inference_mode() because prediction does not need gradients.
    - Apply softmax to convert the model's ten raw scores into probabilities.
    - Use topk() to find the three largest probabilities.
    - Return a list of dictionaries with "class_name" and "confidence" fields.
    """
    if not validate_image_upload(image):
        raise ValueError("Upload a valid image no larger than 2048 × 2048 pixels.")

    image = image.convert("RGB")
    image_tensor = image_transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        scores = model(image_tensor)
        probabilities = torch.softmax(scores, dim=1)
        top_probabilities, top_indices = probabilities.topk(k=3, dim=1)

    results = []
    for probability, class_index in zip(
        top_probabilities[0].cpu().tolist(),
        top_indices[0].cpu().tolist(),
    ):
        results.append({
            "class_name": class_names[class_index],
            "confidence": probability,
        })
    return results
