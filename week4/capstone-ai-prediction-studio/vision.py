"""AI Prediction Studio · Image inference starter.

Students complete the model-loading and prediction functions. Use the exact
preprocessing transform supplied by the selected pretrained torchvision weights.
"""
from pathlib import Path

import torch
from torch import nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = ROOT / "week4/chapter-03-cnns/mini-project/artifacts/resnet18_cifar10_best.pt"
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def validate_image_upload(image: Image.Image) -> bool:
    """Check that the uploaded object is a non-empty PIL image."""
    return isinstance(image, Image.Image) and image.width > 0 and image.height > 0


def load_vision_model():
    """Load the trained ResNet18 checkpoint and its matching image transform."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}. Train Chapter 3 first."
        )

    # TODO 1: Create ResNet18 with weights=None and replace its final layer
    # with nn.Linear(model.fc.in_features, 10), matching the Chapter 3 trainer.
    # TODO 2: Load checkpoint["state_dict"], call model.eval(), and return
    # model, ResNet18_Weights.DEFAULT.transforms(), and the class-name list.
    raise NotImplementedError("Complete TODOs 1 and 2 in vision.py.")


def predict_image(image, model, image_transform, class_names):
    """Return the top three image classes and their probabilities."""
    if not validate_image_upload(image):
        raise ValueError("Upload a valid image before requesting a prediction.")

    # TODO 3: Convert the image to RGB, apply image_transform and add a batch
    # dimension. Run model inference inside torch.no_grad(), apply softmax,
    # select the top three classes and return class_name/confidence dictionaries.
    raise NotImplementedError("Complete TODO 3 in vision.py.")
