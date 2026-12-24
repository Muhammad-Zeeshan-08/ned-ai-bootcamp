"""
Week 4, Chapter 3, Lesson 4: Pretrained Models and Transfer Learning
====================================================================
Run:
  python week4/chapter-03-cnns/lessons/04_transfer_learning.py

The first run downloads pretrained ResNet18 weights. Internet is needed
only for that first download. The model can then be used offline from cache.
"""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def demo_1_load_pretrained_model() -> None:
    """Load ResNet18 and inspect its input transforms and output layer."""
    print("=== Demo 1: Pretrained ResNet18 ===")
    # Load ResNet18 pretrained on ImageNet (1,000 object categories).
    # weights.transforms() gives the exact resize, crop, and RGB normalization ResNet18 expects.
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    print("weight set:", weights)
    print("expected preprocessing:", weights.transforms())
    print("original classifier:", model.fc)


def demo_2_freeze_backbone() -> None:
    """Freeze the pretrained feature extractor and replace its classifier."""
    print("\n=== Demo 2: Freeze the backbone ===")
    # Load ResNet18 pretrained on ImageNet (1,000 object categories).
    # weights.transforms() gives the exact resize, crop, and RGB normalization ResNet18 expects.
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)

    # Frozen parameters keep their pretrained values during optimizer updates.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # The new output layer is randomly initialised for our ten image classes.
    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, 10)

    trainable_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print("new classifier:", model.fc)
    print("trainable parameter count:", trainable_count)


def demo_3_unfreeze_last_block() -> None:
    """Allow the last ResNet block to adapt to the new dataset."""
    print("\n=== Demo 3: Fine-tune the last block ===")
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Unfreeze only layer4 (the highest-level visual features) to adapt gently to our dataset.
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    # Replace the 1,000-class ImageNet head with a new 10-class linear layer (trainable by default).
    model.fc = nn.Linear(model.fc.in_features, 10)
    trainable_names = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    print("trainable layers:", trainable_names[:5], "...")
    print("trainable tensor count:", len(trainable_names))


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_load_pretrained_model()
    # demo_2_freeze_backbone()
    # demo_3_unfreeze_last_block()


if __name__ == "__main__":
    main()
