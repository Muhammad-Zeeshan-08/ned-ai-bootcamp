"""
Week 4, Chapter 1 Mini-project: Handwritten Digit Classifier
============================================================
PROBLEM STATEMENT:
A postal sorting office needs a small, reproducible neural network to classify
28x28 grayscale handwritten digits (0 to 9) and beat a simple majority-class
baseline.

WHAT WE ARE TRYING TO ACHIEVE:
- Build a PyTorch MLP (nn.Module) and train it with a clean train/val loop.
- Compare against a majority-class baseline on the exact same split.
- Plot learning curves, save the best validation checkpoint, and evaluate the
  reserved MNIST test set once at the end.

Run from the repository root (with week4/.venv active):
  python week4/day1/01_neural_networks/05_mini_digit_classifier.py
"""

from pathlib import Path
import json
import random
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
ARTIFACT_DIR = HERE / "artifacts"


# A `class` is a blueprint for a neural network. Writing `(nn.Module)` means `DigitMLP`
# inherits from PyTorch's base model class so PyTorch can track all weights, move the model
# to CPU/GPU with `.to(device)`, and save/load weights with `.state_dict()`.
class DigitMLP(nn.Module):
    """A small fully connected neural network for 28 by 28 digit images."""

    # `__init__` (double underscores = "dunder" method) runs automatically when you create the
    # model: `model = DigitMLP(...)`. `self` refers to THIS model instance storing its layers.
    def __init__(self, hidden_size: int = 128, dropout_rate: float = 0.0):
        # `super().__init__()` runs the parent `nn.Module` setup first (required in PyTorch
        # before attaching layers to `self`).
        super().__init__()
        self.flatten = nn.Flatten()                         # Turn [1, 28, 28] image into 784 numbers
        self.hidden = nn.Linear(28 * 28, hidden_size)       # 784 pixels -> hidden_size learned features
        self.activation = nn.ReLU()                         # Zero out negatives so the model learns curves
        self.dropout = nn.Dropout(dropout_rate)             # Randomly mute neurons during training only
        self.output = nn.Linear(hidden_size, 10)            # hidden_size features -> 10 raw digit scores (logits)

    # PyTorch calls `forward()` automatically whenever you run `model(images)`.
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Turn a batch of images into ten raw class scores per image."""
        values = self.flatten(images)
        values = self.hidden(values)
        values = self.activation(values)
        values = self.dropout(values)
        return self.output(values)


def set_seed(seed: int = 42) -> None:
    """Make the split and model initialisation repeatable."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, data_loader, loss_function, device):
    """Return average loss and accuracy without updating model parameters."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            scores = model(images)
            loss = loss_function(scores, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (scores.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def main() -> None:
    """Train, select the best validation checkpoint and evaluate the test set."""
    set_seed()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # PyTorch uses a device to decide where tensors and model parameters live.
    # CPU works everywhere; CUDA is selected automatically when available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device)

    # Auto-unzip the committed classroom MNIST subset (works offline on Windows, macOS, and Linux).
    zip_path = DATA_DIR / "mnist_classroom_subset.zip"
    npz_path = DATA_DIR / "mnist_subset.npz"
    if not npz_path.exists():
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(DATA_DIR)

    # Load uint8 pixel arrays and scale to float32 in [0.0, 1.0] with channel dim [N, 1, 28, 28].
    bundle = np.load(npz_path, allow_pickle=False)
    train_images = torch.from_numpy(bundle["train_images"]).unsqueeze(1).float() / 255.0
    train_targets = torch.from_numpy(bundle["train_labels"]).long()
    test_images = torch.from_numpy(bundle["test_images"]).unsqueeze(1).float() / 255.0
    test_targets = torch.from_numpy(bundle["test_labels"]).long()

    full_training_data = TensorDataset(train_images, train_targets)
    test_data = TensorDataset(test_images, test_targets)

    # Split before training (10,000 train / 2,000 validation). Validation rows never update weights.
    validation_size = 2_000
    training_size = len(full_training_data) - validation_size
    training_data, validation_data = random_split(
        full_training_data,
        [training_size, validation_size],
        generator=torch.Generator().manual_seed(42),
    )

    # DataLoader groups examples into batches. Shuffle training rows each epoch;
    # keep validation and test order stable so repeated checks are comparable.
    train_loader = DataLoader(training_data, batch_size=128, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=512)
    test_loader = DataLoader(test_data, batch_size=512)

    # A majority-class baseline is deliberately simple. It predicts the most
    # common training label for every image, without looking at pixel values.
    training_labels = train_targets[training_data.indices]
    label_counts = torch.bincount(training_labels, minlength=10)
    majority_label = int(label_counts.argmax())
    validation_labels = train_targets[validation_data.indices]
    baseline_accuracy = (validation_labels == majority_label).float().mean().item()
    print(f"Validation majority baseline: {baseline_accuracy:.2%}")

    model = DigitMLP(hidden_size=128, dropout_rate=0.1).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    training_losses = []
    validation_losses = []
    best_validation_accuracy = 0.0
    best_checkpoint = ARTIFACT_DIR / "mnist_mlp_best.pt"
    patience = 2
    epochs_without_improvement = 0

    for epoch in range(5):
        model.train()
        total_training_loss = 0.0
        total_training_rows = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass: the model produces ten scores for each image.
            scores = model(images)
            loss = loss_function(scores, labels)

            # Backpropagation calculates gradients. The optimizer uses them
            # to update the model's weights and biases.
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_training_loss += loss.item() * labels.size(0)
            total_training_rows += labels.size(0)

        average_training_loss = total_training_loss / total_training_rows
        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, loss_function, device
        )
        scheduler.step(validation_loss)

        training_losses.append(average_training_loss)
        validation_losses.append(validation_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch + 1}: train_loss={average_training_loss:.4f}, "
            f"validation_loss={validation_loss:.4f}, "
            f"validation_accuracy={validation_accuracy:.2%}, lr={current_lr:.5f}"
        )

        # Keep the checkpoint with the best validation accuracy, not simply
        # the weights from the last epoch.
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            epochs_without_improvement = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "hidden_size": 128,
                    "dropout_rate": 0.1,
                    "class_names": list(range(10)),
                    "seed": 42,
                },
                best_checkpoint,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping: validation accuracy did not improve.")
            break

    # Save the curve so students can compare the two lines after training.
    plt.figure(figsize=(7, 4))
    plt.plot(training_losses, label="Training loss")
    plt.plot(validation_losses, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("MNIST MLP learning curve")
    plt.legend()
    plt.tight_layout()
    curve_path = ARTIFACT_DIR / "learning_curve.png"
    plt.savefig(curve_path)
    plt.close()

    # Test rows are opened once, after the validation checkpoint is selected.
    checkpoint = torch.load(best_checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss, test_accuracy = evaluate(model, test_loader, loss_function, device)
    test_baseline = (test_targets == majority_label).float().mean().item()

    print(f"Test majority baseline: {test_baseline:.2%}")
    print(f"Test model accuracy: {test_accuracy:.2%}")
    print(f"Test model loss: {test_loss:.4f}")
    print("Saved checkpoint:", best_checkpoint)
    print("Saved learning curve:", curve_path)

    configuration = {
        "seed": 42,
        "device": str(device),
        "epochs_completed": len(training_losses),
        "best_validation_accuracy": best_validation_accuracy,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "majority_baseline_test_accuracy": test_baseline,
    }
    (ARTIFACT_DIR / "run_config.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )


main()
