"""
Week 4, Chapter 2 Mini-project: Controlled MNIST Experiments
============================================================
PROBLEM STATEMENT:
On a small 10,000-image training set, a plain neural network quickly memorizes
training examples while validation loss stalls. We need controlled, single-change
experiments to measure whether dropout or weight decay genuinely improves
generalization.

WHAT WE ARE TRYING TO ACHIEVE:
- Compare baseline, dropout_only, and weight_decay_only on the exact same
  training and validation rows with the same random seed.
- Track train/val curves, apply LR scheduling and early stopping, and save the
  winning validation checkpoint without touching the reserved test set.

Run from the repository root (with week4/.venv active):
  python week4/day1/02_training_and_generalization/07_mini_experiment.py
"""
from pathlib import Path
import csv
import random
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"


# Inheriting from `nn.Module` lets PyTorch automatically track every layer's learned weights
# when we pass `model.parameters()` to an optimizer or call `model.state_dict()`.
class ExperimentMLP(nn.Module):
    """A small classifier with optional dropout between hidden layers."""

    # `__init__` is Python's constructor ("dunder" method with `__` on both sides).
    # It runs once when we call `ExperimentMLP(dropout_rate)`. `self` is this model object.
    def __init__(self, dropout_rate: float):
        # Always call `super().__init__()` first so PyTorch initializes the parent `nn.Module`.
        super().__init__()
        # Flatten turns each [1, 28, 28] grayscale image into a 784-number row.
        self.flatten = nn.Flatten()
        # Sequential runs each layer in order: Linear -> ReLU -> Dropout -> Linear.
        self.layers = nn.Sequential(
            nn.Linear(784, 128),        # 784 pixels in -> 128 hidden features out
            nn.ReLU(),                  # Zero out negative numbers so the model can learn curves
            nn.Dropout(dropout_rate),   # Randomly mute neurons during training to reduce overfitting
            nn.Linear(128, 10),         # 128 hidden features -> 10 raw digit scores (logits)
        )

    # PyTorch calls `forward()` automatically when we run `model(images)`.
    def forward(self, images):
        """Return ten class scores for each image."""
        return self.layers(self.flatten(images))


def evaluate(model, loader, loss_function, device):
    """Measure loss and accuracy without changing the model."""
    # eval() turns off dropout so every neuron contributes during validation.
    model.eval()
    loss_total = 0.0
    correct = 0
    row_count = 0
    # no_grad() skips gradient tracking: faster and uses less memory at validation time.
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            # Forward pass: images [B, 1, 28, 28] -> raw class scores [B, 10].
            scores = model(images)
            loss = loss_function(scores, labels)
            # Multiply batch average loss by batch size so every row is weighted equally.
            loss_total += loss.item() * labels.size(0)
            # argmax(1) picks the digit index (0..9) with the highest score for each image.
            correct += (scores.argmax(1) == labels).sum().item()
            row_count += labels.size(0)
    return loss_total / row_count, correct / row_count


def train_one_configuration(name, dropout_rate, weight_decay,
                            train_loader, validation_loader, device):
    """Train one configuration and keep its best validation checkpoint."""
    # Reset the random seed before every run so all configurations start from identical weights.
    torch.manual_seed(42)
    model = ExperimentMLP(dropout_rate).to(device)
    # CrossEntropyLoss compares raw scores (logits) against true integer class labels (0..9).
    loss_function = nn.CrossEntropyLoss()
    # AdamW updates weights using gradients and gently shrinks large weights via weight_decay.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=weight_decay
    )
    # ReduceLROnPlateau halves the learning rate if validation loss stops falling.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    training_history = []
    training_accuracy_history = []
    validation_history = []
    best_accuracy = 0.0
    best_state = None
    patience_count = 0

    for epoch in range(4):
        # train() re-enables dropout for the training pass.
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_rows = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            # 1. Clear old gradients from the previous batch (PyTorch accumulates by default).
            optimizer.zero_grad()
            # 2. Forward pass: compute predicted scores for this batch.
            scores = model(images)
            # 3. Compute how wrong the predictions are.
            loss = loss_function(scores, labels)
            total_correct += (scores.argmax(dim=1) == labels).sum().item()
            # 4. Backward pass: compute gradients for every weight and bias.
            loss.backward()
            # 5. Optimizer step: nudge weights in the direction that lowers loss.
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_rows += labels.size(0)

        train_loss = total_loss / total_rows
        train_accuracy = total_correct / total_rows
        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, loss_function, device
        )
        # Tell the learning-rate scheduler the latest validation loss.
        scheduler.step(validation_loss)
        training_history.append(train_loss)
        training_accuracy_history.append(train_accuracy)
        validation_history.append(validation_loss)
        print(
            f"{name} epoch {epoch + 1}: "
            f"train_loss={train_loss:.4f}, train_accuracy={train_accuracy:.2%}, "
            f"validation_loss={validation_loss:.4f}, "
            f"validation_accuracy={validation_accuracy:.2%}"
        )

        # Save a CPU copy of the weights whenever validation accuracy reaches a new high.
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience_count = 0
        else:
            patience_count += 1

        # Early stopping: stop training if validation accuracy did not improve for 2 epochs.
        if patience_count >= 2:
            print(name, "early stopping")
            break

    return {
        "name": name,
        "dropout": dropout_rate,
        "weight_decay": weight_decay,
        "best_validation_accuracy": best_accuracy,
        "training_history": training_history,
        "training_accuracy_history": training_accuracy_history,
        "validation_history": validation_history,
        "best_state": best_state,
    }


def main() -> None:
    """Run a baseline and two controlled regularization experiments."""
    random.seed(42)
    torch.manual_seed(42)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # Auto-unzip the committed classroom MNIST subset (works offline on Windows, macOS, and Linux).
    data_dir = HERE / "data"
    zip_path = data_dir / "mnist_classroom_subset.zip"
    npz_path = data_dir / "mnist_subset.npz"
    if not npz_path.exists():
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(data_dir)

    # Load 12,000 digit images scaled to float32 [0.0, 1.0] and use the exact same 10k/2k split.
    bundle = np.load(npz_path, allow_pickle=False)
    all_images = torch.from_numpy(bundle["train_images"]).unsqueeze(1).float() / 255.0
    all_targets = torch.from_numpy(bundle["train_labels"]).long()
    small_dataset = TensorDataset(all_images, all_targets)
    train_data, validation_data = random_split(
        small_dataset, [10_000, 2_000],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=256)

    # Compute the majority-class baseline from training labels only.
    training_labels = all_targets[train_data.indices]
    validation_labels = all_targets[validation_data.indices]
    majority_label = int(torch.bincount(training_labels).argmax())
    majority_baseline_accuracy = (
        validation_labels == majority_label
    ).float().mean().item()
    print(f"Validation majority baseline: {majority_baseline_accuracy:.2%}")

    configurations = [
        ("baseline", 0.0, 0.0),
        ("dropout_only", 0.2, 0.0),
        ("weight_decay_only", 0.0, 0.0001),
    ]
    results = []
    for name, dropout_rate, weight_decay in configurations:
        result = train_one_configuration(
            name, dropout_rate, weight_decay,
            train_loader, validation_loader, device
        )
        results.append(result)

    table_path = ARTIFACTS / "experiment_results.csv"
    with table_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["name", "dropout", "weight_decay", "best_validation_accuracy", "majority_baseline_accuracy"]
        )
        writer.writeheader()
        for result in results:
            writer.writerow({
                "name": result["name"],
                "dropout": result["dropout"],
                "weight_decay": result["weight_decay"],
                "best_validation_accuracy": result["best_validation_accuracy"],
                "majority_baseline_accuracy": majority_baseline_accuracy,
            })

    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    for axis, result in zip(axes, results):
        axis.plot(result["training_history"], label="Training")
        axis.plot(result["validation_history"], label="Validation")
        axis.set_title(result["name"])
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.legend()
    figure.tight_layout()
    figure.savefig(ARTIFACTS / "experiment_curves.png")
    plt.close(figure)

    # Choose a configuration by validation accuracy, not by test results.
    best_result = max(results, key=lambda item: item["best_validation_accuracy"])
    torch.save(
        {
            "state_dict": best_result["best_state"],
            "configuration": {
                "name": best_result["name"],
                "dropout": best_result["dropout"],
                "weight_decay": best_result["weight_decay"],
            },
        },
        ARTIFACTS / "best_experiment.pt",
    )
    for result in results:
        print(
            result["name"],
            f"best validation accuracy={result['best_validation_accuracy']:.2%}"
        )
    print("Selected checkpoint:", best_result["name"])
    print("Saved results:", table_path)
    print("Saved curves:", ARTIFACTS / "experiment_curves.png")


main()
