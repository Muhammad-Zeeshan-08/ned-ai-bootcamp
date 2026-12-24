"""
Week 4, Chapter 3 Mini-project: CIFAR-10 Transfer Learning
=========================================================
PROBLEM STATEMENT:
A logistics warehouse wants to classify photos into 10 object categories
(CIFAR-10) using a small labeled subset and a CPU laptop, where training a
deep CNN from scratch would overfit and take hours.

WHAT WE ARE TRYING TO ACHIEVE:
- Freeze a pretrained ResNet18 backbone and train a new 10-class linear head
  (with optional --fine-tune to unfreeze layer4).
- Compare against a majority-class baseline, inspect class-wise metrics and a
  confusion matrix, and save the best validation checkpoint for Class 5.

Run from the repository root (with week4/.venv active):
  python week4/day1/03_cnns/05_mini_cifar10_transfer.py
  python week4/day1/03_cnns/05_mini_cifar10_transfer.py --fine-tune
"""

from pathlib import Path
import argparse
import csv
import random
import zipfile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
ARTIFACTS = HERE / "artifacts"
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


class ArrayImageDataset(Dataset):
    """Wrap NumPy RGB image arrays so torchvision PIL transforms work identically offline."""

    def __init__(self, images: np.ndarray, targets: list[int], transform):
        self.images = images
        self.targets = targets
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])
        return self.transform(image), self.targets[index]


def load_offline_cifar10():
    """Auto-unzip the committed classroom CIFAR-10 subset (Windows, macOS, Linux safe)."""
    zip_path = DATA_DIR / "cifar10_classroom_subset.zip"
    npz_path = DATA_DIR / "cifar10_subset.npz"
    if not npz_path.exists():
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(DATA_DIR)
    bundle = np.load(npz_path, allow_pickle=False)
    return (
        bundle["train_images"],
        bundle["train_labels"].tolist(),
        bundle["test_images"],
        bundle["test_labels"].tolist(),
    )


def choose_balanced_indices(labels, per_class, seed):
    """Choose the same number of examples from every class."""
    random_generator = random.Random(seed)
    selected = []
    for class_id in range(len(CLASS_NAMES)):
        class_indices = [
            index for index, label in enumerate(labels) if label == class_id
        ]
        selected.extend(random_generator.sample(class_indices, per_class))
    random_generator.shuffle(selected)
    return selected


def evaluate(model, loader, device):
    """Return labels and predictions without changing the model."""
    model.eval()
    actual_labels = []
    predicted_labels = []
    with torch.no_grad():
        for images, labels in loader:
            scores = model(images.to(device))
            predictions = scores.argmax(dim=1).cpu()
            actual_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.tolist())
    correct = sum(
        actual == predicted
        for actual, predicted in zip(actual_labels, predicted_labels)
    )
    return actual_labels, predicted_labels, correct / len(actual_labels)


def main():
    """Train a pretrained vision model and inspect class-wise errors."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--fine-tune", action="store_true")
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # Loading weights also gives us the correct normalization transform.
    weights = ResNet18_Weights.DEFAULT
    preprocessing = weights.transforms()
    mean = preprocessing.mean
    standard_deviation = preprocessing.std
    training_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, standard_deviation),
    ])
    evaluation_transform = weights.transforms()

    # Load the committed offline CIFAR-10 classroom subset (120 train/val + 30 test per class).
    train_imgs, train_lbls, test_imgs, test_lbls = load_offline_cifar10()
    training_dataset = ArrayImageDataset(train_imgs, train_lbls, training_transform)
    evaluation_training_dataset = ArrayImageDataset(train_imgs, train_lbls, evaluation_transform)
    test_dataset = ArrayImageDataset(test_imgs, test_lbls, evaluation_transform)

    all_training_indices = choose_balanced_indices(
        training_dataset.targets, args.per_class * 4, seed=42
    )
    train_indices = []
    validation_indices = []
    for class_id in range(10):
        class_indices = [
            index for index in all_training_indices
            if training_dataset.targets[index] == class_id
        ]
        train_indices.extend(class_indices[: args.per_class * 3])
        validation_indices.extend(class_indices[args.per_class * 3 :])

    test_indices = choose_balanced_indices(
        test_dataset.targets, args.per_class, seed=99
    )
    train_subset = Subset(training_dataset, train_indices)
    validation_subset = Subset(evaluation_training_dataset, validation_indices)
    test_subset = Subset(test_dataset, test_indices)

    train_loader = DataLoader(train_subset, batch_size=16, shuffle=True)
    validation_loader = DataLoader(validation_subset, batch_size=32)
    test_loader = DataLoader(test_subset, batch_size=32)

    # Because each class has the same number of examples, the baseline has
    # no advantage from class imbalance. It always predicts class zero.
    baseline_accuracy = 1.0 / len(CLASS_NAMES)
    print(f"Balanced majority baseline: {baseline_accuracy:.2%}")

    # The pretrained weights already contain useful visual features.
    model = resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Replace the old 1000-class output layer with one for CIFAR-10.
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

    # Optional fine-tuning updates the last convolutional block as well.
    if args.fine_tune:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

    model = model.to(device)
    trainable_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=0.0005)
    loss_function = nn.CrossEntropyLoss()

    best_validation_accuracy = 0.0
    best_checkpoint = ARTIFACTS / "resnet18_cifar10_best.pt"
    training_losses = []
    validation_accuracies = []

    for epoch in range(args.epochs):
        model.train()
        # Keep the frozen backbone in evaluation mode so its batch-normalization
        # running statistics do not drift when only the classifier is trained.
        if not args.fine_tune:
            model.eval()
            model.fc.train()

        total_loss = 0.0
        total_rows = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            scores = model(images)
            loss = loss_function(scores, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_rows += labels.size(0)

        _, _, validation_accuracy = evaluate(model, validation_loader, device)
        average_loss = total_loss / total_rows
        training_losses.append(average_loss)
        validation_accuracies.append(validation_accuracy)
        print(
            f"epoch {epoch + 1}: train_loss={average_loss:.4f}, "
            f"validation_accuracy={validation_accuracy:.2%}"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "fine_tune": args.fine_tune,
                    "per_class_training_examples": args.per_class * 3,
                    "weights_name": "ResNet18_Weights.DEFAULT",
                    "mean": mean,
                    "std": standard_deviation,
                },
                best_checkpoint,
            )

    # Plot the training loss and validation accuracy so the two measures
    # can be inspected together after the run.
    figure, loss_axis = plt.subplots(figsize=(7, 4))
    loss_axis.plot(training_losses, label="Training loss")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Training loss")
    accuracy_axis = loss_axis.twinx()
    accuracy_axis.plot(validation_accuracies, label="Validation accuracy")
    accuracy_axis.set_ylabel("Validation accuracy")
    figure.tight_layout()
    figure.savefig(ARTIFACTS / "learning_curve.png")
    plt.close(figure)

    # Restore the best validation checkpoint before opening the test subset.
    checkpoint = torch.load(best_checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    actual, predicted, test_accuracy = evaluate(model, test_loader, device)

    print(f"Test accuracy: {test_accuracy:.2%}")
    print("\nClass-wise evaluation:")
    print(classification_report(
        actual, predicted, labels=list(range(10)),
        target_names=CLASS_NAMES, zero_division=0
    ))

    matrix = confusion_matrix(actual, predicted, labels=list(range(10)))
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    display.plot(xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "confusion_matrix.png")
    plt.close()

    predictions_path = ARTIFACTS / "test_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["actual_label", "predicted_label", "correct"])
        for actual_label, predicted_label in zip(actual, predicted):
            writer.writerow([
                CLASS_NAMES[actual_label],
                CLASS_NAMES[predicted_label],
                actual_label == predicted_label,
            ])

    print("Saved checkpoint:", best_checkpoint)
    print("Saved curve:", ARTIFACTS / "learning_curve.png")
    print("Saved confusion matrix:", ARTIFACTS / "confusion_matrix.png")
    print("Saved predictions:", predictions_path)


main()
