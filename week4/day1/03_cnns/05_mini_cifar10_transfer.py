"""
Week 4, Chapter 3 Mini-project: CIFAR-10 Transfer Learning
=========================================================
WHAT IS CIFAR-10?
CIFAR-10 (Canadian Institute For Advanced Research, 10 classes) is a classic
computer-vision dataset of 60,000 tiny 32x32 RGB color photos across 10 everyday
object categories: airplane, automobile, bird, cat, deer, dog, frog, horse,
ship, and truck.
- Because 32x32 photos have 3 color channels (Red, Green, Blue) and real-world
  backgrounds, they are much harder than 28x28 grayscale MNIST digits.
- In class we use a balanced offline classroom subset (120 train/val + 30 test
  images per class = 1,500 images total) so it runs offline in seconds on CPU.
- Pretrained ResNet18 expects 224x224 RGB images, so our transforms resize each
  32x32 CIFAR-10 photo up to 224x224 before feeding it to the network.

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


# A `class` is a blueprint for creating custom objects that bundle data and functions together.
# Writing `(Dataset)` means our class inherits from PyTorch's `Dataset` base class so that
# `DataLoader` knows how to batch, shuffle, and iterate over our images automatically.
class ArrayImageDataset(Dataset):
    """Wrap NumPy RGB image arrays so torchvision PIL transforms work identically offline."""

    # Methods with double underscores (`__name__`, called "dunder" methods) are special hooks
    # that Python and PyTorch call automatically behind the scenes.
    # - `__init__` runs automatically once when you create a new object: ArrayImageDataset(...).
    # - `self` refers to THIS specific object being created so it can store its own data.
    def __init__(self, images: np.ndarray, targets: list[int], transform):
        # Store the inputs on `self` (as attributes) so other methods can access them later.
        self.images = images
        self.targets = targets
        self.transform = transform

    # `__len__` is another Python dunder hook: Python calls it automatically when someone runs
    # `len(dataset)` or when PyTorch's `DataLoader` asks how many total examples exist.
    def __len__(self) -> int:
        return len(self.targets)

    # `__getitem__` is Python's indexing hook: Python calls it automatically when someone runs
    # `dataset[index]` or when `DataLoader` fetches one image+label pair to build a batch.
    def __getitem__(self, index: int):
        # Convert the raw NumPy pixel array into a PIL Image so torchvision transforms work.
        image = Image.fromarray(self.images[index])
        # Apply the image preprocessing transform (resize, tensor conversion, normalization)
        # and return both the transformed image tensor and its integer class label.
        return self.transform(image), self.targets[index]


def load_offline_cifar10():
    """Auto-unzip the committed classroom CIFAR-10 subset (Windows, macOS, Linux safe)."""
    zip_path = DATA_DIR / "cifar10_classroom_subset.zip"
    npz_path = DATA_DIR / "cifar10_subset.npz"
    # Only unzip the first time; skip if the extracted .npz file already exists.
    if not npz_path.exists():
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(DATA_DIR)
    # np.load reads the compressed NumPy bundle (containing 4 arrays: train/test images & labels).
    bundle = np.load(npz_path, allow_pickle=False)
    # .tolist() converts NumPy integer arrays into plain Python lists of ints (0..9).
    return (
        bundle["train_images"],
        bundle["train_labels"].tolist(),
        bundle["test_images"],
        bundle["test_labels"].tolist(),
    )


def choose_balanced_indices(labels, per_class, seed):
    """Choose the exact same number of row indices from every class (0..9)."""
    # Create a dedicated random generator with a fixed seed so every run picks the same rows.
    random_generator = random.Random(seed)
    selected = []
    # Loop over all 10 class IDs (0 = airplane, 1 = automobile, ..., 9 = truck).
    for class_id in range(len(CLASS_NAMES)):
        # List comprehension: find every row position (`index`) whose label matches `class_id`.
        # `enumerate(labels)` yields pairs of (position, label), e.g. (0, 3), (1, 0), (2, 3)...
        class_indices = [
            index for index, label in enumerate(labels) if label == class_id
        ]
        # `random_generator.sample(list, k)` picks `k` unique items at random without repeats.
        # `list.extend(items)` adds each item individually into `selected` (making one flat list).
        # Note: `.append(items)` would put a list inside a list; `.extend()` merges them flat!
        selected.extend(random_generator.sample(class_indices, per_class))
    # Mix the selected indices so classes are not grouped in order (0,0,0..., 1,1,1...).
    random_generator.shuffle(selected)
    return selected


def evaluate(model, loader, device):
    """Run predictions on validation or test data without updating any model weights."""
    # Switch model to evaluation mode: turns OFF dropout and freezes BatchNorm running stats.
    model.eval()
    actual_labels = []
    predicted_labels = []
    # `torch.no_grad()` disables gradient tracking (faster and uses much less memory).
    with torch.no_grad():
        for images, labels in loader:
            # Move images to CPU/GPU and run the forward pass -> raw class scores [batch, 10].
            scores = model(images.to(device))
            # `argmax(dim=1)` picks the column (0..9) with the highest score for each image.
            # `.cpu()` moves the tensor back to CPU so we can convert it to a Python list.
            predictions = scores.argmax(dim=1).cpu()
            # `.extend(list)` appends every item from this batch into our flat result lists.
            actual_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.tolist())
    # `zip(a, b)` pairs up each true label with its matching predicted label.
    # In Python, `True` counts as 1 and `False` counts as 0, so `sum(...)` counts correct rows.
    correct = sum(
        actual == predicted
        for actual, predicted in zip(actual_labels, predicted_labels)
    )
    return actual_labels, predicted_labels, correct / len(actual_labels)


def main():
    """Train a pretrained vision model and inspect class-wise errors."""
    # `argparse` reads optional flags passed in the terminal, e.g. `--per-class 10 --fine-tune`.
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=30)   # Base unit of images per class
    parser.add_argument("--epochs", type=int, default=2)       # Number of passes over training data
    # `action="store_true"` means this flag is False by default, and True when `--fine-tune` is passed.
    parser.add_argument("--fine-tune", action="store_true")
    args = parser.parse_args()

    # Fix random seeds so shuffling and initial head weights are repeatable across runs.
    random.seed(42)
    torch.manual_seed(42)
    # Create the `artifacts/` folder if it does not exist yet (`exist_ok=True` avoids errors if it does).
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    # Use an NVIDIA GPU (`cuda`) if available; otherwise run on CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # Loading ResNet18's pretrained weights also gives us the exact preprocessing (resize + normalize)
    # that ResNet18 was originally trained on (ImageNet mean and standard deviation per RGB channel).
    weights = ResNet18_Weights.DEFAULT
    preprocessing = weights.transforms()
    mean = preprocessing.mean
    standard_deviation = preprocessing.std

    # `transforms.Compose([...])` chains image steps in order (like a factory assembly line).
    # Training images get light random augmentation so the model sees slightly different views
    # each epoch and is less likely to memorize the exact training photos:
    training_transform = transforms.Compose([
        # 1. Scale the tiny 32x32 CIFAR-10 photo up so its shorter side is 256 pixels.
        transforms.Resize(256),
        # 2. Cut out a random slightly zoomed/shifted 224x224 square (ResNet18 expects 224x224).
        #    Cropping from 256 down to 224 gives small position/zoom variety every epoch.
        transforms.RandomResizedCrop(224),
        # 3. Randomly mirror the image left-to-right (50% chance). A flipped car or bird is
        #    still a car or bird, so the label stays valid while doubling visual variety.
        transforms.RandomHorizontalFlip(),
        # 4. Convert the PIL image (height x width x 3, integers 0..255) into a PyTorch float
        #    tensor with shape [3, 224, 224] and pixel values scaled to 0.0..1.0.
        transforms.ToTensor(),
        # 5. Standardize each RGB channel using `(pixel - mean) / std` with ImageNet's mean and
        #    standard deviation so pretrained ResNet18 receives the exact number scale it expects.
        transforms.Normalize(mean, standard_deviation),
    ])
    # Validation and test images use ResNet18's official clean transform (deterministic resize to 256,
    # center crop to 224x224, ToTensor, and Normalize, with NO random flipping or random cropping).
    evaluation_transform = weights.transforms()

    # Load the committed offline CIFAR-10 classroom subset (120 train/val + 30 test per class).
    # Unpack the 4 returned values into 4 separate variables.
    train_imgs, train_lbls, test_imgs, test_lbls = load_offline_cifar10()

    # Wrap the raw arrays in our `ArrayImageDataset` class so transforms run automatically on each image.
    # Notice we wrap `train_imgs` TWICE with different transforms:
    # - `training_dataset` applies random augmentation (used for training rows only).
    # - `evaluation_training_dataset` applies clean transforms (used for validation rows only).
    training_dataset = ArrayImageDataset(train_imgs, train_lbls, training_transform)
    evaluation_training_dataset = ArrayImageDataset(train_imgs, train_lbls, evaluation_transform)
    test_dataset = ArrayImageDataset(test_imgs, test_lbls, evaluation_transform)

    # Pick a balanced pool of row numbers from the training data: `per_class * 4` images per class.
    # Example (default per_class=30): 30 * 4 = 120 images per class (1,200 total across 10 classes).
    # We will split those 4 parts into 3 parts for training (90/class) and 1 part for validation (30/class).
    all_training_indices = choose_balanced_indices(
        training_dataset.targets, args.per_class * 4, seed=42
    )
    train_indices = []
    validation_indices = []
    # Split each class separately (stratified split) so both train and validation stay perfectly balanced.
    for class_id in range(10):
        # Collect only the row indices belonging to this `class_id`.
        class_indices = [
            index for index in all_training_indices
            if training_dataset.targets[index] == class_id
        ]
        # List slicing:
        # - `[: args.per_class * 3]` takes the first 3/4 of this class's rows for training.
        # - `[args.per_class * 3 :]` takes the remaining 1/4 of this class's rows for validation.
        # `.extend(...)` adds every index from the slice directly into the flat list.
        train_indices.extend(class_indices[: args.per_class * 3])
        validation_indices.extend(class_indices[args.per_class * 3 :])

    # Pick a balanced set of held-out test row indices (default: 30 images per class = 300 total).
    test_indices = choose_balanced_indices(
        test_dataset.targets, args.per_class, seed=99
    )

    # `Subset(dataset, indices)` creates a lightweight view containing ONLY the chosen row numbers,
    # without copying image arrays in memory.
    train_subset = Subset(training_dataset, train_indices)
    validation_subset = Subset(evaluation_training_dataset, validation_indices)
    test_subset = Subset(test_dataset, test_indices)

    # `DataLoader` groups individual images into mini-batches (16 for training, 32 for eval).
    # `shuffle=True` randomizes training batch order every epoch; eval loaders stay in fixed order.
    train_loader = DataLoader(train_subset, batch_size=16, shuffle=True)
    validation_loader = DataLoader(validation_subset, batch_size=32)
    test_loader = DataLoader(test_subset, batch_size=32)

    # Because each of the 10 classes has the exact same number of examples, a dumb baseline
    # that always guesses one class gets 1 / 10 = 10% accuracy.
    baseline_accuracy = 1.0 / len(CLASS_NAMES)
    print(f"Balanced majority baseline: {baseline_accuracy:.2%}")

    # Load pretrained ResNet18 (already trained on 1.2M ImageNet photos to detect edges, shapes, textures).
    model = resnet18(weights=weights)
    # "Freeze" every pretrained weight by setting `requires_grad = False` so backpropagation
    # skips them and we don't destroy the pretrained visual features.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Replace the final fully-connected (`fc`) layer (originally 1,000 ImageNet classes)
    # with a brand-new linear layer for our 10 CIFAR-10 classes.
    # New layers have `requires_grad = True` by default, so this head WILL be trained.
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

    # Optional `--fine-tune` mode also unfreezes ResNet18's last convolutional block (`layer4`)
    # so high-level visual features can adapt slightly to CIFAR-10.
    if args.fine_tune:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

    # Move the model onto CPU or GPU (`device`).
    model = model.to(device)
    # Collect ONLY the unfrozen parameters (`requires_grad == True`) to pass to the optimizer.
    trainable_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad
    ]
    # AdamW is our optimizer: it uses gradients to update only `trainable_parameters`.
    optimizer = torch.optim.AdamW(trainable_parameters, lr=0.0005)
    # CrossEntropyLoss compares raw class scores (logits) against true integer labels (0..9).
    loss_function = nn.CrossEntropyLoss()

    best_validation_accuracy = 0.0
    best_checkpoint = ARTIFACTS / "resnet18_cifar10_best.pt"
    training_losses = []
    validation_accuracies = []

    for epoch in range(args.epochs):
        model.train()
        # Keep the frozen backbone in evaluation mode so its batch-normalization
        # running statistics do not drift when only the classifier head is trained.
        if not args.fine_tune:
            model.eval()
            model.fc.train()

        total_loss = 0.0
        total_rows = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()               # 1. Clear old gradients from the previous batch
            scores = model(images)              # 2. Forward pass: images -> 10 raw class scores
            loss = loss_function(scores, labels)  # 3. Compute cross-entropy loss for this batch
            loss.backward()                     # 4. Backpropagation: compute gradients for trainable weights
            optimizer.step()                    # 5. AdamW updates weights to reduce the loss
            # Multiply batch mean loss by batch size so every image is weighted equally.
            total_loss += loss.item() * labels.size(0)
            total_rows += labels.size(0)

        # Measure accuracy on the untouched validation split after each epoch.
        # Underscores (`_, _`) ignore the first two returned lists (actual/predicted labels) for now.
        _, _, validation_accuracy = evaluate(model, validation_loader, device)
        average_loss = total_loss / total_rows
        training_losses.append(average_loss)
        validation_accuracies.append(validation_accuracy)
        print(
            f"epoch {epoch + 1}: train_loss={average_loss:.4f}, "
            f"validation_accuracy={validation_accuracy:.2%}"
        )

        # Save a checkpoint ONLY when validation accuracy reaches a new high.
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save(
                {
                    "state_dict": model.state_dict(),  # Dictionary of all learned weight tensors
                    "class_names": CLASS_NAMES,
                    "fine_tune": args.fine_tune,
                    "per_class_training_examples": args.per_class * 3,
                    "weights_name": "ResNet18_Weights.DEFAULT",
                    "mean": mean,
                    "std": standard_deviation,
                },
                best_checkpoint,
            )

    # Plot training loss (left y-axis) and validation accuracy (right y-axis via `twinx()`)
    # on one chart so students can inspect both curves together.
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

    # Open the reserved test set ONCE at the very end using the best validation checkpoint.
    checkpoint = torch.load(best_checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    actual, predicted, test_accuracy = evaluate(model, test_loader, device)

    print(f"Test accuracy: {test_accuracy:.2%}")
    print("\nClass-wise evaluation:")
    # Print precision, recall, and F1 score for each of the 10 classes individually.
    print(classification_report(
        actual, predicted, labels=list(range(10)),
        target_names=CLASS_NAMES, zero_division=0
    ))

    # Build and save a 10x10 confusion matrix showing which classes get confused with each other.
    matrix = confusion_matrix(actual, predicted, labels=list(range(10)))
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    display.plot(xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "confusion_matrix.png")
    plt.close()

    # Save row-by-row test predictions to CSV so students can inspect individual mistakes.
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
