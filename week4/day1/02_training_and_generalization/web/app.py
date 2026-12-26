"""
Week 4, Day 1, Chapter 2 Web App: Training, Optimizer & Regularization Lab
==========================================================================
Run from the repository root (with week4/.venv active):
  streamlit run week4/day1/02_training_and_generalization/web/app.py

WHAT THIS APP SHOWS:
- Lets students run fast, controlled experiments on the exact same train/validation split
  (2,000 train / 500 validation images from the offline MNIST subset, ~2 seconds on CPU).
- Change ONE setting at a time:
    * Optimizer: SGD vs Adam vs AdamW
    * Learning rate (step size)
    * Dropout rate (regularization)
    * Weight decay (penalty on large weights)
- Plots Training Loss vs Validation Loss live and logs every run into a comparison table.
"""

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

CHAPTER_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = CHAPTER_DIR / "data"


# Inheriting from `nn.Module` lets PyTorch track all weights, run backpropagation,
# and switch layers like Dropout between `train()` and `eval()` modes automatically.
class LabMLP(nn.Module):
    """A small neural network whose dropout rate can be changed per experiment."""

    # `__init__` (double-underscore "dunder" method) runs once when creating `LabMLP(...)`.
    # `self` refers to THIS model instance storing its own layers.
    def __init__(self, hidden_size: int, dropout_rate: float):
        super().__init__()  # Required: initialize PyTorch's parent nn.Module machinery first
        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(
            nn.Linear(28 * 28, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 10),
        )

    # PyTorch calls `forward()` automatically whenever you run `model(images)`.
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass: turn a batch of images into 10 raw digit scores (logits)."""
        return self.layers(self.flatten(images))


@st.cache_data
def load_split_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load a fast, fixed 2,000-train / 500-validation split from the offline MNIST subset."""
    zip_path = DATA_DIR / "mnist_classroom_subset.zip"
    npz_path = DATA_DIR / "mnist_subset.npz"
    if not npz_path.exists():
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(DATA_DIR)

    bundle = np.load(npz_path, allow_pickle=False)
    # Use the first 2,500 images so interactive classroom runs finish in a couple of seconds on CPU.
    images = torch.from_numpy(bundle["train_images"][:2500]).unsqueeze(1).float() / 255.0
    labels = torch.from_numpy(bundle["train_labels"][:2500]).long()

    dataset = TensorDataset(images, labels)
    train_subset, val_subset = random_split(
        dataset, [2000, 500], generator=torch.Generator().manual_seed(42)
    )
    train_x = images[train_subset.indices]
    train_y = labels[train_subset.indices]
    val_x = images[val_subset.indices]
    val_y = labels[val_subset.indices]
    return train_x, train_y, val_x, val_y


def build_optimizer(name: str, parameters, learning_rate: float, weight_decay: float):
    """Create the chosen PyTorch optimizer (SGD, Adam, or AdamW)."""
    if name == "SGD":
        return torch.optim.SGD(parameters, lr=learning_rate, weight_decay=weight_decay)
    if name == "Adam":
        return torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)


def run_experiment(
    optimizer_name: str,
    learning_rate: float,
    hidden_size: int,
    dropout_rate: float,
    weight_decay: float,
    epochs: int,
) -> tuple[pd.DataFrame, float]:
    """Train one configuration from the exact same seed and return per-epoch curves."""
    # Reset seed before every run so all experiments start from identical initial weights.
    torch.manual_seed(42)
    train_x, train_y, val_x, val_y = load_split_tensors()
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=128, shuffle=True)

    model = LabMLP(hidden_size=hidden_size, dropout_rate=dropout_rate)
    loss_function = nn.CrossEntropyLoss()
    optimizer = build_optimizer(optimizer_name, model.parameters(), learning_rate, weight_decay)

    history_rows = []
    best_val_accuracy = 0.0

    for epoch in range(1, epochs + 1):
        # 1. Training pass (Dropout ON, gradients ON).
        model.train()
        total_loss = 0.0
        total_rows = 0
        for batch_images, batch_labels in train_loader:
            scores = model(batch_images)                    # Forward pass
            loss = loss_function(scores, batch_labels)      # Measure cross-entropy error
            optimizer.zero_grad()                           # Clear old gradients
            loss.backward()                                 # Backpropagate error through every layer
            optimizer.step()                                # Update weights with chosen optimizer
            total_loss += loss.item() * batch_labels.size(0)
            total_rows += batch_labels.size(0)

        train_loss = total_loss / total_rows

        # 2. Validation pass (Dropout OFF, gradients OFF).
        model.eval()
        with torch.inference_mode():
            val_scores = model(val_x)
            val_loss = float(loss_function(val_scores, val_y).item())
            val_accuracy = float((val_scores.argmax(dim=1) == val_y).float().mean().item())

        best_val_accuracy = max(best_val_accuracy, val_accuracy)
        history_rows.append({
            "Epoch": epoch,
            "Train Loss": round(train_loss, 4),
            "Validation Loss": round(val_loss, 4),
            "Validation Accuracy": round(val_accuracy, 4),
        })

    return pd.DataFrame(history_rows), best_val_accuracy


def main() -> None:
    """Render the interactive Training & Regularization Lab."""
    st.set_page_config(page_title="Training & Optimizer Lab", layout="wide")
    st.title("Training, Optimizer & Regularization Lab")
    st.caption(
        "Change ONE setting at a time (SGD vs Adam vs AdamW, learning rate, dropout, weight decay) "
        "on the exact same 2,000-train / 500-validation split."
    )

    # Keep a session log of runs so students can compare experiments side by side.
    if "experiment_log" not in st.session_state:
        st.session_state["experiment_log"] = []

    with st.sidebar:
        st.header("Experiment Settings")
        optimizer_name = st.selectbox("Optimizer", ["AdamW", "Adam", "SGD"])
        learning_rate = st.select_slider(
            "Learning rate", options=[0.0005, 0.001, 0.005, 0.01, 0.05], value=0.001
        )
        hidden_size = st.select_slider("Hidden layer neurons", options=[32, 64, 128, 256], value=128)
        dropout_rate = st.slider("Dropout rate", 0.0, 0.5, 0.0, step=0.05)
        weight_decay = st.select_slider(
            "Weight decay", options=[0.0, 0.0001, 0.001, 0.01], value=0.0
        )
        epochs = st.slider("Epochs", 3, 12, 6)
        run_clicked = st.button("Run controlled experiment", type="primary", use_container_width=True)
        if st.button("Clear experiment log", use_container_width=True):
            st.session_state["experiment_log"] = []

    if run_clicked:
        with st.spinner(f"Training with {optimizer_name} for {epochs} epochs..."):
            curve_df, best_val_accuracy = run_experiment(
                optimizer_name, learning_rate, hidden_size, dropout_rate, weight_decay, epochs
            )
        st.session_state["last_curve"] = curve_df
        st.session_state["experiment_log"].append({
            "Run": len(st.session_state["experiment_log"]) + 1,
            "Optimizer": optimizer_name,
            "LR": learning_rate,
            "Hidden": hidden_size,
            "Dropout": dropout_rate,
            "Weight Decay": weight_decay,
            "Epochs": epochs,
            "Final Train Loss": curve_df["Train Loss"].iloc[-1],
            "Final Val Loss": curve_df["Validation Loss"].iloc[-1],
            "Best Val Acc": f"{best_val_accuracy:.2%}",
        })

    if "last_curve" in st.session_state:
        curve_df = st.session_state["last_curve"]
        st.subheader("Latest Run: Training Loss vs Validation Loss")
        st.line_chart(curve_df.set_index("Epoch")[["Train Loss", "Validation Loss"]])
        st.dataframe(curve_df, use_container_width=True, hide_index=True)
    else:
        st.info("Pick your settings in the sidebar and click **Run controlled experiment** to start.")

    if st.session_state["experiment_log"]:
        st.subheader("Experiment Comparison Table")
        st.dataframe(
            pd.DataFrame(st.session_state["experiment_log"]),
            use_container_width=True,
            hide_index=True,
        )


main()
