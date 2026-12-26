"""
Week 4, Day 1, Chapter 1 Web App: Handwritten Digit Classifier Studio
=====================================================================
Run from the repository root (with week4/.venv active):
  python week4/day1/01_neural_networks/05_mini_digit_classifier.py
  streamlit run week4/day1/01_neural_networks/web/app.py

WHAT THIS APP SHOWS:
- Loads the trained PyTorch MLP checkpoint (`artifacts/mnist_mlp_best.pt`) saved by
  Chapter 1's mini-project (works completely offline using the committed MNIST subset).
- Lets you pick a test digit image (or upload your own grayscale digit image).
- Runs a live forward pass (`model(image_tensor)`) and displays:
    1. The 28x28 grayscale input image.
    2. All 10 raw class scores (logits) produced by the output layer.
    3. All 10 softmax probabilities (summing to 1.0) and the predicted digit.
"""

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import torch
from torch import nn

# Locate the Chapter 1 folder relative to this script so paths work from any OS.
CHAPTER_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = CHAPTER_DIR / "data"
CHECKPOINT_PATH = CHAPTER_DIR / "artifacts" / "mnist_mlp_best.pt"


# A `class` is a blueprint for our neural network. Inheriting from `nn.Module` lets
# PyTorch track every layer's weights and load saved values via `load_state_dict()`.
class DigitMLP(nn.Module):
    """Same MLP architecture used during training in 05_mini_digit_classifier.py."""

    # `__init__` (double-underscore "dunder" method) runs once when we create `DigitMLP(...)`.
    # `self` refers to THIS model instance so it can store its own layers.
    def __init__(self, hidden_size: int = 128, dropout_rate: float = 0.1):
        # Always call `super().__init__()` first to initialize PyTorch's parent `nn.Module`.
        super().__init__()
        self.flatten = nn.Flatten()                     # [1, 28, 28] grid -> 784 numbers
        self.hidden = nn.Linear(28 * 28, hidden_size)   # 784 pixels -> hidden_size features
        self.activation = nn.ReLU()                     # Zero out negative numbers
        self.dropout = nn.Dropout(dropout_rate)         # Turned OFF automatically in eval() mode
        self.output = nn.Linear(hidden_size, 10)        # hidden_size -> 10 raw scores (logits)

    # PyTorch calls `forward()` automatically whenever we run `model(images)`.
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass: turn a batch of digit images into 10 raw class scores."""
        values = self.flatten(images)
        values = self.hidden(values)
        values = self.activation(values)
        values = self.dropout(values)
        return self.output(values)


@st.cache_data
def load_test_digits() -> tuple[np.ndarray, np.ndarray]:
    """Load the committed offline MNIST test images and labels."""
    zip_path = DATA_DIR / "mnist_classroom_subset.zip"
    npz_path = DATA_DIR / "mnist_subset.npz"
    if not npz_path.exists():
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(DATA_DIR)
    bundle = np.load(npz_path, allow_pickle=False)
    return bundle["test_images"], bundle["test_labels"]


@st.cache_resource
def load_trained_model(checkpoint_path: Path) -> DigitMLP:
    """Recreate the DigitMLP architecture and restore its saved training weights."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = DigitMLP(
        hidden_size=int(checkpoint.get("hidden_size", 128)),
        dropout_rate=float(checkpoint.get("dropout_rate", 0.1)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    # Switch to evaluation mode so Dropout is disabled and predictions stay deterministic.
    model.eval()
    return model


def predict_digit(model: DigitMLP, image_28x28: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Run one forward pass and return (predicted_digit, raw_logits, softmax_probabilities)."""
    # Scale uint8 pixels (0..255) to float32 (0.0..1.0) and add batch + channel dims -> [1, 1, 28, 28].
    tensor = torch.from_numpy(image_28x28).unsqueeze(0).unsqueeze(0).float() / 255.0

    # inference_mode() skips gradient tracking because we are predicting, not training.
    with torch.inference_mode():
        logits = model(tensor)                        # Raw scores, shape [1, 10]
        probabilities = torch.softmax(logits, dim=1)  # Probabilities summing to 1.0, shape [1, 10]

    predicted_digit = int(logits.argmax(dim=1).item())
    return predicted_digit, logits[0].numpy(), probabilities[0].numpy()


def main() -> None:
    """Render the interactive Handwritten Digit Classifier Studio."""
    st.set_page_config(page_title="Digit Classifier Studio (MLP)", layout="wide")
    st.title("Handwritten Digit Classifier Studio (PyTorch MLP)")
    st.caption(
        "Inspect a 28x28 digit tensor, run a live forward pass, and compare raw logits vs softmax probabilities."
    )

    if not CHECKPOINT_PATH.exists():
        st.warning("No trained checkpoint found yet.")
        st.code("python week4/day1/01_neural_networks/05_mini_digit_classifier.py", language="bash")
        st.info("Run the command above once from the repo root to train the MLP, then refresh this page.")
        st.stop()

    model = load_trained_model(CHECKPOINT_PATH)
    test_images, test_labels = load_test_digits()

    source = st.radio(
        "Choose input image source",
        ["Sample from held-out MNIST test set", "Upload a PNG/JPEG digit image"],
        horizontal=True,
    )

    true_label = None
    if source == "Sample from held-out MNIST test set":
        sample_index = st.slider("Pick a test image index", 0, len(test_images) - 1, 0)
        image_28x28 = test_images[sample_index]
        true_label = int(test_labels[sample_index])
    else:
        uploaded = st.file_uploader("Upload a handwritten digit image", type=["png", "jpg", "jpeg"])
        if uploaded is None:
            st.info("Upload a digit image above (dark digit on light background or vice versa).")
            st.stop()
        invert_colors = st.checkbox("Invert colors (use if your image is dark ink on white paper)", value=True)
        pil_image = Image.open(uploaded).convert("L").resize((28, 28))
        if invert_colors:
            pil_image = ImageOps.invert(pil_image)
        image_28x28 = np.array(pil_image, dtype=np.uint8)

    predicted_digit, logits, probabilities = predict_digit(model, image_28x28)
    confidence = float(probabilities[predicted_digit])

    left_col, right_col = st.columns([1, 2])
    with left_col:
        st.subheader("Input Tensor [1, 1, 28, 28]")
        st.image(image_28x28, width=220, caption="28x28 grayscale pixel grid")
        st.metric("Predicted Digit", str(predicted_digit), f"{confidence:.1%} confidence")
        if true_label is not None:
            status = "Correct" if predicted_digit == true_label else "Mistake"
            st.write(f"**True label:** `{true_label}` ({status})")

    with right_col:
        st.subheader("Output Layer: Raw Logits vs Softmax Probabilities")
        score_table = pd.DataFrame({
            "Digit": [str(digit) for digit in range(10)],
            "Raw Logit": np.round(logits, 3),
            "Probability": np.round(probabilities, 4),
        })
        st.bar_chart(score_table.set_index("Digit")["Probability"])
        st.dataframe(score_table, use_container_width=True, hide_index=True)


main()
