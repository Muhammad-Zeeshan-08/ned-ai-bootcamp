"""
Class 5 · Instructor reference solution
========================================
Run from the repository root after training the Chapter 3 transfer-learning model:

    streamlit run instructor-solutions/week4/ai_prediction_studio_reference/app.py

This complete reference loads the saved CNN checkpoint, validates an uploaded
image, applies the matching pretrained-weight transforms and displays predictions.
"""
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torchvision.models import ResNet18_Weights, resnet18
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT_PATH = (
    ROOT / "week4/chapter-03-cnns/mini-project/artifacts/resnet18_cifar10_best.pt"
)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_model_bundle():
    """Load the saved ten-class ResNet once and cache it for app reruns."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}. "
            "Run the Chapter 3 training script first."
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(DEVICE)
    model.eval()

    # These transforms match the ResNet18 weights used as the starting point.
    image_transform = ResNet18_Weights.DEFAULT.transforms()
    class_names = checkpoint["class_names"]
    return model, image_transform, class_names


def predict(image, model, image_transform, class_names):
    """Return the three most likely CIFAR-10 classes and their probabilities."""
    image = image.convert("RGB")
    batch = image_transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        scores = model(batch)
        probabilities = torch.softmax(scores, dim=1)
        values, indices = probabilities.topk(3, dim=1)

    return [
        {"class": class_names[int(index)], "probability": float(value)}
        for value, index in zip(values[0].cpu(), indices[0].cpu())
    ]


st.set_page_config(page_title="Deep Learning Prediction Demo", page_icon="🧠")
st.title("Deep Learning Prediction Demo")
st.caption("Instructor reference · ResNet18 transfer learning on a small CIFAR-10 subset")
st.write(
    "Upload an image to see the three most likely classes predicted by the trained model."
)
st.info(
    "The model was trained on CIFAR-10. It always chooses among ten labels, "
    "so unrelated photographs may receive misleading predictions."
)

uploaded = st.file_uploader("Choose a PNG or JPEG image", type=["png", "jpg", "jpeg"])
if uploaded is None:
    st.caption("Choose an image above to run inference.")
else:
    try:
        with Image.open(uploaded) as opened:
            opened.verify()
        uploaded.seek(0)
        image = Image.open(uploaded).convert("RGB")

        if image.width > 2048 or image.height > 2048:
            st.error("Please upload an image no larger than 2048 × 2048 pixels.")
            st.stop()

        st.image(image, caption=f"{image.width} × {image.height}", width=320)
        try:
            model, image_transform, class_names = load_model_bundle()
            results = predict(image, model, image_transform, class_names)
            st.subheader("Prediction")
            st.metric("Most likely class", results[0]["class"],
                      f"{results[0]['probability']:.1%} probability")
            st.dataframe(results, hide_index=True, use_container_width=True)
        except FileNotFoundError as error:
            st.error(str(error))
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("This file could not be read as a valid image. Choose a PNG or JPEG.")
